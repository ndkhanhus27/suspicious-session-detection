"""Load one trained artifact and score raw sessions without fitting."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import time
from typing import Literal

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from . import CATEGORICAL_COLUMNS
from .features import FEATURE_COLUMNS, extract_batch
from .validation import ValidationIssue, validate_record

LOGGER = logging.getLogger(__name__)


class ArtifactError(RuntimeError):
    """Startup cannot continue with a missing or incompatible artifact."""


class InferenceSystemError(RuntimeError):
    """A resource/system failure must stop the consumer."""


@dataclass(frozen=True)
class InferenceResult:
    session_id: str | None
    risk_score: float | None
    status: Literal["scored", "recovered", "rejected"]
    issues: tuple[ValidationIssue, ...]
    latency_ms: float

    @property
    def issue_codes(self) -> tuple[str, ...]:
        return tuple(sorted({issue.code for issue in self.issues if issue.should_warn}))


def load_model(model_path: Path, metadata_path: Path) -> tuple[Pipeline, dict]:
    """Validate the trusted repository artifact and metadata before reading a stream."""
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["schema_version"] != 1:
            raise ValueError("Unsupported artifact schema_version")
        if metadata["feature_columns"] != list(FEATURE_COLUMNS):
            raise ValueError("Artifact feature_columns differ from the current schema")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["model_sha256"]:
            raise ValueError("Model SHA-256 checksum mismatch")
        if metadata["dependencies"]["scikit-learn"] != version("scikit-learn"):
            raise ValueError("scikit-learn version differs from the artifact; install requirements.txt")
        model = joblib.load(model_path)
        if not isinstance(model, Pipeline) or not callable(getattr(model, "predict_proba", None)):
            raise ValueError("Expected a fitted sklearn Pipeline with predict_proba")
        check_is_fitted(model)
        preprocessor = model["preprocessor"]
        classifier = model["classifier"]
        check_is_fitted(preprocessor)
        check_is_fitted(classifier)
        if set(model.classes_) != {0, 1} or len(model.classes_) != 2:
            raise ValueError("Expected binary classes 0 and 1")
        if preprocessor.feature_names_in_.tolist() != list(FEATURE_COLUMNS):
            raise ValueError("Fitted model input columns differ from the extraction schema")
        transformed = preprocessor.get_feature_names_out().tolist()
        if transformed != metadata["transformed_feature_columns"]:
            raise ValueError("Fitted transformed features differ from metadata")
        if len(transformed) != metadata["transformed_feature_count"] or classifier.n_features_in_ != len(transformed):
            raise ValueError("Transformed feature count mismatch")
    except Exception as error:
        raise ArtifactError(f"Cannot load model artifact: {error}") from error
    LOGGER.info("Loaded model once: %s (%d transformed features)", model_path, len(transformed))
    return model, metadata


class SessionScorer:
    def __init__(
        self, model_path: Path = Path("artifacts/model.joblib"),
        metadata_path: Path = Path("artifacts/model_metadata.json"),
    ):
        self.model, self.metadata = load_model(model_path, metadata_path)
        self.positive_class_index = int(np.flatnonzero(self.model.classes_ == 1)[0])
        encoder = self.model["preprocessor"].named_transformers_["categorical"]["encoder"]
        self.known_categories = dict(zip(CATEGORICAL_COLUMNS, encoder.categories_))

    def score(self, raw_record: Mapping) -> InferenceResult:
        """Measure validation, extraction and prediction; preserve recoverable issues."""
        started = time.perf_counter()
        session_id = None
        if isinstance(raw_record, Mapping):
            value = raw_record.get("session_id")
            if isinstance(value, str) and value.strip():
                session_id = value.strip()
        issues = []

        def result(score, status):
            return InferenceResult(session_id, score, status, tuple(issues),
                                   (time.perf_counter() - started) * 1000)

        # DictReader uses a None key for extra fields. Reject this record rather
        # than silently scoring a potentially shifted CSV row.
        if isinstance(raw_record, Mapping) and None in raw_record:
            issues.append(ValidationIssue("record", "extra_csv_fields", "malformed", "Record has more fields than its CSV header"))
            return result(None, "rejected")
        try:
            validation = validate_record(raw_record)
            issues.extend(validation.issues)
            if not validation.can_score:
                return result(None, "rejected")
            record = validation.record
            session_id = record.session_id
            for column, known in self.known_categories.items():
                value = record.categorical[column]
                if value is not None and value not in known:
                    issues.append(ValidationIssue(column, "unknown_category", "compatibility_warning", "Value is outside the fitted encoder vocabulary"))
            frame = extract_batch([validation])
        except (OSError, MemoryError, SystemError) as error:
            raise InferenceSystemError(f"System failure during feature preparation: {error}") from error
        except (ValueError, TypeError, ArithmeticError, RecursionError) as error:
            issues.append(ValidationIssue("record", "feature_preparation_error", "malformed", str(error)))
            return result(None, "rejected")
        try:
            probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)
            if probabilities.shape != (1, len(self.model.classes_)):
                raise ValueError("Unexpected predict_proba output shape")
            score = float(probabilities[0, self.positive_class_index])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Risk score must be finite and between zero and one")
        except (OSError, MemoryError, SystemError) as error:
            raise InferenceSystemError(f"System failure during prediction: {error}") from error
        except Exception as error:
            issues.append(ValidationIssue("model", "prediction_error", "malformed", str(error)))
            return result(None, "rejected")
        return result(score, "recovered" if any(issue.should_warn for issue in issues) else "scored")
