"""Account-grouped baseline evaluation and final model export.

Run from the project root: python -m src.train
The artifact accepts extracted features, not raw sessions. Inference must reuse
src.validation and src.features before calling predict_proba.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from . import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from .features import FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS, extract_batch
from .preprocessing import build_preprocessor
from .validation import validate_record

LOGGER = logging.getLogger(__name__)
METRIC_NAMES = ("average_precision", "roc_auc", "precision", "recall", "f1")


@dataclass
class TrainingData:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    session_ids: pd.Series
    issue_counts: dict[str, int]


def prepare_training_data(raw: pd.DataFrame) -> TrainingData:
    """Keep source order and fail fast rather than drop rejected training rows."""
    required = set(NUMERIC_COLUMNS) | set(CATEGORICAL_COLUMNS) | {
        "session_id", "account_id", "event_ts", "sensor_payload",
        "granted_permissions", "client_ua", "label",
    }
    missing_columns = required - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing training columns: {sorted(missing_columns)}")
    if raw.empty:
        raise ValueError("Training data is empty")
    raw = raw.reset_index(drop=True)
    labels = raw["label"].astype("string").str.strip()
    if not labels.isin(["0", "1"]).all():
        raise ValueError("Training labels must be present and equal to 0 or 1")
    y = labels.astype("int64").rename("label")
    if y.nunique() != 2:
        raise ValueError("Training data must contain both label classes")
    groups = raw["account_id"].astype("string").str.strip()
    if groups.isna().any() or groups.eq("").any():
        raise ValueError("Training account IDs must be present")

    results = [validate_record(row) for row in raw.to_dict("records")]
    for index, result in enumerate(results):
        if not result.can_score:
            codes = ", ".join(issue.code for issue in result.issues)
            raise ValueError(f"Rejected training record at row {index}: {codes}")
    session_ids = pd.Series([result.record.session_id for result in results], name="session_id")
    if session_ids.duplicated().any():
        raise ValueError("Training session IDs must be unique after normalization")
    X = extract_batch(results)
    if not (len(X) == len(y) == len(groups) == len(session_ids)):
        raise ValueError("Training features and metadata have different lengths")
    if not all(X.index.equals(values.index) for values in (y, groups, session_ids)):
        raise ValueError("Training features and metadata indexes are not aligned")
    if session_ids.tolist() != raw["session_id"].astype("string").str.strip().tolist():
        raise ValueError("Training session order changed during extraction")
    counts = Counter(issue.category for result in results for issue in result.issues)
    return TrainingData(X, y, groups, session_ids, dict(counts))


def build_model(random_state: int = 42) -> Pipeline:
    """Create fresh preprocessing and a fixed, unweighted baseline classifier."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(
            solver="lbfgs", C=1.0, max_iter=1000,
            class_weight=None, random_state=random_state,
        )),
    ])


def _fit(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> None:
    # Never report an unconverged fit as a successful baseline.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)


def build_splitter(n_splits: int = 5) -> StratifiedGroupKFold:
    """Use deterministic stratification without the 1.6.1 shuffle mapping bug.

    See https://github.com/scikit-learn/scikit-learn/issues/32478.
    Fold configuration is fixed before model evaluation; no seed search.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=False)


def calculate_metrics(y, scores, threshold: float = 0.5) -> dict:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError("Risk scores must be one-dimensional")
    if len(y) != len(scores) or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Expected one finite risk score in [0, 1] per label")
    if set(np.asarray(y)) != {0, 1}:
        raise ValueError("Metrics require both label classes")
    predicted = scores >= threshold
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def evaluate_model(
    data: TrainingData, n_splits: int = 5, random_state: int = 42,
    threshold: float = 0.5,
) -> tuple[dict, pd.DataFrame]:
    """Generate one OOF prediction per row, with account isolation in every fold."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    if n_splits < 2 or data.groups.nunique() < n_splits:
        raise ValueError("Need at least two folds and at least one account per fold")
    splitter = build_splitter(n_splits)
    splits = list(splitter.split(data.X, data.y, groups=data.groups))
    # Validate all splits before fitting any model.
    coverage = np.zeros(len(data.X), dtype=int)
    for train_indices, valid_indices in splits:
        if set(data.groups.iloc[train_indices]) & set(data.groups.iloc[valid_indices]):
            raise ValueError("Account overlap detected within a fold")
        if any(data.y.iloc[indices].nunique() != 2 for indices in (train_indices, valid_indices)):
            raise ValueError("Each training and validation fold must contain both label classes")
        coverage[valid_indices] += 1
    if not np.all(coverage == 1):
        raise ValueError("Every training row must appear in validation exactly once")

    scores = np.full(len(data.X), np.nan)
    fold_ids = np.full(len(data.X), -1, dtype=int)
    fold_results = []
    for fold, (train_indices, valid_indices) in enumerate(splits, start=1):
        model = build_model(random_state)
        _fit(model, data.X.iloc[train_indices], data.y.iloc[train_indices])
        fold_scores = model.predict_proba(data.X.iloc[valid_indices])[:, 1]
        scores[valid_indices] = fold_scores
        fold_ids[valid_indices] = fold
        metrics = calculate_metrics(data.y.iloc[valid_indices], fold_scores, threshold)
        fold_results.append({
            "fold": fold,
            "train_rows": len(train_indices), "validation_rows": len(valid_indices),
            "train_accounts": int(data.groups.iloc[train_indices].nunique()),
            "validation_accounts": int(data.groups.iloc[valid_indices].nunique()),
            "account_overlap": 0,
            "train_positives": int(data.y.iloc[train_indices].sum()),
            "validation_positives": int(data.y.iloc[valid_indices].sum()),
            "train_positive_rate": float(data.y.iloc[train_indices].mean()),
            "validation_positive_rate": float(data.y.iloc[valid_indices].mean()),
            **metrics,
        })
        LOGGER.info(
            "Fold %d/%d: %d validation rows, %d positives; AP=%.4f ROC-AUC=%.4f",
            fold, n_splits, len(valid_indices), int(data.y.iloc[valid_indices].sum()),
            metrics["average_precision"], metrics["roc_auc"],
        )

    summary = {
        metric: {
            "mean": float(np.mean([result[metric] for result in fold_results])),
            "std": float(np.std([result[metric] for result in fold_results], ddof=1)),
        }
        for metric in METRIC_NAMES
    }
    report = {
        "primary_metric": "average_precision", "threshold": threshold,
        "threshold_policy": "Fixed before evaluation; no threshold tuning",
        "validation": {
            "method": "StratifiedGroupKFold", "n_splits": n_splits,
            "group_column": "account_id", "shuffle": False, "random_state": None,
            "split_policy": "Deterministic nonshuffled split; selected for valid stratification, not model metrics",
            "shuffle_workaround_reference": "https://github.com/scikit-learn/scikit-learn/issues/32478",
            "std_definition": "Sample standard deviation across folds (ddof=1)",
        },
        "rows": len(data.X), "accounts": int(data.groups.nunique()),
        "positive_count": int(data.y.sum()), "positive_rate": float(data.y.mean()),
        "folds": fold_results, "fold_summary": summary,
        "oof_metrics": calculate_metrics(data.y, scores, threshold),
        "interpretation": "Cross-validation estimates performance on unseen accounts in this dataset; it is not an independent future-time test.",
    }
    oof = pd.DataFrame({
        "session_id": data.session_ids, "account_id": data.groups,
        "label": data.y, "risk_score": scores, "fold": fold_ids,
    })
    return report, oof


def _write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_training(
    input_path: Path = Path("sessions_train.csv"),
    artifact_dir: Path = Path("artifacts"), output_dir: Path = Path("outputs"),
    n_splits: int = 5, random_state: int = 42, threshold: float = 0.5,
) -> dict:
    started = time.perf_counter()
    input_path, artifact_dir, output_dir = map(Path, (input_path, artifact_dir, output_dir))
    raw = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    data = prepare_training_data(raw)
    LOGGER.info("Prepared %d sessions, %d accounts, %d positives", len(data.X), data.groups.nunique(), data.y.sum())
    report, oof = evaluate_model(data, n_splits, random_state, threshold)
    final_model = build_model(random_state)
    _fit(final_model, data.X, data.y)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    joblib.dump(final_model, model_path)
    transformed_names = final_model["preprocessor"].get_feature_names_out().tolist()
    with input_path.open("rb") as source:
        input_hash = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": input_path.name, "input_sha256": input_hash,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")},
        "training_rows": len(data.X), "training_accounts": int(data.groups.nunique()),
        "training_issue_counts": data.issue_counts,
        "random_state": random_state, "threshold": threshold,
        "validation": report["validation"],
        "input_contract": "ValidationResult -> extract_batch -> 71-column DataFrame; do not pass raw CSV fields to model.predict_proba",
        "feature_columns": list(FEATURE_COLUMNS),
        "numeric_feature_columns": list(NUMERIC_FEATURE_COLUMNS),
        "categorical_columns": list(CATEGORICAL_COLUMNS),
        "transformed_feature_columns": transformed_names,
        "transformed_feature_count": len(transformed_names),
        "classifier": "LogisticRegression",
        "classifier_parameters": final_model["classifier"].get_params(),
        "classifier_iterations": final_model["classifier"].n_iter_.tolist(),
        "final_fit": "Fresh pipeline refitted on all labelled rows after cross-validation",
        "evaluation_file": "metrics.json", "duration_seconds": time.perf_counter() - started,
    }
    _write_json(artifact_dir / "model_metadata.json", metadata)
    _write_json(output_dir / "metrics.json", report)
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    LOGGER.info("OOF AP=%.4f; fold AP=%.4f +/- %.4f", report["oof_metrics"]["average_precision"], report["fold_summary"]["average_precision"]["mean"], report["fold_summary"]["average_precision"]["std"])
    LOGGER.info("Saved model and metadata to %s; metrics and OOF predictions to %s", artifact_dir, output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run_training(args.input, args.artifact_dir, args.output_dir, args.n_splits, args.random_state, args.threshold)
    except (ValueError, OSError, ConvergenceWarning) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
