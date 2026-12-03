"""Exercise the committed artifact and recoverable inference failures."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from src import inference
from src.features import extract_batch
from src.validation import validate_record

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/model.joblib"
METADATA = ROOT / "artifacts/model_metadata.json"
RECOVERABLE_IDS = {
    "h_003290", "h_000748", "h_001175", "h_004034",
    "h_000386", "h_003196", "h_002317", "h_001300",
}


@pytest.fixture(scope="module")
def stream_rows():
    with (ROOT / "stream_sessions.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


@pytest.fixture
def scorer():
    return inference.SessionScorer(MODEL, METADATA)


def test_loaded_artifact_scores_real_session(scorer, stream_rows):
    result = scorer.score(stream_rows[0])
    assert result.session_id == stream_rows[0]["session_id"]
    assert result.status == "scored" and 0 <= result.risk_score <= 1
    assert np.isfinite(result.latency_ms) and result.latency_ms >= 0


@pytest.mark.parametrize("field", ["battery_level", "sensor_consistency"])
def test_expected_missing_does_not_mark_recovered(scorer, stream_rows, field):
    result = scorer.score({**stream_rows[0], field: ""})
    assert result.status == "scored" and not result.issue_codes
    assert any(issue.category == "expected_missing" for issue in result.issues)


def test_all_eight_nonroutine_sessions_have_finite_scores(scorer, stream_rows):
    rows = [row for row in stream_rows if row["session_id"] in RECOVERABLE_IDS]
    assert len(rows) == 8
    for row in rows:
        result = scorer.score(row)
        assert result.status == "recovered" and result.issue_codes
        assert np.isfinite(result.risk_score) and 0 <= result.risk_score <= 1


def test_missing_session_id_rejects_without_prediction(scorer, stream_rows, monkeypatch):
    monkeypatch.setattr(scorer.model, "predict_proba", lambda frame: pytest.fail("Rejected input must not reach model"))
    result = scorer.score({**stream_rows[0], "session_id": ""})
    assert result.status == "rejected" and result.risk_score is None
    assert result.session_id is None and result.issue_codes == ("missing_session_id",)


def test_unknown_category_is_recovered_against_fitted_vocabulary(scorer, stream_rows):
    result = scorer.score({**stream_rows[0], "connection_type": "satellite"})
    assert result.status == "recovered" and "unknown_category" in result.issue_codes
    assert 0 <= result.risk_score <= 1


def test_prediction_exception_is_structured_and_next_record_can_score(scorer, stream_rows, monkeypatch):
    original = scorer.model.predict_proba

    def fail(frame):
        raise RuntimeError("Bad record prediction")

    monkeypatch.setattr(scorer.model, "predict_proba", fail)
    result = scorer.score(stream_rows[0])
    assert result.status == "rejected" and result.issue_codes == ("prediction_error",)
    monkeypatch.setattr(scorer.model, "predict_proba", original)
    assert scorer.score(stream_rows[1]).status != "rejected"


def test_validator_exception_preserves_known_session_id(scorer, stream_rows, monkeypatch):
    def fail(raw):
        raise ValueError("Unexpected field value")

    monkeypatch.setattr(inference, "validate_record", fail)
    raw = {**stream_rows[0], "session_id": " traceable_session "}
    result = scorer.score(raw)
    assert result.status == "rejected" and result.session_id == "traceable_session"
    assert result.issue_codes == ("feature_preparation_error",)


@pytest.mark.parametrize("values", [
    [[0.1, np.nan]], [[0.1, np.inf]], [[0.1, -0.2]], [[0.1, 1.2]], [[0.8]],
])
def test_invalid_risk_score_or_shape_is_rejected(scorer, stream_rows, monkeypatch, values):
    monkeypatch.setattr(scorer.model, "predict_proba", lambda frame: np.array(values))
    result = scorer.score(stream_rows[0])
    assert result.status == "rejected" and result.risk_score is None
    assert "prediction_error" in result.issue_codes


@pytest.mark.parametrize("error", [MemoryError("Out of memory"), OSError("Device unavailable")])
def test_resource_errors_are_system_failures(scorer, stream_rows, monkeypatch, error):
    def fail(frame):
        raise error

    monkeypatch.setattr(scorer.model, "predict_proba", fail)
    with pytest.raises(inference.InferenceSystemError):
        scorer.score(stream_rows[0])


def test_positive_probability_column_follows_classes(stream_rows, monkeypatch):
    model, metadata = inference.load_model(MODEL, METADATA)
    model["classifier"].classes_ = np.array([1, 0])
    monkeypatch.setattr(model, "predict_proba", lambda frame: np.array([[0.8, 0.2]]))
    monkeypatch.setattr(inference, "load_model", lambda *args: (model, metadata))
    scorer = inference.SessionScorer(MODEL, METADATA)
    assert scorer.score(stream_rows[0]).risk_score == 0.8


def test_single_scores_match_batch_without_fit_or_reload(stream_rows, monkeypatch):
    original_load = inference.joblib.load
    loads = []

    def counted(path):
        loads.append(path)
        return original_load(path)

    monkeypatch.setattr(inference.joblib, "load", counted)
    scorer = inference.SessionScorer(MODEL, METADATA)
    monkeypatch.setattr(scorer.model, "fit", lambda *args: pytest.fail("Inference must not fit"))
    rows = stream_rows[:3] + [row for row in stream_rows if row["session_id"] in RECOVERABLE_IDS]
    expected = scorer.model.predict_proba(extract_batch(validate_record(row) for row in rows))[:, 1]
    actual = [scorer.score(row).risk_score for row in rows]
    assert_allclose(actual, expected, atol=1e-12)
    assert len(loads) == 1


def test_latency_measures_only_score_call(scorer, stream_rows, monkeypatch):
    ticks = iter([10.0, 10.005])
    monkeypatch.setattr(inference.time, "perf_counter", lambda: next(ticks))
    assert scorer.score(stream_rows[0]).latency_ms == pytest.approx(5)


@pytest.mark.parametrize("missing", ["model", "metadata"])
def test_missing_artifact_files_fail_fast(tmp_path, missing):
    with pytest.raises(inference.ArtifactError, match="Cannot load"):
        inference.SessionScorer(tmp_path / "missing.joblib" if missing == "model" else MODEL,
                                tmp_path / "missing.json" if missing == "metadata" else METADATA)


@pytest.mark.parametrize("field,value", [
    ("schema_version", 999), ("feature_columns", ["wrong"]),
    ("model_sha256", "wrong"), ("transformed_feature_count", 1),
    ("transformed_feature_columns", ["wrong"]),
])
def test_artifact_contract_mismatch_fails_fast(tmp_path, field, value):
    metadata = json.loads(METADATA.read_text())
    metadata[field] = value
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    with pytest.raises(inference.ArtifactError):
        inference.SessionScorer(MODEL, path)


def test_corrupt_model_with_matching_checksum_still_fails(tmp_path):
    model = tmp_path / "bad.joblib"
    model.write_bytes(b"not a serialized model")
    metadata = json.loads(METADATA.read_text())
    metadata["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    with pytest.raises(inference.ArtifactError):
        inference.SessionScorer(model, path)


def test_dependency_version_mismatch_fails_before_deserialization(tmp_path, monkeypatch):
    metadata = json.loads(METADATA.read_text())
    metadata["dependencies"]["scikit-learn"] = "0.0.0"
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    monkeypatch.setattr(inference.joblib, "load", lambda path: pytest.fail("Do not load incompatible model"))
    with pytest.raises(inference.ArtifactError, match="scikit-learn version"):
        inference.SessionScorer(MODEL, path)


def test_unfitted_pipeline_and_wrong_classes_fail_fast(monkeypatch):
    from src.train import build_model

    original, _ = inference.load_model(MODEL, METADATA)
    monkeypatch.setattr(inference.joblib, "load", lambda path: build_model())
    with pytest.raises(inference.ArtifactError):
        inference.SessionScorer(MODEL, METADATA)
    original["classifier"].classes_ = np.array([0, 2])
    monkeypatch.setattr(inference.joblib, "load", lambda path: original)
    with pytest.raises(inference.ArtifactError, match="binary classes"):
        inference.SessionScorer(MODEL, METADATA)
