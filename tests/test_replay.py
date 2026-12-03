"""Check sequential replay, persistence, backpressure and full-stream coverage."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src import replay
from src.inference import ArtifactError, InferenceResult, InferenceSystemError, SessionScorer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/model.joblib"
METADATA = ROOT / "artifacts/model_metadata.json"


@pytest.fixture
def raw_record():
    with (ROOT / "stream_sessions.csv").open(encoding="utf-8", newline="") as source:
        return next(csv.DictReader(source))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(path, directory, rate=0):
    return replay.run_replay(path, MODEL, METADATA, directory, rate)


def test_csv_iterator_preserves_order_and_raw_empty_values(tmp_path, raw_record):
    path = tmp_path / "stream.csv"
    records = [{**raw_record, "session_id": "first", "battery_level": ""},
               {**raw_record, "session_id": "last", "handshake_ms": "N/A"}]
    write_csv(path, records)
    iterator = replay.replay_sessions(path)
    assert iter(iterator) is iterator
    assert list(iterator) == records


def test_bad_records_do_not_block_later_records_and_outputs_match(tmp_path, raw_record, caplog):
    path = tmp_path / "stream.csv"
    records = [
        {**raw_record, "session_id": "first", "battery_level": ""},
        {**raw_record, "session_id": "recover", "sensor_payload": "broken"},
        {**raw_record, "session_id": ""},
        {**raw_record, "session_id": "extra_fields"},
        {**raw_record, "session_id": "last"},
    ]
    with path.open("w", encoding="utf-8", newline="") as source:
        writer = csv.writer(source)
        writer.writerow(records[0].keys())
        for index, record in enumerate(records):
            writer.writerow(list(record.values()) + (["extra"] if index == 3 else []))
    output = tmp_path / "output"
    summary = run(path, output)
    with (output / "predictions.csv").open(newline="") as source:
        predictions = list(csv.DictReader(source))
    rejected = [json.loads(line) for line in (output / "rejected_records.jsonl").read_text().splitlines()]
    assert [row["session_id"] for row in predictions] == ["first", "recover", "last"]
    assert [row["status"] for row in predictions] == ["scored", "recovered", "scored"]
    assert [row["row_number"] for row in rejected] == [3, 4]
    assert rejected[0]["issue_codes"] == ["missing_session_id"]
    assert rejected[1]["issue_codes"] == ["extra_csv_fields"]
    assert summary["total_records"] == 5
    assert summary["scored_records"] == 3 and summary["rejected_records"] == 2
    assert summary["clean_records"] == 2 and summary["recovered_records"] == 1
    assert summary["expected_missing_counts"] == {"battery_level": 1}
    assert summary["completed"] is True
    assert not any("battery_level" in record.message for record in caplog.records)
    assert json.loads((output / "run_summary.json").read_text()) == summary


@pytest.mark.parametrize("header_only", [False, True])
def test_empty_input_finishes_with_zero_counts(tmp_path, raw_record, header_only):
    path = tmp_path / "empty.csv"
    path.write_text(",".join(raw_record) + "\n" if header_only else "")
    summary = run(path, tmp_path / "out")
    assert summary["completed"] and summary["total_records"] == 0
    assert summary["throughput_records_per_second"] == 0
    assert summary["mean_latency_ms"] is None and summary["p99_latency_ms"] is None
    assert (tmp_path / "out/rejected_records.jsonl").read_text() == ""


def test_missing_input_and_invalid_header_write_failed_summary_only(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "missing.csv", tmp_path / "out")
    path = tmp_path / "bad.csv"
    path.write_text("wrong,header\n1,2\n")
    with pytest.raises(ValueError, match="header columns"):
        run(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out/run_summary.json").read_text())
    assert not summary["completed"] and summary["total_records"] == 0
    assert summary["error"]["type"] == "ValueError"
    assert not (tmp_path / "out/predictions.csv").exists()


def test_broken_csv_quoting_fails_without_false_completion(tmp_path, raw_record):
    path = tmp_path / "broken.csv"
    write_csv(path, [raw_record])
    with path.open("a") as source:
        source.write('"unclosed quoted field\n')
    with pytest.raises(csv.Error):
        run(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out/run_summary.json").read_text())
    assert not summary["completed"] and summary["scored_records"] == 1


def test_artifact_failure_happens_before_stream_iteration(tmp_path, raw_record, monkeypatch):
    path = tmp_path / "stream.csv"
    write_csv(path, [raw_record])

    def fail(*args):
        raise ArtifactError("bad artifact")

    monkeypatch.setattr(replay, "SessionScorer", fail)
    monkeypatch.setattr(replay, "replay_sessions", lambda path: pytest.fail("Do not read stream before model checks"))
    with pytest.raises(ArtifactError):
        run(path, tmp_path / "out")


def test_prediction_exception_rejects_one_record_then_continues(tmp_path, raw_record, monkeypatch):
    path = tmp_path / "stream.csv"
    write_csv(path, [{**raw_record, "session_id": "bad"}, {**raw_record, "session_id": "good"}])
    scorer = SessionScorer(MODEL, METADATA)
    original = scorer.model.predict_proba
    calls = 0

    def fail_once(frame):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("One record failed")
        return original(frame)

    monkeypatch.setattr(scorer.model, "predict_proba", fail_once)
    monkeypatch.setattr(replay, "SessionScorer", lambda *args: scorer)
    summary = run(path, tmp_path / "out")
    assert summary["completed"] and summary["rejected_records"] == summary["scored_records"] == 1


def test_output_write_failure_stops_and_marks_run_failed(tmp_path, raw_record, monkeypatch):
    path = tmp_path / "stream.csv"
    write_csv(path, [raw_record])
    original = csv.DictWriter.writerow

    def fail(self, row):
        if isinstance(row.get("risk_score"), float):
            raise OSError("Disk full")
        return original(self, row)

    monkeypatch.setattr(csv.DictWriter, "writerow", fail)
    with pytest.raises(OSError, match="Disk full"):
        run(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out/run_summary.json").read_text())
    assert not summary["completed"] and summary["error"]["type"] == "OSError"
    assert summary["scored_records"] == 0


def test_system_inference_failure_stops_replay(tmp_path, raw_record, monkeypatch):
    path = tmp_path / "stream.csv"
    write_csv(path, [raw_record])

    def fail(self, raw):
        raise InferenceSystemError("Resource unavailable")

    monkeypatch.setattr(SessionScorer, "score", fail)
    with pytest.raises(InferenceSystemError):
        run(path, tmp_path / "out")
    assert not json.loads((tmp_path / "out/run_summary.json").read_text())["completed"]


def test_failed_run_latency_counts_only_returned_results(tmp_path, raw_record, monkeypatch):
    path = tmp_path / "stream.csv"
    write_csv(path, [{**raw_record, "session_id": str(index)} for index in range(3)])
    calls = 0

    def score(self, raw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InferenceSystemError("Resource failure on second record")
        return InferenceResult(raw["session_id"], 0.1, "scored", (), 10.0)

    monkeypatch.setattr(SessionScorer, "score", score)
    monkeypatch.setattr(replay, "LATENCY_WINDOW", 1)
    with pytest.raises(InferenceSystemError):
        run(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out/run_summary.json").read_text())
    assert not summary["completed"] and summary["total_records"] == 2
    assert summary["latency_count"] == summary["latency_samples"] == 1
    assert summary["mean_latency_ms"] == summary["p99_latency_ms"] == 10
    assert summary["latency_percentiles_scope"] == "all_records"


@pytest.mark.parametrize("failure", ["missing_input", "missing_model", "invalid_header"])
def test_startup_failure_replaces_previous_success_summary(tmp_path, raw_record, failure):
    path = tmp_path / "stream.csv"
    write_csv(path, [raw_record])
    output = tmp_path / "out"
    output.mkdir()
    (output / "run_summary.json").write_text(json.dumps({"completed": True, "run_id": "old"}))
    previous_predictions = "previous run output\n"
    (output / "predictions.csv").write_text(previous_predictions)
    model = MODEL
    expected_error = FileNotFoundError
    if failure == "missing_input":
        path = tmp_path / "missing.csv"
    elif failure == "missing_model":
        model = tmp_path / "missing.joblib"
        expected_error = ArtifactError
    else:
        path.write_text("wrong,header\n1,2\n")
        expected_error = ValueError
    with pytest.raises(expected_error):
        replay.run_replay(path, model, METADATA, output, rate=0)
    summary = json.loads((output / "run_summary.json").read_text())
    assert not summary["completed"] and summary["run_id"] != "old"
    assert summary["total_records"] == 0 and summary["latency_count"] == 0
    assert summary["mean_latency_ms"] is None and summary["error"]
    assert (output / "predictions.csv").read_text() == previous_predictions


@pytest.mark.parametrize("protected_file", ["input", "model", "metadata"])
def test_summary_path_cannot_overwrite_input_or_artifact(tmp_path, raw_record, protected_file):
    path = tmp_path / "stream.csv"
    write_csv(path, [raw_record])
    output = tmp_path / "out"
    output.mkdir()
    summary_path = output / "run_summary.json"
    paths = {"input": path, "model": MODEL, "metadata": METADATA}
    original = paths[protected_file].read_bytes()
    summary_path.write_bytes(original)
    paths[protected_file] = summary_path
    with pytest.raises(ValueError, match="must not overwrite"):
        replay.run_replay(paths["input"], paths["model"], paths["metadata"], output, rate=0)
    assert summary_path.read_bytes() == original


@pytest.mark.parametrize("rate", [-1, float("nan"), float("inf")])
def test_invalid_rates_fail_fast(tmp_path, rate):
    with pytest.raises(ValueError, match="rate"):
        run(tmp_path / "unused.csv", tmp_path / "out", rate=rate)


@pytest.mark.parametrize("processing_time,rate,expected_starts", [
    (0.02, 10, [0, 0.1, 0.2]),
    (0.2, 10, [0, 0.2, 0.4]),
    (0.02, 0, [0, 0.02, 0.04]),
])
def test_rate_limit_and_natural_backpressure(tmp_path, raw_record, monkeypatch, processing_time, rate, expected_starts):
    path = tmp_path / "stream.csv"
    write_csv(path, [{**raw_record, "session_id": str(index)} for index in range(3)])
    clock = [0.0]
    starts = []

    class FakeScorer:
        metadata = {"model_sha256": "test"}

        def score(self, raw):
            starts.append(clock[0])
            clock[0] += processing_time
            return InferenceResult(raw["session_id"], 0.1, "scored", (), processing_time * 1000)

    def sleep(seconds):
        assert seconds >= 0
        clock[0] += seconds

    monkeypatch.setattr(replay, "SessionScorer", lambda *args: FakeScorer())
    monkeypatch.setattr(replay.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(replay.time, "sleep", sleep)
    summary = run(path, tmp_path / "out", rate=rate)
    assert summary["scored_records"] == 3
    np.testing.assert_allclose(starts, expected_starts)
    assert summary["mean_latency_ms"] == pytest.approx(processing_time * 1000)


def test_full_stream_artifact_scoring_has_complete_ordered_output(tmp_path):
    source = ROOT / "stream_sessions.csv"
    model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    summary = run(source, tmp_path / "out")
    with source.open(encoding="utf-8", newline="") as file:
        input_ids = [row["session_id"] for row in csv.DictReader(file)]
    with (tmp_path / "out/predictions.csv").open(newline="") as file:
        predictions = list(csv.DictReader(file))
    output_ids = [row["session_id"] for row in predictions]
    assert input_ids == output_ids and len(set(output_ids)) == 4430
    assert summary["total_records"] == summary["scored_records"] == 4430
    assert summary["clean_records"] == 4422 and summary["recovered_records"] == 8
    assert summary["rejected_records"] == 0 and summary["completed"]
    assert summary["expected_missing_counts"] == {"battery_level": 327, "sensor_consistency": 181}
    assert summary["nonroutine_issue_counts"] == {
        "sensor_payload.invalid_json": 2, "event_ts.missing_timestamp": 2,
        "retry_count.invalid_numeric": 2, "handshake_ms.missing_numeric": 2,
    }
    assert {row["session_id"] for row in predictions if row["status"] == "recovered"} == {
        "h_003290", "h_000748", "h_001175", "h_004034", "h_000386", "h_003196", "h_002317", "h_001300",
    }
    assert all(np.isfinite(float(row["risk_score"])) and 0 <= float(row["risk_score"]) <= 1 for row in predictions)
    assert all(np.isfinite(summary[key]) and summary[key] >= 0 for key in (
        "mean_latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms", "throughput_records_per_second",
    ))
    assert summary["latency_samples"] == 4430
    assert (tmp_path / "out/rejected_records.jsonl").stat().st_size == 0
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == model_hash


def test_cli_runs_without_notebook_or_retraining(tmp_path, raw_record):
    path = tmp_path / "stream.csv"
    write_csv(path, [raw_record])
    result = subprocess.run([
        sys.executable, "-m", "src.replay", "--input", str(path),
        "--model", str(MODEL), "--metadata", str(METADATA),
        "--output-dir", str(tmp_path / "out"), "--rate", "0",
    ], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "out/run_summary.json").read_text())["scored_records"] == 1
