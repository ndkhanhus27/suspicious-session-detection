"""Synchronous CSV replay with incremental output and natural backpressure.

Run: python -m src.replay --rate 100 --output-dir outputs/stream_rate100
Benchmark: python -m src.replay --rate 0 --output-dir outputs/stream_benchmark
Rate is an upper bound; a slow consumer delays the next record without drops.
Outputs are overwritten in the selected directory. No checkpoint/resume or
power-loss durability is provided. Python buffers are flushed per record.
The summary is reset before startup checks; prediction files are replaced only
after startup succeeds. Treat outputs as complete only when completed is true.
"""

import argparse
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timezone
import csv
from itertools import chain
import json
import logging
import math
from pathlib import Path
import time
import uuid

import numpy as np

from . import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from .inference import ArtifactError, InferenceSystemError, SessionScorer

LOGGER = logging.getLogger(__name__)
RAW_COLUMNS = set(NUMERIC_COLUMNS) | set(CATEGORICAL_COLUMNS) | {
    "session_id", "account_id", "event_ts", "sensor_payload", "granted_permissions", "client_ua",
}
PREDICTION_COLUMNS = ("session_id", "risk_score", "status", "issue_codes", "latency_ms")
LATENCY_WINDOW = 10000


def replay_sessions(input_path: Path):
    """Yield raw text fields in CSV order, preserving empty strings.

    An empty/header-only file is a completed zero-record run. Invalid header
    or CSV quoting is a file error: arbitrary quoted rows cannot be safely
    resynchronized. Malformed values inside intact CSV rows are recoverable.
    """
    with Path(input_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames is None:
            return
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Duplicate CSV header columns")
        missing = RAW_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing stream header columns: {sorted(missing)}")
        yield from reader


def _write_summary(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_replay(
    input_path: Path = Path("stream_sessions.csv"),
    model_path: Path = Path("artifacts/model.joblib"),
    metadata_path: Path = Path("artifacts/model_metadata.json"),
    output_dir: Path = Path("outputs"), rate: float = 100,
) -> dict:
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Replay rate must be finite and nonnegative")
    input_path, model_path, metadata_path, output_dir = map(Path, (input_path, model_path, metadata_path, output_dir))
    output_paths = [output_dir / name for name in ("predictions.csv", "rejected_records.jsonl", "run_summary.json")]
    protected = {path.resolve() for path in (input_path, model_path, metadata_path)}
    if any(path.resolve() in protected for path in output_paths):
        raise ValueError("Output paths must not overwrite the input or model artifact")

    # Path protection must run before even the initial summary is written.
    # Reset completion before loading the model or inspecting the CSV header,
    # so a failed startup cannot leave a previous run looking successful.
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "run_summary.json"
    summary = {
        "run_id": uuid.uuid4().hex, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": 0, "scored_records": 0, "clean_records": 0,
        "recovered_records": 0, "rejected_records": 0,
        "expected_missing_counts": {}, "nonroutine_issue_counts": {},
        "configured_rate": rate, "duration_seconds": 0.0,
        "duration_scope": "Startup, replay and output I/O; excludes final summary serialization",
        "throughput_records_per_second": 0.0,
        "mean_latency_ms": None, "p50_latency_ms": None,
        "p95_latency_ms": None, "p99_latency_ms": None,
        "latency_scope": "Validation, feature extraction, prediction; excludes rate sleep and output I/O",
        "latency_percentiles_scope": "all_records",
        "model_sha256": None,
        "completed": False,
    }
    _write_summary(summary_path, summary)
    expected_counts, nonroutine_counts = Counter(), Counter()
    latencies = deque(maxlen=LATENCY_WINDOW)
    latency_sum = 0.0
    latency_count = 0
    started = time.perf_counter()
    last_record_started = None
    records = None

    def update_timing():
        elapsed = time.perf_counter() - started
        summary["duration_seconds"] = elapsed
        summary["throughput_records_per_second"] = summary["total_records"] / elapsed if elapsed else 0.0
        summary["expected_missing_counts"] = dict(expected_counts)
        summary["nonroutine_issue_counts"] = dict(nonroutine_counts)
        summary["latency_samples"] = len(latencies)
        summary["latency_count"] = latency_count
        summary["mean_latency_ms"] = latency_sum / latency_count if latency_count else None
        if latencies:
            for percentile in (50, 95, 99):
                summary[f"p{percentile}_latency_ms"] = float(np.percentile(latencies, percentile))
        if latency_count > LATENCY_WINDOW:
            summary["latency_percentiles_scope"] = f"last_{LATENCY_WINDOW}_records"

    try:
        if not input_path.is_file():
            raise FileNotFoundError(f"Stream input does not exist: {input_path}")
        scorer = SessionScorer(model_path, metadata_path)
        summary["model_sha256"] = scorer.metadata["model_sha256"]
        records = replay_sessions(input_path)
        first = next(records, None)  # Validate header before opening prediction files.
        rate_description = f"{rate} records/s" if rate else "unlimited (no replay delay)"
        LOGGER.info("Replay started: input=%s rate=%s output=%s", input_path, rate_description, output_dir)
        with output_paths[0].open("w", encoding="utf-8", newline="") as predictions, output_paths[1].open("w", encoding="utf-8") as rejected:
            writer = csv.DictWriter(predictions, fieldnames=PREDICTION_COLUMNS)
            writer.writeheader()
            predictions.flush()
            iterator = chain([first], records) if first is not None else iter(())
            for row_number, raw in enumerate(iterator, start=1):
                if rate and last_record_started is not None:
                    delay = last_record_started + 1 / rate - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                last_record_started = time.perf_counter()
                summary["total_records"] += 1
                result = scorer.score(raw)
                latencies.append(result.latency_ms)
                latency_sum += result.latency_ms
                latency_count += 1
                for issue in result.issues:
                    if issue.category == "expected_missing":
                        expected_counts[issue.column] += 1
                    else:
                        nonroutine_counts[f"{issue.column}.{issue.code}"] += 1
                if result.status == "rejected":
                    rejected.write(json.dumps({
                        "row_number": row_number, "session_id": result.session_id,
                        "issue_codes": result.issue_codes,
                        "issues": [asdict(issue) for issue in result.issues],
                        "latency_ms": result.latency_ms,
                    }, allow_nan=False) + "\n")
                    rejected.flush()
                    summary["rejected_records"] += 1
                    LOGGER.error("Rejected record %d session=%s codes=%s", row_number, result.session_id, result.issue_codes)
                else:
                    writer.writerow({
                        "session_id": result.session_id, "risk_score": result.risk_score,
                        "status": result.status, "issue_codes": ";".join(result.issue_codes),
                        "latency_ms": result.latency_ms,
                    })
                    predictions.flush()
                    summary["scored_records"] += 1
                    key = "recovered_records" if result.status == "recovered" else "clean_records"
                    summary[key] += 1
                    if result.status == "recovered":
                        LOGGER.warning("Recovered record %d session=%s codes=%s", row_number, result.session_id, result.issue_codes)
                if row_number % 1000 == 0:
                    LOGGER.info("Processed %d records", row_number)
        if summary["total_records"] != summary["scored_records"] + summary["rejected_records"]:
            raise RuntimeError("Record accounting mismatch")
        if summary["scored_records"] != summary["clean_records"] + summary["recovered_records"]:
            raise RuntimeError("Scored-record accounting mismatch")
        summary["completed"] = True
        update_timing()
        _write_summary(summary_path, summary)
    except BaseException as error:
        summary["completed"] = False
        summary["error"] = {"type": type(error).__name__, "message": str(error)}
        update_timing()
        try:
            _write_summary(summary_path, summary)
        except OSError:
            LOGGER.error("Could not persist failed-run summary")
        LOGGER.error("Replay stopped: %s", error)
        raise
    finally:
        if records is not None:
            records.close()
    LOGGER.info("Replay completed: total=%d scored=%d recovered=%d rejected=%d throughput=%.2f records/s",
                summary["total_records"], summary["scored_records"], summary["recovered_records"],
                summary["rejected_records"], summary["throughput_records_per_second"])
    LOGGER.info("Predictions saved: %s", output_paths[0])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("stream_sessions.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/model_metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--rate", type=float, default=100)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run_replay(args.input, args.model, args.metadata, args.output_dir, args.rate)
    except (OSError, ValueError, csv.Error, ArtifactError, InferenceSystemError, RuntimeError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Replay interrupted\n")


if __name__ == "__main__":
    main()
