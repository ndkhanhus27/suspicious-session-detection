# Suspicious Session Detection

CPU-based Logistic Regression and a fault-tolerant CSV replay pipeline.
Training and inference share validation and feature extraction code.

## How to run

Requires **Python 3.11**, Git and GNU Make. Tested on Windows with Python 3.11.0;
Linux/macOS execution has not been verified.

On Windows, install missing prerequisites with WinGet, then open a new terminal:

```cmd
winget install --exact --id Python.Python.3.11
winget install --exact --id Git.Git
winget install --exact --id ezwinports.make
```

From a fresh checkout:

```sh
git clone https://github.com/ndkhanhus27/suspicious-session-detection.git
cd suspicious-session-detection
make setup
make run
```

`make setup` creates `.venv` and installs pinned runtime dependencies. No manual
activation is needed. Python defaults to `python` on Windows and `python3.11`
on Unix; override with `make setup PYTHON=path/to/python3.11` if needed.
No external services, notebooks or retraining are required.

Expected completion: **4,430 scored, including 8 recovered, and 0 rejected**.
Recovery warnings are expected. A successful run exits with code 0 and writes:

| File | Contents |
|---|---|
| `outputs/predictions.csv` | `session_id`, `risk_score`, `status`, `issue_codes`, `latency_ms` |
| `outputs/rejected_records.jsonl` | Unrecoverable records and structured errors; empty for the provided stream |
| `outputs/run_summary.json` | Completion status, counters, throughput, latency and model checksum |

`risk_score` is the model's estimated probability of label 1 (suspicious).
`recovered` describes input repair, not the predicted class. Check
`completed: true` in the summary; files from an interrupted run may be partial.
A new run overwrites files in its output directory.

```sh
make run RATE=50 OUTPUT_DIR=outputs/run_50
make benchmark
```

`RATE` limits replay starts per second; actual throughput can be lower.
Benchmark mode removes replay delay and writes to `outputs/stream_benchmark/`.

## Model and evaluation

The baseline uses 15,368 labelled sessions, including 646 suspicious sessions
(4.2%). Feature extraction produces 71 fields:

- **Sensor JSON:** sensor presence, count, per-sensor mean/variance/sample count
  and aggregate variance, capturing availability and reading patterns.
- **Permissions:** count and multi-hot indicators of granted capabilities.
- **Client UA:** normalize inconsistent formats and extract version components.
- **Time:** cyclical UTC hour/weekday and supplied hour, preserving periodicity.
- **Other fields:** numerical measurements and three categorical columns.

Numeric features use training medians and standard scaling; categoricals use a
missing-value token and one-hot encoding with unknown-category support.
`session_id` and `account_id` are excluded from model inputs. The classifier is
L2 Logistic Regression (`C=1`, no class weighting or resampling).

Five-fold `StratifiedGroupKFold`, grouped by `account_id`, evaluates unseen
accounts because the stream contains different accounts. Each fold fits fresh
preprocessing and a classifier, preventing learned preprocessing leakage.
Splits use `shuffle=False` to avoid the pinned Scikit-learn version's group
shuffle mapping issue, documented in `src/train.py`.

Average Precision (AP) is primary because positives are rare; accuracy would be
misleading. Precision, recall and F1 use a fixed 0.5 threshold, without tuning.

| Metric | Out-of-fold result |
|---|---:|
| AP | 0.8897 |
| ROC-AUC | 0.9848 |
| Precision | 0.8584 |
| Recall | 0.7786 |
| F1 | 0.8166 |

Fold AP is **0.8861 +/- 0.0450** (mean and sample standard deviation).
See `outputs/metrics.json`, `outputs/oof_predictions.csv` and
`notebooks/04_model_evaluation.ipynb` for details.

These results estimate performance on unseen accounts under similar data
conditions. The main uncertainty is transfer from synthetic data to future
traffic: there is no independent future-time test, stream labels are unavailable,
and probability calibration has not been evaluated.

## Streaming design and failures

```text
CSV iterator -> validate/normalize -> extract features -> fitted pipeline -> CSV
                         |                                      |
                  recover or reject                    counters and summary
```

A synchronous loop scores one session at a time in input order. This keeps
memory bounded and dependencies small; a slow consumer naturally slows replay.
The trade-off is serial throughput and no durable message broker. At 100x volume,
measure the bottleneck first, then consider batching and broker-backed workers.

After cross-validation, training refits on all labelled data and exports
`artifacts/model.joblib` (fitted preprocessing plus classifier) and matching
metadata. Inference loads the committed artifact once, verifies its checksum,
feature schema and Scikit-learn version, then reuses `src/` validation/extraction.

- Malformed JSON, missing timestamps and invalid numeric values become missing
  features with warnings; fitted imputers allow scoring to continue.
- Unrecoverable records are written to the rejection file; later records continue.
- Missing/incompatible models, output I/O failures and system resource errors stop
  the run with a nonzero exit and a failed summary when it can be written.
- Broken CSV quoting fails clearly because record boundaries cannot be recovered
  safely. Startup resets the summary; older prediction files may remain.

Production would need durable ingestion, checkpoint/replay and idempotency,
monitoring and alerting, drift/calibration checks, artifact rollout controls,
and explicit throughput/latency targets.

## Development

```sh
make setup-dev
make test
```

The suite covers validation, features, fold isolation, artifact compatibility,
record recovery, failure handling and full-stream output completeness.
Development dependencies include Pytest and JupyterLab. Notebooks document EDA,
feature design and evaluation; they are not required for inference.

Optional: `make train` reruns validation and replaces the model, metadata, metrics
and OOF predictions. Commit these outputs together. `make run` never trains.
