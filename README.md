# Suspicious Session Detection

CPU-based session classification with Scikit-learn and a CSV replay pipeline.

## Quick start

Requirements: Python 3.11, Git and GNU Make.

```sh
git clone https://github.com/ndkhanhus27/suspicious-session-detection.git
cd suspicious-session-detection
make setup
make run
```

The commands use `.venv` automatically. On Windows, `python` must point to
Python 3.11; override it with `make setup PYTHON=path/to/python.exe` if needed.
The committed model is loaded without retraining.

Results are written to `outputs/predictions.csv`,
`outputs/rejected_records.jsonl` and `outputs/run_summary.json`.
Expected counts: **4,430 scored, 8 recovered, 0 rejected**. Recovered records
are included in the scored total.

## Development commands

```sh
make setup-dev
make test
make benchmark
```

Benchmark mode runs without replay delay and writes to
`outputs/stream_benchmark/`. Use `make run RATE=50 OUTPUT_DIR=outputs/run_50`
to change the replay rate and output directory.

Optional retraining: `make train` (replaces the model and evaluation outputs).

Full documentation will be added in Step 07.
