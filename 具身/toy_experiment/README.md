# Local failure-event toy study

Read `REPORT_zh.md` for results and interpretation, and `PROTOCOL.md` for the design fixed before looking at test outcomes.

This is a CPU synthetic study of weak-evidence accumulation and entity binding. It is not a physical simulator, a complete failure-path graph method, or a demonstration of embodied self-improvement. The proposal itself has not been modified.

## Reproduce

Use Python 3.12 and an isolated virtual environment:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python experiment.py --output results
.venv/bin/python analyze.py --results results
.venv/bin/python verify_results.py
```

For a short implementation check:

```sh
.venv/bin/python experiment.py --smoke --output smoke_results
```

The full run uses the configuration in `config.json`; it has three seeds, 24,000 total generated trajectories across all splits, and separate development and threshold-calibration data. All models use CPU. Saved environment versions are in `results/environment.json`.

`results/<seed>/predictions.npz` and `test_inputs.npz` are local raw outputs; they can be regenerated from the saved config, code, seeds, and dependency versions. The compact result bundle excludes these large arrays and the virtual environment, and includes the source, figures, metric tables, bootstrap intervals, trained weights, and integrity checks.

The repository has no configured course GitHub remote. Add the source and compact outputs to the intended course repository when ready; the virtual environment and raw prediction arrays are excluded by `.gitignore`.
