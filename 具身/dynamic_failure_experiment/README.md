# Dynamic failure-event representation diagnostic

Read `REPORT_zh.md` for the outcomes and limits. `PROTOCOL.md` and `config.json` were written before running the new test sets. This folder is separate from the earlier static-quality toy.

This is a five-state, two-object partially observed process with action-conditioned transitions and noisy observations. It is not a physical robot simulator. The structured method is a Bayesian path filter with supplied topology and simulator training labels. Strong controls include current-observation and bag-summary MLPs, a GRU, all constant interventions, and a state oracle.

The matched-history experiment admits an exact information-loss argument: if opposite-outcome histories map to the same representation, a classifier cannot distinguish them, and a policy must use the same action distribution. The resulting conditional accuracy ceiling and cost lower bound are derived and checked in the report. These claims do not imply that graphs universally outperform sequence models.

## Reproduce

Use Python 3.12 and the pinned environment:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python experiment.py --output results
.venv/bin/python analyze.py --results results
.venv/bin/python verify_results.py
```

A small implementation check is available with:

```sh
.venv/bin/python experiment.py --smoke --output smoke_results
```

In the current workspace, the existing environment at `../toy_experiment/.venv/bin/python` was reused.

## Files

- `experiment.py`: generator, matched histories, learned filter, neural controls, interventions and experience updates.
- `analyze.py`: paired bootstrap, exact representation-loss bounds, figures and report.
- `verify_results.py`: saved-model replay, hidden-label/input checks, metric and rollout verification.
- `results/metrics_all_seeds.csv`: individual seed and test-condition results.
- `results/information_loss_bounds.csv`: exact paired-task cost bounds.
- `results/paired_bootstrap.csv`: confidence intervals conditional on fitted models and simulator rules.
- `results/learning_curve_all_seeds.csv`: fixed-statistics experience curves.
- `results/<seed>/`: weights, parameters, calibration thresholds, integrity checks, raw checkpoint arrays and training histories.
- `figures/`: PNG and SVG outputs.
- `proposal_preliminary_note.md`: an optional English paragraph; the original proposal was not changed.

The compact bundle excludes large raw sensor-history arrays but includes model predictions and compact checkpoint states needed to inspect the reported results. Full raw arrays are saved locally and can be regenerated from seeds and config.

`analyze.py` and `verify_results.py` can also read `compact_evaluation.npz` when full history arrays are absent. The compact file retains all checkpoint labels and paired beliefs, plus 32 sensor-history examples per condition for model replay.
