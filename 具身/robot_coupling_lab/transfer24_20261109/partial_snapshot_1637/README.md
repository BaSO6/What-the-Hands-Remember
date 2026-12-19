# One-source → 24-task transfer

- `PROTOCOL_zh.md`: frozen design, formulas, prior work and interpretation boundaries.
- `TASKS_zh.md`, `config.json`: exact 24 tasks and fixed settings.
- `core.py`: identical model initialization, masked batched decoding, simulator acquisition.
- `train_eval.py`: fixed-source data, 2 objectives × 2 parameter locations × 2 prompt conditions, paired evaluation.
- `diagnostics.py`: physical/task interaction, Fisher versus exact KL, attention paths, physical candidate branches.
- `interface_analysis.py`: probability pushforward through action decoding.
- `summarize.py`: raw-result audit and paired success/harms.
- `postprocess.py`: candidate associations and descriptive event graph.
- `verify_math.py`: algebraic checks, not empirical robot evidence.
- `launch.py`, `finalize.py`: launch only this experiment; final audit/export after actual completion.

Remote experiment: `/home/ma-user/robot_coupling_20261108/transfer24_20261109`.
Parent runtime, model and source repositories are the existing verified installation.
Run scripts through `bash /home/ma-user/robot_coupling_20261108/run_python.sh`.
Two worker logs and `results/*status.json` show progress. `results/source/complete.json` is source acquisition only; `results/models/*/complete.json` means a model has trained; `COMPLETED.json` means evaluation, diagnostics and final audit have actually finished. Lack of a result is never counted as a failed episode.

The compact export contains configuration, code, JSON/JSONL measurements and reports. Raw images, physical checkpoints, full probability arrays, hidden features and model weights remain on the cloud instance; they are not silently discarded.

The source agent is a frozen copy of the student's initial policy, not assumed to be a superior teacher. No new target task demonstration is used to train students. The base checkpoint already contains spatial task learning.
