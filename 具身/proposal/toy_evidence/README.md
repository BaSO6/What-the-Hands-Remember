# Evidence for the completed preliminary toy

These files are copied from the verified dynamic experiment, without retraining or selecting new test results for this proposal revision.

- `metrics_all_seeds.csv`: results for seeds 3101, 3102 and 3103, including all controls.
- `information_loss_bounds.csv`: paired-history accuracy ceilings and conditional action-cost lower bounds.
- `learning_curve_all_seeds.csv`: fixed-size-statistics experience updates.
- `paired_bootstrap.csv`: uncertainty intervals conditional on the fitted models and specified simulator.
- `config.json`, `PROTOCOL.md`, `PROPOSITION.md`: design, assumptions and scope of the conditional proof.
- `verification.json`: saved-model replay, no-label-input checks, and analytic/Monte Carlo consistency results.

The proposal table is generated from `metrics_all_seeds.csv` by `make_toy_table.py` in the parent directory. It reports binary checkpoint accuracy on balanced pairs, mean and sample SD across three seeds. A five-state supervised target was used during training; the reported binary decision is whether the checkpoint state is normal.

This evidence concerns a finite-state diagnostic. It is not a completed robosuite experiment, a learned GNN topology, or autonomous embodied self-improvement. The original data/model experiment bundle is `DATA8014_Dynamic_Failure_Experiment_20261105.zip`, delivered separately.
