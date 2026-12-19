# Robot coupling laboratory

See [PROTOCOL_zh.md](PROTOCOL_zh.md) for the scientific protocol and complete E00–E11 experiment register.
See [STATUS_zh.md](STATUS_zh.md) for verified execution results, negative findings and outstanding experiments. See [the independent local review](cloud_results/review_20261108/LOCAL_RESULTS_zh.md) for the completed paired evaluations.

Uses public OpenVLA weights, official LIBERO human teleoperation demonstrations and MuJoCo simulation. No paid API. The real deployment directory is `/home/ma-user/robot_coupling_20261108` on the user's existing Huawei ModelArts instance.

Statuses and negative results must be retained. A mathematically correct diagnostic or a synthetic unit test is not evidence of improved robotic behavior.

## Files

- `bootstrap_remote.sh`: isolated Python environment and public asset preparation.
- `prepare_assets.py`: pinned model/demo download and source manifests.
- `campaign.json`: split, seed and acquisition configuration.
- `vendor_metadata/`: official source metadata used for version checks.
- Remote `runs/`: actual experiment records, checkpoints, model adapters and videos. Completed evaluation exports and supplemental initial observations are downloaded under `cloud_results/`; the user's original partial snapshot is retained separately.
- `runtime.py`, `collect.py`, `smoke.py`: actual model/simulator integration and trajectory acquisition.
- `diagnose.py`, `branches.py`, `interventions.py`: physical perturbations, attention paths, branch outcomes and activation controls.
- `transfer.py`, `prepare_expert.py`, `selection_train.py`: Teacher/Student and filtering update experiments.
- `analyze.py`, `report_results.py`: probes, descriptive event graphs and complete result audit.
- `audit_snapshot.py`: local verification of exported trajectories, outcomes, source hashes, paired initial observations and direct method comparisons; generates a Chinese report, JSON audit and outcome chart without loading a robot model.

The experiment controller will not buy cloud resources, use paid endpoints, modify other projects, or unlock the final confirmation set implicitly.
