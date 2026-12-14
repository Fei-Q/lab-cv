# Lab-CV: evidence-grounded laboratory video understanding

Research project for COMS 4991-10, Deep Learning for Computer Vision. Reconstruct actual laboratory operations from recorded video, including object/hand interactions, temporal events, procedural steps and evidence-backed execution logs. FineBio is the initial benchmark, not the full definition of correctness.

**Current status (2026-12-12 ET):** Five correction-supervised epochs and final held-out window-level evaluation are complete. E5 achieves 86.09% step F1@.5, 75.22% object F1 and 75.95% description token F1 across 105 natural windows from all 35 official test recordings. Independently aligned MS-TCN++ step F1 is 88.01%; reliable procedural correction remains unresolved. See [held-out results](docs/evaluation/held_out_test_2026-12-12.md) and [completed training](docs/phases/correction_supervised/completed_epochs_1_5.md). Current priority is the working demo, reproducibility and course submission; no further training approved.

## Interactive demonstration

See [demo setup and usage](demo/README.md). For the local CPU viewer, obtain the authorized private data archive `LabCV_demo_assets_private_v4.zip`, place it inside `demo/` without extracting it, and run `python3 demo/launch.py --view` from the repository root. For Jupyter, run `python3 demo/launch.py`. This replays genuine archived validation predictions and recomputes metrics; no GPU is required. Fresh GPU inference and Colab are optional and not yet execution-verified. The data archive is not committed; access must comply with the dataset terms.

## Start here

- [Final held-out test and specialist alignment results](docs/evaluation/held_out_test_2026-12-12.md)

- [Completed correction-supervised training, metrics and limitations](docs/phases/correction_supervised/completed_epochs_1_5.md)
- [Submission and reproducibility plan](docs/COURSE_SUBMISSION.md) (proposed remaining work, not a claim of implemented features)

- [Current status and next steps](docs/CURRENT_STATUS.md)
- [Project scope](docs/PROJECT_SCOPE.md) and [current architecture](docs/ARCHITECTURE.md)
- [Cross-phase results](docs/evaluation/results_summary.md) and [evaluation methodology](docs/evaluation/metrics.md)
- [Current correction-supervised implementation and run](docs/phases/correction_supervised/implementation_and_run.md), [design](docs/phases/correction_supervised/design_and_dataset.md)
- [Documentation index](docs/README.md), [research phases](docs/phases/README.md), [historical archive](docs/archive/README.md) and [research collaboration rules](AGENTS.md)
- Operations: [infrastructure](docs/operations/infrastructure.md), [training/inference](docs/operations/training_and_inference.md), [monitoring and backups](docs/operations/monitoring_and_backup.md)

## Repository and artifacts

`scripts/labcv_pipeline/` and `experiments/qwen3vl_comparisons/` preserve earlier code and experiments. The [Phase IV source snapshots](scripts/labcv_pipeline/phase4/README.md) now contain preparation, training, validation, visual experiments, the correction runner and its ordered performance patches. External executed run archives remain authoritative for exact run-local copies; see [infrastructure and artifact locations](docs/operations/infrastructure.md). Original media, annotations, feature caches, model weights, checkpoints, generated datasets and raw results remain external, including the [previously documented Columbia Drive backup](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm).

Preserve the official recording splits and original results. Held-out window-level performance is established under the documented evaluation contract; autonomous full-recording reconstruction, genuine deviation detection and cross-lab generalization are not established. This repository does not itself authorize GPU execution, data changes or costs.
