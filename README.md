# Lab-CV: evidence-grounded laboratory video understanding

Research project for COMS 4991-10, Deep Learning for Computer Vision. Reconstruct actual laboratory operations from recorded video, including object/hand interactions, temporal events, procedural steps and evidence-backed execution logs. FineBio is the initial benchmark, not the full definition of correctness.

**Current status (2026-12-09 ET):** Five correction-supervised epochs are complete (checkpoint 644, 5,137 example presentations, 40.82 logged training GPU hours). Both development evaluations and the final report backup are verified in the run receipts. See [completed training and results](docs/phases/correction_supervised/completed_epochs_1_5.md). Current priority is documenting the completed research and preparing reproducible inference, qualitative examples and the course submission; no epoch 6 or architectural change is approved.

## Start here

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

Preserve the official recording splits and original results. No held-out test performance established. This repository does not itself authorize GPU execution, data changes or costs.
