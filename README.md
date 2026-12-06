# Lab-CV: evidence-grounded laboratory video understanding

Research project for COMS 4991-10, Deep Learning for Computer Vision. Reconstruct actual laboratory operations from recorded video, including object/hand interactions, temporal events, procedural steps and evidence-backed execution logs. FineBio is the initial benchmark, not the full definition of correctness.

**Current status (2026-12-06):** Phase IV counterfactual training and native-video experiments are complete. The next direction is correction-supervised native-video training from P4 E2. Correction targets and sampling manifests have been prepared according to the prior report; training-only visual audit, loss handling and the new training runner remain pending. See [current status](docs/CURRENT_STATUS.md) for exact dependencies and source limitations.

## Start here

- [Current status and next steps](docs/CURRENT_STATUS.md)
- [Project scope](docs/PROJECT_SCOPE.md) and [current architecture](docs/ARCHITECTURE.md)
- [Cross-phase results](docs/evaluation/results_summary.md) and [evaluation methodology](docs/evaluation/metrics.md)
- [Current correction-supervised training design](docs/phases/correction_supervised/design_and_dataset.md)
- [Documentation index](docs/README.md), [research phases](docs/phases/README.md), [historical archive](docs/archive/README.md) and [research collaboration rules](AGENTS.md)
- Operations: [infrastructure](docs/operations/infrastructure.md), [training/inference](docs/operations/training_and_inference.md), [monitoring and backups](docs/operations/monitoring_and_backup.md)

## Repository and artifacts

`scripts/labcv_pipeline/` and `experiments/qwen3vl_comparisons/` preserve earlier code and experiments. They do not contain all executed Phase IV run-local code; see [infrastructure and artifact locations](docs/operations/infrastructure.md) for external snapshots and exact run paths. Original media, annotations, feature caches, model weights, checkpoints, generated datasets and raw results remain external, including the [previously documented Columbia Drive backup](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm).

Preserve the official recording splits and original results. No held-out test performance established. This repository does not itself authorize GPU execution, data changes or costs.
