# Lab-CV documentation

**Updated 2026-12-06 ET.** [Current status](CURRENT_STATUS.md) is the authoritative status pointer. [Correction-supervised training](phases/correction_supervised/implementation_and_run.md) is the active continuation; training is underway, learned validation results pending.

## Current references

| Document | Purpose |
| --- | --- |
| [Current status](CURRENT_STATUS.md) | Completed work, current artifacts and next dependencies |
| [Project scope](PROJECT_SCOPE.md) | Scientific goals and constraints |
| [Architecture](ARCHITECTURE.md) | Executed pipeline and approved next representation |
| [Results summary](evaluation/results_summary.md) | Cross-phase metrics, matched denominators and conclusions |
| [Evaluation methodology](evaluation/metrics.md) | Historical scoring and implemented correction evaluation |
| [Infrastructure](operations/infrastructure.md) | Environment, run paths and external artifacts |
| [Training/inference](operations/training_and_inference.md) | Historical commands and current resume workflow |
| [Monitoring/backups](operations/monitoring_and_backup.md) | Progress, failures, checkpoint and remote verification |

## Research phases

- [Model selection and frozen baselines](phases/00_model_selection/README.md)
- [Phase I: integrated multitask training](phases/01_multitask_training/README.md)
- [Phase II: visual-only training](phases/02_visual_only_training/README.md)
- [Phase III: execution reconstruction](phases/03_execution_reconstruction/README.md)
- [Phase IV: counterfactual execution training](phases/04_counterfactual_training/README.md)
- [Correction-supervised continuation](phases/correction_supervised/README.md)

## Archive and supporting materials

[Historical decisions and roadmaps](archive/README.md) · [Relocation map](archive/migration_map.md) · [Literature](references/README.md) · [Research collaboration rules](../AGENTS.md).

Earlier [pipeline](../scripts/labcv_pipeline/README.md), [data and execution](../scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md), [host prep](../scripts/labcv_pipeline/qwen/HOST_PREP.md) and [Qwen runner](../scripts/labcv_pipeline/qwen/README.md) guides remain beside their code. They describe historical v2.10 implementation, not the exact executed Phase IV runner. No experiments are authorized by these documents.
