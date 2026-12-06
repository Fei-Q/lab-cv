# Lab-CV documentation index

**Updated 2026-12-06 ET.** The [current status](CURRENT_STATUS.md) is the authoritative status pointer; the [correction-supervised design](decisions/2026-12-06_LabCV_Correction_Supervised_Training.md) is the latest agreed next direction. Earlier ACTIVE filenames represent their historical status, not present instructions.

## Current references

| Document | Purpose |
| --- | --- |
| [Current status](CURRENT_STATUS.md) | Completed work, actual artifacts, pending decisions |
| [Project scope](PROJECT_SCOPE.md) | Broader scientific objectives and validity |
| [Architecture](ARCHITECTURE.md) | Executed system and approved next representation |
| [Results summary](evaluation/results_summary.md) | Cross-phase metrics with matched denominators |
| [Evaluation methodology](evaluation/metrics.md) | Scoring conventions, interpretation, future correction evaluation |
| [Infrastructure](operations/infrastructure.md) | Environment, paths and external artifact inventory |
| [Training/inference](operations/training_and_inference.md) | Historical commands vs pending runner |
| [Monitoring/backups](operations/monitoring_and_backup.md) | Runtime progress, failures, checkpoint and remote verification |

## Research history

| Stage | Record |
| --- | --- |
| Initial Qwen comparison | [Frozen-pilot findings](../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md) |
| Phase I | [M1 results](decisions/2026-12-03_ACTIVE_LabCV_v2.10_Training_Attempt_1_Results.md) |
| Phase II | [Visual-only results](decisions/2026-12-05_LabCV_Phase_II_Results_and_Findings.md) |
| Phase III | [Execution plan](decisions/2026-12-05_LabCV_Phase_III_Training_and_Execution_Plan.md), [results](decisions/2026-12-05_LabCV_Phase_III_Results_and_Findings.md) |
| Phase IV | [Original plan](decisions/2026-12-05_LabCV_Phase_IV_Counterfactual_Execution_Training_Plan.md), [dataset](decisions/2026-12-06_LabCV_Phase_IV_Dataset_and_Implementation.md), [training results](decisions/2026-12-06_LabCV_Phase_IV_Training_Results.md), [visual experiments](decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md) |
| Current continuation | [Correction-supervised training and annotation audit](decisions/2026-12-06_LabCV_Correction_Supervised_Training.md) |

Additional [historical decisions](decisions/README.md), [literature](references/README.md), [broader VLM-first plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [historical living roadmap](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md), and [repository research rules](../AGENTS.md).

Earlier source guides: [pipeline](../scripts/labcv_pipeline/README.md), [data and execution](../scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md), [host prep](../scripts/labcv_pipeline/qwen/HOST_PREP.md), [Qwen runner](../scripts/labcv_pipeline/qwen/README.md). These document historical v2.10 implementation, not necessarily the exact executed Phase IV runner. Research findings remain in dated locations until the approved reorganization. No experiments authorized by this index.
