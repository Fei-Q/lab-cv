# Phase IV source snapshots

Published 2026-12-06 from the delivered packages. These are exact archived source files (including their original documentation and tests), not a new implementation or authorization to run. See [source inventory](SOURCE_INVENTORY.json) for archive SHA-256, per-file SHA-256, Git blob IDs and provenance.

| Directory | Package and purpose |
| --- | --- |
| [preparation](preparation/README.md) | LabCV_Phase_IV_Preparation: counterfactual dataset builder |
| [counterfactual_train](counterfactual_train/TRAINING.md) | LabCV_Phase_IV_Training: original p4-v1 training |
| [counterfactual_monitoring](counterfactual_monitoring/MONITORING.md) | LabCV_Phase_IV_Monitoring: later monitoring package |
| [full_validation](full_validation/README.md) | LabCV_Phase_IV_Validation: matched 136-record evaluation |
| [visual_experiment1](visual_experiment1/README.md) | LabCV_Visual_Experiment1: native-video V1/V2/V3 |
| [a3_inspection](a3_inspection/README.md) | LabCV_A3: evaluator-guided multi-pass detail inspection |
| [correction_supervised](correction_supervised/README.md) | LabCV_Correction_Training_Run base, CPU prefetch patch, GPU speed patch |

The original executed P4 archive (Phase_IV_Results.tar.gz) remains authoritative for run-local code. Its archived 15 code files match the original training package except launch.sh, which unsets HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE. The original package launcher is preserved unchanged in this tree. The separate monitoring package is not a replacement for the archived training source.

Generated data, evaluator-only case manifests, raw predictions, video frames, checkpoints, optimizer state and review footage stay external. The source snapshots alone are not standalone runnable packages. Use the complete delivered ZIPs or reconstruct their required inputs from verified archives. Tests that require those data will not pass without staging them. Do not point older scripts at the live run.

[Current implementation record](../../../docs/phases/correction_supervised/implementation_and_run.md) | [Operations](../../../docs/operations/training_and_inference.md)
