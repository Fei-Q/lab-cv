# Infrastructure and artifact locations

**2026-12-06 ET.** Operational reference compiled from executed run records and earlier handoff. Historical paths are recorded, not independently checked for current VM availability. Never assume a VM is running, has free space, or a remote file still exists.

## Executed environment

| Component | Recorded Phase IV configuration |
| --- | --- |
| GPU | NVIDIA RTX Pro 6000 Blackwell DC-2-48Q, MIG 2g.48gb (48 GB nominal) |
| CUDA / torch | CUDA 12.8; torch 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| transformers / peft | 4.57.3 / .18.0 |
| bitsandbytes / accelerate | .48.2 / 1.11.0 |
| Environment path | /mnt/disks/labcv/env_qwen_v210_blackwell_cu128 |
| HF cache default in A3 launcher | /mnt/disks/labcv/hf_cache |
| Backbone | Qwen/Qwen3-VL-4B-Instruct, revision b5de4d4fe33c25175f7c795d8926a4915d264377 |

The original Phase IV launch hit OfflineModeIsEnabled during tokenizer model-info lookup; the subsequent loading path worked. A3 launcher unsets HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE but uses local-files-only model loading. Preserve the pinned environment and inspect the exact archived launcher; don't install different packages or download weights by default. MIG may expose physical memory reports rather than actual instance allocation and may lack utilization; report N/A and distinguish device/process measurements.

## Recorded filesystem layout

| Asset | Path |
| --- | --- |
| Original validation videos (A3) | /mnt/disks/labcv/media/valid |
| Phase II runs | /mnt/disks/labcv/phase2/{action-visual-v1,object-visual-v1,temporal-visual-v1} |
| Phase III dataset | /mnt/disks/labcv/execution/inputs-v1 |
| Phase III run / selected adapter | /mnt/disks/labcv/execution/run-v2/checkpoints/step-00057/adapter |
| Phase IV dataset | /mnt/disks/labcv/phase4/datasets/phase4-v1 |
| Phase IV training | /mnt/disks/labcv/phase4/runs/p4-v1 |
| P4 E1 / E2 adapters (relative to run) | checkpoints/step-00050/adapter; checkpoints/step-00100/adapter |
| Full evaluation | /mnt/disks/labcv/phase4/runs/p4-full-validation |
| Native video experiment | /mnt/disks/labcv/phase4/runs/p4-visual-exp1 |
| Targeted inspection | /mnt/disks/labcv/phase4/runs/p4-a3 |
| Optional correction token verification output | /mnt/disks/labcv/phase4/correction-data-verification |

Keep original source annotations and candidate caches read-only. Every new run must use a separate output root with immutable consumed dataset snapshot, source/code hashes and checkpoint lineage. Verify source media against recorded receipts; annotation and video timeline mapping must be consistent. Do not use held-out predictions in development.

## External artifact inventory

[Columbia Drive generated-artifact backup](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm) (previously documented location). Recorded rclone remote roots: `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/execution/run-v2` and `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4/p4-v1`. Actual remote availability and authorization are not checked here. The [December 1 setup handoff](../decisions/2026-12-01_ACTIVE_LabCV_v2.10_Setup_Handoff.md) links historical dense/spatial archives and separate held-out specialist assets; do not fetch test data for current training.

| Export/package | Purpose |
| --- | --- |
| Execution_v2_results.tar.gz | Phase III run provenance and results |
| Phase_IV_Results.tar.gz | P4 training snapshot, code/logs/evaluation |
| Phase_IV_Full_Validation_Results.tar.gz | Full 136-case evaluation |
| Phase_IV_Visual_Experiment1_Results.tar.gz | Native-video comparisons |
| Phase_IV_A3_Results.tar.gz | Detailed inspection, per-pass outputs |
| LabCV_Correction_Data.zip | Prepared correction targets/plans, generator, CPU verification |
| LabCV_Priority_Visual_Audit_CPU.ipynb | Training-only CPU visual-review extraction |

Exact source hashes for verified run exports in [Phase IV results](../decisions/2026-12-06_LabCV_Phase_IV_Training_Results.md), [dataset](../decisions/2026-12-06_LabCV_Phase_IV_Dataset_and_Implementation.md) and [visual report](../decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md). The correction data package and notebook were reported prepared; their availability and Colab processing are not independently confirmed here. Source recordings remain external; code/weights/media are not implied by GitHub documentation.

## Resource policy

Use CPU for preparation, inventory, annotation derivation and exact tokenizer counts where possible; GPU for authorized model forward/backward/inference. Preserve current caches, check actual disk usage and available VRAM before work. Correction plan estimates ~90.5 GiB raw RGB for training alone and ~6.09 GiB validation overview (reported preparation figures); use bounded or compressed cache with exact frame reconstruction rather than unbounded raw RGB. No infrastructure purchase, VM restart, deletion, training or auto-shutdown authorization is implied. See [execution](training_and_inference.md) and [monitoring](monitoring_and_backup.md).
