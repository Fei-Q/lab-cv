# Infrastructure and artifact locations

> **December 9 update:** [Completed run and artifact provenance](../phases/correction_supervised/completed_epochs_1_5.md) records E3/E4/E5 checkpoints 396/520/644, their validation and verified report receipts. E5 run root remains `/mnt/disks/labcv/phase4/runs/p4-correction-v1`; final adapter under `checkpoints/step-00644/adapter`. The December 8 monitor reported a completed worker and idle GPU; current VM state is not independently verified. Do not provision or restart GPU solely to read results.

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
| Current correction run | /mnt/disks/labcv/phase4/runs/p4-correction-v1 |
| Installed correction package | ~/LabCV_Correction_Training_Run |

Keep original source annotations and candidate caches read-only. Every new run must use a separate output root with immutable consumed dataset snapshot, source/code hashes and checkpoint lineage. Verify source media against recorded receipts; annotation and video timeline mapping must be consistent. Do not use held-out predictions in development.

## External artifact inventory

[Columbia Drive generated-artifact backup](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm) (previously documented location). Recorded rclone remote roots: `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/execution/run-v2` and `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4/p4-v1`. Actual remote availability and authorization are not checked here. The [December 1 setup handoff](../phases/01_multitask_training/setup_and_specialist_baselines.md) links historical dense/spatial archives and separate held-out specialist assets; do not fetch test data for current training.

| Export/package | Purpose |
| --- | --- |
| Execution_v2_results.tar.gz | Phase III run provenance and results |
| Phase_IV_Results.tar.gz | P4 training snapshot, code/logs/evaluation |
| Phase_IV_Full_Validation_Results.tar.gz | Full 136-case evaluation |
| Phase_IV_Visual_Experiment1_Results.tar.gz | Native-video comparisons |
| Phase_IV_A3_Results.tar.gz | Detailed inspection, per-pass outputs |
| LabCV_Correction_Data.zip | Prepared correction targets/plans, generator, CPU verification |
| LabCV_Priority_Visual_Audit_CPU.ipynb | Training-only CPU visual-review extraction |
| LabCV_Priority_Visual_Audit_v1.zip | Visual review decisions and mask patch |
| LabCV_Correction_Training_Inputs.zip | Finalized inputs and exact order |
| LabCV_Correction_Training_Run.zip | Full base trainer plus finalized inputs |
| LabCV_Correction_Speed_Patch.zip | CPU prefetch and cache-cap resume compatibility |
| LabCV_Correction_GPU_Patch.zip | GPU profiling, batched attention, selective checkpointing, optional RAM feature cache |

Exact source hashes for verified run exports in [Phase IV results](../phases/04_counterfactual_training/results.md), [dataset](../phases/04_counterfactual_training/dataset.md) and [visual report](../phases/04_counterfactual_training/visual_input_experiments.md). The correction packages were reopened for the source publication; [Phase IV source inventory](../../scripts/labcv_pipeline/phase4/SOURCE_INVENTORY.json) records package and source hashes. The user supplied [ten Colab review batches](https://drive.google.com/drive/u/3/folders/1qPEKjqiQiYQ1kTX5evNucMz9NU6ao1VQ), and the audit was completed as described in the [run record](../phases/correction_supervised/implementation_and_run.md). Full generated data, weights and recordings remain external.

## Resource policy

Use CPU for preparation, inventory, annotation derivation and exact tokenizer counts where possible; GPU for authorized model forward/backward/inference. Preserve current caches, check actual disk usage and available VRAM before work. Correction plan estimates ~90.5 GiB raw RGB for training alone and ~6.09 GiB validation overview (reported preparation figures); use bounded or compressed cache with exact frame reconstruction rather than unbounded raw RGB. No infrastructure purchase, VM restart, deletion, training or auto-shutdown authorization is implied. See [execution](training_and_inference.md) and [monitoring](monitoring_and_backup.md).

## Reported current VM storage (December 6)

Project lab-cv-515508, blackstone-20261202-161431, us-central1-b, Flex-start. User expanded the Hyperdisk Balanced boot disk from 250 to 350 GB and online-resized the ext4 root filesystem; df reported 340 GiB usable, 158 used, 182 available. The current frame cache limit is 110 GiB; optional feature cache is 16 GiB RAM if GPU profiling selects it. Storage and worker state are snapshots, not guaranteed availability. Boot disk Keep disk was observed in console; remote checkpoint verification still matters. No new storage purchase or VM action authorized here.
