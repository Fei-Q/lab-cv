# Lab-CV v2.10: evidence-grounded laboratory video understanding

**Current implementation update (2026-11-29):** All 500 M1 slots and 74 validation inspection slots materialized; boundary-corrected drafts preserved. Review/release framework, window and specialist recovery metrics, paired comparison, recording aggregation and sampled-media export are implemented and CPU-tested. Dense DETR/BoT-SORT integration verified on two actual M1 examples (P02_01_02); full dense integration, visual review, processor audit, P0 and releases remain pending. See the [host preparation guide](scripts/labcv_pipeline/qwen/HOST_PREP.md), [readiness guide](scripts/labcv_pipeline/qwen/READINESS.md) and [latest inspection artifacts](https://drive.google.com/file/d/1Acxl9uK9CWG-tqkfXX5LDxugZNV50Y7r/view?usp=drivesdk).


Research project for COMS 4991-10, Deep Learning for Computer Vision. The objective is an inspectable offline execution log reconstructed from laboratory video, with object/hand roles, atomic actions, temporal events, procedural reasoning and evidence support. FineBio is the initial benchmark, not the full definition of correctness.

## Start here

- [Current approved research and evaluation plan (v2.10)](docs/decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md)
- [Generated artifacts backup (Columbia Drive)](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm)
- [Current implementation and execution guide](scripts/labcv_pipeline/README.md)
- [Data staging and interface contracts](scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md)
- [Current host preparation and dense-cache handoff](scripts/labcv_pipeline/qwen/HOST_PREP.md)
- [Qwen training, inference and evaluation runner](scripts/labcv_pipeline/qwen/README.md)
- [Project scope and roadmap](docs/PROJECT_SCOPE_AND_ROADMAP.md), [decision history](docs/decisions/README.md), [research collaboration rules](AGENTS.md)

## Implementation status (2026-11-29)

Frozen MS-TCN++ / ActionFormer and sparse spatial predictions exist for training and validation. The 500-example M1 and 74-example inspection validation drafts are constructed, including all temporal evidence. Dense inference is external; two real integrated training examples pass the current loader. Full dense coverage, supervision review, approval of two proposed validation image substitutions, actual processor and GPU integration, release, training and evaluation remain pending.

The active pipeline uses one shared Qwen3-VL-4B-Instruct QLoRA adapter with task-specific and joint reconstruction examples, full video + independent specialist candidates + expected protocol context, and assistant-only SFT. Initial comparisons are B0/B1/B2/M1. See the approved plan for scientific details, numerical defaults and deferred extensions.

Raw media, source annotations, features, checkpoints, native prediction caches, generated datasets and training outputs remain in external project storage. Preserve official train/validation/test partitions and original results. Existing experiments and earlier specialist scripts remain historical and should not be confused with the active pipeline. This repository documents implementation; it does not itself authorize GPU execution, training or new experimental costs.
