# Lab-CV v2.10: evidence-grounded laboratory video understanding

**Current implementation update:** Dataset-readiness pass (2026-11-29): split-aware materializer, explicit review/release receipts and paired cluster comparison implemented; 63/74 validation reference drafts and 27/27 training diagnostic slots materialized, 500-slot training plan generated. All 23 CPU regressions passed. None of these drafts is released; dense inputs, remaining candidate caches, actual processor/P0, full M1 materialization, verified corrections and recording-level aggregation remain pending. See the [readiness guide](scripts/labcv_pipeline/qwen/READINESS.md) and [generated artifact backup](https://drive.google.com/file/d/1uhARkLI8Vc_iC7FL0PczakzB1riQX9x8/view?usp=drivesdk).


Research project for COMS 4991-10, Deep Learning for Computer Vision. The objective is an inspectable offline execution log reconstructed from laboratory video, with object/hand roles, atomic actions, temporal events, procedural reasoning and evidence support. FineBio is the initial benchmark, not the full definition of correctness.

## Start here

- [Current approved research and evaluation plan (v2.10)](docs/decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md)
- [Generated artifacts backup (Columbia Drive)](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm)
- [Current implementation and execution guide](scripts/labcv_pipeline/README.md)
- [Data staging and interface contracts](scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md)
- [Qwen training, inference and evaluation runner](scripts/labcv_pipeline/qwen/README.md)
- [Project scope and roadmap](docs/PROJECT_SCOPE_AND_ROADMAP.md), [decision history](docs/decisions/README.md), [research collaboration rules](AGENTS.md)

## Implementation status (2026-11-29)

Frozen MS-TCN++ / ActionFormer predictions and sparse spatial outputs exist for training and validation. Dense Deformable DETR at 8 FPS and BoT-SORT are being run externally; completed coverage must be verified. The Qwen dataset builder has produced an unreleased 49-example inspection pilot. The multimodal adapter, core window-level scorer, training and frozen-model inference runners have passed CPU regression checks; actual processor/GPU integration, reviewed supervision, materialized validation data, scalable M1 allocation, full evaluation and training remain pending. The 74-slot validation sampling plan is not a finished evaluation dataset.

The active pipeline uses one shared Qwen3-VL-4B-Instruct QLoRA adapter with task-specific and joint reconstruction examples, full video + independent specialist candidates + expected protocol context, and assistant-only SFT. Initial comparisons are B0/B1/B2/M1. See the approved plan for scientific details, numerical defaults and deferred extensions.

Raw media, source annotations, features, checkpoints, native prediction caches, generated datasets and training outputs remain in external project storage. Preserve official train/validation/test partitions and original results. Existing experiments and earlier specialist scripts remain historical and should not be confused with the active pipeline. This repository documents implementation; it does not itself authorize GPU execution, training or new experimental costs.
