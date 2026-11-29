# Lab-CV project scope and current roadmap pointer

**Status:** **[CURRENT PROJECT SCOPE POINTER]**, 2026-11-29  
**Authoritative plan:** **[ACTIVE v2.10 integrated research, evaluation and implementation plan](decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md)**  
**Prior roadmap:** [[SUPERSEDED v2] Four-task audit and integration](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)

## Purpose

Reconstruct **observed laboratory activity from video**, including scene and object comprehension, actor/hand relationships, temporally localized atomic actions, concurrent activities, procedural-step histories, state changes, uncertainty and timestamped source evidence. Preserve a distinction between visible actions, inferred laboratory intent, unseen outcomes and expected SOP behavior. FineBio labels do not exhaust scene understanding; protocol deviations and streaming/AR assistance remain long-term goals.

## Near-term status and direction

**Completed:** Pretrained MS-TCN++ and ActionFormer inference on 30/30 official FineBio validation recordings, with raw model predictions, timing/feature checks and native metrics saved to Columbia Drive. These establish native baselines, **not** complete execution-log accuracy.

**Current research direction:** One shared Qwen3-VL-4B-Instruct decoder-only QLoRA adapter, trained with focused and joint reconstruction examples across six task families (A–F), using native full-frame video, independent frozen MS-TCN++/ActionFormer/Deformable DETR candidates, optional BoT-SORT associations, and independent expected protocol. Dense DETR is configured at the original checkpoint resize (~1067 × 800), 8 FPS. Initial SFT uses assistant-only token cross-entropy and full inputs; modality dropout, mandatory cross-specialist association, auxiliary heads and multistage Qwen inference are deferred. Compare B0/B1/B2/M1 with matched inputs and human-reviewed evidence. P0 → T0 → fresh M1 are preparation/validation stages, not authorization to execute.

**Target deliverable:** An inspectable offline video-to-evidence-linked chronological execution log with conservative uncertainty handling, event relationships, object/hand roles where visually grounded and a defensible comparative evaluation. Supervised fine-tuning is the next development priority; external benchmarks, cross-dataset generalization and real-time streaming remain longer-term research components.

**Implementation status:** Implementation snapshot (2026-11-29): the train-only builder has produced 49 unreleased inspection examples; canonical schemas, multimodal adapter, core window-level scorer, frozen-model inference and QLoRA runner are implemented and CPU-tested. The 74-slot validation plan is not a released dataset. Completed dense cache coverage, actual processor/GPU integration, scalable dataset allocation, reviewed targets, validation materialization, remaining evaluation extensions and training still require verification. See the [pipeline guide](../scripts/labcv_pipeline/README.md).

[Superseded pre-literature snapshot](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md).

## Research validity and approval boundary

Preserve official FineBio 161/30/35 train/validation/test split, original labels, all raw predictions, configurations and older evaluations. Annotation-negative does not mean visually absent; annotation-positive does not mean visually recoverable. Use held-out test data only for frozen final assessment. Disclose exact FPS, resolution, windowing, frame selection, prompts, class maps, output format, scoring, hardware, timing and costs before evaluating a new comparison.

**This file is a navigation summary, not permission for code changes, inference runs, downloads, fine-tuning, GPU rental or expenditures.** See the full [active v2 roadmap](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md), [decision archive](decisions/README.md), [repository research rules](../AGENTS.md), and [broader 2026-11-22 plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md).
