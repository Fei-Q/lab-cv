# Lab-CV project scope and current roadmap pointer

**Status:** **[CURRENT PROJECT SCOPE POINTER]**, 2026-11-28  
**Authoritative plan:** **[[ACTIVE v2] Four-Task FineBio Audit and CV-Qwen Integration](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)**  
**Prior implementation plan:** [[SUPERSEDED predecessor] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)

## Purpose

Reconstruct **observed laboratory activity from video**, including scene and object comprehension, actor/hand relationships, temporally localized atomic actions, concurrent activities, procedural-step histories, state changes, uncertainty and timestamped source evidence. Preserve a distinction between visible actions, inferred laboratory intent, unseen outcomes and expected SOP behavior. FineBio labels do not exhaust scene understanding; protocol deviations and streaming/AR assistance remain long-term goals.

## Near-term status and direction

**Completed:** Pretrained MS-TCN++ and ActionFormer inference on 30/30 official FineBio validation recordings, with raw model predictions, timing/feature checks and native metrics saved to Columbia Drive. These establish native baselines, **not** complete execution-log accuracy.

**Next:** Audit the remaining FineBio object-detection (DINO/Deformable DETR) and manipulated/affected hand-object detection models, checkpoint/config compatibility and inference/evaluation contracts. After separate authorization, run bounded spatial validation and compare Qwen receiving **original video** with versus without timed steps, atomic candidates, object boxes and hand-object relations. Include controls for sampling differences, model anchoring, matched frame/compute budgets, missing detections and independent Qwen event discovery.

**Target deliverable:** An inspectable offline video-to-evidence-linked chronological execution log with conservative uncertainty handling, event relationships, object/hand roles where visually grounded and a defensible comparative evaluation. External benchmarks such as LabOS/LSV, cross-dataset generalization, supervised fine-tuning and real-time streaming remain planned/conditional research components rather than immediate implementation requirements.

## Research validity and approval boundary

Preserve official FineBio 161/30/35 train/validation/test split, original labels, all raw predictions, configurations and older evaluations. Annotation-negative does not mean visually absent; annotation-positive does not mean visually recoverable. Use held-out test data only for frozen final assessment. Disclose exact FPS, resolution, windowing, frame selection, prompts, class maps, output format, scoring, hardware, timing and costs before evaluating a new comparison.

**This file is a navigation summary, not permission for code changes, inference runs, downloads, fine-tuning, GPU rental or expenditures.** See the full [active v2 roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md), [decision archive](decisions/README.md), [repository research rules](../AGENTS.md), and [broader 2026-11-22 plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md).
