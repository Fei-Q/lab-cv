# Lab-CV project scope and current roadmap pointer

**Status:** **[CURRENT PROJECT SCOPE POINTER]**, 2026-11-28  
**Authoritative plan:** **[[ACTIVE v2] Procedure-Conditioned CV-Qwen Architecture and Training](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md)**  
**Prior roadmap:** [[SUPERSEDED v2] Four-task audit and integration](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)

## Purpose

Reconstruct **observed laboratory activity from video**, including scene and object comprehension, actor/hand relationships, temporally localized atomic actions, concurrent activities, procedural-step histories, state changes, uncertainty and timestamped source evidence. Preserve a distinction between visible actions, inferred laboratory intent, unseen outcomes and expected SOP behavior. FineBio labels do not exhaust scene understanding; protocol deviations and streaming/AR assistance remain long-term goals.

## Near-term status and direction

**Completed:** Pretrained MS-TCN++ and ActionFormer inference on 30/30 official FineBio validation recordings, with raw model predictions, timing/feature checks and native metrics saved to Columbia Drive. These establish native baselines, **not** complete execution-log accuracy.

**Next:** Provisionally select Qwen3-VL-4B and retain the existing frozen specialist models. Prepare supervised multitask QLoRA data for T2 hand-object interaction, T3 temporal localization, T5 CV-assisted extraction, T10 procedure-conditioned reconstruction and T6 candidate assessment. Use independent expected protocol context, preliminary deterministic candidate association, discrepancy-driven selective visual inspection with discovery coverage, and joint Qwen semantic synthesis; avoid mandatory two-pass VLM processing, redundant full-plus-crop streams and generated intermediate graphs. Compare a generative M1 baseline with a proposed M2 auxiliary candidate-assessment head. Stop exploratory frozen-model screening; defer specialist retraining, calibrated bypass, feature fusion and further architectural optimization until justified. Exact protocol availability, supervision, training configuration and compute require separate approval.

**Target deliverable:** An inspectable offline video-to-evidence-linked chronological execution log with conservative uncertainty handling, event relationships, object/hand roles where visually grounded and a defensible comparative evaluation. Supervised fine-tuning is the next development priority; external benchmarks, cross-dataset generalization and real-time streaming remain longer-term research components.

**2026-11-28 literature-informed revision (v2.1, ACTIVE v2):** Independent FineBio step-level protocol tables located; exact transcription and mapping pending. Add compact prior predicted execution history, distinguish required steps from variable atomic implementations, verify irregular timestamp handling in training, and compare M1 with M2a (auxiliary training only) and M2b (same checkpoint, inference-active heads). Candidate assessment and temporal regression are both prioritized options; head ordering remains open. The five initial tasks and T0/T1 priority are unchanged. See the active roadmap sections 13–15 for source-by-source evidence and limitations.

[Superseded pre-literature snapshot](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md).

## Research validity and approval boundary

Preserve official FineBio 161/30/35 train/validation/test split, original labels, all raw predictions, configurations and older evaluations. Annotation-negative does not mean visually absent; annotation-positive does not mean visually recoverable. Use held-out test data only for frozen final assessment. Disclose exact FPS, resolution, windowing, frame selection, prompts, class maps, output format, scoring, hardware, timing and costs before evaluating a new comparison.

**This file is a navigation summary, not permission for code changes, inference runs, downloads, fine-tuning, GPU rental or expenditures.** See the full [active v2 roadmap](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md), [decision archive](decisions/README.md), [repository research rules](../AGENTS.md), and [broader 2026-11-22 plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md).
