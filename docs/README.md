# Lab-CV documentation index

**Current as of 2026-11-29.** Authoritative plan: **[ACTIVE v2.10 integrated research, evaluation and implementation plan](decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md)**. The [living decision register](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md) retains the detailed rationale and revision history. Earlier plans are historical.

## Scientific goal and current status

Reconstruct **what actually happened** in laboratory videos: objects and hand-object interactions, atomic operations, overlapping temporal events, procedural steps and state changes, with source-video evidence, uncertainty, and an inspectable execution history. Distinguish visual observation, candidate predictions, inferred function and SOP expectations. FineBio is an initial benchmark, **not** an exhaustive truth schema. Long-term streaming/AR and procedural verification remain in scope.

**Completed 2026-11-28:** Independent pretrained MS-TCN++ and ActionFormer inference on all **30 FineBio validation recordings**. MS-TCN++ frame accuracy **88.90%** and F1@50 **91.66%**; ActionFormer fused atomic-operation mean mAP **40.62%** over tIoU 0.3–0.7. Native outputs, mappings, timing checks and manifests are saved in Columbia Drive `lab-cv/v2_outputs/`. These are **native validation task scores**, not evidence that the final Qwen system has been built or that all source events were recognized.

**Current agreed research direction:** One shared Qwen3-VL-4B-Instruct decoder-only QLoRA adapter, trained with focused and joint reconstruction examples across six task families (A–F), using native full-frame video, independent frozen MS-TCN++/ActionFormer/Deformable DETR candidates, optional BoT-SORT associations, and independent expected protocol. Dense DETR is configured at the original checkpoint resize (~1067 × 800), 8 FPS. Initial SFT uses assistant-only token cross-entropy and full inputs; modality dropout, mandatory cross-specialist association, auxiliary heads and multistage Qwen inference are deferred. Compare B0/B1/B2/M1 with matched inputs and human-reviewed evidence. P0 → T0 → fresh M1 are preparation/validation stages, not authorization to execute.

**Implementation status:** Implementation snapshot (2026-11-29): the train-only builder has produced 49 unreleased inspection examples; canonical schemas, multimodal adapter, core window-level scorer, frozen-model inference and QLoRA runner are implemented and CPU-tested. The 74-slot validation plan is not a released dataset. Completed dense cache coverage, actual processor/GPU integration, scalable dataset allocation, reviewed targets, validation materialization, remaining evaluation extensions and training still require verification.

## Navigation

- [Current pipeline source and operational guide](../scripts/labcv_pipeline/README.md)
- [Data staging and execution gates](../scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md)
- [Active consolidated plan v2.10](decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md)

- [SUPERSEDED v2 pre-literature snapshot](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md)

- [**ACTIVE v2 roadmap and evidence/approval boundaries**](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md)
- [[SUPERSEDED v2] Four-task audit and CV-Qwen integration](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)
- [[SUPERSEDED predecessor] CV-guided implementation plan](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)
- [Condensed project scope and roadmap pointer](PROJECT_SCOPE_AND_ROADMAP.md)
- [Dated decisions and historical status index](decisions/README.md)
- [Research-agent instructions](../AGENTS.md)
- [2026-11-22 broader VLM-first research plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md)
- [Original Qwen pilot findings](../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md)
- [Relevant literature](references/README.md)

**Scientific/operational controls:** Original video, prompts, raw model predictions, evaluator files, source annotations, corrected reviews, checkpoint versions, run configurations and historical plans remain preserved. This index **does not** authorize code changes, GPU experiments, training or paid work.
