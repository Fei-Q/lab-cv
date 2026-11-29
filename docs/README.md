# Lab-CV documentation index

**Current as of 2026-11-28.** Authoritative roadmap: **[[ACTIVE v2] Procedure-Conditioned CV-Qwen Architecture and Training](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md)**. The [SUPERSEDED v2 four-task audit roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md) and earlier implementation plan remain historical records.

## Scientific goal and current status

Reconstruct **what actually happened** in laboratory videos: objects and hand-object interactions, atomic operations, overlapping temporal events, procedural steps and state changes, with source-video evidence, uncertainty, and an inspectable execution history. Distinguish visual observation, candidate predictions, inferred function and SOP expectations. FineBio is an initial benchmark, **not** an exhaustive truth schema. Long-term streaming/AR and procedural verification remain in scope.

**Completed 2026-11-28:** Independent pretrained MS-TCN++ and ActionFormer inference on all **30 FineBio validation recordings**. MS-TCN++ frame accuracy **88.90%** and F1@50 **91.66%**; ActionFormer fused atomic-operation mean mAP **40.62%** over tIoU 0.3–0.7. Native outputs, mappings, timing checks and manifests are saved in Columbia Drive `lab-cv/v2_outputs/`. These are **native validation task scores**, not evidence that the final Qwen system has been built or that all source events were recognized.

**Next agreed research direction:** Provisionally select Qwen3-VL-4B and retain the existing frozen specialist models. Prepare supervised multitask QLoRA data for T2 hand-object interaction, T3 temporal localization, T5 CV-assisted extraction, T10 procedure-conditioned reconstruction and T6 candidate assessment. Use independent expected protocol context, preliminary deterministic candidate association, discrepancy-driven selective visual inspection with discovery coverage, and joint Qwen semantic synthesis; avoid mandatory two-pass VLM processing, redundant full-plus-crop streams and generated intermediate graphs. Compare a generative M1 baseline with a proposed M2 auxiliary candidate-assessment head. Stop exploratory frozen-model screening; defer specialist retraining, calibrated bypass, feature fusion and further architectural optimization until justified. Exact protocol availability, supervision, training configuration and compute require separate approval.

**2026-11-28 literature-informed revision (v2.1, ACTIVE v2):** Independent FineBio step-level protocol tables located; exact transcription and mapping pending. Add compact prior predicted execution history, distinguish required steps from variable atomic implementations, verify irregular timestamp handling in training, and compare M1 with M2a (auxiliary training only) and M2b (same checkpoint, inference-active heads). Candidate assessment and temporal regression are both prioritized options; head ordering remains open. The five initial tasks and T0/T1 priority are unchanged. See the active roadmap sections 13–15 for source-by-source evidence and limitations.

## Navigation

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
