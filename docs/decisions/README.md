# Lab-CV decision and roadmap history

**Current authoritative roadmap (2026-11-28):** **[[ACTIVE v2] Procedure-Conditioned CV-Qwen Architecture and Training](../2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md)**.

Dated filenames in older records can contain the word `ACTIVE` because that was their status when written. Their *current* standing is determined by the explicit status and supersession below. Preserve historic files and empirical outputs rather than rewriting them to match new hypotheses.

| Current status | Date | Record | Role |
| --- | --- | --- | --- |
| **[ACTIVE v2]** | 2026-11-28, 22:08 ET | [Literature-informed procedure-conditioned architecture and training](../2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md) | Revision v2.1; current authoritative plan |
| **[SUPERSEDED v2]** | 2026-11-28, pre-review | [Procedure-conditioned architecture and training snapshot](../2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md) | Preserved pre-literature decisions |
| **[SUPERSEDED v2]** | 2026-11-28 | [Four-task CV audit and Qwen integration](../2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md) | Historical audit and frozen-model plan |
| **[SUPERSEDED predecessor]** | 2026-11-28 | [Earlier CV-guided frozen-Qwen execution plan](../2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md) | Historical priority: MS-TCN++/ActionFormer first and optional spatial CV; now revised |
| **[HISTORICAL RESULTS]** | 2026-11-27 | [Frozen Qwen A0/B0, partial Thinking A0 and C0 findings](../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) | Empirical limits and baseline observations, not replaced by a new roadmap |
| **[HISTORICAL / DEFERRED STREAMING]** | 2026-11-27 | [Streaming-compatible two-speed research architecture](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md) | Longer-term streaming and AR scope; not the current next implementation |
| **[SUPERSEDED PILOT PLAN]** | 2026-11-26 | [Expanded Qwen pilot design](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md) | Historical prompt/evaluation decisions; retain useful evidence standards |
| **[HISTORICAL]** | 2026-11-26 | [VLM-first model selection and delivery](2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md) | Earlier model-selection plan |
| **[HISTORICAL]** | 2026-11-22 | [VLM-first research plan](../2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md) | Broader project and SteMy objectives |
| **[SUPERSEDED]** | 2026-11-15 | [Offline VLM protocol understanding](2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) | Earlier VLM-first phase |
| **[SUPERSEDED]** | 2026-11-13 | [Modular temporal/object-grounded roadmap](2026-11-13_SUPERSEDED_modular_temporal_roadmap.md) | Early conventional-CV planning |

**Current decision in brief:** Provisionally select Qwen3-VL-4B and retain the existing frozen specialist models. Prepare supervised multitask QLoRA data for T2 hand-object interaction, T3 temporal localization, T5 CV-assisted extraction, T10 procedure-conditioned reconstruction and T6 candidate assessment. Use independent expected protocol context, preliminary deterministic candidate association, discrepancy-driven selective visual inspection with discovery coverage, and joint Qwen semantic synthesis; avoid mandatory two-pass VLM processing, redundant full-plus-crop streams and generated intermediate graphs. Compare a generative M1 baseline with a proposed M2 auxiliary candidate-assessment head. Stop exploratory frozen-model screening; defer specialist retraining, calibrated bypass, feature fusion and further architectural optimization until justified. Exact protocol availability, supervision, training configuration and compute require separate approval.

**2026-11-28 literature-informed revision (v2.1, ACTIVE v2):** Independent FineBio step-level protocol tables located; exact transcription and mapping pending. Add compact prior predicted execution history, distinguish required steps from variable atomic implementations, verify irregular timestamp handling in training, and compare M1 with M2a (auxiliary training only) and M2b (same checkpoint, inference-active heads). Candidate assessment and temporal regression are both prioritized options; head ordering remains open. The five initial tasks and T0/T1 priority are unchanged. See the active roadmap sections 13–15 for source-by-source evidence and limitations.

**Change protocol:** For material shifts, create a dated decision record, mark the former active roadmap superseded *in its body*, update this index and the top-level scope/index pointers. A research plan does not authorize executing experiments, modifying datasets, training, paying for compute or changing existing results.
