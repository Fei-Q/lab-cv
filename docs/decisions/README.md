# Lab-CV decision and roadmap history

**Current authoritative roadmap (2026-11-29):** **[ACTIVE v2.10 integrated research, evaluation and implementation plan](2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md)**; [implementation guide](../../scripts/labcv_pipeline/README.md).

Dated filenames in older records can contain the word `ACTIVE` because that was their status when written. Their *current* standing is determined by the explicit status and supersession below. Preserve historic files and empirical outputs rather than rewriting them to match new hypotheses.

| Current status | Date | Record | Role |
| --- | --- | --- | --- |
| **[ACTIVE v2.10]** | 2026-11-29 | [Consolidated research, evaluation and implementation plan](2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md) | Current authoritative plan |
| **[ACTIVE living register]** | 2026-11-28–29 | [Procedure-conditioned architecture and training](../2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md) | Detailed revisions v2.0–v2.10 and empirical history |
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

**Current decision in brief:** One shared Qwen3-VL-4B-Instruct decoder-only QLoRA adapter, trained with focused and joint reconstruction examples across six task families (A–F), using native full-frame video, independent frozen MS-TCN++/ActionFormer/Deformable DETR candidates, optional BoT-SORT associations, and independent expected protocol. Dense DETR is configured at the original checkpoint resize (~1067 × 800), 8 FPS. Initial SFT uses assistant-only token cross-entropy and full inputs; modality dropout, mandatory cross-specialist association, auxiliary heads and multistage Qwen inference are deferred. Compare B0/B1/B2/M1 with matched inputs and human-reviewed evidence. P0 → T0 → fresh M1 are preparation/validation stages, not authorization to execute.

**Implementation status:** Implementation snapshot (2026-11-29): the train-only builder has produced 49 unreleased inspection examples; canonical schemas, multimodal adapter, core window-level scorer, frozen-model inference and QLoRA runner are implemented and CPU-tested. The 74-slot validation plan is not a released dataset. Completed dense cache coverage, actual processor/GPU integration, scalable dataset allocation, reviewed targets, validation materialization, remaining evaluation extensions and training still require verification.

**Change protocol:** For material shifts, create a dated decision record, mark the former active roadmap superseded *in its body*, update this index and the top-level scope/index pointers. A research plan does not authorize executing experiments, modifying datasets, training, paying for compute or changing existing results.
