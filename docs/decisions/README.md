> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This file is preserved as historical documentation/index material. Any earlier claims that it is the current or authoritative implementation plan are superseded. See **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](../2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Existing historical content below remains unmodified for provenance.

---

# [SUPERSEDED] Lab-CV architecture decisions and research roadmaps

**Current authoritative research direction (2026-11-27):** [**Streaming-compatible, evidence-grounded video understanding and offline execution logs**](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md).

Major decisions are dated. Historical documents and raw outputs remain available for provenance; earlier wording about proposed experiments and whether inference had happened reflects the status **at that date**, not the current execution plan. This index identifies the single active decision.

| Status | Date | Decision / evidence | How to use it |
|---|---|---|---|
| **[ACTIVE]** | **2026-11-27** | [Streaming-compatible, two-speed architecture and offline-first delivery](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md) | **Current conceptual architecture**, research scope, service/latency and dataset principles, planned gates; no implementation or GPU costs authorized by documentation alone |
| **[EXPERIMENTAL RESULTS]** | 2026-11-27 | [Frozen Qwen A0/B0, partial Thinking A0 and C0 findings](../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) | Empirical baseline: strict annotation agreement, schema, repetition, cost, qualitative audit and limitations; not a comprehensive scene benchmark |
| **[SUPERSEDED FOR EXECUTION]** | 2026-11-26 expanded | [Qwen3-VL expanded pilot and evidence-audit design](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md) | Preserves pilot history, the source of the 45-case plan and **still-applicable** evidence/evaluation principles; old A0/B0/C0/one-shot sequencing is no longer the next workstream |
| **[HISTORICAL RESEARCH PLAN]** | 2026-11-22 | [VLM-first research execution and SteMy integration](../2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md) | Broad task hierarchy, baseline/LoRA rationale, evidence-aware method selection, online/offline distinction, execution-log goal |
| **[SUPERSEDED FOR PILOT]** | 2026-11-26 original | [Initial VLM-first model selection and offline-to-log roadmap](2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md) | Original 25-case Qwen Instruct/Thinking work and historical assumptions |
| **[SUPERSEDED]** | 2026-11-15 | [Offline VLM procedural understanding plan](2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) | Historical VLM-first pivot and annotation/split rationale |
| **[SUPERSEDED]** | 2026-11-13 | [Modular temporal + traditional CV roadmap](2026-11-13_SUPERSEDED_modular_temporal_roadmap.md) | Historical detector/temporal ideas; not mandatory architecture |

## Current decision in brief

The near-term deliverable is a **working offline video-to-evidence-grounded laboratory execution log**. Preserve future streaming/AR benchside guidance as an important objective and require causal-compatible inputs/interfaces. The system direction is a **two-speed pipeline**: continuous inexpensive visual/temporal monitoring, selective fast semantic inference, asynchronous detailed VLM analysis, shared revision-aware event/state ledger, and eventual on-device capture plus edge/cloud inference. FineBio remains a source of training and evaluation labels, not the sole ground truth for understanding or guidance.

Qwen3-VL-8B-Instruct is the **frozen baseline and detailed-analysis candidate**, not a settled best real-time model. Smaller 2B/4B models and a hybrid CV temporal detector are options to assess under latency, error and budget constraints. VideoMind-inspired **independent role LoRAs** remain a possible offline/detailed specialization; several serial 8B calls on every video window are not the default fast path. First establish the interfaces and a bounded serving-feasibility design, then train one selected task adapter only with an approved data/metric/resource specification.

**Training windows do not require an upstream trained event parser.** Sample natural windows deterministically, use *training* annotations for targets, and preserve causal trailing-window input at inference. Event-triggered processing may save compute but can miss actions, so background coverage checks and retrospective audit remain necessary.

**No new inference, model training, code changes, hardware rental, paid calls or data changes are approved merely by this roadmap.** Obtain explicit approval for concrete tasks and resource limits.

## Supporting references

- [Repository research agent instructions](../../AGENTS.md), including mandatory source review, transparency, evidence/split safeguards, authorization and preserving the broad project scope.
- [Project scope and current pointer](../PROJECT_SCOPE_AND_ROADMAP.md).
- [Qwen pilot directory and frozen prompt versions](../../experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/README.md).
- [Lab-CV research literature matrix](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0), used alongside source papers, not as proof that methods transfer to our task.

**Decision maintenance:** For a material new direction, add a dated ACTIVE document, explicitly supersede the old active record in its body, and update this index plus the top-level project pointer. Preserve historical predictions, prompts, manifests, labels, configurations and old decision text rather than overwriting the basis for research conclusions.
