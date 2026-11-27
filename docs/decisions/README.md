# Lab-CV architecture decisions and research roadmaps

This folder contains dated architecture and research decisions. **The single document marked [ACTIVE] governs current pilot decisions; historical roadmaps remain for provenance and broader research context.** Old decisions and experiment outputs remain accessible for provenance, but do not impose design requirements on new work.

| Status | Decision date | Document | Execution priority |
| --- | --- | --- | --- |
| **[ACTIVE]** | **2026-11-26 (expanded)** | **[Expanded Qwen3-VL pilot evaluation and evidence audit](./2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md)** | Annotation-guided screening and visual review of ~40-50 atomic clips from 30 validation recordings / 5 participants; direct, description-first and graph-first; schema zero-shot then genuine one-shot; Instruct-first; full semantic/evidence analysis; inference behind sign-off gates |
| **[SUPERSEDED FOR PILOT]** | 2026-11-26 (original) | [Original VLM-First Model Selection, Training, and Offline Video-to-Log roadmap](./2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md) | Original five-recording/25-case screen, now completed; historical empirical and broader-scope context, not the current pilot-execution contract |
| **[SUPERSEDED]** | 2026-11-15 | [Offline Video-to-VLM Protocol Recognition, Understanding, and Evidence-Grounded Logging](./2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) | Earlier VLM-first plan, preserved under its old filename for link compatibility; **not active** |
| **[SUPERSEDED]** | 2026-11-13 (revised Nov 14) | [Modular Temporal and Object-Grounded Research Roadmap](./2026-11-13_SUPERSEDED_modular_temporal_roadmap.md) | Earlier YOLO/I3D/FACT/ActionFormer/TriDet/temporal-fusion plan; historical only |

## Current research decision (expanded pilot, November 26, 2026)

**North star:** Understand laboratory video at scene, atomic, temporal, procedural and evidence-grounded execution levels. FineBio labels and strict JSON are only parts of that evaluation.

The previous 25-case Instruct/Thinking screen was completed and found atomic hand+verb F1 about 26.1%/27.3%, with Thinking about six times slower. These results are exploratory, with closed labels, format and annotation/observability limitations; the old selection and Condition B are **not** the next experiment.

**Approved now:** Mine ~100-150 annotation-guided candidates from all 30 FineBio validation recordings (five participants), independently review original source videos and sampled frames, propose ~40-50 atomic cases with clear inclusion/exclusion/ambiguity reasons, and prepare task-specific demonstrations separately from the training split. The user reviews a narrowed shortlist.

**Planned next inference after explicit authorization:** Same-input Qwen3-VL-8B-Instruct zero-shot comparison of direct JSON (A0), description-first JSON (B0), and timestamped relation-graph-first JSON (C0). Preserve intermediate observations/graphs and raw outputs. Prepare one-shot A1/B1/C1 examples in parallel; run only after separate review. Thinking and two-shot are conditional. Use hierarchical/evidence metrics alongside strict F1 and schema validity. Broader scene, temporal and procedure studies remain within the project scope, though not replaced by this initial atomic pilot.

**Detailed conditions, gates, assumptions, deferred ideas and decision ledger:** [Expanded Qwen3-VL pilot](./2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md). No GPU/model/training experiment is authorized by the documentation update alone.

## Documentation pointers

- [Top-level scope and current-plan pointer](../PROJECT_SCOPE_AND_ROADMAP.md).
- [Current authoritative pilot plan](./2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md).
- [Historical VLM-first roadmap and original screen](./2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md).
- Previous artifacts, configs, checkpoints and metrics remain the sources for claims about experiments already completed. Never reinterpret those outputs as results from newer models or more rigorous held-out tests.

To change the direction, create a new dated ACTIVE record, mark the current one superseded in its content, and update this index and the top-level pointer.
