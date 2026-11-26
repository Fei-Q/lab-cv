# SteMy Lab-CV: Current Project Scope and Research Roadmap

**Status:** Compatibility pointer to the **ACTIVE November 26, 2026 roadmap**. Earlier detailed plans are preserved as historical decisions.

## Current source of truth

**[ACTIVE: VLM-First Model Selection, Training, and Offline Video-to-Log Delivery (2026-11-26)](./decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md)**

**Current priority:** Select between Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking using five researcher-distinct FineBio validation recordings and a small configurable task-specific clip set (Condition A first; Condition B only if a meaningful accuracy/cost ambiguity remains); analyze all saved results locally/with CPU; fine-tune one atomic-action LoRA; and deliver offline recorded-video -> evidence-linked execution log.

**Architecture policy:** VLM-first; no mandatory conventional-CV modules. Prior YOLO/FACT/ActionFormer/temporal models were exploratory and are **not structural prerequisites**. Additional temporal, object, or motion tools can be considered later from measured failures. A Chain-of-LoRA-style shared backbone with independently trained task adapters is a possible later expansion, not a first-deliverable requirement.

**Dataset and evidence:** Preserve FineBio's original participant-disjoint 161/30/35 train/validation/test partitions; select five recordings from its validation set, never train on their clips, and leave its 35-video test split untouched until final assessment. FineBio supplies the initial annotations **but does not define SteMy's entire success criterion**. Add independently adjudicated evidence labels, procedure relationships, protocol-deviation cases or other laboratory video datasets when FineBio lacks the needed ground truth. Never equate unannotated with absent. Do not mistake expected protocol actions for video observations or suppress unknown/unobservable outputs.

## Historical decisions

- [SUPERSEDED 2026-11-15: Offline Video-to-VLM Protocol Roadmap](./decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md), kept at its original filename for stable references.
- [SUPERSEDED 2026-11-13: Modular Temporal and Object-Grounded Roadmap](./decisions/2026-11-13_SUPERSEDED_modular_temporal_roadmap.md).
- [Dated decisions index](./decisions/README.md).

Future substantive roadmap changes should update the active record, this compatibility pointer, and the dated decision index. Prior experiment artifacts and scripts remain the evidence for their own reported results.
