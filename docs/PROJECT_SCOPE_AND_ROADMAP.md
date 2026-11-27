# SteMy Lab-CV: Current project scope and pilot roadmap

**Status:** Compatibility pointer. Updated November 26, 2026 after completion of the initial Qwen3-VL screen and agreement on a broader follow-up pilot.

## Current authoritative pilot plan

**[ACTIVE: Expanded Qwen3-VL pilot evaluation and evidence audit (2026-11-26)](./decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md)**

**Immediate authorized work:** Inventory the 30 FineBio validation recordings (five participants), mine roughly 100-150 candidate atomic windows, visually inspect sampled inputs and source video, and propose about 40-50 reviewed clips from diverse recordings/protocols. Keep evidence, selection and exclusion rationales, independently versioned reviewed labels, a user-auditable shortlist, and separate training-split demonstration candidates. **No new GPU run is yet authorized.**

**Next planned pilot after sign-off:** Single-call Instruct-only schema-guided zero-shot comparison across direct action extraction (A0), observable description -> action extraction (B0), and timestamped relation graph -> action extraction (C0), with common final structured events and expanded semantic/evidence evaluation. Prepare genuine one-shot A1/B1/C1 examples during zero-shot work, but authorize the inference stage separately. Two-shot and Thinking are conditional. Use exploratory task-specific sampling as an initial controlled input, not a validated optimal configuration. Freeze prompts, graph conventions, case selection, generation limits, resource budget and scoring before inference.

**Historical findings:** Completed 25-case-per-model FineBio screen: atomic hand+verb F1 Instruct ~26.1%, Thinking ~27.3%, Thinking ~6x slower. Interpretation is limited by small sample, missing genuine examples, narrowly closed vocabulary, ambiguous/partially observable labels, fixed frame sampling and output validity; not an assessment of all video understanding capabilities.

## Project north star

From laboratory footage, understand scene, hands/objects, actions, relationships, temporal events and procedural steps, then reconstruct what actually happened in an evidence-linked, uncertain-aware execution log. Extend to protocol verification, deviations and cross-lab generalization. The near-term deliverable remains an offline video-to-log pipeline evaluated defensibly.

**Research architecture:** VLM-first (Qwen3-VL-8B initial), potentially independent task-specific LoRAs on a shared backbone; optional conventional CV only when motivated by evidence. Preserve FineBio's official 161/30/35 train/validation/test split; use train examples for demonstrations, validation for development, untouched test for final evaluation. FineBio is a starting dataset, not the sole definition of correctness. Evaluate general free-form scene comprehension, fine-grained event/object grounding, procedural/temporal reasoning, uncertainty/hallucinations, partial semantic credit, output validity, and inference cost.

## Historical decisions and source code

- [Original 2026-11-26 five-recording selection roadmap (superseded for the pilot)](./decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md): retains larger project rationale and records assumptions of the completed 25-case study.
- [2026-11-15 VLM roadmap (superseded)](./decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md).
- [2026-11-13 modular temporal roadmap (superseded)](./decisions/2026-11-13_SUPERSEDED_modular_temporal_roadmap.md).
- [Dated decision index](./decisions/README.md).
- [Original Qwen3-VL screening implementation](../experiments/qwen3vl_selection_20261126/README.md): historical implementation, not the new pilot's final scripts or run instructions.

Consequential experiments, architecture changes, scoring policies and resource allocations require prior user agreement. Preserve all original predictions, configurations, raw annotations and decision history.
