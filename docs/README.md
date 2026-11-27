# SteMy Lab-CV documentation

## Current active pilot

**[Expanded Qwen3-VL pilot evaluation and evidence audit (November 26, 2026)](./decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md)** is the current source of truth for the next evaluation and its authorization gates.

The first five-recording, 25-case-per-model Qwen3-VL-8B Instruct-versus-Thinking study is already complete. Atomic hand+verb F1 was about 26.1%/27.3%; Thinking was about six times slower. Its narrow closed-set schema, zero paired video demonstrations, annotation ambiguity and fixed sampling make it **exploratory, not comprehensive evidence of model capability**.

**Approved immediate work:** Annotation-guided selection, automated/agent-assisted visual screening, and evidence review of ~40-50 atomic validation clips from the available 30 recordings / five participants; separately select and review training-split demonstration candidates. Report inclusion/exclusion reasons, ambiguities, coverage, originals versus reviewed labels and reproducibility metadata. User reviews shortlist.

**Next pilot only after sign-off:** Instruct zero-shot A0/B0/C0 comparing direct output, natural-language observations and timestamped relation graphs as single-call intermediates; all share the final extraction schema. Prepare genuine one-shot A1/B1/C1 demonstrations in parallel. Compare exact and hierarchical semantic scores, factual visual evidence, hallucinations/omissions, schema compliance and inference cost. One-shot GPU runs, Thinking, two-shot, fine-tuning and expanded architecture are separately conditional. **No new GPU inference has been authorized by this documentation update.**

## Broader project objective

An offline video-to-evidence-grounded laboratory execution log requires general scene understanding, objects/interactions, atomic and temporal recognition, procedural inference and uncertainty handling. FineBio is the primary initial reference, not the whole task specification. VLM-first remains the architectural direction; task LoRAs and optional specialist CV methods are evidence-dependent future options.

## Navigation

- [**ACTIVE: Expanded pilot plan and complete decision ledger**](./decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md)
- [Short current scope and roadmap pointer](./PROJECT_SCOPE_AND_ROADMAP.md)
- [Dated decision index](./decisions/README.md)
- [Historical 2026-11-26 VLM-first selection roadmap](./decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md)
- [Original five-recording Qwen3-VL screening scripts](../experiments/qwen3vl_selection_20261126/README.md)

Historical decisions and original experiment artifacts are preserved. Do not rerun old "Condition A/B" instructions as though they described the new expanded pilot.
