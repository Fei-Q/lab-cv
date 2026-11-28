> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This file is preserved as historical documentation/index material. Any earlier claims that it is the current or authoritative implementation plan are superseded. See **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Existing historical content below remains unmodified for provenance.

---

# [SUPERSEDED] SteMy Lab-CV documentation

## Current research direction, November 27, 2026

**[ACTIVE: Streaming-compatible, two-speed evidence-grounded laboratory video understanding and offline execution logs](decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md)** is the authoritative current architecture and execution-planning document.

**North star:** Recover what actually happened in laboratory footage, including people/hands, objects, spatial relationships, atomic actions and overlapping events, temporal boundaries, procedural steps, uncertainty, evidentiary grounding and a reviewable experiment record. FineBio is a valuable initial training/evaluation dataset, not the complete specification of visible reality or benchside guidance.

**Near-term deliverable:** A working offline video-to-evidence-linked execution log. The input and orchestration architecture must remain compatible with future causal streaming monitoring and AR assistance, but no real-time performance claim is presently validated.

**Architecture:** A continuous inexpensive sensing/temporal perception path, selectable fast semantic inference, asynchronous detailed VLM/LoRA reasoning, shared source-linked event/state history and revisions. Qwen3-VL-8B-Instruct is the frozen baseline/detail candidate; 2B/4B and conventional-CV temporal proposals are deployment alternatives. VideoMind-inspired role LoRAs are conditional, independently trained on a common backbone, and **not** required to run serially for each incoming frame/window. Fixed natural windows require no upstream learned segmentation. Event triggers require coverage safeguards.

**Next proposed work (not automatically authorized):** Formalize S0 event/timestamp/latency interfaces, design S1 minimum streaming-compatible buffer/scheduler/ledger, define S2 bounded serving feasibility, then train one task-specific adapter if warranted and build the offline full-video deliverable. Each code/GPU/training step requires explicit user authorization and disclosed resource assumptions.

## Historical Qwen3-VL pilot

The original 25-case-per-model Instruct/Thinking screen was exploratory. The subsequent frozen 45-case expanded FineBio validation pilot produced Instruct A0/B0 runs and partial Thinking A0 (22 cases), and retained historical graph-first prompt failures. Its exact FineBio-label F1, schema validity, repetition and latency data provide diagnostic baselines, **not a definitive ranking of general laboratory scene understanding**.

See [November 27 detailed empirical findings](../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) and [November 26 expanded-pilot decision (now superseded for active execution)](decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md). Original prompts, predictions and run configurations remain preserved.

## Documentation map

- [Current active streaming-compatible architecture, literature and staged road map](decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md)
- [Condensed scope and roadmap pointer](PROJECT_SCOPE_AND_ROADMAP.md)
- [Decision/status index](decisions/README.md)
- [Research-agent instructions and approval safeguards](../AGENTS.md)
- [November 22 VLM-first research execution and SteMy integration](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md)
- [Qwen3-VL November 27 zero-shot pilot results](../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md)
- [Relevant literature reviews](references/README.md)
- [Lab-CV literature matrix](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0)

Historical documentation is kept for scientific provenance. Do not execute old "Condition A/B/C" instructions, infer unperformed runs, overwrite original annotations or assume newly proposed architecture stages are already implemented.
