# Lab-CV architecture decisions and research roadmaps

This folder contains dated architecture and research decisions. **Only the latest document marked [ACTIVE] governs current execution priorities.** Old decisions and experiment outputs remain accessible for provenance, but do not impose design requirements on new work.

| Status | Decision date | Document | Execution priority |
| --- | --- | --- | --- |
| **[ACTIVE]** | **2026-11-26** | **[VLM-First Model Selection, Training, and Offline Video-to-Log Delivery](./2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md)** | Five researcher-distinct FineBio validation recordings, task-specific clips (25 by default) for Qwen3-VL-8B Instruct vs Thinking; FineBio primary but not exclusive evidence; **Condition A first, B conditional only**; richer CPU-side evaluation; one action LoRA; working video-to-log deliverable; temporal and procedural LoRAs later; traditional CV optional only on measured need |
| **[SUPERSEDED]** | 2026-11-15 | [Offline Video-to-VLM Protocol Recognition, Understanding, and Evidence-Grounded Logging](./2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) | Earlier VLM-first plan, preserved under its old filename for link compatibility; **not active** |
| **[SUPERSEDED]** | 2026-11-13 (revised Nov 14) | [Modular Temporal and Object-Grounded Research Roadmap](./2026-11-13_SUPERSEDED_modular_temporal_roadmap.md) | Earlier YOLO/I3D/FACT/ActionFormer/TriDet/temporal-fusion plan; historical only |

## Current research decision (November 26, 2026)

**North star:** From an offline laboratory video, reconstruct what **actually occurred** at atomic-operation and procedural-step levels, preserving source-video evidence, uncertainty and simultaneous actions, then generate a reviewable execution log.

**Immediate milestone:** Compare **Qwen3-VL-8B-Instruct** and **Qwen3-VL-8B-Thinking** using **five original FineBio validation recordings from five different researchers** and **25 configurable task-specific clips by default, or 50 Condition-A inferences** (15 atomic, 5 grounding, 5 procedural, two models). Record accuracy and performance costs from the same inputs. Compute comprehensive downstream metrics from exported results on local/CPU-only environments.

**Do not automatically run Condition B.** If Instruct is better or comparable on the primary atomic recognition task and cheaper, skip the 512-token condition. More generally, B is allowed only if Thinking has a meaningful benefit but its inference cost creates an unresolved model-selection decision. If A establishes a clear winner, stop model comparison and move to training. If triggered, B is eight cases for two models, **16 additional inference calls**.

**Next:** Choose one backbone; train a FineBio atomic-action LoRA; build an end-to-end, offline video -> evidence-linked timeline/log. Grounding, procedure and verification adapters are phased additions, not mandatory prerequisites. A larger training GPU and later teacher-to-student distillation require measured justification.

**Conventional CV policy:** Prior YOLO26s, FACT, ActionFormer and related work were exploratory, not mandatory reusable components or architecture anchors. Preserve earlier measurements as historical baselines when appropriate. Object detectors, motion features and temporal CV heads may be reintroduced **only when a controlled VLM-first failure analysis justifies their accuracy/latency/storage tradeoff**.

## Documentation pointers

- [Top-level scope and current-plan pointer](../PROJECT_SCOPE_AND_ROADMAP.md).
- [Current authoritative plan](./2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md).
- Previous artifacts, configs, checkpoints and metrics remain the sources for claims about experiments already completed. Never reinterpret those outputs as results from newer models or more rigorous held-out tests.

To change the direction, create a new dated ACTIVE record, mark the current one superseded in its content, and update this index and the top-level pointer.
