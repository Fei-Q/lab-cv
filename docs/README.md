# SteMy Lab-CV documentation

**Current authoritative research and implementation roadmap (2026-11-26):**  
[**VLM-First Model Selection, Training, and Offline Video-to-Log Delivery**](./decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md)

The current project is **VLM-first**, focused on selecting a Qwen3-VL-8B Instruct/Thinking backbone, training one action-recognition LoRA, and delivering an offline video-to-evidence-linked-log system. **FineBio is our primary initial source, not the whole evaluation objective**; independently reviewed annotations and additional datasets may be necessary for evidence validity, procedural relationships, deviations, and generalization. Previous conventional-CV models (YOLO/FACT/ActionFormer and others) are exploratory historical work, **not required building blocks**.

## Quick navigation

- [**Current plan: complete experiment, metrics, selection gates, GCP execution, training and deliverable stages**](./decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md)
- [Short project scope/current-plan pointer](./PROJECT_SCOPE_AND_ROADMAP.md)
- [Architecture decisions: current and superseded](./decisions/README.md)

### Immediate experiment

- **Condition A (mandatory):** five researcher-distinct FineBio validation recordings with 25 task-specific clips by default (15 atomic, 5 query grounding, 5 procedural) evaluated by Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking, **50 inference requests total by default**, with accuracy, raw predictions, token counts, latency and VRAM preserved.
- **Condition B (conditional):** Eight of those examples with limited generation, **16 requests**, only if Thinking shows a useful quality gain but its cost leaves the choice unresolved. **Skip B if Instruct wins/ties on the primary task at no higher cost, or A yields any other clear selection.**
- **Analysis:** Export compact raw predictions and metadata from the GPU VM; score and inspect them on local or CPU-only compute.
- **After selection:** Train one FineBio action-specialist LoRA, evaluate held-out performance, and implement video-to-timeline/log. Add temporal, verification, procedure, distillation or conventional CV modules only when measured results justify them.

Older roadmaps are archived for reproducibility. Follow the dated decision index rather than assuming a historically named [ACTIVE] filename is still active.

## Standalone Qwen3-VL screening implementation

- [**Qwen3-VL-8B Instruct vs Thinking: independent FineBio selection scripts**](../experiments/qwen3vl_selection_20261126/README.md). New original-data parser, seeded five-recording/25-case default selection, label-free inference packaging, L4 evaluation runner, CPU scoring and tests. The actual video/frame extraction, visual approval and GPU preflight are still pending.
