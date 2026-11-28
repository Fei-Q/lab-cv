# Lab-CV documentation index

**Current as of 2026-11-28.** The authoritative research roadmap is **[[ACTIVE v2] Four-Task FineBio Audit, CV-Qwen Ablations, and Evidence-Grounded Execution Logs](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)**. The preceding [[SUPERSEDED predecessor] CV-Guided VLM Implementation](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md) is retained intact as historical reasoning below its supersession notice.

## Scientific goal and current status

Reconstruct **what actually happened** in laboratory videos: objects and hand-object interactions, atomic operations, overlapping temporal events, procedural steps and state changes, with source-video evidence, uncertainty, and an inspectable execution history. Distinguish visual observation, candidate predictions, inferred function and SOP expectations. FineBio is an initial benchmark, **not** an exhaustive truth schema. Long-term streaming/AR and procedural verification remain in scope.

**Completed 2026-11-28:** Independent pretrained MS-TCN++ and ActionFormer inference on all **30 FineBio validation recordings**. MS-TCN++ frame accuracy **88.90%** and F1@50 **91.66%**; ActionFormer fused atomic-operation mean mAP **40.62%** over tIoU 0.3–0.7. Native outputs, mappings, timing checks and manifests are saved in Columbia Drive `lab-cv/v2_outputs/`. These are **native validation task scores**, not evidence that the final Qwen system has been built or that all source events were recognized.

**Next agreed research direction:** Finish a compatibility and evidence audit of FineBio object detection (DINO/Deformable DETR) and manipulated/affected hand-object detection. After explicit approval of inference conditions, test raw-video Qwen against controlled combinations of temporal, spatial and interaction hypotheses; preserve independent Qwen event discovery. Add modules only if their measured incremental benefit justifies error and compute costs. Longer-term: LabOS/LSV and other external benchmarks; label-compatible fine-tuning only if diagnosed gaps warrant it.

## Navigation

- [**ACTIVE v2 roadmap and evidence/approval boundaries**](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)
- [[SUPERSEDED predecessor] CV-guided implementation plan](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)
- [Condensed project scope and roadmap pointer](PROJECT_SCOPE_AND_ROADMAP.md)
- [Dated decisions and historical status index](decisions/README.md)
- [Research-agent instructions](../AGENTS.md)
- [2026-11-22 broader VLM-first research plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md)
- [Original Qwen pilot findings](../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md)
- [Relevant literature](references/README.md)

**Scientific/operational controls:** Original video, prompts, raw model predictions, evaluator files, source annotations, corrected reviews, checkpoint versions, run configurations and historical plans remain preserved. This index **does not** authorize code changes, GPU experiments, training or paid work.
