# Lab-CV architecture decisions and research roadmaps

This folder records dated project decisions. **Only the document marked [ACTIVE] defines the current execution priorities.** Superseded documents are preserved for reproducibility and the rationale behind earlier experiments.

| Status | Created | Document | Scope |
| --- | --- | --- | --- |
| **[ACTIVE]** | **2026-11-15** | [Offline Video-to-VLM Protocol Recognition, Understanding, and Evidence-Grounded Logging Roadmap](./2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) | Offline-first, raw-RGB/VLM-first step and atomic-operation recognition; FineBio full training/validation; hierarchical protocol reconstruction and experiment logging; error and streaming work deferred |
| **[SUPERSEDED]** | **2026-11-13** (revised 2026-11-14) | [Modular Temporal and Object-Grounded Research Roadmap](./2026-11-13_SUPERSEDED_modular_temporal_roadmap.md) | Historic spatial+I3D temporal model plan (YOLO, FACT, TriDet/ActionFormer, fusion, online bridge). Preserved verbatim following the archive header |

## Decision of November 15, 2026

**Current priority:** Given an actual recorded laboratory experiment, recognize step and atomic-operation intervals, reconstruct what **actually occurred** (not just the expected protocol), and create evidence-linked logs. Start with pretrained VLM evaluation on FineBio RGB videos, fine-tune one candidate on all 161 training recordings after diagnostic validation, and use the fixed 30-recording validation set for model selection. Hold the 35-recording test set for final assessment.

**Later:** Laboratory-domain transfer (LSV and independent protocols), mistake detection, low-latency streaming, and specialized perception modules only as justified by measured failures.

## Historical continuity

Prior YOLO26s, FACT, and multi-head ActionFormer checkpoints and measurements remain useful research artifacts even though their architecture-first development is no longer the active critical path. Their train/validation/test settings and saved metrics must not be silently recast as VLM evaluation results.

The original top-level path [`docs/PROJECT_SCOPE_AND_ROADMAP.md`](../PROJECT_SCOPE_AND_ROADMAP.md) is retained as a short compatibility pointer to the active plan.
