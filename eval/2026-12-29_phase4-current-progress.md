# LabCV current direction and progress, December 29, 2026

This branch extends the completed Phase 3 archive without changing the original presentation branch. Phase 4 is an atomic detector investigation, not a replacement of the entire laboratory execution reconstruction pipeline.

## Stage 6A and related Phase 3 evidence

- [Stage 6A](2026-12-26_stage6A_independent-visual-adaptation/): complete source (actual VM v2), frozen plans, metrics, and private archive fingerprints. Mixed-view direct extraction: 800 training clips, 120 validation clips, 200 updates, 83.3% valid outputs, 46.93% untimed phrase F1, 15.59% event F1 at tIoU .5. M0/E5 strict format failures are not proof of absent semantic understanding.
- Initial Stage 6A CPU audit: 600 underlying training windows, 90 validation windows; 800/120 selected view examples. Candidate event rows 16,244/2,126; exact duplicates beyond first 473/86, fine plunger-motion flags 3,930/509, intervals under .25 s 1,474/142. Preliminary blind paired visual review of 10 validation windows (20 clips) found TPV often cannot distinguish plunger state, occluded hands, precise contact or liquid transfer. Approximate 1 Hz contact sheets cannot establish precise subsecond time alignment. These are annotation-derived weak labels, not independently verified facts; avoid interpreting annotation-empty areas as negatives. Full case-level audit remains private.
- [Stage 6B](2026-12-26_stage6B_integrated-and-focused-training/), [6D](2026-12-27_stage6D_expanded-task-balanced-training/) and [6E](2026-12-27_stage6E_lower-lr-continuation/) retain controlled and continuation comparisons. E450 improves focused temporal mean IoU (.206 to .356 versus D450) but lowers exact text agreement (28/45 to 23/45); integrated validity falls 95.0% to 90.8%. Do not claim blanket improvement or proven task interference. Repeated validation remains development evidence.

## Phase 4 direction

- [Full prior research discussion and literature](2026-12-28_phase4-research-plan.md) records the considered architectures (dense proposals, DETR/TadTR, ActionFormer specialists, DualDETR, Rendezvous interaction reasoning, AdaTAD temporal adaptation), shared VLM backbone, adapters, grounding, and deferred alternatives. Its original pre-implementation status is superseded by the present update.
- [D1 completed](2026-12-29_phase4_D1_atomic-dualdetr/): 37.18% validation joint mAP over tIoU .3–.7 with cached FPV I3D; 22,170 updates, about 31 minutes. No matched ActionFormer validation or official test score yet.
- [D2A implemented](2026-12-29_phase4_D2A_compositional-dualdetr/): compositional decoder and event-level matching, scratch and warm options, tested on CPU and actual D1 checkpoint. Real validation is pending.
- D2B: conditional role prediction/association only if D2A error analysis establishes incoherent role pairings. No implementation or training scheduled.

## Next experimental decisions

1. Train D2A on the exact D1 FPV features and official train/validation split; compare joint temporal mAP, role metrics, boundary errors, class frequency and infeasible unconstrained tuples. Compare scratch D2A directly with D1; assess warm transfer separately. Select architecture on validation before any final test evaluation.
2. Match D1 against official ActionFormer on a common split / evaluation configuration. Published test scores are not directly comparable to current validation scores; evaluation of frozen D1 on official test can provide a reference, provided all test features are authorized and checkpoint selection is frozen.
3. TPV is the deployment priority (hood cameras), not an optional end goal. Current I3D features are FPV-only. Before extracting every TPV video, benchmark candidate frozen extractors on a small representative training/validation subset with identical temporal sampling, report actual extraction wall time, throughput, storage, and validation performance; consider I3D, modern video encoder features, or Qwen visual features depending on local availability. Do not assume stronger generic representations or zero-shot lab-specific grounding transfer. Preserve a common downstream detector, splits and annotations for a controlled comparison. Existing FPV D1/D2A are proof of concept; do not infer TPV performance.
4. Retain Qwen and existing procedural specialists for later execution reconstruction and targeted visual verification. Assess event-to-step integration, uncertainty and actual visual evidence separately. Do not add an association decoder, end-to-end VLM modifications, spatial grounding, or costly feature extraction merely for novelty. No new experiment is authorized by this documentation.

Research objective: reliable, time-ordered, evidence-grounded descriptions of what actually occurred. Closed-vocabulary FineBio metrics are intermediate diagnostics, not the full task specification. Prioritize accuracy, failure modes, latency and memory under realistic TPV conditions.

## December 30 superseding update

Both D2A GPU runs completed. Scratch collapsed; warm achieved 40.52% validation joint mAP (D1 37.18%). See [results, diagnosis and updated prospective research options](2026-12-30_phase4_D2A_results-and-diagnostics/RESULTS.md). Earlier pending-status statements and proposed next steps are historical. Retain D1/warm; consider brief diagnosis, class-agnostic/verb proposal alternatives, TPV feature and open-vocabulary object pilot, then grounded association if supported. No additional runs authorized.
