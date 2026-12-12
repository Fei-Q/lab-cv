# Current project status

**As of 2026-12-12 ET.** Authoritative current status. See [held-out evaluation](evaluation/held_out_test_2026-12-12.md) and [completed correction-supervised development results](phases/correction_supervised/completed_epochs_1_5.md) for distinct evaluation scopes and provenance. This record does not authorize new execution or costs.

## Current objective and decision boundary

Reconstruct actual laboratory execution from recorded video, fallible temporal specialist evidence and independent SOP context. Five correction-supervised epochs and the final held-out window-level evaluation are complete. E5 remains the final reconstruction checkpoint; E3 is an intermediate explicit-correction comparator. No epoch 6 or architectural change approved. The immediate priority is the course report, working demonstration and reproducibility.

## Current evidence

| Item | Status |
| --- | --- |
| Correction training | Completed E1–E5, 644 updates, 5,137 example presentations, 40.82 logged update hours |
| Model | Shared Qwen3-VL-4B-Instruct decoder QLoRA initialized from Phase IV E2 |
| Development | Full 136-case E5 step F1@.5 60.66%, object F1 58.22%, description F1 64.39%; enabled correction F1 8.13% |
| Held-out scope | All 35 official test recordings, 105 natural windows, 47 secondary challenge cases; M0/E0/E3/E5 all complete |
| Natural E5 | Step F1@.5 86.09%, @.7 76.60%, object F1 75.22%, description F1 75.95%; 104/105 valid steps, 103/105 full-schema valid |
| Natural specialist | Model-visible MS-TCN++ step F1@.5 88.01%; AF atomic tuple F1@.5 40.84%; independently scored |
| Natural E5 relative diagnostics | Recover 3/38, preserve 260/268, reject 3/35; no net gain in procedural matches |
| Challenge | E3/E5 corruption step F1@.5 68.88/66.67%; both 0/4 exact contrast pairs; edited/combined each n=4 |
| Explicit correction | All 152 cases E3/E5 enabled F1 17.36/10.31%; E3 stronger correction, E5 slightly stronger natural reconstruction |
| Artifacts | Verified local test export and executed specialist notebook; remote backup receipt and VM shutdown not independently verified |

The held-out test confirms structured reconstruction gains under the shared correction-first prompt, including format adherence, but not an isolated visual-perception gain. E0/M0 prompt mismatch and malformed outputs are material confounds. MS-TCN++ is already strong; ActionFormer supplies some correct constituent atomic evidence for 26/36 assessable missed steps, but VLM recovery remains limited. No autonomous full-recording, genuine deviation-detection or cross-laboratory result established. Do not tune on this test partition.

## Remaining submission work

Exact specialist/VLM alignment join and representative visual review; reproducible end-to-end demonstration with cached specialist evidence disclosed if used; final report and video. See [submission plan](COURSE_SUBMISSION.md), subject to the newer course-chat requirements confirmed by the user. The old notebook's course instructions are superseded. No additional training or specialist inference required for the current report. The demo entrypoint remains proposed unless separately implemented and verified.

## Key references

- [Held-out test and specialist analysis](evaluation/held_out_test_2026-12-12.md)
- [Cross-phase results](evaluation/results_summary.md) and [evaluation methodology](evaluation/metrics.md)
- [Architecture](ARCHITECTURE.md)
- [Correction design](phases/correction_supervised/design_and_dataset.md), [implementation and audit](phases/correction_supervised/implementation_and_run.md), [completed results](phases/correction_supervised/completed_epochs_1_5.md)
- [Training and inference](operations/training_and_inference.md), [infrastructure](operations/infrastructure.md), [monitoring and backups](operations/monitoring_and_backup.md)
- [Phase index](phases/README.md), [documentation index](README.md)

## Historical status snapshot (December 9; superseded)

The following record is retained for provenance. Its test-pending status is historical.

**As of 2026-12-09 ET.** Authoritative status and navigation. Earlier dated records remain historical; see [completed correction-supervised results](phases/correction_supervised/completed_epochs_1_5.md) for archive provenance and exact metrics. This document does not authorize execution or costs.

### Current objective and decision boundary

Reconstruct actual laboratory execution from recorded video, fallible temporal specialist evidence and independent SOP context. Preserve the broader SteMy research scope. Five correction-supervised epochs are complete; the course submission is the immediate priority. The user prefers no major architecture or training change before the deadline. E6 is not approved. Limited diagnostic inference, held-out evaluation or demonstration implementation require separate approval. Continue longer-term research after submission.

### Current evidence

| Item | Status |
| --- | --- |
| Correction training | Completed E1–E5, 644 updates, 5,137 example presentations, 40.82 logged update hours |
| Model | Shared Qwen3-VL-4B-Instruct decoder QLoRA, initialized from Phase IV E2, native video and existing specialists |
| E3/E4/E5 checkpoints | 396/520/644; all preserved with recorded verified backup receipts |
| Evaluation | Seven 52-case screens; full 136-case overview at E3/E4/E5, plus deterministic B0 |
| E5 execution metrics | Step F1@.5 60.66%, @.7 47.95%, object F1 58.22%, description token F1 64.39%; 136/136 valid step logs, 131/136 full-schema-valid |
| B0 reference | Step F1@.5 61.95%, @.7 47.59%, object F1 50.11%, description token F1 47.99% |
| Explicit correction | Full enabled F1 E3 13.41%, E4 10.18%, E5 8.13%; both precision and recall decline |
| Missing-event recovery and preservation | E5 recovers 11/191, rejects 37/180 unmatched specialist candidates, retains 285/302 matched candidates |
| Contrast pairs | 0/12 both sequences correct at E3/E4/E5 and B0 |
| Final test | Not evaluated; no verified cross-laboratory or autonomous full-recording result |

Training loss is token-weighted over microbatch records: .126948/.108011/.097376/.094258/.090731. E1 uses 1,177 variants, E2–E5 the retained 990. This is not 5,137 independent videos. Semantic reference agreement and valid structured output improve; explicit correction reporting remains a bottleneck. E5 is a useful reconstruction checkpoint; E3 has stronger full-overview explicit correction. No single universally best model selected.

### Remaining submission work

See [submission and reproducibility plan](COURSE_SUBMISSION.md). Verify a runnable inference path, preserve external dependencies and provenance, review footage and demonstrate actual input-to-output behavior with clear disclosure of precomputation. Distinguish window-level reconstruction from unestablished full-recording aggregation. The repository remains a research source archive; the new demonstration entrypoint and notebook are proposed, not implemented. The user will write the course report under the course AI policy.

### Key references

- [Architecture](ARCHITECTURE.md)
- [Cross-phase results](evaluation/results_summary.md)
- [Correction design](phases/correction_supervised/design_and_dataset.md), [implementation/audit](phases/correction_supervised/implementation_and_run.md), [completed results](phases/correction_supervised/completed_epochs_1_5.md)
- [Training and inference](operations/training_and_inference.md), [infrastructure](operations/infrastructure.md), [monitoring and backups](operations/monitoring_and_backup.md)
- [Phase index](phases/README.md), [documentation index](README.md)


## Historical status snapshot (December 6)

The following earlier status is retained for provenance and must not be used as current launch instructions.

**As of 2026-12-06 ET.** This is the authoritative navigation and implementation-status summary. For precise experimental settings, evidence and limitations, use the linked dated records. This document does not authorize execution or costs.

## Current objective and next direction

Build an offline laboratory-video-to-execution-log system that reconstructs actual operations from visual evidence and imperfect specialist predictions, distinguishing observation, inference and expected SOP. The immediate continuation is **correction-supervised native-video training**, still within Phase IV; no Phase V designation has been agreed. See [architecture](ARCHITECTURE.md) and the [approved correction design and preparation record](phases/correction_supervised/design_and_dataset.md).

## What is completed

| Stage | Actual outcome | Record |
| --- | --- | --- |
| Frozen model and specialist screening | Qwen pilots, pretrained temporal specialist predictions, spatial diagnostics; no general model ranking established | [Initial findings](../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md), [specialist handoff](phases/01_multitask_training/setup_and_specialist_baselines.md) |
| Phase I | M1 multitask run, 3 epochs / 162 updates; E1 selected by composite | [Results](phases/01_multitask_training/results.md) |
| Phase II | Three visual-only pilots: action, object and temporal | [Results](phases/02_visual_only_training/results.md) |
| Phase III | Execution reconstruction, 150 training / 15 validation windows, 57 updates; E3 selected | [Results](phases/03_execution_reconstruction/results.md) |
| Phase IV dataset | 400 underlying train windows / 1,177 records, 45 validation windows / 136 records, 143/23 recordings | [Dataset](phases/04_counterfactual_training/dataset.md) |
| Phase IV training | p4-v1, 100 updates, 800 presentations, 621 distinct records; E2 preferred continuation, both checkpoints preserved | [Results](phases/04_counterfactual_training/results.md) |
| Visual experiments | Native-video V1/V2/V3 (149 new generations), A3 (78 passes, 52 cases); no further training | [Results](phases/04_counterfactual_training/visual_input_experiments.md) |
| Correction dataset | Finalized 1,177 records, 1,600 correction proposals; 1,059 enabled, 541 masked; 708 detailed examples | [Implementation](phases/correction_supervised/implementation_and_run.md) |
| Training-only visual audit | 86 clips, 108 priority corrections, 29 mask promotions; 79 priority proposals remain flagged | [Audit and limitations](phases/correction_supervised/implementation_and_run.md) |
| Correction-supervised training | Implemented and started; user reported step 28/148 and 224/1,177 committed presentations, GPU speed profile active | [Run record](phases/correction_supervised/implementation_and_run.md) |

The correction source packages, aggregate summaries and audit metadata were reopened for this publication. The latest VM state is user-reported, not independently live-verified. No learned correction-supervised validation metrics have been received.

## Empirical position

Full Phase IV validation (136 records): B0/E3/P4 E1/P4 E2 step F1@0.5 = 61.95/56.31/59.68/60.04%. E2 object F1 56.14% vs B0 50.11% and E3 39.58%; rejection 35/180, recovery 7/191, damage 28/302. E2 improves several metrics relative to E3 but does not exceed B0 on primary step F1. E1 has higher rejection and aggregate correction rate than E2. In the original 50-case visual screen, V2 (6 FPS native video) has step F1 62.78%, A3 59.83%; A3 recovers 1/71 vs V2 6/71. No held-out test results or demonstrated autonomous visual error detection.

See the [cross-phase results](evaluation/results_summary.md) for scope-specific tables and interpretations.

## Current artifacts and implementation boundary

- Starting adapter: /mnt/disks/labcv/phase4/runs/p4-v1/checkpoints/step-00100/adapter. Preserve Phase III E3, P4 E1/E2 and earlier results.
- Finalized correction inputs, versioned mask patch, exact base trainer and ordered CPU/GPU optimization patches are documented in [implementation and run](phases/correction_supervised/implementation_and_run.md). The [source snapshots](../scripts/labcv_pipeline/phase4/README.md) and hashes are now in Git; full generated datasets and actual run-local checkpoint/runtime state remain external.
- Current run: /mnt/disks/labcv/phase4/runs/p4-correction-v1, one pass through 1,177 examples, 148 updates, native 4 FPS overview plus 12/16 FPS detail, 768×576, unchanged specialist predictions and SOP, corrections then steps.
- Latest reported runtime: step 28, GPU profile in progress. CPU prefetch and 110 GiB frame-cache cap applied; boot disk expanded to 350 GB. No confirmed final GPU profile selection or correction-model validation result yet.

## Next work

1. Inspect the completed GPU profile and measured post-patch throughput; retain original-path fallback if profiling rejects candidates.
2. At step 50, collect completed 52-case screen predictions, correction and execution metrics and verified backup receipt while training continues. Assess missing-operation recovery, misclassification, rejection and retention rather than training loss alone.
3. Decide whether to continue, pause or stop early given actual validation performance and compute constraints. Remaining scheduled screens at 100/148, selected checkpoint full 136 overview validation. Keep the official test untouched until the system and evaluation are frozen.
4. Preserve raw logs, input/code/runtime revisions, optimizer/checkpoints, and verified remote backup status. No new data, replay or architecture changes implied.

Longer-term scene/action understanding, adaptive scrutiny, full-recording reconstruction, procedural verification and generalization remain in scope, not prerequisites to the immediate trial.

## Navigation

[Project scope](PROJECT_SCOPE.md) · [Architecture](ARCHITECTURE.md) · [Evaluation](evaluation/metrics.md) · [Operations](operations/infrastructure.md) · [Research phases](phases/README.md) · [Historical archive](archive/README.md)
