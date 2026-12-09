# Correction-supervised Phase IV: completed epochs 1–5

**Record date: 2026-12-09 ET.** Run `p4-correction-v1` completed December 8 at checkpoint 644. This is an operational and empirical research record, not the course report. Historical plans and implementation records remain unchanged except for status pointers. No new training, inference, or architecture change is authorized.

## Sources and provenance

Primary archive: `LabCV_Epoch5_Results.tar.gz`, SHA-256 `f1d8efdd9c6ee0039a3f4a7b16f8259b3cba6df135cdced27924fd7e8e438b6d`. Predecessor `LabCV_Epoch4_Results.tar.gz`: `242b03e7c8e32f007c876756ea72731ba890480eb6feb3a3167a8db41f01ea76`. E5 package `LabCV_Correction_Epoch5.zip`: `57b4b6f2b223a86850c926ae65357bb45a8e809e3b3b1ce973d021dc40484094`. Archive contains original manifest, continuation plans, 644 update records, 5,137 microbatch records, selection and runtime records, GPU profile, validation metrics and per-case predictions, E4/E5 source snapshots, completion records and backup receipts. It does not contain model weights, original video, full prepared inputs, or original specialist feature caches. The run-local sources and external immutable artifacts are authoritative; source-only Git snapshots are not standalone runnable packages.

Run root: `/mnt/disks/labcv/phase4/runs/p4-correction-v1`. Remote root: `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4/p4-correction-v1`. Verified receipts for checkpoints 50, 100, 148, 272, 396, 520, 644; full overview validation at 396, 520, 644; E4 and E5 reports. Receipt status is recorded verification, not a new independent remote read. Preserve every checkpoint and raw prediction.

## Training and dataset

See [design](design_and_dataset.md) and [implementation and audit](implementation_and_run.md). Qwen3-VL-4B-Instruct revision b5de4d4fe33c25175f7c795d8926a4915d264377, NF4/BF16 decoder QLoRA rank 16, alpha 32, dropout .05; frozen base and vision encoder; initialized from P4 E2 (step 100). MS-TCN++ and ActionFormer evidence remain fallible; independently specified SOP/context. Native 4 FPS overview at 768×576 with selected 12/16 FPS detail in training and annotation-guided inspection, overview-only full evaluation. Output corrections (insert/remove/modify/merge/split, from/to occurrence arrays and evidence) followed by steps (step/time/objects/desc/flag). Direct loss masks on flagged correction spans, not proof of fully visually verified supervision. AdamW8bit, accumulation 8, gradient clipping 1, context ceiling 65,536, generation cap policy 1,024–4,096 from original token audit. Original LR 2e-5; continuation renews schedule while preserving optimizer state. E4 and E5 peak LR 5e-6, seven warmup updates and cosine decay, seeds 45/46, parent checkpoints 396/520 respectively. Exact earlier continuation plan in continuation-v1.json.

Official FineBio recording train/validation/test splits 161/30/35; available train/validation 143/23. Prepared pool 1,177 train variants from 400 windows; 136 development variants from 45 windows. Original/prediction-corruption/edited/combined train counts 400/516/95/166; validation 45/58/12/21. 95 train and 12 validation exact evidence contrast pairs; synthetic variants are correlated. Finalized training correction proposals 1,600: 1,059 enabled and 541 masked after 29 visual-audit mask promotions. Epoch 1 uses all 1,177 records, E2–E5 the same retained 990 records; do not conflate presentations with independent examples. No official test evaluation or cross-lab claim.

Hardware: NVIDIA RTX PRO 6000 Blackwell DC-2-48Q (48 GB nominal MIG instance). Profile selected 36 checkpointed layers, no vision batching or feature cache; CPU frame cache cap 110 GiB. See manifest, continuation and GPU profile for exact run state. Training hours below sum logged update durations, not cloud billing time, validation, backups or all prior project runs. Loss is token-weighted across logged microbatches.

| Epoch | End update | Presentations in epoch | Cumulative presentations | Training hours | Loss |
|---|---:|---:|---:|---:|---:|
| 1 | 148 | 1177 | 1177 | 9.9392 | .126948 |
| 2 | 272 | 990 | 2167 | 7.7199 | .108011 |
| 3 | 396 | 990 | 3157 | 7.7242 | .097376 |
| 4 | 520 | 990 | 4147 | 7.7177 | .094258 |
| 5 | 644 | 990 | 5137 | 7.7199 | .090731 |
| Total | 644 | 5137 | 5137 | 40.8208 | |

## Full overview development validation (136 records)

B0 is deterministic specialist assembly, not a VLM. F1 percentages, counts and seconds below from stored metrics.json files. B0 schema is deterministic; no explicit correction task. Step-only validity and full schema validity are different. Object F1 and description token overlap reflect reference agreement, not verified visual truth. Sequence accuracy is edit similarity, not exact sequence accuracy.

| Metric | B0 | Correction E3 | E4 | E5 |
|---|---:|---:|---:|---:|
| Step F1@.3 (%) | 75.08 | 71.99 | 72.95 | 73.36 |
| Step F1@.5 (%) | 61.95 | 59.34 | 60.25 | 60.66 |
| Step F1@.7 (%) | 47.59 | 45.64 | 47.34 | 47.95 |
| Object F1 (%) | 50.11 | 56.17 | 57.62 | 58.22 |
| Description token F1 (%) | 47.99 | 61.49 | 63.90 | 64.39 |
| Sequence edit similarity (%) | 79.02 | 77.01 | 77.84 | 78.44 |
| Matched boundary MAE (s) | .906 | .921 | .896 | .892 |
| Miss-inclusive mean IoU (%) | 49.73 | 47.07 | 48.71 | 48.91 |
| Valid step logs | 136 | 130 | 133 | 136 |
| Full schema valid | N/A | 128 | 130 | 131 |
| Consistent complete outputs | N/A | 90 | 92 | 89 |
| Enabled correction F1 (%) | N/A | 13.41 | 10.18 | 8.13 |
| All correction F1 (%) | N/A | 13.67 | 9.52 | 7.28 |

E5 step matches/predictions/references at .5 = 296/483/493, at .7 = 234/483/493. All 136 E5 generations reach EOS; none hit cap. Exact contrast pairs with both sequences correct: 0/12 for B0 and E3–E5. No significance claim.

## Matched inspection screen (52 records)

Annotation-guided detail is a diagnostic upper-bound configuration, not autonomous deployment. Full overview and inspection screen differ in input and composition; compare identical IDs to isolate composition. Percentages below are stored aggregates.

| Checkpoint | Step F1@.5 | Object F1 | Description F1 | Enabled correction F1 | Full valid /52 | Consistent /52 |
|---|---:|---:|---:|---:|---:|---:|
| 50 | 55.70 | 51.90 | 57.15 | 6.21 | 36 | 7 |
| 100 | 57.14 | 55.25 | 62.09 | 9.09 | 42 | 16 |
| 148 | 56.45 | 54.32 | 60.91 | 13.76 | 43 | 19 |
| 272 | 56.17 | 54.48 | 62.13 | 14.69 | 50 | 28 |
| 396 | 56.92 | 54.70 | 62.64 | 17.26 | 49 | 27 |
| 520 | 56.48 | 54.84 | 63.11 | 15.54 | 46 | 25 |
| 644 | 56.70 | 55.04 | 62.76 | 16.84 | 48 | 25 |

Previously computed matched-subset diagnostic from archived per-case scores (same 52 IDs and references): overview correction F1 E3/E4/E5 13.61/12.50/8.96%; inspection 17.26/15.54/16.84%. E5 overview vs inspection: 6/29 vs 16/85 matched/scored predictions, 105 enabled references; recall 5.71 vs 15.24%; precision 20.69 vs 18.82%; step F1 60.00 vs 56.70%. Detail encourages more correction attempts, not higher precision or final step F1. Selection/prompt differences prevent attributing effect solely to frame rate.

## Error decomposition (full validation)

| Metric | E3 | E4 | E5 |
|---|---:|---:|---:|
| Recovered missing references /191 | 11 | 10 | 11 |
| Rejected unmatched candidates /180 | 32 | 30 | 37 |
| Damaged matched candidates /302 | 27 | 18 | 17 |
| Retained matched candidates /302 | 275 | 284 | 285 |
| New unmatched predictions | 43 | 41 | 44 |
| Matched repeat flags /18 | 3 | 3 | 2 |
| False-positive repeat flags | 2 | 6 | 8 |
| All explicit predictions | 115 | 86 | 70 |
| Enabled-scored predictions | 104 | 80 | 66 |
| Enabled matches /254 | 24 | 17 | 13 |
| Enabled precision (%) | 23.08 | 21.25 | 19.70 |
| Enabled recall (%) | 9.45 | 6.69 | 5.12 |

| Correction op | Enabled refs | E3 matched/predicted | E4 | E5 |
|---|---:|---:|---:|---:|
| Insert | 29 | 3/16 | 1/14 | 1/15 |
| Modify | 196 | 21/84 | 16/61 | 12/48 |
| Merge | 4 | 0/0 | 0/0 | 0/0 |
| Split | 25 | 0/3 | 0/5 | 0/3 |
| Remove | 0 | 0/1 | 0/0 | 0/0 |

No enabled removal target does not mean no false candidates. There are 397 total reference corrections, 254 enabled. Previously computed raw-output diagnostic: cases with empty correction lists 75/93/98; recovered occurrences in such cases 2/4/6; rejected candidates 5/13/18. Thus explicit reporting deteriorates while implicit final-log changes and retention can improve. Not proof of independent visual error detection; annotation limitations and alternate decompositions matter.

| Condition (n) | B0 step F1@.5 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|
| Original (45) | 71.67 | 68.97 | 69.39 | 70.99 |
| Prediction corruption (58) | 60.41 | 54.82 | 55.28 | 55.64 |
| Edited (12) | 59.13 | 61.82 | 62.61 | 63.72 |
| Combined (21) | 50.87 | 51.76 | 54.44 | 52.63 |

Earlier matched-case diagnostic: E5 vs E4 9 improved, 120 unchanged, 7 regressed in per-case step F1; unchanged metric does not imply identical output. Candidate qualitative examples P4_VALID_0005_04 (repeated spindown recovery), P4_VALID_0007_03 (implicit missing pipetting recovery at E4), P4_VALID_0010_02 (E4 regression), P4_VALID_0036_02 (E5 preserves B0 sequence after E3/E4 omissions). Review footage before making visual claims. The data are development-selected; do not present selected cases as representative.

## Interpretation boundaries and next work

E5 improves final execution agreement, object/description metrics and candidate retention relative to E3/E4; B0 remains stronger at step F1@.5. Explicit correction precision and recall decline on full overview; inspection-screen trajectory is nonmonotonic. Neither simple copying nor overfitting alone explains these observations. Potential mechanisms include objective imbalance, teacher-forced context, uncertainty in targets and visual selection. These are hypotheses, not established causes. Retain E3 for explicit-correction comparisons and E5 for final reconstruction comparisons; no single universally best checkpoint. No epoch 6 approved. Prefer submission preparation and limited separately approved diagnostics rather than major new architecture/training before the course deadline. After submission, investigate verification-first supervision, missing-event discovery, visual dependence and adaptive inspection.

This record uses archived scorer outputs and recomputed update/microbatch aggregates; not an independent scorer rerun, footage review, checkpoint reload or remote backup check. Earlier post-hoc matched and qualitative diagnostics are recorded separately from stored aggregate metrics. No test-set performance, autonomous raw-video inference, cross-window reconciliation, protocol correctness or cross-lab generalization established.
