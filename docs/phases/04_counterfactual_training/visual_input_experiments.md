# LabCV Phase IV: native-video and targeted-inspection experiments

> **Navigation note (2026-12-06):** Historical empirical or preparation record; original evaluation scope retained. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md). Original status labels below are retained as historical context.

**Date:** 2026-12-06 ET. **Status:** both inference-only experiments completed. No optimizer updates. Related: [Phase IV training results](results.md) and [correction-supervised continuation](../correction_supervised/design_and_dataset.md).

## Research question

Does a temporally denser native-video representation improve procedural correction with the existing image-trained P4 E2 adapter? If additional evidence is specifically directed at a known discrepancy, can Qwen use it to recover missing or misclassified operations? The experiments test practical utility of visual input changes, not the contribution of every modality or intrinsic Qwen capabilities. The user prioritized direct experimentation over extra control arms given available time and compute.

## Sources

Reopened Phase_IV_Visual_Experiment1_Results.tar.gz, SHA-256 `0dd26614960da9c2e0418d62d4b6265f2132f9f9e1a95bebc7bca93966eeaf4d`, and Phase_IV_A3_Results.tar.gz, SHA-256 `38a7c36f020de3c1bc9b7bf08cc6b8197c36060c2ece5ff2d466c73f0fa51b49`. Run roots `/mnt/disks/labcv/phase4/runs/p4-visual-exp1` and `p4-a3` under the same runs directory. Each includes manifest, frame plans, comparison.json, completed.json, raw predictions, exact source code and selected input snapshots. A3 includes per-pass predictions, target_scores and evaluator-only inspection metadata. Neither export includes original recordings or raw media cache. P4 E2 frozen adapter `p4-v1/checkpoints/step-00100/adapter`, pinned Qwen revision b5de4d4fe33c25175f7c795d8926a4915d264377; 65,536 context, 1,024 generation cap, SDPA, greedy generation. Historical V0 and B0 predictions reused, not fresh reruns.

## Experiment 1: uniform native-video overview

| Config | Visual representation | Cases | Mean input tokens | Mean generation seconds | Peak allocated GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| V0 | Historical P4 E2 timestamped image input | 50 | — | — | — |
| V1 | Native video 4 FPS, 768×576 | 50 | 27,686 | 18.52 | 15.24 |
| V2 | Native video 6 FPS, 768×576 | 50 | 38,667 | 22.67 | 20.36 |
| V3 | Native video 4 FPS, 1024×768 | 49 | 44,013 | 25.66 | 22.30 |

The 50-case development subset contains 23 recordings; the actual plan reports 38 media views and 149 new generations. One V3 example, P4_VALID_0041_06, exceeded context and was excluded, not truncated. The exact max input tokens were 39,412 / 56,192 / 62,226 for V1/V2/V3. Raw cache ~13.91 GiB. Native video uses Qwen temporal patch grouping and video timestamps rather than treating each frame as a separate image; it can be cheaper than independent images for equal frames, but increasing coverage or resolution still increases token and compute cost. Source recordings were 1920×1440. Processor checks verify frame counts, video grids, visual tokens and output-timeline timestamps. Original/edited source frame mappings are preserved. Native processing is not continuous uncompressed video; samples remain discrete.

### Fair 49-case comparison, including V3

| Model | Step F1 .3 | .5 | .7 | Object F1 | Desc. F1 | Sequence | Recovery /68 | Rejection /68 | Damage /112 | Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 73.89 | 62.22 | 46.67 | 50.12 | 46.88 | 82.38 | 0 | 0 | 0 | 49 |
| V0 | 74.20 | 62.03 | 47.54 | 58.02 | 63.47 | 79.68 | 3 | 14 | 8 | 44 |
| V1 | 75.80 | 62.97 | 48.40 | 58.65 | 62.92 | 80.54 | 4 | 16 | 8 | 44 |
| V2 | 75.92 | 63.46 | 47.59 | 56.68 | 63.41 | 81.15 | 6 | 13 | 6 | 46 |
| V3 | 75.14 | 61.58 | 47.46 | 57.57 | 63.04 | 81.25 | 3 | 12 | 6 | 46 |

F1 and sequence values are percentages; correction columns are counts, validity denominator 49. Native overview is viable with the image-trained adapter. V2 improves .5 F1 and recovery over V0/V1, but object F1 is lower than V1. Increased resolution (V3) does not justify its additional cost on this sample. No claim of statistically reliable superiority; the 49-case and 50-case scopes must not be mixed. No controlled isolation of visual modality from all other pipeline choices.

## A3: evaluator-guided detailed scrutiny

Following the user's decision to skip A2 and test whether correctly targeted scrutiny helps, build on the original 50 cases and add two missing-label cases (P4_VALID_0003_02 and P4_VALID_0010_03). The local and global MS-TCN++ predictions lack the reference operation label; other textual evidence may still contain clues. Reference discrepancies select intervals; labels and correction reasons are not provided in prompts. This is an oracle-guided capability test, not an autonomous selector test. No fixed number of inspection clips; pad, merge and split around discrepancy intervals subject to context. Overview native video 4 FPS and detailed clips 12–16 FPS, both 768×576. The resolution reduction preserves more temporal coverage.

| Workload | Actual |
| --- | ---: |
| Cases / underlying windows / recordings | 52 / 27 / 23 |
| Inspection targets / clips | 186 / 116 |
| Cases receiving additional scrutiny | 51 |
| Single-pass / multi-pass / reused no-inspection | 33 / 18 / 1 |
| Maximum passes per case | 4 |
| Completed inference passes | 78/78 |
| Valid complete passes | 74/78 |
| Fallback to earlier valid draft | 2 cases |
| Mean / max inspection duration | 5.37 / 14.08 s |
| Total detailed footage | 623.22 s |
| Raw cache | 8.22 GiB |
| Peak allocated GPU memory | 21.91 GiB |

Every call contains full overview, current detailed clips, original evidence and SOP. Subsequent calls also receive the previous valid generated execution draft and must regenerate the full log. Preserve intermediate predictions; retain the last complete strictly valid draft if a revision fails. No ground-truth merge. Context planning and actual encoded video grids/timestamps are checked; no silent truncation or frame reduction. The 1 no-inspection case reuses V1. A3 preflight completed four valid passes and paused for a separate manual execute command; full launch subsequently completed all passes. Future workflow decision: integrate preflight into the normal execute path, immediately continue on success, retain optional preflight-only flag; this decision does not assert that the future training runner has been implemented.

### Matched 50 results: compare A3 with prior overview representations

| Model | Step F1 .3 | .5 | .7 | Object F1 | Desc. F1 | Sequence | Recovery /71 | Rejection /70 | Damage /113 | New unmatched | Valid /50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 73.57 | 61.58 | 46.32 | 49.96 | 46.77 | 82.23 | 0 | 0 | 0 | 0 | 50 |
| V0 | 73.86 | 61.36 | 47.16 | 57.69 | 62.95 | 79.58 | 3 | 14 | 8 | 9 | 45 |
| V1 | 75.43 | 62.29 | 48.00 | 58.12 | 62.32 | 80.42 | 4 | 16 | 8 | 8 | 45 |
| V2 | 75.56 | 62.78 | 47.22 | 56.21 | 62.82 | 81.03 | 6 | 14 | 6 | 10 | 47 |
| A3 | 72.58 | 59.83 | 45.43 | 56.44 | 61.85 | 80.41 | 1 | 14 | 6 | 14 | 49 |

All 52 comparison (only B0/V0/A3): step F1 .5 = 62.11/61.54/60.05%, object F1 = 50.15/57.97/56.71%, recovery = 0/73, 3/73, 1/73; rejection = 0/71, 14/71, 14/71; damage = 0/118, 9/118, 7/118; validity = 52/52, 47/52, 51/52. No new V1/V2 outputs for the two added examples. No repeat flag recovered in any configuration.

### Target-specific outcomes (matched 50)

| Target category | Opportunities | V1 | V2 | A3 |
| --- | ---: | ---: | ---: | ---: |
| Improve matched temporal boundary | 58 | 22 | 22 | 24 |
| Reject unmatched prediction | 17 | 6 | 4 | 7 |
| Recover unmatched same-label temporal occurrence | 45 | 3 | 3 | 1 |
| Recover locally absent label present globally | 12 | 1 | 3 | 0 |
| Recover possible wrong-label reference | 6 | 0 | 0 | 0 |
| Recover another occurrence of existing label | 8 | 0 | 0 | 0 |

These are targeted categories, not independent aggregate tests. Boundary improvement counts any reduction in absolute error, including negligible differences. Some inspection targets (atomic discrepancies and edit junctions) are not directly scorable by a step-output evaluator; 34/186 targets on the full 52 plan have no direct structured score. Supplying clips does not establish that Qwen used them.

### Failure analysis

The missing vortex operation in P4_VALID_0003_02 is covered by the detailed clip; Qwen still groups vortex-mixer and centrifuge interactions within a spindown step, suggesting a possible action-to-procedure association failure. The generated description names the vortex mixer, which could originate in specialist input, not necessarily perception. P4_VALID_0010_03 omits the tube-strip lid closure even with the full interval inspected; the output also omits the associated lid manipulation. These are output-versus-annotation findings, not independent visual confirmation.

Previously reported pass-level analysis of the 17 original cases requiring multiple passes: first-pass .5 step F1 36.64%, final 37.41%; recovery 0/39 in both; rejection 6/38 both; damage fell 6/30 to 4/30, new unmatched increased 8 to 12. Only two procedural label sequences changed. Across the original 50, 5 per-case .5 F1 values improved, 33 unchanged and 12 declined relative to V2; A3 shares B0's exact label sequence in 33 cases. All six V2 recoveries were lost; A3's one different recovery is a boundary change, not independent discovery of a new label. The four invalid passes and sequential revisions do not explain the overall pattern alone. Those post hoc comparisons were reported in the previous analysis of the same exported cases; the primary tables above are read directly from comparison.json.

## Conclusion

The image-trained P4 E2 adapter can consume native video. Modestly denser uniform coverage (4–6 FPS at 768×576) remains a reasonable empirical baseline. Targeted high-FPS footage alone did not improve reconstruction or missing-occurrence recovery under the tested configuration, despite high schema validity. It does not disprove adaptive inspection after suitable training. Possible explanations include training/inference representation mismatch, overlap between views, weak visual recognition, inability to map actions to procedural events and reliance on specialists. No experiment here isolates these mechanisms. Annotation discrepancies may not be observable; footage has not independently been reviewed for this report.

The approved next direction is to train with native overview plus selective detailed clips and explicit corrections/evidence before the final execution log, retaining the existing adapter and pool. Autonomous selection and additional architecture components remain deferred. No automatic remote backup was verified for A3; retain/export the archived outputs. No new inference or training is authorized by this document.
