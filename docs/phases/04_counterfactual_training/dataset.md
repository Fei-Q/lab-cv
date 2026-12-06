# LabCV Phase IV: dataset construction and executed implementation

> **Navigation note (2026-12-06):** Historical empirical or preparation record; original evaluation scope retained. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-06_LabCV_Phase_IV_Dataset_and_Implementation.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-06_LabCV_Phase_IV_Dataset_and_Implementation.md). Original status labels below are retained as historical context.

**Date:** 2026-12-06 ET. **Status:** completed historical preparation for p4-v1, not an instruction to rerun. The original [Phase IV design](design.md) is preserved. Actual training is documented in [training results](results.md), subsequent video experiments in [visual-input experiments](visual_input_experiments.md), and the current continuation in [correction-supervised training](../correction_supervised/design_and_dataset.md).

## Objective and design evolution

Phase III produced usable structured execution logs but largely reproduced procedural specialist predictions. Phase IV sought to improve correction of inaccurate or missing specialist hypotheses, preservation of correct hypotheses, and recognition of actual execution differences. Retain Qwen3-VL-4B-Instruct, frozen MS-TCN++ procedural candidates, ActionFormer atomic candidates and independent expected SOP; initialize from Phase III E3. SOP is normative context, not evidence of execution. Spatial evidence was not supplied in the executed Phase IV dataset. The research goal remains evidence-grounded video understanding, not simply matching FineBio labels.

The approved expansion emphasized genuine diversity before augmentation. Phase III used 150 training and 15 validation windows; the Phase IV target was approximately 400 underlying training windows (300–500 provisional), 30–60 validation windows, and all available recordings and protocols. A training pool is distinct from the number of presentations actually used.

## Source and reproducibility

Reopened user-exported **Phase_IV_Results.tar.gz**, SHA-256 `a599371ba8cb89598919d62bec17f9d6d34ff294764e9ff91d4408fb4187de82`. Run root `/mnt/disks/labcv/phase4/runs/p4-v1`; immutable consumed dataset `/mnt/disks/labcv/phase4/datasets/phase4-v1`. The exported archive contains `dataset_snapshot/{summary.json,config.json,diversity_report.json,source_inventory.json,base_windows.jsonl,edit_manifests.jsonl,provenance.jsonl,train/,valid/}`, run manifest, raw logs, evaluation records and exact run-local source under `code/`. The snapshot is the authority for actual data, not the proposed design or earlier scripts in GitHub. Raw footage, actual extracted frames and checkpoint weights are not included in this export; do not imply independent byte verification of those assets. Keep originals and external backups intact.

## Actual source inventory and allocation

| Property | Train | Validation |
| --- | ---: | ---: |
| Official recording split | 161 | 30 |
| Available and selected recordings | 143 | 23 |
| Participants | 22 | 5 |
| Protocols | 7 | 7 |
| Candidate windows in actual preparation pool | 7,016 | 1,279 |
| Selected underlying windows | 400 | 45 |
| Selected annotated procedural occurrences | 1,284 | 151 |
| Distinct step labels represented | 32 | 32 |
| Original records | 400 | 45 |
| Prediction corruption | 516 | 58 |
| Edited execution | 95 | 12 |
| Combined edited + corrupted | 166 | 21 |
| **Total records** | **1,177** | **136** |
| Exact shared-evidence counterfactual pairs | 95 | 12 |

The earlier Phase III candidate counts (8,010/1,457) belong to its own inventory and selection policy, not the executed Phase IV pool. Official test split (35 recordings) remained untouched. Selected train windows per protocol 01–07: 65, 64, 53, 54, 73, 45, 46; validation: 7, 9, 8, 6, 7, 4, 4. Coverage across available recordings improved to 143/143 and 23/23, with about 2.80 train windows per recording instead of Phase III's 1.23. This is diversity within the available FineBio sources, not independent cross-laboratory generalization.

## Construction procedure

1. Inventory source recordings, split identities, annotations, native specialist predictions and feasible windows. Use nominal 24 s windows, 3 s overlap in candidate construction, deterministic selection seed 42; seek coverage of recordings, protocols, steps, transitions, durations, repeated actions and challenging evidence. The planning window range was 15–30 s where feasible. Exclude unverified annotation-negative windows from supervised examples rather than inventing background negatives; the recorded eligible-pool audit reports zero further exclusions by that criterion.
2. Create the four conditions above. Candidate-only corruption preserves the underlying visual evidence and reference. Operations include deletion, insertion, substitution, boundary shift, splitting, atomic omission/shift and object substitution; focused occurrence drops, stale original evidence and shared contrast hypotheses support edited examples. Retain unmodified candidate sources and corruption metadata. Corruptions simulate fallible predictions, not observed new specialist inference.
3. Construct conservative omission and repetition footage as virtual timelines, using source-frame segments and output-frame intervals. Require complete operations and adequate neighboring context, avoid cutting through other overlapping steps or atomic actions, enforce duration criteria. Map procedural and atomic annotations, evidence intervals and frames onto the edited timeline. Omitted occurrences disappear from the target; repeated source segments create separate output occurrences. Never describe the source protocol as genuinely executed incorrectly merely because an edit was generated. Preserve original labels, original source indices and edit provenance.
4. Generate simplified execution targets and prompts, materialize shared source frames, check identifiers, split membership, timeline correspondence and target shape. Keep evaluator provenance separate from model-visible inputs. Shared evidence pairs are particularly useful: candidate text held constant while depicted execution changes; they test whether outputs respond to the visual change. They do not prove real-world deviation recognition.

### Actual edit and corruption audit

| Edit | Train | Validation |
| --- | ---: | ---: |
| Omission | 47 | 6 |
| Repetition | 48 | 6 |
| Eligible omission opportunities (windows) | 108 (81) | 20 (12) |
| Eligible repetition opportunities (windows) | 122 (95) | 19 (12) |
| Rejection: incomplete / insufficient context | 1,962 | 240 |
| Rejection: overlapping other step | 309 | 14 |
| Rejection: duration | 95 | 6 |
| Rejection: atomic cut | 6 | 3 |

| Candidate perturbation / evidence construction | Train | Validation |
| --- | ---: | ---: |
| delete | 49 | 7 |
| focused_occurrence_drop | 95 | 12 |
| stale_original_evidence | 45 | 6 |
| shared_contrast_hypotheses | 140 | 16 |
| insert | 49 | 5 |
| substitute | 47 | 5 |
| boundary | 52 | 5 |
| split | 50 | 5 |
| atomic_omit | 51 | 6 |
| atomic_shift | 52 | 5 |
| object_substitute | 52 | 6 |

These are the builder's operation/evidence counts; do not add them to the number of base windows or interpret each as an independently observed specialist error. The resulting dataset includes natural discrepancies even in uncorrupted records. Atomic candidate cap 96 affected 124 training records and zero validation records.

## Actual model-facing representation

Input: timestamped images of the full window and selected dense regions, local procedural and atomic candidate predictions, recording-wide procedural hypotheses, and compact independent SOP. The actual encoder received separate images, not native video. Working sampling defaults: 1 FPS overview, up to two 6 s regions at 4 FPS, maximum 64 images, 768 × 576, seed 42. Visual sampling is shared where compatible. A nominal rate does not ensure action observability.

Output: one object with `steps`, each containing `step`, `time`, `objects`, `desc`, `flag`. Use recording-relative (edited timeline where applicable) time, preserve repeated occurrences, keep ordinary correctness unknown; only supported synthetic repeat labels are supervised. Omission is an absent occurrence and evaluator provenance, not a local assertion that an expected step was skipped. Reagent identity, amounts, biochemical success and unseen events cannot be established by SOP.

| Media statistic | Train | Validation |
| --- | ---: | ---: |
| Requested frame occurrences | 65,027 | 7,654 |
| Unique source frames | 24,852 | 2,841 |
| Estimated maximum visual tokens | 27,648 | 27,216 |

The archive's summary reports frames_materialized. Reuse of decoded frames does not remove repeated model forward/backward cost. This preparation did not independently visually adjudicate every edited junction or reference occurrence.

## Operational implementation and preservation

Archived preparation sources: `prepare.py`, `core.py`, `build_evidence.py`, `sample_frames.py`, `prompts.py`, `execution_data.py`; runner sources: `sampling.py`, `modeling.py`, `train.py`, `evaluate.py`, `launch.sh`. Read the archived `PLAN.md` and `TRAINING.md` as dated package documentation. Separate output directories keep Phase III datasets and adapters immutable. The actual training run was completed after model-loading/preflight issues were resolved (see results). Monitoring and full validation packages were subsequently developed; the original archive is not a complete repository of all later tools.

Known limitations: heuristic selection, artificial edits and simulated candidate corruption; annotation completeness and observability not guaranteed; sparse timestamped imagery may omit brief interactions; no fresh specialist inference on edited footage; limited recording availability; no held-out test results. The expanded corpus was only partially presented in the first run (621 distinct records out of 1,177). The later correction-supervised preparation preserves this pool and adds explicit correction targets rather than replacing the historical dataset.

## Status

Preparation and p4-v1 completed. No additional data creation, model training or GPU execution is authorized by this retrospective record.
