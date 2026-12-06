# LabCV / SteMy: Phase III execution reconstruction results and findings

> **Navigation note (2026-12-06):** Historical empirical or preparation record; original evaluation scope retained. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-05_LabCV_Phase_III_Results_and_Findings.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-05_LabCV_Phase_III_Results_and_Findings.md). Original status labels below are retained as historical context.

**Date:** December 5, 2026 (ET)  
**Status:** Completed exploratory experiment; retrospective empirical record. Phase IV is the current training direction.  
**Related documents:** [Phase III plan](design.md) · [Phase II results](../02_visual_only_training/results.md) · [Phase IV plan](../04_counterfactual_training/design.md) · [ACTIVE v2 roadmap](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md).

## 1. Executive findings

The Phase III execution-v1 experiment (actual run-v2) completed 57 optimizer updates over three epochs. Epoch 3 (E3, step 57) is the selected trained adapter. Training learned a largely usable structured execution-documentation interface but did not establish an improvement in overall procedural reconstruction over deterministic specialist assembly (B0). At tIoU 0.5, step F1 was 88.68% for B0 and 87.62% for E3; at tIoU 0.7 it was 69.81% and 76.19%, respectively. E3 object precision increased and recall decreased, leaving object F1 virtually unchanged. E3 largely reproduced specialist step occurrences. Frozen M0's zero accepted-step score reflects severe output-contract failures, not proof of zero semantic understanding.

The next-stage decision is to retain the architecture and E3 checkpoint, expand and diversify training supervision, introduce paired specialist corruption and conservative edited-video counterfactuals, simplify the output schema, and improve visual coverage. No further unchanged training is recommended. Independent VLM perception, a new temporal refinement network and a learned reliability model are deferred, not ruled out.

## 2. Source and reproducibility

Primary source: user-exported `Execution_v2_results.tar.gz`, SHA-256 `6676f7fee07f6e14dcb3173f17dfa6ec2a14d56178c156fe9523fe57b9013d25`. Archive reopened for this report. The run contains archived code, manifest and model audit, dataset input/target/prompt snapshots, update and microbatch logs, smoke test, checkpoint selection, completion and backup receipts, per-condition metrics and raw validation responses. Original footage, extracted frames and checkpoint weights are not included; recorded hashes and backup receipts are not an independent inspection of those bytes.

Run root: `/mnt/disks/labcv/execution/run-v2`. Dataset: `/mnt/disks/labcv/execution/inputs-v1`. Private remote backup root: `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/execution/run-v2`. Receipts report verified checkpoints at updates 19, 38 and 57 and report-epoch-3. Selected adapter: `/mnt/disks/labcv/execution/run-v2/checkpoints/step-00057/adapter`. Preserve all checkpoints, reports and raw predictions. Do not confuse this E3 with previous Phase II E3 or an earlier incomplete run-v1.

Key archive paths (relative to run-v2):
- `manifest.json`, `model_audit.json`, `smoke.json`, `selection.json`, `completed.json`, `backups.jsonl`
- `dataset_snapshot/{summary.json,source_manifest.json,train/,valid/}`
- `code/{build_dataset.py,build_evidence.py,sample_frames.py,prompts.py,execution_data.py,modeling.py,train.py,evaluate.py}`
- `updates.jsonl`, `microbatches.jsonl`, `target_tokens.json`
- `validation/{B0,M0,epoch-01,epoch-02,epoch-03}/{metrics.json,cases/}`

The archive is retained privately; do not commit dataset media, raw annotations, model weights or private source records to GitHub.

## 3. Actual experiment

### 3.1 Dataset

| Property | Train | Validation |
|---|---:|---:|
| Windows | 150 | 15 |
| Unique recordings | 122 | 15 |
| Participants | 22 | 5 |
| Protocols | 7 | 7 |
| Challenge windows | 50 | 5 |
| Routine windows | 100 | 10 |
| Step targets | 592 | 52 |
| Frame requests | 4512 | 448 |
| Spatial evidence unavailable | 150 | 15 |
| Local source recordings | 143 | 23 |
| Eligible window pool | 8010 | 1457 |

Seed 42, official FineBio train/validation separation. No test evaluation. Training protocol counts 21–22 each; validation 2–3 each. Challenge selection used annotation disagreement with specialist predictions, so this is an enriched development set, not a prevalence-random sample. Training and validation source coverage is incomplete relative to official 161/30 recordings. Candidate-negative windows without reference steps were excluded. Very short clipped reference fragments may not be visually recoverable. DETR evidence was unavailable throughout this run; this is an ActionFormer/MS-TCN++ experiment, not a test of all intended specialists.

### 3.2 Inputs and supervision

Local windows were generated from neighboring step candidates and gap regions, with one to four candidate steps where feasible. The system supplies the independent SOP, recording-wide MS-TCN++ step hypotheses, local step and atomic candidates, overlap associations, unassigned evidence and individually timestamped images. ActionFormer candidates use a 0.2 score floor and a maximum of 48 selected candidates. Scores are native model scores, not calibrated probabilities. Visual inputs are 16 or 32 images at 768 x 576, using uniform coverage plus specialist-guided selection, not native continuous video. Median effective sampling rates in the earlier CPU audit were approximately 0.89 FPS train and 1.03 FPS validation; dense brief interactions may fall between frames.

The archived prompt explicitly says that specialist labels may be wrong, expected SOP steps are not observations, and unsupported quantities, reagent identities, successful transfer or biochemical outcomes should not be inferred. Target records use native step label `s`, interval `t` (recording-relative, clipped to window), two Boolean clipping flags `c`, involved `objects`, `execution` description, and `result`. Optional `flags` are not supervised. References are generated from FineBio step and atomic annotations: atomic operations are associated by overlap, objects aggregated, descriptions deterministically formatted from up to six distinct operation tuples. Identical tuples are collapsed, potentially losing repeated operations. All result targets are null. This is annotation-derived weak supervision, not independently visually verified descriptions or procedural correctness labels.

### 3.3 Model and configuration

| Setting | Actual |
|---|---|
| Backbone | Qwen/Qwen3-VL-4B-Instruct |
| Revision | b5de4d4fe33c25175f7c795d8926a4915d264377 |
| Adaptation | NF4/BF16 QLoRA, frozen vision encoder |
| Trainable parameters | 33,030,144 |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Learning rate | 1e-4, cosine schedule, three warmup updates |
| Optimizer | AdamW, betas 0.9/0.999, weight decay 0.01 |
| Gradient accumulation / clipping | 8 / 1.0 |
| Attention | SDPA |
| Context ceiling | 65,536 tokens |
| Generation cap settings | 1024, maximum 2048 |
| Epochs / updates | 3 / 57 (19 each) |
| GPU | RTX Pro 6000 Blackwell MIG 2g.48gb |
| Software | torch 2.8.0+cu128, transformers 4.57.3, peft 0.18.0, bitsandbytes 0.48.2, accelerate 1.11.0 |

Fresh Phase III adapter, not a continuation of Phase II. The smoke test passed on TRAIN_001 (300 supervised tokens). The completed run and verified report backup are recorded by completion markers. No independent weight reload or fresh GPU run performed for this report.

## 4. Matched validation

All conditions below use the same 15 development windows and 52 reference step occurrences. B0 is deterministic assembly from MS-TCN++/ActionFormer candidates, not a VLM. M0 is frozen Qwen with the same evidence contract. E1–E3 are trained checkpoints.

| Metric | B0 | M0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|---:|
| Step F1@0.3 (%) | 90.57 | 0 | 78.00 | 89.52 | 89.52 |
| Step F1@0.5 (%) | 88.68 | 0 | 76.00 | 87.62 | 87.62 |
| Step F1@0.7 (%) | 69.81 | 0 | 54.00 | 74.29 | 76.19 |
| Sequence edit similarity (%) | 89.29 | 0 | 75.44 | 87.50 | 87.50 |
| Object precision (%) | 59.40 | 0 | 60.93 | 64.89 | 65.59 |
| Object recall (%) | 86.34 | 0 | 57.14 | 75.78 | 75.78 |
| Object F1 (%) | 70.38 | 0 | 58.97 | 69.91 | 70.32 |
| Description token F1 (%) | 64.70 | 0 | 51.86 | 62.21 | 62.18 |
| Matched boundary MAE (s) | 0.821 | N/A | 1.194 | 0.831 | 0.841 |
| Miss-inclusive mean tIoU (%) | 74.43 | 0 | 57.41 | 73.88 | 74.32 |
| Strict schema-valid | 15/15 | 0/15 | 11/15 | 14/15 | 14/15 |
| EOS | N/A | 10/15 | 15/15 | 15/15 | 15/15 |
| Generation limit | N/A | 5/15 | 0/15 | 0/15 | 0/15 |

E3 selected lexicographically by step F1@0.5, object F1, strict-valid count, EOS count and earlier epoch. It ties E2 at the primary threshold and wins on object F1. This is checkpoint selection on development validation, not evidence of statistically reliable superiority.

### 4.1 Scoring contract

The archived evaluator uses one-to-one maximum-cardinality matching of equal native step labels above the relevant tIoU threshold, breaking ties by IoU sum. Micro-F1 is 2TP/(predicted + reference). Object and description counts are compared on step matches at 0.5; unmatched occurrences contribute known missing reference items or extra predicted items. Descriptions use case-normalized word multiset overlap, not semantic factuality. Sequence similarity is one minus total edit distance divided by summed maximum sequence lengths, not exact sequence accuracy. Boundary MAE excludes clipped reference endpoints and unmatched occurrences. Miss-inclusive mean tIoU assigns zero to unmatched references.

The parser accepts complete valid step records from parseable JSON even if other records are invalid; unparseable JSON yields no accepted records. It requires native labels, finite bounded intervals, Boolean c, valid unique object labels and required field types. It does not validate visual truth, clipping flag accuracy, SOP membership or duplicate/overlapping semantic occurrences. B0 strict validity is supplied as true by the deterministic assembly routine; do not interpret it as a measured VLM formatting success. B0 and reference descriptions share the same deterministic formatting function, which favors lexical agreement and limits comparison of actual documentation quality.

## 5. Interpretation and failure analysis

### 5.1 Format learning versus semantic performance

M0 yielded five generation-limit responses and ten EOS responses, but zero strict-valid outputs and zero accepted steps. Inspection in the prior CPU audit found 30 step records in parseable responses, all with invalid clipping fields (e.g., timestamps or objects instead of Boolean pairs); other label, interval and object errors overlap. Consequently zero accepted-step F1 is largely a contract failure, not an estimate of all meaningful observations.

Training fixed most generation issues. E3 produces 14/15 strict-valid responses and all terminate normally. E3 is near the specialist baseline in ordinary metrics, but its higher F1 at 0.7 does not establish better general temporal grounding. E3 has 53 predicted steps, 46 matches at 0.5 and 40 at 0.7; B0 has 54, 47 and 37. At the primary threshold E3 has one fewer match, and its matched boundary MAE is slightly higher. No held-out significance or population-level conclusion is justified.

### 5.2 Dependence on specialist hypotheses

Earlier CPU comparison of the archived predictions found identical B0/E3 label sequences for 14/15 windows; all 53 E3 occurrences correspond to same-label B0 occurrences, with approximately 95.08% mean IoU and median absolute endpoint difference 0.0064 s. E3 recovered no new step occurrence beyond B0 and removed one correct occurrence. Exact sequence equality to reference was 10/15 for B0 and 9/15 for E3. These are retrospective diagnostics, not part of checkpoint selection.

Object counts: B0 139 matches / 234 predictions / 161 references; E3 122 / 186 / 161. E3 filters object predictions more aggressively, improving precision but losing correct objects, leaving F1 virtually unchanged. A useful refinement in one step does not establish improvement across a recording.

The prior normalized-string audit found 242/247 generated E3 semicolon-delimited operation clauses exactly match the template phrase of a local ActionFormer candidate; 221/247 match a candidate with positive overlap with the predicted step. Sixteen of 53 E3 steps exceed six clauses despite the target cap. This is strong evidence of textual correspondence, not proof of absent visual attention, hallucination, or verified factual correctness. A matched video-versus-text intervention was not run. The model can minimize loss by adopting the supplied candidate structure; whether it actually does so independently of pixels remains an open question.

### 5.3 Routine versus challenge (post hoc)

| Subset | Metric | B0 | E3 |
|---|---|---:|---:|
| Routine (10) | Step F1@0.5 | 98.46% | 96.88% |
| Routine | Step F1@0.7 | 83.08% | 90.63% |
| Routine | Object F1 | 73.09% | 74.88% |
| Challenge (5) | Step F1@0.5 | 73.17% | 73.17% |
| Challenge | Step F1@0.7 | 48.78% | 53.66% |
| Challenge | Object F1 | 65.75% | 63.24% |

These earlier CPU stratifications use the dataset's existing difficulty labels. Challenge denotes annotation disagreement with specialist candidates, not independently established visual difficulty. Small and correlated subsets preclude strong conclusions.

### 5.4 Representative cases

- VALID_006: two annotated pipetting occurrences (9.59–22.79 and 22.88–33.735 s) were represented by one B0/E3 pipetting interval (8.5085–36.2362 s). The label sequence therefore does not recover the reference multiplicity. Incorrect pipette color assignments also remain relative to reference. Whether separate occurrences are visually distinguishable requires footage inspection.
- VALID_001: E3 attributes centrifuge operations to the clipped wash-buffer segment adjacent to spindown. This exposes temporal evidence association problems and potential inconsistency between object list and prose; it is not independently adjudicated visual error.
- VALID_015: E3's ethanol step removes several extra candidate objects and matches its reference object set. Other steps in the window lose correct objects; do not treat the case as an unqualified success.
- VALID_012: E3 drops the short final aspirate_supernatant reference occurrence. VALID_005/014 retain extra aspirate_pbs candidates, and VALID_010 retains extra transfer_water/load-PCR candidates relative to annotations.
- VALID_007: a reference fragment of approximately 0.0484 s was classified routine by selection and contributes to scoring; B0 is empty and E3 generates invalid step labels. Such tiny boundary fragments should be handled explicitly in future evaluation, preserving the original metrics.

All cases above are annotation/prediction comparisons, not footage-adjudicated examples. No claims of actual human execution failure follow.

### 5.5 Outcomes and deviation detection

Every supervised result is null, and no accepted E3 result is non-null. This establishes neither ability nor inability to verify a visible outcome. No controlled specialist corruption, edited omission/repetition footage, complete recording-level log evaluation or genuine deviation benchmark was performed. Expected SOP and annotation agreement cannot establish correct reagent identity, volume, hidden liquid transfer or biochemical success.

## 6. Runtime and learning trajectory

| Epoch | Updates | Mean logged update loss | Sum of update duration (min) | Validation generation (min) |
|---|---:|---:|---:|---:|
| 1 | 19 | 0.4892 | 26.92 | 4.91 |
| 2 | 19 | 0.2149 | 26.08 | 4.48 |
| 3 | 19 | 0.1787 | 26.08 | 4.50 |

Loss is the unweighted arithmetic mean of logged update losses, not global token-weighted CE. Total recorded optimizer-update time 79.07 min across 450 example presentations, roughly 10.54 s/presentation. E3 generation totals 5401 tokens and 270.04 seconds across 15 windows, about 18.0 s/window. M0 generated 8906 tokens in 258.41 seconds; E1/E2 generated 6021/5366 tokens. These are logged components, not total job wall time, fresh-video latency or GPU bill. Loading, preprocessing outside update timers, checkpointing, backups and specialist feature extraction may add costs. Lower loss does not establish increased visual grounding; E2–E3 largely plateau at the primary reconstruction threshold.

## 7. Limitations and Phase IV decision

The completed local-window experiment supports continuing the existing architecture as a usable baseline, not freezing the final architecture or claiming successful procedural verification. Principal limitations: small selected validation set; annotation-derived supervision and templated descriptions; no independently adjudicated visual ground truth; sparse frames, missing spatial evidence, specialist-guided sampling, selection of annotation-positive windows; no explicit corruption training; outcome and flag supervision absent; possible specialist training-set exposure; schema errors confounding M0; no controlled modality ablation; no complete recording or test-set result.

Phase IV should keep the existing specialists and one VLM adapter, with deterministic time alignment and one contextual multimodal request per window. Prioritize paired candidate-only corruption and conservative edited-video omissions/repetitions, including matched cases where identical/similar candidate hypotheses require different outputs depending on footage. Simulated remapped specialist predictions on edited videos must be distinguished from genuine inference. Keep five-field execution records, optional dense inspection, automated structural audits and limited retrospective review; do not infer procedural pass/fail from annotation disagreement. Preserve ordinary performance and measure correction versus damage, missed occurrence recovery and visual dependence, alongside the original metrics. Numerical settings, edit eligibility and GPU expenditure remain subject to feasibility and approval. See the [Phase IV plan](../04_counterfactual_training/design.md).

No new GPU experiment, dataset modification, model change or visual adjudication was conducted for this retrospective documentation. Aggregate metrics, manifest, selection and update logs were reopened; supplementary case/stratified/string diagnostics are retained from the earlier CPU audit and identified as retrospective, not independently preregistered results.
