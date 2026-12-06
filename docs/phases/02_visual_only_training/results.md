# LabCV: Phase II visual-only LoRA pilots — results and findings

> **Navigation note (2026-12-06):** Historical empirical or preparation record; original evaluation scope retained. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-05_LabCV_Phase_II_Results_and_Findings.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-05_LabCV_Phase_II_Results_and_Findings.md). Original status labels below are retained as historical context.

**Date:** 2026-12-05 (ET)  
**Project:** COMS 4991-10, Deep Learning for Computer Vision  
**Status:** Completed exploratory experiments; historical empirical record. Phase III supersedes the Phase II training direction for the immediate deliverable.  
**Related documents:** [ACTIVE v2 roadmap](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md) · [Phase II preparation/progress](preparation.md) · [M1 training results](../01_multitask_training/results.md) · [Phase III plan](../03_execution_reconstruction/design.md).

## 1. Executive findings

Phase II tested whether task-specific Qwen adapters could learn independently from laboratory imagery and video, without specialist predictions or procedural context in their inputs. All three pilots completed three epochs, checkpoint selection and final validation reporting. No additional training is recommended on these unchanged datasets.

| Pilot | Frozen M0 | Selected trained checkpoint | Interpretation |
|---|---:|---:|---|
| Dense action, untimed verb F1 | 23.95% | 54.01% | Partial semantic improvement |
| Dense action, untimed complete-action F1 | 4.39% | 21.70% | Improved annotation agreement, visual dependence unverified |
| Dense action, complete-action F1 at tIoU >= 0.5 | 0.00% | 3.45% | Precise reconstruction remains weak |
| Focused action, complete-action F1 | 5.00% | 12.90% | Improved precision on complete tuples, reduced coarse recall |
| Object category presence F1 | 54.14% | 12.10% | Severe category collapse |
| Object class + box F1 at IoU >= 0.5 | 7.49% | 1.27% | Dense detection deteriorates |
| Queried temporal interval F1 at tIoU >= 0.5 | 1.85% | 26.09% | Apparent improvement confounded by stereotyped temporal predictions |

The central conclusion is that **visual-only adaptation did not establish sufficiently reliable independent perception to justify continuing specialist-replacement training under the remaining time and compute constraints**. These experiments do not establish that visual-only VLMs are inherently unsuitable, or that specialization is intrinsically inferior to multitask training. Task definitions, evidence, supervision, data volumes and output distributions differ from M1.

Phase III therefore returns to full specialist evidence plus the expected protocol and selected footage. The VLM's primary role is procedural interpretation, reconciliation and execution documentation, not independent reproduction of object detection, atomic-action detection or step segmentation.

## 2. Experimental design and implementation

### 2.1 Motivation

The original evidence-conditioned M1 run achieved higher benchmark agreement in some tasks, but could reproduce supplied specialist predictions and showed generation reliability failures. Phase I investigated frozen-checkpoint behavior. Phase II then tested fresh, small, independently trained visual-only adapters to examine whether perception capabilities could be learned without copying specialist outputs. This was an exploratory research choice, not a requirement of the long-term execution-log architecture.

### 2.2 Actual completed configurations

| Run directory | Task family | Train examples | Validation cases | Epoch screen | Optimizer updates | Selected checkpoint |
|---|---|---:|---:|---:|---:|---|
| action-visual-v1 | B focused recognition + E dense action-only discovery | 75 B + 30 E = 105 | 10 B + 24 E = 34 | 10 B + 12 E = 22 | 42 | Epoch 3, step 42 |
| object-visual-v1 | A dense object detection | 50 | 10 | 10 | 21 | Epoch 1, step 7 |
| temporal-visual-v1 | C queried temporal grounding | 75 | 10 | 10 | 30 | Epoch 2, step 20 |

The 230 training examples and 54 validation cases are task-example counts, not counts of unique recordings or independent participants. The action pilot shares one adapter across B and E. The other pilots have independent adapters.

Common manifest configuration:

- Backbone: Qwen/Qwen3-VL-4B-Instruct, pinned revision `b5de4d4fe33c25175f7c795d8926a4915d264377`.
- Fresh decoder-only QLoRA adapters, frozen vision encoder; 4-bit language-model quantization using the established runner.
- Seed 42; LoRA rank 16, alpha 32, dropout 0.05; learning rate 1e-4; Adam betas 0.9/0.999; weight decay 0.01; warmup fraction 0.05; gradient clip 1.0; gradient accumulation 8; SDPA; manifest context ceiling 65,536 tokens.
- Assistant-only supervised cross-entropy with termination supervision. Abbreviated named JSON targets; not positional JSON.
- Three epochs per pilot, with fixed validation screens. Generation ceilings: B 512, E 4,096, A 4,096 and C 1,024 new tokens.
- Task-appropriate visual inputs: single images for A; short focused clips for B (nominally 4 s at 8 FPS); 8 s queried clips for C (nominally 4 FPS); longer action-discovery windows for E (nominally 16 or 30 s at 4 FPS). Actual decoded frame counts, timestamp offsets, native indices, padded frames and processed dimensions are in the archived per-case processor metadata.
- All M0 comparisons within a pilot use that pilot's matched validation examples and input/output contract. The epoch-level E screen is smaller than the full E validation set, so its scores must not be compared directly with the full M0 result.

Visual-only means no specialist predictions or SOP are supplied to the model for the task. Text instructions, label vocabulary and query information (where required) remain available; this is not a test of unconditioned visual recognition.

### 2.3 Scoring and checkpoint selection

Primary scores are recovered semantic annotation agreement, using the archived task-specific parsers and matching rules. Recovered metrics can include usable records parsed from malformed output; strict-schema metrics, EOS termination and generation-limit counts are reported separately. They should not be conflated. F1 values are aggregate micro-F1, 2TP/(predicted + reference records).

For action matching, H1 requires verb agreement, H2 adds hand identity, H3 adds manipulated object, and H4 adds affected object. Timed variants additionally require temporal intersection-over-union (tIoU) above the named threshold. Matches are one-to-one within cases; independently calculated semantic levels need not share identical matched-event assignments. A scores object category presence, class-instance counts, spatial boxes alone, and class-aware box matches. C scores the intervals for a supplied action query.

The action selection rule is maximum recovered E H4@0.5, then B H4, then EOS count, then earliest epoch. Object selection uses class_box@0.5, class_instance, EOS and earliest epoch. Temporal selection uses interval@0.5, interval@0.3, EOS and earliest epoch. Selection among trained checkpoints is not proof that the trained model should replace M0. Selected-full results are development validation, not held-out test results.

## 3. Action adapter (B/E)

### 3.1 Matched learning trajectory

All rows below use the same ten B cases and twelve E cases at every checkpoint, including M0. Values are percentages.

| Recovered F1 | M0 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| B H1 (verb) | 40.00 | 23.53 | 32.26 | 32.26 |
| B H4 (complete action) | 5.00 | 7.06 | 12.90 | 12.90 |
| E H1 | 22.46 | 16.27 | 61.58 | 55.45 |
| E H2 | 18.18 | 11.23 | 41.38 | 43.56 |
| E H3 | 7.13 | 8.46 | 31.53 | 33.17 |
| E H4 | 2.85 | 5.70 | 24.14 | 24.26 |
| E H4@0.5 | 0.00 | 1.14 | 2.46 | 3.47 |

The largest semantic improvement occurs between epochs 1 and 2. Epoch 3 yields modest additional fine-grained/timed gains while coarse E verb F1 declines. Extending the same run was not justified by this trajectory.

### 3.2 Full selected-checkpoint evaluation

The full dense discovery set contains 336 annotated actions across 24 windows.

| Metric | M0 F1 (%) | Selected E3 F1 (%) | M0 TP | E3 TP |
|---|---:|---:|---:|---:|
| E H1 | 23.95 | 54.01 | 131 | 219 |
| E H2 | 20.84 | 43.65 | 114 | 177 |
| E H3 | 7.50 | 29.59 | 41 | 120 |
| E H4 | 4.39 | 21.70 | 24 | 88 |
| E H4@0.3 | 0.18 | 7.64 | 1 | 31 |
| E H4@0.5 | 0.00 | 3.45 | 0 | 14 |
| E H4@0.7 | 0.00 | 0.99 | 0 | 4 |

M0 generates 758 dense action predictions; the selected adapter generates 475. The increase in semantic matches therefore is not a simple result of generating more records. However, untimed matching permits a plausible action to match a reference irrespective of its location in the window, so it does not establish temporal grounding or independent visual perception.

### 3.3 Raw-output diagnostics (post hoc)

**Sequential timing bias.** Counting pairs of actions with different acting hands whose temporal intervals overlap by more than 1e-6 s gives 60 reference pairs in 22/24 windows and only one predicted pair in 1/24 windows. Of the 451 adjacent pairs in the saved predicted record order, 445 have adjoining end/start timestamps. This is strong evidence of a sequential-output pattern that fails to represent concurrent laboratory activity. It is not proof of the internal mechanism producing that pattern.

**Focused single-action bias.** 45/75 B training targets and 9/10 B validation targets contain more than one action. Every B prediction at epochs 2 and 3 contains exactly one action; all ten raw responses are identical across those two epochs. With ten predictions and 21 reference actions, maximum possible recall is 47.6%. Actual verb recall decreases from 8/21 (38.1%) to 5/21 (23.8%), even though H4 F1 improves. In B04 and B08 the adapter identifies a correct operation while omitting other annotated operations. B03 confuses pipette identity and B06 confuses a tube rack with a tube.

**Temporal observability.** 107/336 dense reference intervals last at most 0.5 s. At nominal 4 FPS, many such events occupy very few sampled frames; the video encoder's temporal patching further limits the available representation. This is a plausible contributor, but does not explain the systematic adjoining-boundary and concurrency failures on its own.

**Training imbalance.** B contributes 75/105 examples but 3,281/22,493 supervised target tokens (14.6%) per epoch; E contributes 85.4%. Within mixed accumulation groups, token-normalized loss may favor the longer E targets. This is a hypothesis for differential learning, not an isolated causal result.

**Conclusion:** retain the action adapter and its outputs as research evidence. It shows partial semantic improvement, but should not become a required perception component in Phase III. Do not train additional unchanged epochs or assume that lower loss means reliable action reconstruction.

## 4. Object adapter (A)

### 4.1 Matched validation

All checkpoints use ten images with 349 reference object instances.

| Recovered F1 (%) | M0 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| Category presence | 54.14 | 12.10 | 10.70 | 13.77 |
| Class-instance | 27.72 | 2.07 | 2.87 | 2.15 |
| Box-only @0.5 | 12.17 | 8.41 | 7.43 | 9.18 |
| Class + box @0.5 | 7.49 | 1.27 | 1.17 | 1.25 |
| Class + box @0.7 | 5.62 | 1.04 | 0.78 | 1.13 |
| EOS responses | 3/10 | 0/10 | 0/10 | 0/10 |
| Strict-valid responses | 3/10 | 0/10 | 0/10 | 0/10 |

Every trained validation response reaches the 4,096-token generation limit. Epoch 1 is selected by the primary class-aware localization metric; none of the trained checkpoints improves this task over M0.

### 4.2 Generation and class collapse (post hoc)

| Statistic | M0 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| Recovered predicted records | 719 | 1,386 | 1,186 | 1,416 |
| Distinct class/box records summed within images | 180 | 193 | 294 | 382 |
| Exact duplicate records | 539 | 1,193 | 892 | 1,034 |
| Distinct predicted valid classes across images | 35 | 6 | 6 | 8 |
| Correct class-instance matches | 148 | 18 | 22 | 19 |
| Correct class + box matches @0.5 | 40 | 11 | 9 | 11 |

Of 1,828 annotated training instances, only three belong to `8_tube_stripes_rack_lid`, whereas 621 are microtubes. Yet the selected adapter predicts the rack-lid category 875 times (63.1% of recovered records), with almost no microtube predictions. No left- or right-hand class is recovered in any of the 30 trained validation responses.

This is not ordinary majority-class prediction. It is a severe category and sequence-generation failure. The raw outputs include exact repeated records, repeated labels with changing coordinates, and coordinate sequences that continue beyond the permitted normalized image range. For instance, A03 epoch 1 alternates between two rack classes with the same box. A03 epoch 3 shows coordinate extrapolation. Simple deduplication, a repetition penalty, or a larger generation limit would not resolve the semantic problem.

### 4.3 Spatial information survives category collapse (post hoc)

For each case, compare the first recovered predicted box with the reference box of maximum IoU, independently of its class; count it as class-correct only if that best-overlap reference also has the predicted category.

| First-record diagnostic | M0 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| Box IoU >= 0.5 | 6/10 | 9/10 | 8/10 | 9/10 |
| Box IoU >= 0.5 and correct class | 6/10 | 2/10 | 3/10 | 3/10 |

In A09 the selected adapter assigns the wrong rack category to a box with almost exact overlap with the annotated microtube rack (IoU about 0.98). A04 similarly localizes a red pipette but calls it an 8-channel pipette. These examples show that some useful spatial information remains despite semantic collapse. They do not demonstrate improved comprehensive detection, because the first predicted object can differ across checkpoints and the full box-only metric deteriorates.

### 4.4 Possible causes and decision

The training targets require about 36.6 object records per image on average from only 50 distinct examples. They require category recognition, counting, spatial localization, serialization and termination together. Their annotation order is not a standardized spatial ordering, which can make set prediction through an autoregressive sequence harder. Teacher-forced learning and autoregressive error accumulation are plausible explanations for declining loss alongside pathological generation. No causal intervention was performed.

The archived runner includes assistant termination supervision; maximum abbreviated training target length is 1,268 tokens, far below the 4,096-token cap. Thus legitimate target length is not a convincing explanation for universal cap hits. Prior inspection found no obvious implementation defect accounting for the collapse, but does not rule out preprocessing or supervision defects.

**Decision:** do not deploy this adapter or extend unchanged training. Retain the existing Deformable DETR specialist for spatial evidence. Region-conditioned classification, class-conditioned localization and better detection supervision are possible future investigations, not prerequisites for Phase III.

## 5. Temporal adapter (C)

### 5.1 Matched validation

Ten query-conditioned clips contain 13 reference intervals. One validation case (C09) contains four occurrences of the queried action.

| Metric | M0 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| Interval F1@0.3 (%) | 3.70 | 34.78 | 26.09 | 17.39 |
| Interval F1@0.5 (%) | 1.85 | 17.39 | 26.09 | 17.39 |
| Interval F1@0.7 (%) | 1.85 | 0.00 | 8.70 | 0.00 |
| Miss-inclusive mean tIoU (%) | 16.73 | 17.46 | 20.75 | 18.08 |
| Matches@0.5 | 1 | 2 | 3 | 2 |
| Predicted records | 95 | 10 | 10 | 10 |
| EOS | 6/10 | 10/10 | 10/10 | 10/10 |
| Strict valid | 2/10 | 10/10 | 10/10 | 10/10 |

The improvement in F1 reflects both an increase from one to three matched reference intervals and a decrease from 95 to ten predictions. Output reliability improves substantially; localization quality remains poor.

### 5.2 Stereotyped temporal prediction (post hoc)

At the selected epoch 2 checkpoint, nine of ten videos/queries receive exactly:

```json
{"intervals":[{"t":[2.55,3.55],"c":[false,false]}]}
```

C06 receives [3.55, 4.55] instead. Every trained checkpoint predicts exactly one interval per case. C09 receives one interval despite four reference occurrences, and epoch 2 recovers none of them at tIoU >= 0.5. The uniform one-second duration and near-identical timestamp predictions are inconsistent with accurate reconstruction of the diverse target intervals.

### 5.3 Training-distribution prior (post hoc CPU diagnostic)

Of 75 training queries, 64 have one occurrence, six have two, two have three, two have four and one has seven. There are no zero-occurrence training targets. 46/64 single-occurrence centers lie between 3 and 5 s in nominally 8 s clips. The annotation-centered sampling policy with limited offset variation creates a temporal shortcut.

As a diagnostic, calculate the coordinate-wise median start and end times from the 64 single-occurrence training targets. Predict [3.1495, 4.2825] s for every validation query, without video or query identity. The interval is derived solely from training labels. For a single prediction per case, match the best-overlap reference interval; unmatched reference intervals contribute zero to the mean.

| Metric | Selected E2 | Fixed training-median prior |
|---|---:|---:|
| F1@0.3 (%) | 26.09 | 43.48 |
| F1@0.5 (%) | 26.09 | 17.39 |
| F1@0.7 (%) | 8.70 | 17.39 |
| Miss-inclusive mean tIoU (%) | 20.75 | 24.84 |
| Matches@0.5 | 3/13 | 2/13 |

This prior is comparable to or better than the trained adapter on most metrics. The adapter's advantage at the primary threshold amounts to one additional match. The diagnostic was constructed after inspecting the predictions and is not an independently preregistered benchmark.

**Conclusion:** there is insufficient evidence of learned temporal grounding beyond the training-distribution prior. The results are consistent with a position and occurrence-count shortcut; they do not prove the model ignores video. A later study could vary event position across the entire window, include repeated and visually verified absent events, and test temporal shifts of the same event. Given the deadline, use the existing temporal specialists and defer such experiments.

## 6. Efficiency, optimization and operational lessons

### 6.1 Output reliability and inference time

The following values use full M0 and selected-full evaluations, with recorded generation time rather than full end-to-end wall time.

| Pilot | M0 EOS / strict-valid | Selected EOS / strict-valid | M0 tokens | Selected tokens | M0 generation (min) | Selected generation (min) |
|---|---|---|---:|---:|---:|---:|
| Action | 29/34 / 19/34 | 34/34 / 33/34 | 68,848 | 18,191 | 28.1 | 13.4 |
| Object | 3/10 / 3/10 | 0/10 / 0/10 | 31,939 | 40,960 | 12.4 | 26.7 |
| Temporal | 6/10 / 2/10 | 10/10 / 10/10 | 5,766 | 230 | 2.42 | 0.38 |

Shorter generation is not inherently improved understanding. For C it reflects a collapsed one-record output; for action it accompanies improved untimed dense semantic agreement. For A, every trained response consumes its full output allowance.

### 6.2 Format measurements

These are tokenizer counts of equivalent projected training targets, not a controlled performance comparison between serialization formats.

| Pilot | Original named JSON | Abbreviated named JSON | Positional JSON | Abbreviated reduction |
|---|---:|---:|---:|---:|
| Action (B + E) | 33,147 | 22,493 | 15,270 | 32.1% |
| Object | 78,140 | 47,064 | 39,802 | 39.8% |
| Temporal | 3,238 | 2,193 | 1,761 | 32.3% |

Abbreviated named JSON is retained for Phase III because it reduces tokens while preserving field identity and interpretability. Positional JSON saves additional tokens but a missing field can shift subsequent positions ambiguously. Format alone neither explains nor resolves the failures. No causal comparison of named versus positional output accuracy was executed.

### 6.3 Teacher-forced training loss and runtime

| Pilot | Epoch 1 CE | Epoch 2 CE | Epoch 3 CE | Recorded preparation (min) | Recorded forward/backward (min) |
|---|---:|---:|---:|---:|---:|
| Action | 0.39227 | 0.29403 | 0.26741 | 82.41 | 25.41 |
| Object | 0.79260 | 0.67400 | 0.64381 | 0.10 | 2.22 |
| Temporal | 0.83924 | 0.58942 | 0.55394 | 54.56 | 12.70 |

Cross-entropy is the sum of logged loss sums divided by supervised tokens within each epoch. Preparation and forward/backward totals are sums of microbatch logs, not complete job runtimes; loading, validation, checkpointing, optimizer overhead, backups and infrastructure time are excluded.

Video preparation dominates logged training computation for action and temporal pilots. Object validation alone accounts for approximately 92.5 minutes of recorded generation over M0 and three epoch screens, compared with only 2.22 minutes of forward/backward computation. The A/C selected-full evaluations reuse their selected screen results; they should not be counted again as new inference calls.

Operational recommendations:

- Verify representative examples and measure actual processor/token costs before committing to a full run.
- Cache deterministic preprocessing when compatible with the existing model/runner; preserve exact timestamp and media mappings.
- Screen early for severe repetitive generation, invalid output and semantic collapse. Do not spend entire epochs or full validation budgets on obviously failing configurations.
- Use a matched frozen baseline first. Train only if the actual downstream task benefits; use one initial epoch and a conditional second epoch rather than automatically completing several.
- Preserve frequent checkpoints, backups, raw generation records and progress-aware monitoring. All three completion records and backup logs report completion with nine verified backup entries per pilot; the exports omit checkpoint weights and therefore cannot independently verify their remote bytes.

## 7. What Phase II establishes and does not establish

| Established observation | Interpretation or unresolved question |
|---|---|
| Untimed dense action agreement improves markedly under the visual-only action pilot. | Some task adaptation is useful. The contribution of video versus learned language/action priors is not isolated. |
| Focused actions omit multiple reference events; dense outputs almost eliminate cross-hand concurrency. | Completeness and temporal relationships remain problematic even when individual semantic labels improve. |
| Object training degrades category recognition and termination despite lower training loss. | Dense autoregressive detection is a poor immediate objective under this setup. Some first-box localization remains promising. |
| Temporal predictions collapse toward a nearly fixed central interval. | Annotation-centered sampling and single-occurrence supervision create a shortcut. Direct visual sensitivity is untested. |
| Compact named JSON reduces target tokens across all three pilots. | Useful engineering decision; not proof of semantic improvement from the format. |
| Small task-specific pilots expose failures hidden by composite scores. | Does not imply that training more adapters is the best route to a usable system. |

Limitations: small development validation sets; checkpoint selection on these same validation examples; no independent held-out Phase II test; no controlled multitask-versus-single-task architecture comparison; no direct video adjudication from the exported results; annotation incompleteness and visual observability constraints; no controlled visual counterfactuals or evidence ablations. A reference mismatch is not necessarily a factual visual error, and an unannotated prediction is not automatically false. The experiments do not demonstrate protocol-deviation detection or recording-level execution-log feasibility.

The decision to complete all three visual-only pilots before reconsidering the overall architecture incurred avoidable compute relative to the deadline. Early stopping and focusing on the actual procedural documentation objective would have been preferable. Preserve these negative results rather than discard them or reinterpret them as definitive evidence about all VLMs.

## 8. Consequences for Phase III

The project goal remains reconstructing actual laboratory execution. The immediate deliverable is narrowed to a time-ordered, evidence-grounded step-level record: which steps occurred, their intervals, what was done, involved objects, observable results (when supported), and optional unresolved/suspicious flags. Explicit atomic action lists, manipulated/affected role enumeration, dense object boxes and standalone temporal grounding are no longer required VLM outputs.

The agreed Phase III design retains Deformable DETR, ActionFormer and MS-TCN++ as imperfect evidence sources. Software sorts and groups their predictions by temporal overlap, retaining gaps, contradictions and original source IDs. Frozen Qwen receives the compact recording-wide evidence and expected SOP in text, proposes a provisional actual execution sequence, and identifies regions requiring inspection. Targeted local visual inspection comes first; sparse documentation of remaining step groups follows, reusing sufficient prior inspections. The SOP is an expectation, never evidence that its steps occurred.

Use one unified protocol-conditioned execution-documentation objective and at most one fresh LoRA, contingent on frozen performance, available supervision and the approved compute budget. No additional visual-only adapter training, no A–F multitask requirement, no mandatory full-recording visual overview, and no obligation to outperform individual specialists on their respective perception benchmarks. Initially use normally executed experiments and naturally imperfect predictions, rather than require synthetic corruption or edited-video supervision. Edited omissions/repetitions/order changes are a possible subsequent evaluation.

Evaluate the complete system against specialist-only deterministic documentation and frozen Qwen under matched evidence. Prioritize useful step correspondence, temporal consistency, object involvement, factual descriptions, supported reconciliation, uncertainty and recording-level usability. FineBio step and atomic annotations support derivable targets, but do not by themselves supervise all execution descriptions or observable biochemical outcomes. Unknown results must remain unknown. See the [Phase III training and execution plan](../03_execution_reconstruction/design.md) for the agreed architecture and provisional implementation gates.

## 9. Reproducibility and source archive index

This document summarizes the actual exported Phase II runs, not the earlier preparation specifications alone. Aggregate scores are transcribed from the saved metrics and completion/selection reports; the selected raw-output diagnostics were recomputed from the archived canonical predictions and targets. Values are rounded for readability. Earlier analyses are exploratory, not independent validation.

| Original export filename | SHA-256 |
|---|---|
| PhaseII_action_results.tar.gz | `5548bc5f520fceee78a19a8a612296f31a3da1fb0df3cddf94dae1fe0f05faed` |
| PhaseII_object_results.tar.gz | `dd6fd688759618454f502973a872f408239052c9cfec15f0eb649548231630bc` |
| PhaseII_temporal_results.tar.gz | `310511587ff9a9df3e65f2a5e97264d8a67dc32ef40dae90412226acf061d23e` |

Within each archive, consult the run-root files:

- `manifest.json`: actual configuration, selected example IDs, data and runner hashes, vocabulary, caps.
- `selected_targets.json`: train/validation target records.
- `validation/M0/metrics.json`, `baseline_screen_metrics.json`, `validation/epoch-01/metrics.json` through `epoch-03`, and `validation/selected-full/metrics.json`: matched aggregate metrics.
- `validation/<stage>/cases/<id>.json`: raw responses, generated token IDs, prompt, processor metadata, canonical predictions, per-case matching counts.
- `microbatches.jsonl`, `updates.jsonl`, `token_comparison.json`: optimization and efficiency logs.
- `selection_result.json`, `completed.json`, `status.json`, `backups.jsonl`, `report/summary.json`: selection, completion and provenance.
- Archived run-local code/model audit in the report, where present.

VM run roots: `/mnt/disks/labcv/phase2/action-visual-v1`, `/mnt/disks/labcv/phase2/object-visual-v1`, `/mnt/disks/labcv/phase2/temporal-visual-v1`. Preserve all checkpoints and prior results. The raw result archives are not uploaded to GitHub by this documentation change. This record does not authorize new GPU work or alter implementation code, datasets, checkpoints or training settings.
