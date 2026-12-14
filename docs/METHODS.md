# Methods

Technical reference for the completed Lab-CV course project (December 2026). This guide describes executed methods and evaluation contracts, not a new architecture or training proposal. Exact parameters and artifact identity are in [Reproducibility](REPRODUCIBILITY.md); data locations and access are in [Data access](DATA_ACCESS.md).

## 1. Task and dataset

Given a first-person laboratory video window, reconstruct the actual sequence of procedural occurrences, their time intervals, involved objects and action descriptions; identify warranted changes to initial recognition hypotheses and report supporting evidence. Protocols describe intended execution, not observations. Neither an absent annotation nor an absent model prediction establishes that an operation did not occur. This is offline window-level reconstruction, not autonomous whole-recording verification.

[FineBio](https://github.com/aistairc/FineBio) contains 226 simulated molecular biology trials, seven protocols, 32 participants and approximately 14.5 hours of experiment footage, with hierarchical procedural, atomic-operation and object annotations. The official first-person recording split is 161 train / 30 validation / 35 test. Preserve participant/recording boundaries. The main development dataset uses the 143 available training and 23 available validation recordings, not all official train/validation recordings. All 35 official test recordings are represented in the final held-out evaluation.

The final system uses released frozen MS-TCN++ and ActionFormer models operating on precomputed two-stream I3D features. MS-TCN++ supplies procedural labels and temporal segments; ActionFormer's fused head provides atomic verb, manipulated-object and affected-object hypotheses. Neither is ground truth. Dense DETR/tracking was explored earlier but is not an input of the completed Phase IV/E0–E5 pipeline. The specialist inference path uses the released features; raw-video-to-I3D extraction is not part of the demonstrated implementation.

## 2. Specialist-guided reconstruction

```mermaid
flowchart TD
    V[Timestamped video window] --> Q[Qwen3-VL-4B-Instruct + decoder LoRA]
    MS[MS-TCN++ step hypotheses] --> A[Temporal alignment and evidence construction]
    AF[ActionFormer atomic hypotheses] --> A
    A --> Q
    SOP[Independent expected protocol] --> Q
    Q --> C[Explicit corrections and supporting evidence]
    Q --> L[Chronological execution log]
    A --> B[Deterministic B0 reconstruction]
    C --> E[Evaluator]
    L --> E
    B --> E
    R[Annotation-derived references: evaluator only] --> E
```

Model-facing evidence includes local step candidates, local atomic candidates and recording-wide step hypotheses. Align/clamp candidate times to the requested interval on the original or virtual edited timeline, preserving occurrence identity and multiplicity. Atomic hypotheses use a confidence floor of 0.2 and cap of 96 in the final held-out configuration; scores are not calibrated probabilities. The independently supplied compact SOP provides contextual labels and ordering; it does not establish reagent identity, amount, completion, biochemical outcome or an unseen operation.

B0 assembles occurrences deterministically from clipped procedural hypotheses and overlapping atomic hypotheses, derives associated objects and descriptions, and does not use a VLM or direct video understanding. Reference steps are derived separately from annotations; temporally associated atomic annotation tuples supply objects and deterministic text descriptions. This is weak annotation-derived supervision; temporal overlap need not establish functional membership, and collapsing repeated atomic tuples can omit detail.

Final model output is one JSON object with exactly two keys, corrections followed by steps. Each step contains step (native label), time (recording-relative interval in seconds), objects (canonical categories), desc (action description), and flag (qualification or null). Preserve repeated occurrences. Null-time records require an appropriate missing/uncertain/not-observed flag and null objects/description; they are not timed localization predictions. For edited media the coordinates are on the virtual edited timeline. Do not infer global omission from a local window.

| Correction op | from occurrences | to occurrences |
| --- | ---: | ---: |
| insert | 0 | 1 |
| remove | 1 | 0 |
| modify | 1 | 1 |
| merge | at least 2 | 1 |
| split | 1 | at least 2 |

Each correction contains op, from, to and evidence. Each occurrence in from/to has exactly step and time. Modify may change label, timing or both. Evidence is a list of relevant atomic action/interaction phrases (empty if unavailable), not a restatement of SOP. An empty corrections list means no explicit changes were reported, not necessarily an unchanged final log. The evaluator checks both the generated log and explicit correction records separately.

## 3. Development trajectory and checkpoint nomenclature

| Stage | Executed scope and purpose |
| --- | --- |
| Model selection | Frozen 2B/4B/8B and Instruct/Thinking comparisons, spatial/temporal specialist diagnostics. Qwen3-VL-4B-Instruct selected for practical training; not an established intrinsic accuracy advantage. |
| Phase I | Shared multitask adapter; 425 training examples, three epochs, 74 development cases. Focused recognition improved but joint action/object reconstruction and format stability remained limited. |
| Phase II | Independent visual-only action/object/grounding adapters; 105/50/75 train and 34/10/10 validation respectively. Distinct task metrics and recovered vs strict scoring. |
| Phase III | Fresh execution reconstruction adapter, 150 train/15 validation windows, three epochs, 57 updates. Selected step 57 largely preserved procedural candidate sequences. |
| Phase IV initial | Counterfactual pool; Phase III step 57 warm start, two passes of 400 underlying windows (800 presentations), 100 updates. Selected step 100 is **E0**, the initialization for correction supervision. |
| Correction-supervised continuation | E1–E5, 644 cumulative updates. E3 (396) retained for explicit-correction comparison and E5 (644) for final reconstruction. |

M0 denotes the pretrained quantized Qwen3-VL-4B-Instruct without a trained adapter. The historical Phase III E3 and Phase IV E2 labels are not the final correction-supervised E3/E2. Earlier exploratory tasks have different schemas and scoring regimes. Their full evidence remains in the [cross-phase results](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/evaluation/results_summary.md) and [phase index](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/phases/README.md); no effort to rerun missing historical experiments is part of submission cleanup.

## 4. Counterfactual construction and training data

| Condition | Train | Validation |
| --- | ---: | ---: |
| Original | 400 | 45 |
| Prediction corruption | 516 | 58 |
| Edited execution | 95 | 12 |
| Combined edited and corrupted | 166 | 21 |
| Total variants | 1177 | 136 |
| Underlying windows | 400 | 45 |
| Recordings | 143 | 23 |
| Exact shared-evidence pairs | 95 | 12 |

The Phase IV candidate pool contains 7,016 training and 1,279 validation windows. Nominal 24-second candidate windows overlap by 3 seconds; seed 42 and coverage selection target recordings, protocols, steps, transitions and challenging evidence. Selected windows span all 32 procedural labels and seven protocols. Original split membership and source annotations remain immutable.

Prediction corruption leaves footage and execution references unchanged. Operations include procedural deletion, insertion, substitution, boundary change and splitting; atomic omission, shift and object substitution; and focused occurrence drops. Edited execution uses conservative virtual omission or repetition of complete intervals, with neighboring context, duration and overlap checks. Frame and annotation intervals map through source/output segment provenance; repetition creates distinct occurrences. Train edits: 47 omissions, 48 repetitions; validation: six of each. No new specialist inference is implied on edited media: cached hypotheses are remapped or deliberately held fixed/corrupted. Shared-evidence pairs change depicted execution while holding designated hypotheses constant. They test sensitivity to visual change but are correlated variants and not naturally observed protocol deviations. The exact construction and eligibility audits are archived in [Phase IV dataset record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/phases/04_counterfactual_training/dataset.md).

Correction proposals compare model-visible local procedural hypotheses against clipped references, including natural disagreements; they are not simply inversions of synthetic perturbations. The preparation uses temporal association, same-label-first matching in complex groups, explicit split/merge checks and timing tolerances (unchanged corresponding pairs have both boundary errors below 0.5 s and tIoU at least 0.7). Correction evidence is generated from relevant atomic annotations, limited to six distinct chronologically ordered phrases. Audit-only metadata and reference labels are excluded from prompts.

| Final training supervision | Count |
| --- | ---: |
| All proposed correction operations | 1600 |
| Enabled | 1059 |
| Directly masked | 541 |
| All-enabled examples | 547 |
| Mixed examples | 186 |
| Flagged-only examples | 187 |
| No-correction examples | 257 |

An initial heuristic reliability screen flagged 570 proposals. The priority visual audit considered 108 insertion/label-changing proposals from 86 distinct intervals in 45 recordings, with AI-assisted sampled frame-sequence review; 29 masks were promoted. This is selective review, not comprehensive independent human ground truth. The final operation totals are insert 363, remove 333, modify 705, merge 31, split 168. Enabled counts respectively 311, 112, 437, 31, 168. The 397 validation proposals include 254 enabled targets; validation masks/targets were not modified by the training audit. The recovered finalized training package has the exact consumed data hashes.

## 5. Visual input and adaptation

The original Phase IV E0 used timestamped separate images (1 FPS overview, up to two 6-second regions at 4 FPS, 64-image cap, 768 x 576). Subsequent frozen E0 experiments compared native 4/6 FPS at 768 x 576 and 4 FPS at 1024 x 768; the higher-resolution variant excluded one over-context case, so its matched panel contains 49 cases. The original overview comparison contains 50; A3 adds two evaluator-selected missing-label examples (52 total). A3 uses a 4 FPS overview and 12–16 FPS selected detail, including iterative regeneration with earlier valid draft fallback. These are diagnostic externally selected inspection locations, not an autonomous selector. See [visual experiments](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/phases/04_counterfactual_training/visual_input_experiments.md).

E1–E5 always use native 4 FPS overview video at 768 x 576. The final training plan contains 708 detailed and 469 overview-only examples; 1081 detail clips (865 error-focused, 216 confirmation; 856 at 12 FPS, 225 at 16 FPS), up to three per example. All 190 training members of shared-evidence pairs remain overview-only. Detail is selected from annotation-informed discrepancies and confirmation intervals without telling the model the selection reason. Full 136-case validation and held-out test use overview only. The separate 52-case inspection screen uses annotation-guided detail. Exact frame plans, source CFR indices, processor grids, input token checks and context constraints are preserved in the run artifacts.

Qwen3-VL-4B-Instruct revision b5de4d4fe33c25175f7c795d8926a4915d264377; frozen vision encoder and base weights, NF4 double-quantized decoder, BF16 computation, SDPA, decoder projection-layer LoRA rank 16/alpha 32/dropout 0.05 (33,030,144 trainable parameters in the training lineage). Use next-token autoregressive cross entropy on supervised assistant answer tokens, with prompt/padding and flagged correction character-span-overlapping tokens masked (labels -100). Include the steps target and supported correction entries; masked text can still be visible as teacher-forced context. The loss is normalized by supervised tokens; correction masking does not guarantee visually verified targets.

AdamW8bit, betas .9/.999, weight decay .01, gradient clipping 1, accumulation 8, context 65,536. E1 starts from E0 with fresh optimizer; later continuations preserve optimizer state and renew the recorded schedule. The exact schedule, input order, cap and environment are in [Reproducibility](REPRODUCIBILITY.md).

## 6. Evaluation contract

The archived original scorer is authoritative. Same native procedural label and temporal IoU at least threshold (0.3, 0.5 or 0.7, primary 0.5); one-to-one maximum-cardinality assignment, breaking ties by overlap. Micro-F1 = 2 x matched / (predicted + reference), aggregating counts across cases. Timed occurrences only for localization; null-time records separately counted. Object-name and description word-multiset overlap use matched step pairs at .5 (exclude matched fields with null reference); unmatched occurrences contribute known predicted/reference items to denominators. Description overlap is lexical, not semantic factuality; object agreement is not bounding-box accuracy. Sequence similarity = 1 minus summed edit distance / summed maximum sequence lengths; not exact sequence accuracy. Boundary MAE excludes clipped reference endpoints and unmatched occurrences. Miss-inclusive mean IoU assigns zero to unmatched references.

Step parser accepts valid entries from parseable JSON even when full schema fails; invalid/unparseable records are not silently repaired. Step and correction validity, full schema, termination, generation cap hits and semantic agreement are separate. Malformed or unfinished step outputs receive no recovery/rejection credit under the original scorer; a format failure does not establish absent visual understanding. No case is dropped because of generation failure.

For each window match B0 and generated steps independently to reference at .5. Recovery = newly matched initially unmatched references; damage = initially matched references lost; retention = initially matched references retained. Rejection = unmatched baseline candidates not matched among unmatched output occurrences. New unmatched outputs are counted separately. A retimed occurrence can be recovered; displaced or relabeled candidates can count as rejected. Denominators are the corresponding eligible opportunity counts (N/A when zero); these metrics are annotation-based, not independently observed errors.

Explicit correction matching requires the same operation, equal from/to cardinalities and one-to-one same-label occurrence matches at .5 on both sides; maximize matched corrections, then overlap. Match enabled targets first, then remaining predicted corrections to weak/masked targets; the latter are excluded from the enabled-prediction denominator. Record all-target and enabled metrics separately. Evidence token overlap is computed for matched enabled corrections and is not direct visual verification. Consistency for complete EOS/full-valid outputs checks from occurrences against B0 and to occurrences against output at .5, then one-to-one remaining unchanged occurrences at .7; all must be accounted for. Correct sequences in both valid completed members are required for contrast-pair success. Repeat flag recall is separate from reconstructing repeated occurrences.

## 7. Held-out design and independent specialist analysis

December 12 evaluation: all 35 official test recordings (five participants), three disjoint centered windows per recording (one per chronological third, at most 24 s each); natural selection independent of labels, predictions and errors. All 105 natural windows have procedural references; sampled 2519.0165 of 7350.8435 s (34.27%). Secondary challenges use the middle window, seed 42 and eligibility-filtered simulated edits; 39 corruption, four edited, four combined, total 152 per model, four exact contrast pairs. No replacement for ineligible edits. Natural scope is primary; pooled correlated variants are diagnostic. Same correction-first prompt, greedy generation, 1408 generation cap, 65,536 context, native 4 FPS overview, 768 x 576 and no oracle detail for M0/E0/E3/E5. The prompt is not native to M0/E0 training, so observed improvements include output adaptation. E3 was selected as a development comparison, not from test performance. No separate B0 test run; B0-style diagnostics are internal to the VLM scorer.

Independent specialist analysis evaluates all full test recordings and the same 105 raw and model-visible windows. MS-TCN++ step F1 and ActionFormer confidence-ranked temporal AP/fixed-operating-point tuple F1 measure different tasks. ActionFormer tuple = verb, manipulated, affected (not hand). Associate reference atomic events to steps by unique maximum positive temporal overlap, keeping ambiguous ties separate; measure independently matched atomic coverage conditional on procedural specialist misses. This is reference-conditioned complementarity, not a prediction fusion mechanism or proof of VLM use. The analysis is not an exact reproduction of every native benchmark metric.

On natural windows E5 step F1@.5 86.09%, object 75.22%, description token 75.95%; independently aligned model-visible MS-TCN++ step F1@.5 88.01%. E3 has higher explicit correction F1, E5 stronger natural reconstruction. Correct atomic evidence exists for 26/36 assessable MS-missed steps, while E5 recovers 3/38 overall; no causal inference about visual or atomic evidence usage. Exact result tables and counts are in the [held-out record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/evaluation/held_out_test_2026-12-12.md) and [development validation record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/phases/correction_supervised/completed_epochs_1_5.md), with original machine-readable metric objects, scope notes and provenance in [results](../results/README.md).

The system is evaluated against imperfect references, not adjudicated biological outcomes. Real deviation detection, autonomous inspection, reliable cross-window reconciliation, calibrated uncertainty, cross-lab generalization and causal visual dependence remain unestablished. No further model training is implied by repository cleanup.
