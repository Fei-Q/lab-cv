# Cross-phase empirical results

**Updated 2026-12-12 ET.** The December 6 historical synthesis below is retained; [completed correction-supervised results](../phases/correction_supervised/completed_epochs_1_5.md) supersede its provisional correction-run status. Synthesis of existing repository reports, not a new evaluation or reanalysis of raw archives. All percentages and denominators below retain their original evaluation scopes. Compare rows only within a matched scope and metric. Held-out window-level results are now available below; no cross-lab accuracy established.

## Final held-out evaluation (December 12)

See [complete held-out results and provenance](held_out_test_2026-12-12.md). All 35 official test recordings represented by 105 natural windows, plus 47 secondary challenge cases (39 corruption, 4 edited, 4 combined). All four VLM checkpoints completed 152 cases each; natural scope primary.

| Natural metric (%) unless count | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Step F1@.5 | 14.53 | 12.61 | 85.25 | 86.09 |
| Step F1@.7 | 12.85 | 10.21 | 74.43 | 76.60 |
| Object F1 | 2.56 | 10.87 | 74.87 | 75.22 |
| Description token F1 | 0.57 | 8.68 | 74.74 | 75.95 |
| Full schema valid /105 | 2 | 1 | 100 | 103 |

Independent specialist alignment: MS-TCN++ full-recording step F1@.5 92.65%, raw windows 87.87%, visible windows 88.01%; ActionFormer full-recording diagnostic mAP 33.25%, visible-window atomic tuple F1@.5 40.84%. Correct atomic evidence for 26/36 assessable missed steps, but E5 recovers only 3/38 overall. E3/E5 pooled enabled correction F1 17.36/10.31%; both 0/4 exact contrast pairs. E5 remains final reconstruction model; E3 stronger explicit correction. M0/E0 shared prompt format mismatch, small synthetic subsets, annotation limits and no causal visual dependence test constrain interpretation. No separate B0 test run. Historical development tables below are retained unchanged in scope.

## Research trajectory

| Stage | Question and completed scope | Main result and decision |
| --- | --- | --- |
| Initial frozen selection | 25 cases/model (15 atomic), 5 recordings; 8B Instruct vs Thinking | Hand+verb F1 ~26.1 vs 27.3%; Thinking ~6× slower; no demonstrated advantage |
| Expanded frozen pilots | 45 A0 and 45 B0 8B Instruct; Thinking 22/45; targeted 4B screen | 23 strict clean positive cases: 25.88 vs 28.17% hand+verb; duplication vs omissions; 4B 0 atomic operations on ten selected clips, not evidence of zero semantics |
| Specialist diagnostics | 30 official validation recordings each | MS-TCN++ frame accuracy 88.90%, segment F1@50 91.66%; ActionFormer fused atomic mAP 40.62% at tIoU .3–.7. Native tasks, not end-to-end Qwen accuracy |
| Phase I | Integrated M1 multitask SFT | Focused recognition improves; joint action/objects and generation stability weak. Select E1 composite; stop unchanged training |
| Phase II | Independent visual-only action, object and temporal LoRAs | Partial untimed action learning, object collapse, temporal prior-like behavior. Prioritize specialist-guided reconstruction |
| Phase III | Simplified execution reconstruction | Much better structured generation, mostly reproduces procedural candidates. Expand and train on correction/deviation examples |
| Phase IV | Counterfactual training + larger validation | Better description/object agreement and rejection relative to E3, limited recovery, B0 remains stronger on step F1 |
| Visual experiments | Native overview and targeted scrutiny with P4 E2 | 4–6 FPS useful baseline, higher resolution/targeted detail not sufficient alone |
| Current continuation | Explicit correction/evidence supervision | Training-only audit and masks finalized; five correction epochs completed. See the dedicated results record. |

Initial sources: [model comparison synthesis](../../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md), [December 1 handoff](../phases/01_multitask_training/setup_and_specialist_baselines.md). Early provisional 8B choice was subsequently replaced by practical 4B selection; this is not a claim that 4B is intrinsically superior. The native specialist scores are not comparable to the generative action/step F1 below.

## Phase I: M1, 74 development cases

425 train examples/epoch (75 D cases excluded), 3 epochs/162 updates. Validation has unreleased/unadjudicated references; composite is historical, not a final accuracy measure.

| Metric | B0 | M1 E1 | M1 E2 | M1 E3 |
| --- | ---: | ---: | ---: | ---: |
| B complete action F1 | N/A | 45.2 | 48.5 | 55.0 |
| C grounding F1@.5 | N/A | 69.6 | 69.6 | 81.5 |
| E complete action F1@.5 (recovered) | N/A | 42.96 | 39.37 | 25.61 |
| E step F1@.5 | 91.1 | 88.9 | 92.0 | 82.6 |
| F step F1@.5 | 92.4 | 92.8 | 93.8 | 94.4 |
| Composite v1 (%) | N/A | 61.9265 | 61.8527 | 56.7517 |

E1 selected under composite. E3 joint recovered F1 falls partly from runaway duplicate generation; strict-only scoring differs. Do not infer independent visual understanding from focused recognition alone. [Full Phase I report](../phases/01_multitask_training/results.md).

## Phase II: distinct visual-only tasks

| Task (selected checkpoint) | Train / validation | Frozen M0 | Trained |
| --- | --- | ---: | ---: |
| Dense action untimed verb F1 (E3) | 105 / 34 across B/E | 23.95 | 54.01 |
| Dense complete-action untimed F1 | same E subset | 4.39 | 21.70 |
| Dense complete-action F1@.5 | same E subset | 0.00 | 3.45 |
| Focused complete-action F1 | B subset | 5.00 | 12.90 |
| Object category F1 (E1) | 50 / 10 | 54.14 | 12.10 |
| Object class+box F1@.5 | 50 / 10 | 7.49 | 1.27 |
| Queried temporal F1@.5 (E2) | 75 / 10 | 1.85 | 26.09 |

Temporal fixed training-median prior F1@.3/.5/.7 = 43.48/17.39/17.39, compared with selected E2 26.09/26.09/8.70; learned predictions not reliably visually grounded. Selected object adapter has zero strict-valid outputs, recovered record metrics are not strict valid-generation scores. These pilots do not establish general visual incapability. [Full Phase II report](../phases/02_visual_only_training/results.md).

## Phase III: execution-v1 run-v2, 15 validation windows

150 train windows, 3 epochs/57 updates. M0 has zero accepted steps from severe format failures; this is not proof of zero semantic understanding.

| Model | Step F1@.3 | @.5 | @.7 | Object F1 | Description F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 90.57 | 88.68 | 69.81 | 70.38 | 64.70 |
| E1 | 78.00 | 76.00 | 54.00 | 58.97 | 51.86 |
| E2 | 89.52 | 87.62 | 74.29 | 69.91 | 62.21 |
| E3 | 89.52 | 87.62 | 76.19 | 70.32 | 62.18 |

E3 selected, 14/15 strict-valid; B0 still stronger primary .5 F1. Higher .7 F1 suggests partial timing improvements on this scope, not general grounding. [Full Phase III report](../phases/03_execution_reconstruction/results.md).

## Phase IV: p4-v1 training and full 136-record validation

Expanded 400/45 unique windows (1,177/136 records), 143/23 recordings. Two epochs/100 updates, 800 presentations but 621 distinct records. Train loss .200978 → .137163. E3 means Phase III adapter re-evaluated on this new pool, not the original 15-window evaluation.

| Model | Step F1 .3 | .5 | .7 | Object F1 | Desc F1 | Sequence | Recovery /191 | Rejection /180 | Damage /302 | Strict valid /136 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 75.08 | 61.95 | 47.59 | 50.11 | 47.99 | 79.02 | 0 | 0 | 0 | 136 |
| E3 | 64.95 | 56.31 | 43.22 | 39.58 | 32.52 | 62.75 | 11 | 16 | 74 | 90 |
| P4 E1 | 72.51 | 59.68 | 46.63 | 54.26 | 59.21 | 75.29 | 6 | 41 | 29 | 122 |
| P4 E2 | 73.50 | 60.04 | 46.79 | 56.14 | 61.07 | 76.71 | 7 | 35 | 28 | 122 |

All scores in first six metric columns are %. Correction rate E3 7.28%, E1 12.67%, E2 11.32%; E2 retention 90.73%, E3 75.50%. E2 has 29 newly unmatched predictions vs E1 35. E1 rejects more false candidates; E2 recovers one more reference and improves object and description agreement. All models 0/18 repeat flag recall, 0/12 exact contrast pair success. B0 retains all its own correct candidates by definition. E2 is the preferred continuation, not uniformly superior. [Training screen (35), previously unevaluated 101, per-condition results and scoring](../phases/04_counterfactual_training/results.md).

## Native video and inspection with frozen P4 E2

### Matched 49 records including higher-resolution V3

| Input | Step F1 .5 | Object F1 | Recovery /68 | Rejection /68 | Damage /112 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 62.22 | 50.12 | 0 | 0 | 0 |
| V0 images | 62.03 | 58.02 | 3 | 14 | 8 |
| V1 4 FPS 768×576 | 62.97 | 58.65 | 4 | 16 | 8 |
| V2 6 FPS 768×576 | 63.46 | 56.68 | 6 | 13 | 6 |
| V3 4 FPS 1024×768 | 61.58 | 57.57 | 3 | 12 | 6 |

V3 excludes one over-context case. V1/V2/V3 mean generation seconds 18.52/22.67/25.66. Costs and sample coverage differ.

### Original matched 50 including A3

| Input | Step F1 .5 | Object F1 | Recovery /71 | Rejection /70 | Damage /113 | Valid /50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 61.58 | 49.96 | 0 | 0 | 0 | 50 |
| V0 | 61.36 | 57.69 | 3 | 14 | 8 | 45 |
| V1 | 62.29 | 58.12 | 4 | 16 | 8 | 45 |
| V2 | 62.78 | 56.21 | 6 | 14 | 6 | 47 |
| A3 4 FPS + 12–16 FPS detail | 59.83 | 56.44 | 1 | 14 | 6 | 49 |

A3's full 52-case scope adds two missing-label examples; neither recovered. 78 passes, 74 valid complete, two earlier-draft fallbacks; no training. Targeted scrutiny improved 24/58 matched boundaries vs 22/58 V1/V2, but no recovery of the 12 locally absent-label targets vs V2 3/12. Boundary improvement includes tiny changes. Sequential revision does not explain the entire failure. Possible reasons: input/training mismatch, action-to-procedure association, visual recognition or reliance on text; not isolated. [Complete visual-input report](../phases/04_counterfactual_training/visual_input_experiments.md).

## Current unresolved capability

Explicit correction supervision is the next intervention: reported 1,600 correction proposals across all 1,177 train records; 570 flagged for caution, 108 priority errors awaiting visual adjudication. No metrics yet. [Design and preparation](../phases/correction_supervised/design_and_dataset.md).

Report source-specific uncertainty: results above transcribe existing dated records; those records identify archival provenance and limitations. No new raw result recomputation for this synthesis. Descriptive comparisons across correlated windows are exploratory; no statistical significance, independent visual adjudication, held-out test performance or production reliability claim.

## Historical correction-supervised status (2026-12-06; superseded)

[Implementation and audit](../phases/correction_supervised/implementation_and_run.md) records 29 visual corroboration mask promotions and 1,059 enabled/541 masked training corrections. This is data-audit evidence, not model accuracy. User reported checkpoint step 28/148 during GPU optimization profiling; learned validation results and actual selected profile are pending. Do not update the historical metric tables with training loss or extrapolated results.


## Completed correction-supervised training (December 8)

See [complete results and provenance](../phases/correction_supervised/completed_epochs_1_5.md). Five epochs / 644 updates / 5,137 presentations / 40.82 hours of logged optimizer-update durations. Full matched 136-case development overview:

| Metric | B0 | Correction E3 | E4 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Step F1@.5 (%) | 61.95 | 59.34 | 60.25 | 60.66 |
| Step F1@.7 (%) | 47.59 | 45.64 | 47.34 | 47.95 |
| Object F1 (%) | 50.11 | 56.17 | 57.62 | 58.22 |
| Description token F1 (%) | 47.99 | 61.49 | 63.90 | 64.39 |
| Enabled correction F1 (%) | N/A | 13.41 | 10.18 | 8.13 |
| Valid step logs /136 | 136 | 130 | 133 | 136 |

Explicit reporting regresses while final-log agreement and preservation improve; neither independent visual verification nor generalization is established. Retain earlier checkpoints and evaluate capabilities separately. No further training approved.
