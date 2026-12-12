# Evaluation methodology and comparability

**Updated 2026-12-12 ET.** This page consolidates historical scoring conventions and proposed extensions; exact archived evaluator/configuration is authoritative for reproducing a run. Do not silently rescore old results using new rules.

## Evaluation layers

| Layer | Measurement | Interpretation limit |
| --- | --- | --- |
| Native specialists | Frame accuracy, segmental F1, temporal mAP, detection metrics | Distinct tasks and vocabularies; not full-system step accuracy |
| Atomic action | Hierarchical verb / role / object match; untimed and temporal F1 | Exact tuple agreement may miss partial semantic correctness |
| Procedural occurrences | Same-label one-to-one temporal matching at .3/.5/.7, primarily .5 | Labels and annotation boundaries are not exhaustive visual truth |
| Objects | Matched-step object precision/recall/F1 under run-specific vocabulary | Not spatial localization or independent detection AP |
| Description | Token overlap F1 | Lexical similarity, not factuality |
| Sequence | Normalized edit similarity | Order similarity, not exact execution correctness |
| Correction | Recovery, rejection, retention, damage, new unmatched | Depends on baseline errors and matching thresholds |
| Format and operations | Strict schema validity, EOS, cap hits, time, memory | Separate from semantic accuracy |

Historical phase-specific task schemas differ: M1 A–F, Phase II visual-only action/object/interval, Phase III execution-v1 and Phase IV five-field steps. See [results summary](results_summary.md) and linked original evaluations. Recovered outputs and strict-valid outputs are different scoring regimes; report both when available. A zero accepted-record score from malformed JSON is not proof that no useful content exists.

## Phase IV occurrence matching

For intervals A and B, temporal IoU = length(intersection) / length(union). At threshold t, pair equal procedural labels one-to-one under the archived matching implementation; preserve multiplicity even for identical labels. F1 = 2 TP/(number predicted + number reference), with the archived empty-set handling. Aggregate counts before computing micro-F1 when reproducing reported tables; do not average per-case percentages without labeling the change. Boundary error and sequence scoring have separate denominators. Match only within the intended window and timeline (edited or original as applicable).

Define R = reference occurrences, B = B0 candidate-derived occurrences, P = model output. Match B to R at .5 and separately match P to R. Then:

- Recovery: count initially unmatched R occurrences now matched by P / initially unmatched R.
- Damage: count initially matched R occurrences no longer matched by P / initially matched R. Retention = 1 − damage rate.
- Rejection: among initially unmatched B occurrences, count those not reproduced by unmatched P under the same-label .5 rule / initially unmatched B. This can count displacement or relabeling as rejection; examine new unmatched P too.
- Aggregate correction rate = (recovered references + rejected candidates)/(initially unmatched references + initially unmatched candidates).
- Report count and denominator for each metric. Zero eligible opportunities = N/A, not a perfect or zero rate. Historical malformed/unfinished outputs receive no correction credit under the Phase IV policy.
- Repeat-flag recall and exact shared-evidence pair success are separate: the latter requires correct sequences in both paired views and valid completed outputs. Recognizing a repeated occurrence is not identical to flagging a repetition.

A recovered reference can be an existing label with changed timing, not an independently discovered missing operation. Stratify local label presence, global-only presence and absence in both. SOP/ActionFormer may still cue missing labels. No causal attribution to video alone.

## Matched comparisons and development scopes

| Scope | Intended use |
| --- | --- |
| Phase III 15 | Original execution experiment only |
| Phase IV 35 records / 8 base windows | Epoch selection screen |
| Phase IV 136 / 45 base windows | Full prepared development pool; 101 outside prior screen |
| Visual 49 | Matched V0/V1/V2/V3 comparison (V3 over-context exclusion) |
| Visual 50 | Original subset, matched V0/V1/V2/A3 |
| A3 52 | Adds two absent local/global label examples; matched B0/V0/A3 only |
| Next 136 overview | Proposed normal correction-model evaluation |
| Next 52 evaluator-guided detail | Optional separate inspection capability evaluation |

The official 35-recording test split was subsequently evaluated on December 12; see the new held-out section. Never combine denominators across different case sets or report full-pool development metrics as held-out test performance. Correlated variants and overlapping windows make record-level counts non-independent; report unique base windows/recordings. If estimating uncertainty later, group at recording/base level as appropriate.

## Historical proposed correction-supervision evaluation (December 6; superseded by completed runs)

Use agreed operations insert/remove/modify/merge/split and uniform from/to/evidence. Define occurrence-level matching of correction proposals before scoring: compare original candidate associations and corrected reference occurrences, allow declared temporal tolerance, preserve multiplicity. Report correction precision and recall overall/by type; separate modify label-only/time-only/both. Evaluate evidence agreement against atomic annotations and, where available, independent visual review. Do not interpret absent evidence annotations as false evidence automatically. Track correction-log consistency by comparing from/to changes with final steps, tolerating minor boundary differences per declared rule. Cases with ambiguous targets require separate accounting rather than silently labeling every unmatched prediction incorrect. Exact new matching/normalization and treatment of weak targets still need implementation and approval; no new scores exist.

Measure inspection interval coverage and whether relevant detail was supplied in valid passes. Externally selected locations are privileged evaluator information and must be distinguished from autonomous selection. For long-term visual factuality evaluate actual video, supporting vs contradictory evidence, partial observability and uncertainty, not merely label agreement. Keep full-recording and streaming claims separate from offline window metrics.

## Completed held-out evaluation (December 12)

[Held-out results and provenance](held_out_test_2026-12-12.md) are authoritative for the 105 natural and 47 secondary challenge cases, M0/E0/E3/E5. Natural windows sampled independently of labels, with cached specialist evidence, SOP, 4 FPS native video and no oracle detail. Report natural primary and individual challenge conditions separately; pooled correlated variants are diagnostic. Do not tune on test scores. The original scorer retains its deterministic candidate-assembly recovery/rejection diagnostics even though B0 was not separately run. Enabled correction scores use the existing reliability masks and separate all versus enabled predictions; full-schema validity is distinct from accepted step records. Use matched-step object overlap and description token overlap as annotation agreement, not direct detection or visual factuality.

Independent specialist CPU analysis compares full-recording, raw-window and prompt-visible predictions. MS-TCN++ step matching and ActionFormer confidence-ranked AP / fixed-operating-point event F1 are distinct tasks. Complete atomic tuple = verb, manipulated object, affected object (not hand). Reference atomic-to-step association uses unique maximum positive temporal overlap, ambiguous ties separately. Complementarity measures conditional reference coverage rather than prediction fusion; no inferred functional membership or causal integration. These diagnostic metrics are not exact official evaluator reproductions. Keep the raw exported alignments and all unmatched cases for future analysis.

## Reporting minimum

Record run/config/checkpoint IDs, dataset/version/hash, case IDs, unique base windows/recordings, model revision, prompts, output schema, timestamps, frame indices/FPS/resolution, exact processor grids/tokens, validity/termination and error handling, cost/runtime/memory, matching rules, all raw predictions and reference versions. No silent sample removal, truncation or altered geometry. Distinguish measured vs estimated performance.

Sources: [M1](../phases/01_multitask_training/results.md), [Phase II](../phases/02_visual_only_training/results.md), [Phase III](../phases/03_execution_reconstruction/results.md), [Phase IV](../phases/04_counterfactual_training/results.md), [A3/V1–V3](../phases/04_counterfactual_training/visual_input_experiments.md), [correction design](../phases/correction_supervised/design_and_dataset.md).
