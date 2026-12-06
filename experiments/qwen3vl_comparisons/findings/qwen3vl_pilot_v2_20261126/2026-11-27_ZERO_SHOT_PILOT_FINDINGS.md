# Qwen3-VL laboratory-video pilot: prompt development, zero-shot results, and evidence audit

> **File location update:** The original expanded-pilot findings were moved to the centralized findings directory. Source code and prompts remain in [qwen3vl_pilot_v2_20261126](../../qwen3vl_pilot_v2_20261126/README.md). Historical commands referring to `scripts/` are relative to that source experiment directory.

**Report date:** 2026-11-27  
**Study:** COMS 4991-10 Lab-CV / SteMy, expanded FineBio validation pilot  
**Experiment directory:** experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126  
**Status:** Retrospective exploratory report; results preserved, semantic evaluation incomplete; Thinking A0 paused after 22 cases and no further Thinking inference planned for this pilot  
**Scope:** Frozen Qwen3-VL-8B Instruct A0/B0, partial Thinking A0, historical C0 and prompt-development diagnostics. This report documents findings and limitations; it does not silently change the approved evaluation rubric or authorize further experiments.

## 1. Executive findings

1. **The frozen Instruct runs are reusable.** A0 (direct atomic extraction) produced 45/45 outputs, 44 schema-valid; B0 (chronological description/hand-state followed by atomic extraction) produced 45/45, 41 schema-valid. Both used identical 45 selected clips and the same model revision, quantization, maximum generation budget, and source manifest.
2. **Exact FineBio agreement does not establish general scene-understanding performance.** On the 23 annotation-positive clips with no boundary-partial event, hand-plus-verb micro-F1 was **25.88% for A0** and **28.17% for B0**. B0 had higher precision but lower recall; the difference is small, sensitive to A0 repetition failures, and not evidence that descriptions improve underlying visual perception.
3. **A0 had pathological repetition on five cases.** It generated 98 repeated identical operation records across all schema-valid cases, including 97 across five particularly repetitive cases. B0 generated one such duplicate among schema-valid records. Removing duplicates is only a sensitivity diagnostic, because repeated real operations can occur.
4. **B0 reduces repetition at the cost of action coverage.** Its 41 valid outputs contained 78 operations versus 244 in A0's 44 valid outputs. B0 also produced visual descriptions that sometimes correctly captured activities outside the ten-verb ontology, yet its intermediate descriptions did not consistently justify all final actions. The reduction in operation count is **not**, by itself, evidence of fewer hallucinations.
5. **Thinking A0 did not establish a quality benefit commensurate with its cost.** The run was interrupted after 22/45 cases, with 17 schema-valid and five 4,096-token truncations. On those same 22 cases, measured inference was **4,940.79 s for Thinking** versus **506.41 s for Instruct** (approximately 9.76 times), with 63,506 versus 6,461 generated tokens. The 17-valid-case hand-plus-verb F1 values were nearly identical (28.07% Thinking, 27.78% Instruct), while Thinking recalled substantially fewer annotated actions. This comparison is exploratory and not a definitive backbone ranking.
6. **The historical graph-first C0 prompt failed to execute the intended task reliably.** A first 12-case run produced schema-valid but empty entities, relations, and operations in every case. A separate four-case diagnostic yielded two invalid and two truncated outputs. This justifies discontinuing **that particular zero-shot C0 prompt/implementation** in the immediate pilot, not rejecting graph-based representations or temporal action graphs as a research direction.
7. **The central methodological requirement is unfinished.** The approved research plan explicitly requires hierarchical/semantic partial credit, independent scene comprehension, visually adjudicated evidence and omissions, temporal/procedural evaluation, and separate schema/cost metrics. Only strict official-label agreement, limited object-family diagnostics, review queues, and cost/validity reporting are implemented. The present numeric results must not be presented as the comprehensive evaluation originally specified.

**Current practical decision:** Preserve all raw results; use Instruct as the provisional cost-conscious backbone for subsequent *approved* investigations; do not complete Thinking's remaining 23 cases or run Thinking B0. Do not claim intrinsic superiority of Instruct, definitive inferiority of Thinking, or failure of the larger video-understanding objective.

## 2. Scientific question and what this pilot can establish

The project's overarching objective is to reconstruct *what happened* in recorded laboratory experiments: visible people/hands/objects, interactions, state changes, atomic operations, temporal relationships, procedural steps, supporting footage, unknowns, and eventually an evidence-grounded execution log. FineBio is an initial dataset, **not** the complete task specification or an exhaustive source of visually recoverable truth.

The immediate zero-shot comparison asks: for fixed video inputs and a shared action-output contract, how do **direct extraction (A0)** and **observable description-first extraction (B0)** differ in output completeness, agreement with source annotations, unsupported/repeated events, evidence fidelity, format reliability, and runtime? The partial Thinking run additionally probes whether additional reasoning changes this behavior at acceptable cost.

This design can compare frozen **model-plus-prompt systems** under the given 3-second/8-FPS, ten-verb task. It cannot isolate a causal benefit of an intermediate representation, since prompt wording, generation length and output burden also change. It cannot establish full-video procedural competence, generalization to new labs, intrinsic backbone ceilings, or the correctness of chemical/sample inferences not visually observable.

### Reference plans and implementation

- [Active expanded pilot/evaluation decision](../../../../docs/archive/historical_decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md), particularly Section 7 (mandatory dimensions beyond F1).
- [Experiment README](../../qwen3vl_pilot_v2_20261126/README.md), [frozen November 27 A0/B0 contract](../../qwen3vl_pilot_v2_20261126/prompt_versions/test_v2/README.md), and [evaluation protocol](../../qwen3vl_pilot_v2_20261126/docs/EVALUATION_PROTOCOL.md).
- [CPU scorer](../../qwen3vl_pilot_v2_20261126/scripts/score.py), [paired comparator](../../qwen3vl_pilot_v2_20261126/scripts/compare_conditions.py), [full-run launcher](../../qwen3vl_pilot_v2_20261126/scripts/run_pilot_ab_v2.sh), [inference implementation](../../qwen3vl_pilot_v2_20261126/scripts/infer_ab_v2.py), and [prompt-test launcher](../../qwen3vl_pilot_v2_20261126/scripts/run_prompt_test_v2.sh).
- The earlier [five-recording model screen](../../qwen3vl_selection_20261126/README.md) is historical and must not be conflated with this 45-case run.

Some existing README/protocol text records *pre-execution* authorization and planned C0/Thinking stages. This retrospective report describes **actual observed run completion as of November 27**; those historical documents are retained for provenance.

## 3. Dataset, reference and frozen inference contract

| Property | Actual pilot contract |
|---|---|
| Source/split | FineBio **validation**; original official split preserved |
| Selected input | **45 clips**, three seconds each; 23 recordings from five participants |
| Frames | **24 sampled frames/clip at 8 FPS**, 448-pixel staged source; 1,080 total frames |
| Selection | Annotation-guided, coverage/challenge-enriched, **not prevalence-random** |
| Source references | 41 annotation-positive cases and four annotation-empty diagnostics |
| Event mentions | 151 overlapping official FineBio atomic mentions: 130 fully contained, 21 boundary-partial |
| Strict primary subset | 23 positive clips without boundary-partial event, containing 85 complete reference events |
| Additional ambiguity | An annotated action can be visually unrecoverable; an unannotated action can be visible |
| Output | JSON atomic operations: verb, hand, manipulated, affected; other visible activity retained |
| Atomic verb contract | Ten FineBio verbs; the limited vocabulary does not cover every visible activity |
| Checkpoint configuration | NF4 4-bit, greedy decoding, seed 20261126, max_new_tokens = 4096, one RTX 4090 |
| Source manifest SHA256 | a1d3bfad4a3aecff1bab8b0f7bf2299f6b4fe9afa956c856c0347b66110bded6 |
| Instruct revision | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |
| Thinking revision | 92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b |
| Reported software from run configs | Python 3.12.16, transformers 4.57.6, torch 2.14.1+cu132, CUDA 13.2; qwen_vl_utils recorded as unknown |

The official label references were independently reconstructed from corresponding FineBio source annotation files and the 45-case manifest for this post hoc analysis. They have **not** been replaced by a fully human-adjudicated, video-verified gold standard. The earlier 45-case approved source package and regenerated frames need provenance/hash reconciliation as documented in the experiment README. The 23 strict clips exclude annotation-empty diagnostics and clips containing boundary-partial reference events. For broader positive-case sensitivity, 41 clips contain 130 fully contained events, with 21 partial mentions tracked separately.

### Frozen prompts

| Condition | Meaning | Exact composed prompt SHA256 |
|---|---|---|
| A0 | V3 direct atomic extraction | 2da58b39bd9700e9f8e9ac7e175a28c481c340e9ea237a63c435905f617560bb |
| B0 | V4 hand-state/chronological observations, then final operations in one call | 5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1 |

A0 and B0 used the same final schema and source manifest. The Thinking checkpoint spends part of the shared 4,096-token cap on reasoning, so equal maximum generated tokens does **not** mean equal capacity for final JSON. Raw outputs, including invalid and truncated generations, were retained.

## 4. Prompt-development and test history

The progression matters scientifically; selecting a working prompt after inspecting failures is development-set iteration and cannot be treated as a blinded comparison.

| Phase | Evidence / state | Interpretation and limitations |
|---|---|---|
| Earlier 25-case/model screen | Instruct hand+verb F1 approximately 26.1%; Thinking approximately 27.3%; Thinking roughly six times slower; five recordings and mixed atomic/grounding/procedure inputs | Exploratory and not comparable as a definitive model ranking: small sample, different generation ceilings, limited schema and unreviewed visibility |
| Initial expanded 45-case contract | Direct A0, observation-first B0, graph-first C0; source manifest and CPU scoring scripts | Valuable reproducible staging framework; automatic strict scorer was never a substitute for required semantic evaluation |
| Early preflights and prompt tests | VM records include preflight A0/B0, test_v1 C0, test_v2, and multiple prompt probes | Preserve exact predictions/configs/logs to justify changes. Probe outputs are not all available in the evidence archives inspected for this report |
| C0 early full attempt | 12 saved predictions, each labeled schema-valid, but all 12 have **zero entities, zero relations, zero operations** | Empty JSON can pass structural validation while entirely failing the intended graph extraction task |
| C0 example-free four-case diagnostic | Four saved results: two invalid schema outputs and two truncated at 4,096 tokens | Removing/example-adjusting instructions alone did not establish reliable C0 task execution; different prompt and very small sample |
| A0 V3 | Final frozen prompt retained and reused for the 45-case Instruct A0 and partial Thinking A0 | Reproducible direct baseline, but severe repeated-output failure in selected cases |
| B0 V4 hand-state | Selected frozen description-first prompt tested on the same 45 clips | Produced useful observations and fewer repeated operations; also omissions, wrong objects, and vocabulary-invalid predictions |
| Genuine one-shot preparation | Training-split TR_010 demonstration bundle and A1/B1 scripts prepared | **Preparation only**; no A1/B1 scored run has been established by the provided archives |
| Thinking A0 partial | 22/45 saved, five truncated; Thinking B0 created config/log files but no predictions | Stopped before full factorial comparison; do not imply Thinking B0 was evaluated |

The user-provided VM inventory also identifies **prompt_probes_20261127** runs for zero_shot_v3, task_first, no_empty_template, A0 V3.1 diagnostics, B0 event-first versus hand-state, and C0 example-free diagnostics. The latest comprehensive VM experiment-history archive containing *all* these probe predictions/configurations was not among the raw archives verified for this report. Consequently, the precise per-probe success rates, model outputs, decision rationale and prompt-selection chronology **remain to be independently audited from that archive**; their filenames alone are not evidence of improvement. Preserve original runs rather than rewriting earlier prompt versions or inventing aggregate prompt-trial outcomes.

**C0 conclusion is prompt-specific:** A zero-shot sparse graph followed by extraction was unreliable in the tested single-call form. Graphs, temporal action graphs, multi-pass verification and trained graph representations remain within the broader research scope.

## 5. Raw output validity, repetition and computational cost

The following counts include **only schema-valid rows** when counting operations/observations; the separate parsed-invalid counts are given below. Timing uses each record's **inference_seconds**, excluding model-loading time and some outer-loop overhead.

| Run | Saved / planned | Schema-valid | Invalid / truncated | Operations in valid rows | Other visible actions in valid rows | Exact duplicate operation records in valid rows | Generated tokens, all saved rows | Inference time, all saved rows | Median inference/clip |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Instruct A0 | 45/45 | 44 | 1 invalid / 0 truncated | **244** | 72 | **98** | 12,300 | **958.48 s** | 14.85 s |
| Instruct B0 | 45/45 | 41 | 4 invalid / 0 truncated | **78** | 48 | **1** | 12,153 | **957.78 s** | 16.94 s |
| Thinking A0 | 22/45 | 17 | 0 invalid / **5 truncated** | **17** | 19 | **0** | **63,506** | **4,940.79 s** | **240.39 s** |
| Historical C0 first full attempt | 12/45 | 12 structurally valid | 0 invalid / 0 truncated | **0** | 1 | 0 | 214 | 27.99 s | 1.94 s |

**Counting convention:** Across *all parsed* outputs, including schema-invalid ones, Instruct A0 contains 246 operations and 73 other-visible-action records; B0 contains 87 operations, 91 observations and 49 other-visible-action records. Counting valid outputs only yields the 244/72 and 78/87/48 entries above (B0 has 87 valid observations). For B0, every one of the **91 parsed observations** asserted certainty = visible; none marked ambiguity. Twenty-six of the 45 B0 cases used a single observation. These are indicators of limited calibration and possibly coarse temporal decomposition, not automatic proof of incorrectness.

Measured outer wall time differs slightly: Instruct A0 **966.45 s**, Instruct B0 **965.66 s**, Thinking A0 22 cases **4,944.56 s**. Model-loading metrics report approximately 21.29 s for Instruct A0, 21.23 s for Instruct B0, and 178.77 s for Thinking A0; VM billing totals cannot be inferred without instance pricing and full session accounting.

### Specific schema failures

- **A0 VC_124:** generated the visible action word *hold*, outside the ten permitted atomic verbs. The activity may still be semantically correct.
- **B0 VC_070 and VC_078:** generated *rotate*, which is outside the atomic vocabulary.
- **B0 VC_086:** generated *write* for a visible pen/document activity. This is a taxonomy/schema failure, not evidence of scene misunderstanding.
- **B0 VC_124:** generated *hold*, also outside the atomic vocabulary.
- **Thinking A0 VC_008, VC_030, VC_057, VC_059, VC_060:** reached 4,096 generated tokens without an accepted complete final schema. Preserve their reasoning and incomplete responses; do not silently discard them in the primary comparison.

### Repetition concentration

Five A0 cases produced 24 or 25 operations apiece: VC_036 (24), VC_057 (25), VC_059 (24), VC_075 (24), VC_088 (25). Together these are **122 of 244 valid operations** and **97 of 98 identical-repeat records**. This explains why naive operation-count and precision comparisons are especially sensitive to a few decoding pathologies. An exact-string de-duplication or excluding those clips can help diagnose the issue, but is **post hoc**, may erase genuine repeated actions, and must never replace the frozen primary metric.

## 6. Official FineBio annotation agreement

These scores use one-to-one maximum-cardinality matching, treating invalid/truncated responses as **no valid predicted operations**. No predicted record is removed merely because it is repeated. Object comparison is a literal normalized-string check; this score is *official-annotation agreement*, not visual truth or the requested graded semantic score.

### 6.1 Primary clean-reference diagnostic: 23 annotation-positive clips, 85 complete events

| Metric | Instruct A0 | Instruct B0 |
|---|---:|---:|
| Verb-only precision / recall / F1 | 25.29% / 50.59% / **33.73%** | 38.60% / 25.88% / **30.99%** |
| Hand+verb precision / recall / F1 | 19.41% / 38.82% / **25.88%** | 35.09% / 23.53% / **28.17%** |
| Hand+verb true positives | 33 | 20 |
| Full-tuple exact F1 | 0% | 0% |

The zero full-tuple exact F1 primarily reflects nonidentical object vocabulary and roles under a strict matching rule, and should **not** be interpreted as zero object recognition. B0's modest hand+verb F1 advantage reflects substantially higher precision and lower recall, with fewer operation proposals. The pilot does not establish that B0 understands visual activity better.

### 6.2 All 41 annotation-positive clips, partial events excluded from recall

| Metric | Instruct A0 | Instruct B0 |
|---|---:|---:|
| Verb-only F1 | 35.83% | 33.65% |
| Hand+verb precision / recall / F1 | 20.90% / 39.23% / **27.27%** | 42.31% / 25.38% / **31.73%** |
| Fully contained reference events | 130 | 130 |

This **secondary sensitivity** includes clips with partially visible events. Unmatched predictions in those windows can correspond to boundary-partial or unannotated activity. Do not call unmatched records visually hallucinated without checking the footage.

### 6.3 Repetition sensitivity and uncertainty

In a post hoc clean-subset comparison excluding five A0 repetition-heavy cases, A0 hand+verb F1 rose to approximately **38.9%**, versus approximately **28.1%** for B0 on those same remaining cases. Exact-duplicate suppression on the clean subset yielded approximately **37.3%** for A0 versus **28.4%** for B0. These are **diagnostics, not defensible replacement primary scores**, since exclusion is informed by observed model output and repeated actions may be genuine.

The previously computed exploratory recording-cluster bootstrap for the B0-minus-A0 clean-subset hand+verb F1 difference was approximately **+2.3 percentage points**, with a broad 95% interval extending across zero (about **-9.8 to +9.2 points**). With five participants and correlated recordings, do not interpret this as a population-level superiority claim. The relative performance can change substantially depending on repetition handling, strict schema failures and the set of visually recoverable events.

## 7. Thinking A0: matched partial comparison

The 22 saved Thinking cases are an **ordered prefix of the frozen case manifest**, not an independently sampled 22-case evaluation. They include only the first three participant IDs represented in the 45-case sequence; the remaining 23 cases were not attempted. Thinking B0 has no saved scored predictions.

### 7.1 Same 22 clips, including Thinking truncations

| Measurement | Instruct A0 | Thinking A0 |
|---|---:|---:|
| Schema-valid clips | 22/22 | **17/22** |
| Operations in valid outputs | 129 | **17** |
| Exact duplicate operations | 58 | 0 |
| Generated tokens | 6,461 | **63,506** |
| Inference time | 506.41 s | **4,940.79 s** |
| Median inference/clip | 15.32 s | **240.39 s** |
| Verb F1 against 57 complete annotation events | 33.33% | 29.73% |
| Hand+verb precision / recall / F1 | 17.83% / 40.35% / **24.73%** | 47.06% / 14.04% / **21.62%** |

The complete-reference matching here covers the 57 fully contained events in those 22 windows, but some windows also contain partial events. The methodologically stricter **11 clean-reference clips** (39 events) give hand+verb F1 **22.22% Instruct** versus **17.02% Thinking**, with four Thinking truncations in that subset.

### 7.2 Conditional 17-case valid-output sensitivity

When conditioning on the 17 cases for which Thinking returned valid outputs, hand+verb F1 is **27.78% Instruct** versus **28.07% Thinking**. Instruct has higher recall (**37.50% vs 20.00%**); Thinking has higher annotation-relative precision (**47.06% vs 22.06%**). Verb-only F1 is **40.74% versus 38.60%**. This valid-only comparison is subject to **selection on successful Thinking completion**; it is not the primary intention-to-evaluate estimate.

The five truncated cases alone consumed 20,480 generated tokens and approximately 26 minutes of inference time, without a schema-valid final prediction. Thinking's lack of repetition could reflect more cautious output behavior rather than superior perception. Conversely, its higher precision under incomplete source annotations does not prove that unmatched Instruct actions are visually false. The observed cost/quality tradeoff supports pausing Thinking **for this frozen prompt/configuration**, not a categorical scientific judgment against Thinking models.

## 8. Scene understanding, semantic relationships, and visual evidence

The preliminary visual review examined sampled contact sheets/frame sequences for selected clips and, for some cases, source recording footage. These are **qualitative, nonblinded diagnostic observations**, not a completed independent, versioned visual-adjudication layer. Do not count these judgments as a comprehensive semantic score.

| Case | Observed or source-annotated activity | Diagnostic model behavior | Interpretation |
|---|---|---|---|
| **VC_086** | Blue-gloved person visibly writes with a pen in a document; writing is outside FineBio's atomic taxonomy | A0 describes writing under other visible actions; B0 describes the hand roles/document correctly but places *write* in the restricted operations field and becomes schema-invalid | Concrete evidence that schema failure and FineBio annotation emptiness need not imply visual misunderstanding |
| **VC_053** | Multiwell plate movement by the left hand; FineBio marks left-hand shaking | A0/B0 primarily describe right-hand pipette activity; Thinking recognizes right-hand pipette but misses the principal left-hand plate action | Incomplete coverage of simultaneous interactions; distinguishing shake from reorientation requires source-rate motion review |
| **VC_036** | Red strip/rack-like object manipulated, including hand/object interactions | Instruct A0 produces 24 operations with 19 exact duplicates; B0 misidentifies details involving tips/tip box; Thinking gives a shorter description of red tray and pipette | A0 repetition is a generation failure, while B0/Thinking have different object-identity and action-completeness errors |
| **VC_013** | Pipette and tip-rack/container interaction | Thinking labels the pipette as a *bottle*; Instruct more clearly identifies pipette and opening context | A concrete object-identification error in Thinking |
| **VC_067** | Pipette interacting with a microtube | Instruct A0 refers to a microtube; Thinking refers to a *microplate well* | Object-target relationship confusion; nominal verb agreement alone understates the difference |
| **VC_070** | Plate movement/manipulation | B0 uses *rotate* and fails the allowed-verb schema; Thinking labels a taking operation with unknown hand | Different deficits in vocabulary mapping, hand specificity and event coverage |
| **VC_124** | Holding object(s) | Both Instruct methods generate *hold*, disallowed as an atomic verb | Restrictive ontology conflicts with natural description of a visible state |

The cases above are illustrative, not a prevalence estimate. Some object identities or instantaneous motions may be ambiguous at 8 FPS and 448-pixel staging, especially given events shorter than a frame interval. Source-rate video and reviewer notes are needed before assigning definitive perception-error labels.

### Intermediate evidence: B0 observations versus final operations

Across the 41 schema-valid B0 cases, 87 observations were retained, all labeled **visible**. Across all 45 parsed cases, the total was 91 observations. Twenty-six cases produced a single broad observation. These data suggest weakly informative certainty reporting and sometimes coarse chronological decomposition, but the prompt's certainty vocabulary may itself have biased this pattern.

In a **string-search diagnostic**, 20 of 24 B0 valid predicted *press/release* operations had no explicit occurrence of *press*, *release*, *plunger*, or *button* in their associated observation texts. This is **not a hallucination rate**: paraphrases may convey the motion, and descriptions are not guaranteed causal traces. It nevertheless motivates an evidence-support audit of observation-to-operation transitions.

Semantic interpretation must distinguish: (a) visible objects and positions; (b) temporal movement/state changes; (c) plausible action labels; and (d) procedural or physical outcomes that video does not establish. Pipette motion does not prove exact liquid identity, dispensed volume, or assay success.

## 9. The outstanding evaluation gap: agreed versus implemented

Section 7 of the active November 26 research decision requires a substantially broader evaluation. Actual implementation status at report time:

| Required dimension | Current state | Consequence |
|---|---|---|
| Exact FineBio verb/hand/full tuple matching | **Implemented**, one-to-one assignment | Useful diagnostic baseline only |
| Hierarchical semantic partial credit | **Not implemented** as an agreed numerical score | Cannot compare coarse-correct and subtype-correct outputs fairly |
| Parent object-family agreement | **Partial diagnostic** conditional on an already matched hand+verb | Misses otherwise useful action/object matches; taxonomy requires validation |
| Independent open-ended scene understanding | **Not systematically evaluated** | Cannot rank models on genuine general comprehension |
| Description/graph intermediate correctness | Review queue/selected qualitative inspection, **not a completed score** | Cannot claim descriptions caused improved predictions |
| Unsupported predictions, unannotated true activity, omissions | Review needed; original labels incomplete | False positives and hallucinations are not interchangeable |
| Temporal grounding / step reconstruction | **Not tested** in this 3-second atomic output contract | No conclusion about action boundaries, ordering across clips or procedures |
| Output/schema validity, tokens, runtime | **Implemented and measured** | Important operational distinction from semantic correctness |

The current scorer's coarse object-family logic is a **heuristic**, not a vetted ontology: for example, matching substrings containing *plate* before *lid* can classify a plate lid as a plate. It is applied only **after exact hand+verb matching**. Fixing the taxonomy and assigning graded weights requires a predeclared reviewed rubric; do not retrospectively tune it to make the preferred model win.

A defensible extension should preserve official annotation scores as their own ledger; create independently versioned human-reviewed visual references and eligibility flags; define semantic equivalence/entailment, hierarchy, actor/object-role matching, omission/unsupportedness, and uncertain/partial events; and report schema/format validity independently. Reviewers should inspect video without being led by model predictions where practical. Exact, hierarchical, and open-ended scene metrics answer different questions; no single weighted F1 should stand in for all of them.

## 10. Interpretation, decisions, and next evaluation gates

### Supported observations

- Instruct A0 covers more annotated atomic operations but can generate pathological duplicates.
- B0 produces broader natural-language observations and far fewer repeated operation records, but can omit annotated actions, confuse objects or roles, and violate the restrictive final vocabulary for genuinely visible activity.
- The prompt/system comparison yields no stable evidence of superior general understanding from B0. The descriptive intermediate is **generated output**, not a verified reasoning trace.
- Thinking A0 is far more expensive and truncation-prone under the frozen 4,096-token contract; it produces fewer final operations and shows no demonstrated quality/cost advantage on this ordered 22-case prefix.
- Historical C0 failures involve prompt execution and representation constraints, not a principled rejection of graph-based perception/reasoning.

### Not established

- That either checkpoint is intrinsically better at scene understanding or temporal/procedural reasoning.
- That B0's higher annotation precision represents objectively fewer visually unsupported events.
- That the official FineBio labels exhaust visible actions, or that every annotated micro-action is recoverable at 8 FPS.
- That exact full-tuple zero F1 means no object understanding.
- That one-shot demonstrations, higher FPS, alternative output vocabularies, multi-call graphs or task-specific LoRAs will improve performance; these remain testable possibilities.
- That the GPU cost in dollars can be calculated from prediction timestamps alone.

### Current decisions and required approvals

1. **Do not rerun the existing A0/B0 predictions.** Preserve raw text, invalid/truncated outputs, prompt snapshots, configs, source hashes, model revisions, metrics and logs.
2. **Pause/drop Thinking from this immediate pilot**, as requested after review of the 22-case partial run. Retain its results; do not characterize this as rejecting Thinking for all future project tasks.
3. **Retain C0 historical outputs.** Its failure motivates research into evidence graphs but does not select or rule out a future graph architecture.
4. **Finish the previously agreed evaluation design before another major run.** Agree on semantic hierarchy and scoring rules, visually adjudicate representative cases, repair implementation gaps, then reanalyze the same raw predictions. Do not substitute arbitrary weighted partial credit.
5. **Keep general scene comprehension, temporal grounding and procedural reasoning in scope**, with distinct tasks, context lengths and reference standards. No new experiments or GPU expenditure are authorized by this report.
6. **Treat the provisional Instruct backbone as a pragmatic near-term choice**, not a final scientific model-selection result. Reconsider after genuinely broader validation.

## 11. Reproducibility and provenance checklist

### Raw evidence available for this report

- Uploaded archive **instruct_ab_results.tar.gz**: final Instruct A0/B0 predictions and configs; A0 model-load metrics; B0 log and frozen prompt snapshots.
- Uploaded archive **qwen_pilot_results.tar.gz**: Instruct B0 copy; partial Thinking A0 predictions/config/log/prompt snapshots and model-load metrics; Thinking B0 configuration and startup log but **no scored predictions**.
- Uploaded archive **runs.zip**: original Instruct A0, the historical first 12 C0 outputs, and B0/C0 smokes.
- Uploaded archive **C0_a77a78425282_VC_003_VC_053_VC_070_VC_097.zip**: example-free four-case C0 diagnostic outputs/log.
- Original FineBio annotation text files for the selected 23 recordings and sampled source-video frames used for limited visual checks were accessible to the review process; they should remain in private storage, not Git.
- Exact prompt definitions, scoring scripts, case-ID manifest and run launchers remain versioned in this experiment directory.

The user's November 27 VM directory inventory also showed **prompt_probes_20261127/**, **prompt_tests/**, **runs/preflight_***, **pilot_v3fix_20261127/**, and **pilot_ab_v2/**. Exporting the complete experiment-history archive is the correct preservation step before VM deletion. At writing, that complete history archive was **not supplied for inspection**; the report therefore does not invent detailed outcomes of its uncopied probe runs.

### Necessary retention and verification

- [ ] Archive every trial's **predictions_raw.jsonl**, run_config.json, model_load_metrics.json, infer.log, and frozen prompt files, including failed, empty and truncated outcomes.
- [ ] Record VM repository commit SHA, tracked diff, untracked files, dependency freeze and GPU details; a source repo path alone does not prove the VM revision.
- [ ] Preserve label-free selected manifest, per-frame checksums, preprocessing settings and preferably all exact staged JPEGs; reconcile earlier approved source ZIP/video hashes where possible.
- [ ] Preserve immutable original FineBio annotations and any reviewed corrections **separately**, with reviewer identity, timestamps, eligibility and uncertainty notes.
- [ ] Store original/private videos, review evidence and training-only one-shot demonstration frames in access-controlled storage, not this GitHub Markdown report.
- [ ] Keep all 45-case raw outputs even if invalid, all 22 Thinking outputs, and historical C0 output; never silently relabel or overwrite a model run.
- [ ] Version new rubric, scorer changes and post hoc diagnostics; report scores computed with the original scorer alongside revised scores.
- [ ] Preserve participant/recording clustering and train/validation/test boundaries. The held-out test split remains untouched.

### Metric reproduction notes

The report's official-label figures were recomputed by pairing the saved run outputs with the manifest and original FineBio atomic rows: clip overlap threshold greater than approximately 0.04001 s, event wholly contained versus boundary-partial determined from absolute row timestamps, and one-to-one maximum-cardinality matching for verb, hand+verb, and full tuple. Parsed outputs with non-OK status contribute zero valid operations. Repetition counts use identical tuples of verb, hand, manipulated and affected **within each clip**, without deduplicating the metric inputs. Inference timing sums are from each record's inference_seconds; outer wall totals use wall_seconds. These post hoc reconstruction choices and original source-row timing precision must be preserved when rerunning the CPU scorer; any change in overlap tolerance or reference eligibility changes denominators.

---

**Research conclusion:** The current evidence supports continuing with a frozen Instruct-based development baseline while correcting the evaluation system. The low strict-label scores expose representation, event-completeness, visual-resolution, vocabulary and generation-control issues, but do **not** by themselves establish poor laboratory-scene understanding. The next scientifically justified deliverable is the already-agreed, independently evidence-reviewed hierarchical/semantic evaluation, not another unconditional GPU comparison.
