# [ACTIVE v2] SteMy Lab-CV: Procedure-Conditioned CV-Qwen Architecture and Training

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md). Original status labels below are retained as historical context.

> **Current direction (2026-12-05 ET, Phase IV):** [Phase IV counterfactual execution reconstruction training plan](../../phases/04_counterfactual_training/design.md) is the latest agreed research direction and next-stage training reference. Phase III execution-v1 completed three epochs (57 updates); the E3 adapter is retained as a baseline and preferred warm-start. Keep MS-TCN++ and ActionFormer, optional existing DETR, deterministic evidence alignment, and a single Qwen3-VL adapter. Expand training with paired original/corrupted specialist evidence and conservatively edited omission/repetition footage, automated timestamp/annotation transformations, multiscale visual inputs, and a five-field execution schema. Defer independent visual perception, additional temporal refiners, learned reliability models, and mandatory separate VLM planning. Phase IV supersedes conflicting immediate implementation choices in Phase III and earlier v2.10 records; those records remain historical evidence. Numerical defaults, dataset composition, feasibility checks, and resource allocation remain provisional. This documentation update does not initiate dataset preparation, code implementation, or GPU execution.

> **Phase III completed results (2026-12-05 ET):** [Phase III execution reconstruction results and findings](../../phases/03_execution_reconstruction/results.md) records the completed run-v2 experiment (150 training windows, 15 validation windows, three epochs, 57 updates), selected E3 adapter, matched B0/M0/E1–E3 metrics, output-contract failures, specialist correspondence, representative errors, runtime and limitations. E3 step F1@0.5 is 87.62% versus 88.68% for B0; F1@0.7 is 76.19% versus 69.81%. E3 improves structured generation over M0 but does not establish independent visual verification or additional occurrence recovery. These findings motivate the Phase IV training plan above; the historical Phase III plan below is preserved.

> **Historical Phase III direction (2026-12-05 ET, superseded for next-stage training by Phase IV above):** [Phase III training and execution plan](../../phases/03_execution_reconstruction/design.md) is the current reference for the agreed, deadline-constrained protocol-conditioned execution documentation objective. All three Phase II visual-only pilots are complete; further independent perception training and the A–F multitask training plan are superseded for the immediate deliverable. Phase III uses timestamped specialist evidence, a text-only provisional sequence and inspection plan, targeted visual reconciliation, sparse step-group documentation, and at most one conditional unified-task LoRA. The earlier v2.10 design and status statements below are retained as historical records. Numerical settings and resource allocation remain provisional; this documentation update does not authorize training or GPU execution.

> **Phase II completed results (2026-12-05 ET):** [Phase II results and findings](../../phases/02_visual_only_training/results.md) consolidates all three completed visual-only LoRA pilots (action, object and temporal), matched M0/checkpoint metrics, raw-output diagnostics, computational costs, limitations and the rationale for the Phase III direction. Action semantics improved partially, dense object generation deteriorated, and temporal grounding remained comparable to a simple training-distribution prior. The earlier Phase II preparation/progress notice below is historical; no further unchanged visual-only training is planned.

**Last updated:** 2026-12-04 (ET; progress documentation only)

**Revision:** v2.10 (ACTIVE v2). Baseline remains MS-TCN++, ActionFormer and Deformable DETR under Approach B. Agreed detector cache: original checkpoint resolution (~1067 x 800), 8 FPS, low-confidence candidates retained; tracking optional, BoT-SORT recommended at 8 FPS initially (flexible <= 8 FPS, camera-motion compensation on, ReID off). Seven-clip spatial pilot and sampled visual review complete per supplied reports; full-recording cache remains pending. Training strategy, six task families (A–F covering T1–T10), event reconstruction as the primary objective, and one shared QLoRA adapter with generative SFT are agreed (section 16.1). Provisional example allocation: 10/15/15/15/30/15%. Input architecture agreed (section 16.2): focused plus joint reconstruction examples, one joint Qwen invocation per inference window, native full-frame video, independent CV candidates and full compact protocol, no deliberate evidence dropout initially. Provisional Qwen visual settings subject to training feasibility. Output design agreed (section 16.3): hierarchical graph-compatible JSON, hybrid vocabulary, referenced multi-level records, clip-relative intervals, separate verification and evidential status, compact annotation-supported targets. Supervision and training-example construction proposal documented (section 16.4): programmatic annotation-grounded builder, hybrid sampling, targeted review, target projections and provisional staged counts. Evaluation proposal documented (section 16.5): hierarchical and temporal metrics, joint reconstruction primary, B0/B1/B2/M1 comparisons, human-reviewed evidence and provisional 74-example validation pilot. Fine-tuning proposal documented (section 16.6): decoder-only QLoRA, rank 16/alpha 32, assistant-only token-averaged loss, P0 feasibility, T0 overfit and M1 fresh-adapter pilot. User agrees compute is not a fixed bottleneck; larger VM if necessary to preserve scientifically relevant inputs. The [ACTIVE v2.10 consolidated research, evaluation and implementation plan](../../phases/01_multitask_training/design.md) is now the active implementation reference, with numerical defaults, operational specifications and empirical validation pending. Resolve those details and execution gates in parallel with spatial-cache preparation. See [revision history](#revision-history), section 9.13 and [Training design](#16-training-design-living-decision-register).

**Status:** Agreed research direction; exact implementation, training configurations and compute require separate approval.

**Phase II progress (2026-12-04 ET):** [Standalone Phase II record](../../phases/02_visual_only_training/preparation.md): after M1 and reported Phase I diagnostics, a fresh visual-only action LoRA v1 is prepared (75 B + 30 action-only E train; 34 B/E validation, fixed 22-case epoch screen; abbreviated named JSON, 3 epochs/42 updates default). The supplied package reports 13 passing CPU tests; VM preflight, GPU smoke, matched M0 and training results remain pending verification. Broader P/T/V/R adapter architecture remains proposed; this focused pilot does not replace the original v2.10 baseline or authorize further work.

**Current empirical status (2026-12-03 ET):** [Training attempt 1 results and diagnostic record](../../phases/01_multitask_training/results.md): three exploratory M1 epochs completed (425 annotation-grounded examples/epoch, D excluded; 54/108/162 updates; 74 unreleased validation cases). Epoch 3 validation recovered with 71 preserved + 3 new responses, no optimizer updates. Composite 0.619265/0.618527/0.567517; recovered joint complete-action F1@0.5 42.96/39.37/25.61%. Epoch 1 is the current composite selection; retain all three. Focused recognition/grounding improve, while object generation, joint reconstruction and verification expose reliability failures. No formal release, held-out test result or approved redesign. Prior preparation snapshots below remain historical; run-local code differs from GitHub preparation code.

**Historical implementation update (2026-11-29):** Implementation snapshot (2026-11-29): the train-only builder has produced 49 unreleased inspection examples; canonical schemas, multimodal adapter, core window-level scorer, frozen-model inference and QLoRA runner are implemented and CPU-tested. The 74-slot validation plan is not a released dataset. Completed dense cache coverage, actual processor/GPU integration, scalable dataset allocation, reviewed targets, validation materialization, remaining evaluation extensions and training still require verification. See [current pipeline source and guide](../../../scripts/labcv_pipeline/README.md). This is a status update to the active v2.10 decision, not a new research direction.

**Supersedes:** [Pre-literature roadmap](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md) and [Four-task FineBio audit and integration roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md).

## Revision history

Dates are ET. Each revision supersedes the previous active document's current-status statements, not its historical measurements. Earlier snapshots remain recoverable through Git history; the filename and ACTIVE v2 designation are unchanged. Commit links below refer to the revisions that introduced the corresponding changes; blob IDs identify exact prior document contents.

| Revision | Date | Main changes | Snapshot |
|---|---|---|---|
| v2.0 (pre-review) | Nov 28 | Procedure-conditioned CV-Qwen architecture; five initial tasks and supervised training direction; superseded earlier four-task integration plan. | [Pre-literature snapshot](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md) |
| v2.1 | Nov 28, 22:08 | Targeted literature review; provisional Qwen3-VL-4B; E1/E2/E3 refinements, independent protocol conditioning, M1/M2a/M2b distinctions and training gates. | Blob `e765109ab53b0338f6f427fa09fb77b5a9e5a432` |
| v2.2 | Nov 28 | Source-data inventory, seven independent protocols, vocabulary and atomic/spatial annotation audit. Retain full laterality supervision; defer ActionFormer laterality refinement. | [c6d7592](https://github.com/Fei-Q/lab-cv/commit/c6d7592c31093b41f55c5845d8eae1adf79ce0c8); blob `97015633be85f0002e5c8766650bd7ac2a8f3194` |
| v2.3 | Nov 28 | Verified 124 protocol instances mapped to 32 native foreground classes and 122 lossy class runs; 14 representative annotation comparisons. | [129e340](https://github.com/Fei-Q/lab-cv/commit/129e34087981843b2671a4c0fed817986ed8a98f); blob `03601cd8513ae4a2cf30a4424bc0a298e3968190` |
| v2.4 | Nov 28 | Partial timebase/spatial synchronization audit; remaining empirical checks deferred to extraction. Inventoried 11 documented error cases and separated missing footage from execution error. | [dab8c37](https://github.com/Fei-Q/lab-cv/commit/dab8c3791198f14cefdd6857893a71ce4a014a98); blob `71ec599a029ee5d9e5722658703ba5c6aec8c6b4` |
| v2.5 | Nov 29 | Preliminary recording/protocol distributions; existing specialist notebook and runtime review; initial deviation-specific supervision deferred. | [05b6ba3](https://github.com/Fei-Q/lab-cv/commit/05b6ba3fe3521bde2e84a22a6f8a72cbc7ba42fd); blob `f21b587d7bb7859fa66ffaee1a877426e7b22076` |
| v2.6 | Nov 29 | Completed five-specialist train inference and archive audit (3,172 records); agreed minimal preprocessing (Approach B); bounded remaining diagnostic audit to approximately 20 minutes total. | [051920d](https://github.com/Fei-Q/lab-cv/commit/051920dd12b53030b21b427e1a97f8cc360331e1); blob `efc6b22bff7426fb3ca5980cd70444dc042ff097` |
| v2.7 | Nov 29 | Completed diagnostic audit (budget overrun disclosed); selected MS-TCN++, ActionFormer (fused head primary), Deformable DETR. DINO and modified DINO deferred; relationship specialist improvement retained. | [f207812](https://github.com/Fei-Q/lab-cv/commit/f207812ec8894af4ecaeffea9d1700dc5f5ec853); blob `5bdd8bd1b6b9eda1e519a6720700be75e2d3f0d7` |
| v2.8 | Nov 29 | Sampled-video spatial evidence extension; resolution/rate pilot and optional tracking plan; conditional future DETR/YOLO comparison. Reorganized revision history. | [e0dbfd4](https://github.com/Fei-Q/lab-cv/commit/e0dbfd4a94e475a782c9b8957c3a0bf672cd4e7d); blob `f66e1d5d8c42feddf542201ca5316fa97817cf19` |
| v2.9 | Nov 29 | one-clip smoke test results; agreed original-resolution 8 FPS reusable DETR cache; provisional BoT-SORT and flexible tracking rate. Added dedicated living training-design register with six decision areas. Subsequent §16.1 update (same v2.9): agreed hybrid multitask strategy, four understanding levels plus cross-level verification, six task families, provisional example allocations, and shared generative SFT. Subsequent §16.2 update (same v2.9): Option C focused + joint training and joint inference; native video and revised multiscale-duration input defaults; independent textual CV candidates, full protocol, independent windows, no initial dropout, canonical evidence records; output design next. Subsequent §9.13.6–9.13.7 update: full seven-clip DETR/resolution/tracking pilot and 42-scene qualitative review complete; original-resolution 8 FPS cache reaffirmed, BoT-SORT at 8 FPS recommended, spatial pilot closed. Subsequent §16.3 update: agreed canonical hierarchical graph-compatible JSON, hybrid vocabulary, spatial/temporal conventions, separate candidate assessment and evidential status, focused/joint target projections and supervision-dependent implementation scope. Subsequent §16.4 update: documented supervision sources, task-wise construction, hybrid sampling, actual specialist errors, target projections, review, split safeguards and provisional staged dataset sizes; confirmation pending. Subsequent §16.5 update: documented evaluation layers, benchmark/review references, hierarchical and temporal metrics, one-to-one matching, procedural and evidence verification, B0/B1/B2/M1, provisional 74-example validation pilot, deferred ablations and efficiency/validity reporting; exact training configuration next after confirmation. Section order corrected at user request: evaluation §16.5, fine-tuning methodology §16.6. Subsequent §16.6 update: documented fine-tuning configuration, loss, memory, P0/T0/M1 progression, monitoring and implementation; explicit user agreement to escalate VM resources rather than constrain scientific design; numerical settings pending confirmation. | Final v2.9 snapshot at [f2db370](https://github.com/Fei-Q/lab-cv/commit/f2db3706368f0f089d0b68abe1ce358b407782fc); pre-fine-tuning snapshot at [ee42de5](https://github.com/Fei-Q/lab-cv/commit/ee42de572901bcd0cb3c68537f464e20a15517bd); pre-reordering evaluation snapshot at [164983b](https://github.com/Fei-Q/lab-cv/commit/164983b35c71e6babfd9277911ce947ba95d4ee4); §16.4 snapshot at [bd50d10](https://github.com/Fei-Q/lab-cv/commit/bd50d106900fc96751b1a467528d8c032374d148); §16.3 snapshot at [f8485de](https://github.com/Fei-Q/lab-cv/commit/f8485dedd48e0fbcfea3712d8e34451554573fe1); spatial pilot snapshot at [fdb3f66](https://github.com/Fei-Q/lab-cv/commit/fdb3f66a62cbaaaeb78d23548a766265e63d1048); §16.2 snapshot at [b28806e](https://github.com/Fei-Q/lab-cv/commit/b28806e7380538c272c9a55266d8a2383b647eb7); §16.1 snapshot at [a4898ea](https://github.com/Fei-Q/lab-cv/commit/a4898ead42d1ea076ac1d3e072d39a24b739fd97); initial v2.9 register at [f26900a](https://github.com/Fei-Q/lab-cv/commit/f26900ab5e5fbe3a201797f20f3092050ef9c2db) |
| **v2.10** | **Nov 29** | **Current:** publish consolidated research, evaluation and implementation plan in `docs/decisions/`, link it directly under §16, preserve the detailed decision register and prior empirical findings. Consolidated high-level design active; numerical and implementation details remain provisional. | [ACTIVE consolidated plan](../../phases/01_multitask_training/design.md); plan creation commit [00d1a16](https://github.com/Fei-Q/lab-cv/commit/00d1a163db47bf45a67e91b04b0ba78a56adf0d1) |
| v2.10 (empirical update; no version increment) | Dec 3 | Exploratory training attempt 1, three epochs and matched CPU validation audit; actual run deviations, reliability failures, evidence utilization, hypotheses and proposed next directions. No architecture approval. | [Training attempt 1 record](../../phases/01_multitask_training/results.md) |
| v2.10 (Phase II progress; no version increment) | Dec 4 | Record proposed specialization and prepared single visual-only action pilot, actual data/format/validation/runner contract and pending empirical gates. | [Phase II progress](../../phases/02_visual_only_training/preparation.md) |

Published results are author-reported unless explicitly identified as our measurements. Prior audit results are recorded with their verification scope in section 9; a new document revision does not imply a new binary-integrity audit, inference run or experimental validation. The architecture, original T1–T12 capability inventory, M1/M2 comparisons and literature review remain in scope. The initial five-objective selection has been expanded and consolidated into six task families covering T1–T10 (section 16.1); T11/T12 are deferred.

## 1. Research objective

Reconstruct actual laboratory execution from video: objects, hand-object interactions, atomic actions, temporal intervals, concurrency, state changes and procedural steps, with evidence provenance and uncertainty. FineBio is the initial benchmark, not the full task definition. Retain open-vocabulary discovery, procedural deviations, external generalization and eventual streaming/AR assistance. The near-term deliverable remains a reproducible offline execution log.

The revised hypothesis is that a smaller VLM can learn to integrate specialist perception, selectively sampled visual evidence and independent protocol context more efficiently than unrestricted full-video interpretation. Stop exploratory frozen-model screening and begin supervised model development. Do not require complete routing optimization, learned feature fusion or graph generation before training.

## 2. Empirical basis

MS-TCN++ and ActionFormer completed 30/30 official validation recordings each. Native step frame accuracy 88.90%, F1@50 91.66%; fused atomic operation mAP 40.62% over tIoU 0.3–0.7. DINO, Deformable DETR and modified DINO spatial predictions cover 183 selected images, not continuous tracks. Preserve native predictions, configurations, timestamps and scores.

| Pilot | Design | Predictions | Observation |
|---|---|---:|---|
| A | 8B video-only, temporal and two full-CV conditions | 8 | Feasible, but object-role errors and unsupported evidence claims |
| B | Six specialist ablations | 12 | ActionFormer improves some coverage; spatial hints inconsistently used |
| C | Increased temporal/spatial sampling | 12 | Selective gains, nonmonotonic with more visual tokens |
| F0 | 2B and 4B matched to original 8B | 16 | 4B promising; 2B repetition and truncation |
| D | 4B additive overlays and crops | 6 | Mixed results, added visual tokens, no consistent hierarchy benefit |

All 54 predictions concern only two six-second diagnostic clips, P05_02_02 and P32_07_01. They are not independent generalization samples. F0 valid JSON: 2B 6/8, 4B and 8B 8/8. Mean allocated peaks about 2.45, 3.79 and 7.58 GiB respectively; 8B used cumulative peak measurement. 4B mean latency 57.56 s versus 8B 60.28 s, so memory is the clearest observed advantage. 4B corrected P05 recipient in two guided conditions but omitted some P32 actions recognized by 8B. No training efficiency claim yet. D3 added roughly 28% input tokens; instance crops omitted active instrument and recipient. No obvious duplicated events in six D outputs, but temporal correspondence of added images was not established. Earlier graph-first frozen 8B did not demonstrate a compelling benefit.

[Raw archives and provisional reference audits](https://drive.google.com/drive/folders/1whTwXErtped1YijEMXWuFv2onRCFN-YX). D archival to Drive was not yet confirmed. The visual audit is annotation-aware, not blinded adjudication. Preserve original labels and all historical records.

## 3. Revised architecture

```mermaid
flowchart TD
 V[Original video] --> CV[Frozen specialist models]
 CV --> S[MS-TCN++ steps]
 CV --> A[ActionFormer operations]
 CV --> O[DINO or Deformable DETR objects]
 CV --> H[Modified DINO hand relations]
 S --> N[Normalize and associate candidate records]
 A --> N
 O --> N
 H --> N
 P[Independent expected protocol] --> R[Preliminary alignment and discrepancy screening]
 N --> R
 R --> B{Inspection needed?}
 B -->|Eligible agreement| K[Retain CV-supported candidate]
 B -->|Unresolved| W[Group temporal neighborhoods]
 W --> X[Select timestamped spatial views]
 V --> X
 X --> Q[Qwen3-VL-4B with adapter]
 N --> Q
 P --> Q
 J[Compact prior execution history] --> Q
 Q --> U[Joint semantic synthesis and corrections]
 U --> M[Validate and merge event records]
 K --> M
 M --> L[Chronological execution history]
 M -. earlier accepted events only .-> J
 L -. optional .-> G[Derived graph or timeline]
```

This is a longer-term logical architecture, not a mandatory series of VLM invocations. **Initial training simplification (Approach B agreed v2.6; specialist selection updated v2.7):** use uniform sampled frames plus window-local minimally processed outputs from MS-TCN++, ActionFormer (fused operation head primary, separate heads optional), and Deformable DETR, and, for the relevant task, independent protocol context (sections 9.11–9.12). The diagram retains the broader specialist architecture, but its DINO and modified-DINO branches are deferred alternatives for now. Qwen still learns acting-hand and hand-object relationships directly from video and reference supervision; absence of a dedicated relationship specialist is not a scope reduction. The diagram's more extensive association, discrepancy-driven routing and bypass remain research options for later downstream-driven testing, not gates to M1/M2. Use one multimodal invocation per selected group where possible, not one per candidate or a mandatory independent full-video pass followed by reconciliation. The bypass branch is a future policy requiring validation; do not treat agreement as independent visual verification.

## 4. Procedure-conditioned selective sampling

Independent expected procedures specify operations, roles, ordering, optional branches, repetitions and dependencies where actually available. FineBio's published supplementary material, Tables 3–6, provides independent procedural step sequences for seven protocols. All seven independent protocol sequences (124 step instances) have been transcribed and saved in Columbia Drive `FineBio_data/protocol/`, with source PDF, canonical master JSON, compact TXT and seven individual JSON files. The official recording naming convention `P<participant_id>_<protocol_id>_<take_id>` confirms the middle-field protocol mapping. The [versioned protocol-to-native-step mapping](https://drive.google.com/file/d/1WQMjXkv5yzyUsu1B8J42XOwRKqsc_MP-/view) is complete and independently verified (section 9.2): 124 distinct expected instances project to 122 native class runs across the seven protocols. The class-run projection is explicitly lossy and is for compatibility checking, not instance-level execution reconstruction. Target-recording execution annotations cannot be used as the expected procedure or inference-time sampling oracle. If only coarse independent descriptions exist, use those or mask the affected task. Protocol expectations are not observed events.

Preliminary alignment flags missing expected candidates, contradictory labels/roles, duplicates, unexpected operations and uncertain boundaries. Missing candidates may indicate perception failures, actual deviations or inadequate visibility. For P05, an illustrative expected transfer sequence includes retrieval/opening, insertion, press, detachment, closure and ejection. ActionFormer missed retrieval/opening and predicted release around the annotated press. Discrepancy-driven inspection could prioritize those neighborhoods, rather than inspecting every candidate boundary. This expected sequence is illustrative, not an independently verified SOP.

For later selective inspection, select relevant times and one appropriate spatial view per selected observation instead of adding global and local duplicate streams. Initial Approach B uses ordinary uniform frame sampling as a discovery baseline; do not require explicit cross-head grouping of overlapping intervals. Preserve concurrent hypotheses. Prefer stable padded regions over short snippets, containing actor, instrument and target. Moving crops can induce artificial motion. Use wider/global context when needed; do not propagate single-frame boxes as tracks. Preserve absolute timestamps, source frame IDs, original crop coordinates and transforms. Spatial inference beyond existing anchors is now a bounded video-frame DETR work package (section 9.13); optional tracking may supply approximate object-instance continuity. Do not assume detector boxes or track IDs establish a verified relationship.

Retain limited discovery coverage in gaps and unexplained activity using sparse context, motion or hand-state changes. Candidate-only sampling cannot recover events outside observed intervals. Budget actual visual tokens and total cost including CV inference, preprocessing and all VLM calls.

Consistent candidates may eventually bypass further VLM processing, with CV-supported provenance. Agreement with a protocol is not proof an operation occurred. Calibrated bypass, audit of skipped intervals, thresholds and specialist error propagation are deferred; no efficiency claim until measured.

### 4.1 Protocol granularity and execution history (literature-informed revision)

Distinguish required published steps, explicitly curated preconditions/dependencies, and typical but variable atomic implementations. Atomic actions may be simultaneous, optional, repeated or completed before the current window. A missing typical action is not a protocol violation. For example, opening a tube is not required within every transfer window if the tube is already open. Preserve possible parallel orders and repeated wash/centrifugation counts. Use protocol definitions independent of target annotations; protocol ID must be available from a legitimate experimental input, not inferred from the target labels.

LabOS and instruction-conditioned procedural monitoring motivate supplying compact prior execution history alongside the protocol and current candidates. History includes earlier event IDs, object identities with uncertainty, state changes and pending expected steps, not a ground-truth history at deployment. For offline processing, record whether later observations were available; for causal processing, use only earlier available evidence. Training with oracle history is an explicitly labeled teacher-forcing condition; evaluate with predicted history to measure exposure mismatch. Do not finalize a missing step merely because it has not yet occurred; omission assessment depends on completion, ordering constraints and available evidence. Keep history bounded and relevant to prevent context growth.

## 5. Integration contract

Initially (Approach B, agreed v2.6; updated v2.7), code performs minimal parsing/normalization, synchronization and validity checks, selects predictions from the three retained specialists relevant to a window, and serializes compact source-specific evidence. Use MS-TCN++ segments, ActionFormer fused operation hypotheses (separate heads optional), and Deformable DETR classes/boxes/scores with verified frame correspondence. Native modified-DINO relationship decoding was implemented for the diagnostic audit but its predictions are deferred from initial model inputs due to the observed state/relationship failures (section 9.12). Preserve the decoder semantics and outputs for possible future refinement or replacement. Preserve native scores and alternatives; Qwen jointly interprets evidence, frames and expected operations where appropriate. Exact duplicate handling, proposed temporal/spatial associations, cross-model fusion, and revision application are available later as separately tested design choices; complex grouping is not an initial prerequisite. Code cannot generally resolve semantic ambiguity; validate output references.

If more extensive association is later justified (Approach C), candidate associations may use temporal intersection divided by action duration, same-frame box IoU, class compatibility, native hand states/offsets and spatial distance. Protocol-to-candidate compatibility may combine action, role, temporal and relationship scores. These are heuristic scores, not calibrated probabilities. Dynamic programming with insertion/deletion/substitution is an option for simple ordered procedures; concurrent or optional actions need more flexible partial-order matching. Keep alternatives; matching category names or overlapping intervals do not establish identity or contact. Do not build a comprehensive protocol planner before training.

Use simple typed JSON records for observations, native CV predictions, expected operations, entity/event hypotheses and revisions. Preserve original raw IDs, native scores, timebase, coordinate conventions, source provenance and uncertainty. No mandatory intermediate generated graph. A graph can be derived from event records later for querying and visualization.

Illustrative revision output:

```json
{"retain":["A01","A03"],"revise":[{"candidate_id":"A02","action":"press"}],"remove":[],"add":[],"unresolved":[]}
```

Retain raw records even when removed from accepted events. Validate that referenced observations exist, were supplied to the call, and have compatible timestamps; valid IDs do not prove semantic truth. Separate CV-supported hypotheses, visual observations, inference, expected protocol, unresolved conflicts and rejected candidates. An annotation-positive event need not be visible; an unannotated event need not be absent.

### 5.1 Actor laterality and replaceable specialist evidence (agreed v2.2)

Retain the current ActionFormer and spatial checkpoints for initial Qwen fine-tuning; do not make specialist retraining a prerequisite. FineBio's original temporal annotations distinguish the anatomical acting hand, but the released ActionFormer benchmark omits that attribute. The native spatial categories include left/right hands, and modified DINO is hand-specific; verify runtime adapters retain these distinctions. Hand detection, anatomical laterality classification and attribution of an action to a particular hand are separate tasks. A localized hand does not by itself establish who performed an operation; screen-side position is not anatomical laterality, particularly with crossed hands or occlusion.

Keep native labels and source-specific actor availability separate from canonical semantic targets. For instance, an ActionFormer event may have `actor.type = hand`, `actor.side = null`, `actor.side_status = not_predicted`; the corresponding valid supervised Qwen target may specify left or right. A future specialist could provide the same field with a predicted value, its source and score. These are illustrative fields, not a finalized schema. Distinguish not predicted, unknown/ambiguous, not applicable, and explicitly negative supervision. Do not substitute a reference actor into a real CV candidate or assume all annotation-positive actors are visually recoverable. Preserve multiple concurrent actors, evidence references and source/model/checkpoint provenance. Use manipulated_object and affected_object as the canonical roles, not universally instrument/target.

The existing data representation is intended to allow specialist replacement without changing Qwen's output ontology. T2/T3 visual/reference examples remain reusable when their inputs are unchanged; T5/T10/T6 guided inputs and candidate-reference matches may require regeneration after a specialist upgrade, and continued QLoRA adaptation may be useful. Schema compatibility does not establish distributional compatibility: candidate counts, errors, confidences, sampling/routing and available attributes can change. Retain raw predictions, stable recording/frame/event references, separate native-to-canonical adapters and versioned derived examples. Consider varying evidence availability and explicitly marked synthetic conflicts/dropout in training, but do not treat simulated or oracle inputs as genuine predictions. Exact mixture remains to agree.

Deferred options for laterality-aware ActionFormer, in increasing engineering complexity: post-hoc actor association with spatial observations; event-conditioned actor head on cached I3D features; separate left/right event-detection branches with shared temporal encoder; hand-conditioned visual features if existing features prove insufficient. Naively doubling the 244 fused classes to at most 488 exacerbates rare-combination sparsity. A single actor label at each temporal position cannot reliably represent overlapping events; preserve actor-event association and validate target assignment, suppression and decoding. Precomputed features and hand-specific annotations make bounded retraining plausible, but code changes, feature sufficiency, runtime and downstream benefit are unverified.

After M1, a possible diagnostic uses the same Qwen checkpoint and matched validation windows: (A) current hand-agnostic ActionFormer; (B) spatially attributed candidates; (C) oracle actor attributes only for correctly matched candidates (diagnostic, not deployable); (D) laterality-aware retrained specialist if justified. Keep visual evidence and non-actor attributes fixed when isolating actor information; a full model swap tests a different intervention. Measure actor-aware and actor-agnostic event metrics, concurrent-event/role association, uncertainty/coverage and cost. Compare against hand/verb priors to detect shortcuts. The value of accurate hand evidence to downstream reconstruction, not native laterality accuracy alone, should determine priority. No specialist refinement or new experiment is authorized by this decision.

## 6. E1/E2/E3 revisions

- E1: retain typed evidence records; initial Approach B does not require algorithmic temporal candidate grouping or cross-model fusion. More extensive grouping remains a later experimental option; defer graph-first generation and learned graph encoders.
- E2: abandon mandatory independent full-video extraction followed by reconciliation. Train independent and guided recognition as capabilities of the same model. Conditional independent reinspection remains an option.
- E3: supply relevant candidates within one multimodal window invocation; assess attributes separately (action, actor, instrument, target, interval, evidence), rather than binary whole-event judgments or one call per candidate. Window-local retrieval is not the same as merging overlapping predictions into a hypothesized event; defer the latter under initial Approach B.
- Defer feature-map fusion, extra specialist retraining, calibration, adaptive 2B/4B/8B routing and exhaustive frozen-model screening. Retain 8B as comparator and 2B as possible constrained-task model.

## 7. Initial training objectives

Use Qwen3-VL-4B-Instruct as the agreed initial backbone family with one shared QLoRA adapter and native LM head. Verify exact training-compatible checkpoint, revision and processor; the quantized inference artifact is not automatically training compatible. The table below records the historical initial five-objective selection (v2.1–v2.9 before the §16.1 agreement). **Current superseding training scope:** six task families A–F covering T1–T10, with event reconstruction primary and T11/T12 deferred; see section 16.1 for full inventory, examples, rationale and priorities. All five original objectives are retained within those families.

| Priority | Task | Input | Target / mechanism |
|---|---|---|---|
| 1 | T2 Hand-object interaction recognition | Selected visual snippet | Actor, action, manipulated and affected object, visible state; generative |
| 2 | T3 Temporal localization | Timestamped snippet and action query | Start/end, censoring flags; generative initially, regression candidate |
| 3 | T5 CV-assisted event extraction | Visual evidence and actual CV candidates | Corrected sequence or revisions; generative |
| 4 | T10 Procedure-conditioned reconstruction | Visual evidence, CV candidates, independent protocol | Actual execution, step association, expected-but-unconfirmed separate; generative |
| 5 | T6 Candidate assessment | Candidate group, evidence and context | Retain/revise/reject/unresolved, optional attribute judgments; classification head candidate |

T2 incorporates object recognition and anatomical hand laterality, with separate manipulated/affected roles and visibility-aware supervision. T5/T10 can incorporate missing-event recovery, conflict resolution and duplicate consolidation; ActionFormer supplies no actor side, and procedural background is not evidence of inactivity. T3 must distinguish concurrent queried events and support censored boundaries. Independent protocol files and verified native step mapping now exist for T10; distinguish instance-level targets from lossy native runs and preserve history provenance. Use original interval annotations for finer procedural boundaries subject to synchronization and visibility checks. T6 annotation agreement is not visually verified support; mask unknown labels or obtain separately reviewed evidence. No automatic rejection of every unmatched candidate. Preserve compositional generative targets; a fixed fused-operation classifier is not a substitute for open-ended event reconstruction.

Historically the remaining capabilities were listed as broader tasks: T1 object recognition, T4 unguided event discovery, T7 missing-event recovery, T8 conflict/duplicate resolution, T9 action-to-step association, T11 actual protocol discrepancy identification, T12 execution-log synthesis. In the current six-family design, T1/T4/T7/T8/T9 join initial training alongside the five original objectives; dedicated T11 and T12 training remains deferred. Real deviations and synthetic candidate errors are distinct.

## 8. M1 and M2 training architecture

### M1: Generative multitask QLoRA

```mermaid
flowchart TD
 X[Task instruction and selected visuals] --> Q[Qwen 4B frozen quantized backbone + LoRA]
 C[Independent CV candidates] --> Q
 P[Full expected protocol] --> Q
 Q --> LM[Native LM head]
 LM --> A[A: Scene and object grounding T1]
 LM --> B[B: Atomic action recognition T2]
 LM --> C1[C: Temporal grounding T3]
 LM --> D[D: Verification and conflict resolution T6 T8]
 LM --> E[E: Event reconstruction and discovery T4 T5 T7]
 LM --> F[F: Procedural reasoning T9 T10]
 A --> L[Assistant target token cross-entropy]
 B --> L
 C1 --> L
 D --> L
 E --> L
 F --> L
 L -. gradients .-> Q
```

Standard generative SFT with token-level cross-entropy and one shared QLoRA adapter across all six families is the agreed initial optimization strategy (section 16.1.6). Mask prompts and padding; verify multimodal collator, assistant target masking, EOS, gradients, checkpoint saving/restoration. Use a mixture of focused task-specific examples and explicitly joint multi-level reconstruction examples; instructions specify the desired output. The initial training condition is video + CV + full expected protocol, without deliberate modality dropout (section 16.2). Unguided discovery remains a capability and a possible evaluation/future training condition; its exact operationalization within the full-evidence baseline is to be resolved in dataset design. Use real imperfect specialist predictions, not oracle substitutions. One joint generation invocation per deployment window is the initial inference plan. Auxiliary heads and separate task-specific LoRAs remain subsequent experiments only if the initial results justify them.

### M2: Hybrid generative and multihead Qwen

```mermaid
flowchart TD
 X[Visual evidence + CV candidates + protocol + prior history] --> Q[Shared Qwen 4B + LoRA]
 Q --> LM[Native LM head]
 Q --> H[Candidate-specific hidden states]
 H --> V[Shared candidate assessment classifier]
 H -. candidate auxiliary .-> T[Temporal regression head]
 H -. later .-> E[Entity pointer or action classifier]
 LM --> G[Open-ended events and revisions]
 V --> R[Retain revise reject unresolved]
 G --> M[Validate and combine]
 R --> M
 LM --> L1[Token cross-entropy]
 V --> L2[Masked classification loss]
 T -. when enabled .-> L3[Masked temporal regression loss]
 L3 -.-> J
 L1 --> J[Weighted joint loss]
 L2 --> J
 J -. gradients .-> Q
```

Multihead and multitask are compatible. M2 retains generative capability and introduces direct discriminative supervision. Candidate-specific query/marker tokens appear after the context in Qwen's causal decoder; extract their hidden states and apply shared head weights per candidate. Explicit candidate mappings, masks and variable counts are needed. A pooled snippet state cannot independently identify arbitrary concurrent events. If adding tokens, verify embeddings, trainability and serialization; existing delimiters are another option.

Candidate assessment remains central to cross-source synthesis. Temporal regression now has equally strong priority for design review because TimeRefine and VideoMind supply direct precedents and FineBio intervals offer relatively straightforward supervision. The first head to implement remains conditional on target availability and engineering feasibility: temporal regression may be simpler to validate than candidate assessment. Do not treat both heads as mandatory prerequisites. Temporal targets use normalized boundaries, with Smooth L1/L1 or tIoU and explicit censoring; preserve queried-event identity. Entity pointers need variable candidate sets and unknown/none options. Closed candidate heads cannot discover arbitrary missing events; keep the LM head for open vocabulary discovery and synthesis.

Initial M2 loss = LM token loss + lambda_v times masked assessment cross-entropy + lambda_t times masked temporal regression loss, enabling only the heads under study. Normalize each loss over its valid supervised examples/candidates; if none are valid, omit that term. With normalized endpoints s/T and e/T, an L1 temporal loss measures magnitude of endpoint error directly. Parameterize or constrain endpoints to satisfy 0 <= start <= end <= 1; distinguish clipped/censored boundaries from observed endpoints. GradNorm is a later option if fixed weighting yields task imbalance, not an initial requirement. Declare normalization, weights and missing-label masks; evaluate gradient competition and head disagreement. Heads add few parameters relative to the backbone but require custom forward, collator, losses and checkpoint handling. Visual prefill costs remain; only constrained predictions can avoid autoregressive generation. Heads and LM use the shared representation in the same invocation, not a second call conditioned on head outputs. Code combines outputs using declared conflict rules.

### M2 variants: auxiliary supervision versus deployment use

| Variant | Training | Inference | Question |
|---|---|---|---|
| M1 | Generative SFT | Native LM head | Does ordinary multitask adaptation help? |
| M2a | LM + one or more auxiliary losses | LM only; ignore auxiliary output | Does extra supervision improve generative representation? |
| M2b | Same M2 checkpoint | LM + relevant head outputs | Does direct head prediction improve quality or efficiency? |
| M2c | Specialized interleaved decoding | Task-specific output pathways | Later option inspired by TRACE/TimeExpert; greater complexity |

M2a and M2b should reuse the same checkpoint and matched evaluation inputs, rather than require separate training. A training-only auxiliary head can be omitted from deployment, as motivated by TimeRefine; this does not establish that our auxiliary loss will improve generation. M2b can save decoding for tasks that use the discriminative output instead of text, but not if all tokens are still generated. M2c is deferred. For a candidate marker, place all information it needs before its causal position; check that no target answer tokens leak into that representation. For temporal query heads, distinguish an existing candidate from a novel-event query. Preserve head/LM conflicts with explicit precedence or abstention rules. Verify Transformers hidden-state access and PEFT saving of trainable head modules (e.g. modules_to_save), exact checkpoint and library compatibility, and L4 training memory empirically.

M1 is the reference for M2. Use identical training examples, inputs, checkpoint, splits and comparable optimization budget; both receive assessment targets, M2 additionally receives direct classification supervision. Compare quality, generation length, latency and memory. Design M2 alongside M1, but verify the supervised baseline first; neither is implemented yet. Include M2a vs M2b inference comparison and per-task metrics. Standard M1 and M2 must share target information; if auxiliary labels provide extra supervision unavailable to M1, describe that as a separate factor.

## 9. Data and evaluation

Preserve FineBio official 161/30/35 train/validation/test recordings. Train and demonstrations use train; development uses validation; untouched test for frozen final assessment. Group recordings/participants; prevent overlapping source frames across split-derived data. The source-data inventory is complete at the coverage level and all five training-split specialist outputs have now been generated and archived (sections 9.1, 9.10). Validation outputs cannot train Qwen. Existing temporal predictions cover complete recordings and need not be rerun for changes in window length, prompting or formatting. Existing spatial predictions cover only annotated JPEGs; the v2.8 video-frame DETR pilot addresses this gap, with a later train/validation cache conditional on pilot findings and approval (section 9.13). Defer test inference until final held-out evaluation. Pretrained specialist exposure to train recordings may yield cleaner training candidates; disclose distribution shift, defer out-of-fold inference and systematic error propagation analysis. Do not replace real predictions with oracle ground truth.

Version manifests for frame IDs, timestamps, crops, protocol source/version, history provenance, task prompts, native records and supervision. Verify Qwen3-VL processor handling of native video versus individually timestamped images, especially irregular sampling and actual elapsed time. Do not assume ordered images carry physical timestamps. Keep exact source times, frame indices and processor metadata; if the native video pathway assumes uniform FPS, use an explicitly verified timestamp mechanism or retain individually timestamped images. This is a collator correctness check, not another frozen-model screening requirement. Preserve original annotations and independently version visual corrections. Mask unavailable supervision, do not invent visual evidence from annotation timestamps. Declare task mixture, sample counts, resolution, token budget, adapter rank/targets, optimizer, learning rate, batch/accumulation, epochs, seed, precision and GPU budget before execution.

Broader fixed validation sample with multiple recordings, procedures, small objects, occlusion, concurrency, ambiguity and non-anchor windows. Earlier 24-clip proposal is provisional. Existing two clips remain diagnostic. Baselines: CV-only log, frozen 4B video-only, frozen matched CV-assisted 4B; trained M1 with/without guidance and procedure, M2 matched, later selective-vs-uniform and bypass comparisons. Keep 8B as reference where useful.

Separate scene semantics, object/role correctness, event precision/recall/F1, temporal boundaries/IoU, step association, unsupported claims, uncertainty, evidence references, schema validity and cost. Declare semantic matching rules before scoring. Native benchmark metrics are separate. Measure full pixel-to-log cost including specialist inference, preprocessing, visual/generation tokens, call counts, memory and latency. Audit bypass errors and missing-event recall before efficiency claims. External LabOS/LSV and LabProc remain in scope after data/license/task compatibility review. Streaming needs causal replay and emission latency, not offline throughput alone.

### 9.1 Source-data inventory and specialist prediction readiness

Source: November 28 Columbia Drive inventory and readback checks documented in the "11/28 V2 continue" conversation (pp. 37–46, 54–71 of the exported transcript). Coverage was checked from file listings, recording IDs, selected contents and manifests; this is not a full byte-integrity, tensor-compatibility or video-decoding audit.

| Asset | Verified coverage / status |
|---|---|
| FPV train / validation / test MP4 | 161/161 (30.60 GB), 30/30 (6.57 GB), 35/35 (6.17 GB); 226 total, approximately 43.35 GB |
| Atomic annotations and prepared procedural labels | 226 recordings each; all 161 train recordings |
| Atomic and procedural I3D collections | 226 NPY each, 452 files total (~16.06 GB); exact recording-ID coverage |
| FPV spatial train images | 950/950 annotated filenames present, across 144 train recordings; 17 train recordings lack spatial anchors |
| FPV spatial train annotations | 34,226 boxes, 35 categories, 915 left/right triplets (323 left, 572 right) |
| Specialist checkpoints | Required checkpoints located; verify exact config and environment before inference |
| Independent protocol definitions | 7/7, prepared and verified as described below |
| Train specialist predictions | Complete: all five frozen models, 3,172/3,172 valid archived records; see section 9.10 |

Recording IDs match across all 226 FPV videos, temporal annotations and both feature collections. The spatial training-image filename lists from Drive and COCO annotation data matched computed checksums; this was a filename-set check, not image-file integrity verification. Use official train-only annotations, not trainval. Sparse spatial annotations cannot establish continuous hand-object supervision or tracks. Available checkpoint files: `mstcn.model`, `actionformer.pth.tar`, `dino.pth`, `deformable-detr.pth`, `dino_checkpoint_e30.pth`, `handobj_checkpoint_e5.pth`, `asformer.model` (ASFormer available but not an initial required specialist). Existing notebooks: `FineBio_MS_TCN2_P05_02_02_Colab.ipynb`, `FineBio_ActionFormer_P05_02_02_Colab.ipynb`, `FineBio_Spatial_Three_Models_Colab.ipynb`, `FineBio_CV_Qwen_Spatial_Ablation_Pilot.ipynb`.

The prior spatial manifest confirms all 183 official FPV validation images were processed by the three spatial specialists with no invalid outputs and no oracle reference annotations as prediction inputs; native relationship mAP was not reproduced. Training predictions were the main missing derived input in v2.5; the following scope has since been completed (section 9.10):

| Specialist | Train inference scope | Existing validation scope |
|---|---:|---:|
| MS-TCN++ | 161 recordings using cached features | 30 recordings |
| ActionFormer | 161 recordings using cached features | 30 recordings |
| DINO | 950 annotated FPV images | 183 images |
| Deformable DETR | 950 annotated FPV images | 183 images |
| Modified DINO | 950 annotated FPV images | 183 images |

Total completed for the original scope: 322 recording-level temporal results and 2,850 image-level spatial results. Preserve model configs, native predictions, scores, coordinate/time conventions and split membership. The v2.8 sampled-video DETR extension is a separate scope (section 9.13), not a rerun of the completed JPEG audit or new I3D extraction. T2/T3 data construction need not wait for full train specialist predictions once their synchronization and supervision contracts are ready. T5/T10/T6 depend on actual candidates for their intended guided conditions.

### 9.2 Independent protocol preparation and alignment

Completed: transcribed FineBio supplement Tables 3–6 (PDF pp. 5–8) with unique ordered step-instance IDs and source provenance, retaining repeated operations as separate instances. Saved and verified ten files under Columbia Drive `FineBio_data/protocol/`: `finebio_protocols_v1.json` (canonical master), `finebio_protocols_v1.txt`, `protocol_01.json` through `protocol_07.json`, and original `11263_2025_2523_MOESM1_ESM.pdf`. The seven individual JSONs are derived from the master, include its SHA-256 and were validated against it; do not maintain independent divergent copies. Serialize only the relevant protocol into compact numbered text for Qwen. Minor transcription normalization is documented; no inferred atomic operations added.

| Protocol ID | Published protocol | Step instances |
|---|---|---:|
| 01 | Lysis and recovery of cultured cells (1) | 9 |
| 02 | Lysis and recovery of cultured cells (2) | 12 |
| 03 | DNA extraction with magnetic beads (1) | 25 |
| 04 | DNA extraction with magnetic beads (2) | 31 |
| 05 | Polymerase chain reaction | 10 |
| 06 | DNA extraction with spin columns (1) | 17 |
| 07 | DNA extraction with spin columns (2) | 20 |
| Total | Seven variants | 124 |

Official [FineBio repository](https://github.com/aistairc/FineBio) confirms `P<participant_id>_<protocol_id>_<take_id>`, e.g. P05_02_02 maps to protocol_02. All seven protocol IDs occur in train. Completed: the separate [protocol_step_mapping.json](https://drive.google.com/file/d/1WQMjXkv5yzyUsu1B8J42XOwRKqsc_MP-/view) is saved under `FineBio_data/protocol/` (schema `finebio_protocol_step_mapping_v1.0`, 89,609 bytes, SHA-256 `d746ea0c02f22575d8f5ee97e32f677e11e4b9b9b4253fd14f900c3559f92953`). It maps all 124 published step instances to the 32 native foreground classes (background excluded), retaining unique step IDs, full canonical wording, source table/page, native ID/label, run-group ID, ambiguity flags, source file IDs/checksums and representative validation records. The expected instance sequence remains independent of target execution; the native run projection collapses adjacent identical labels only for compatibility checks. Original protocol and annotation sources remain unchanged. Distinguish independent prescribed steps from variable atomic realizations. Supplement Table 1 (p. 3) lists three major and eight minor error cases; the named metadata inventory and split cross-check are complete (section 9.7). Counts differ across publication materials; excluded cases are not added to official splits.

#### 9.2.1 Mapping verification and granularity implications (v2.3)

The subsequent "Continue Project Context" report (pp. 1–6) records completion. Independent readback verification retrieved the actual Drive JSON, canonical master, consolidated vocabulary, native mapping.txt, official train manifest and 14 annotation files. The SHA-256 hashes of the master, vocabulary and manifest match the mapping's recorded provenance. All 124 canonical descriptions, ordered IDs and step numbers match; the native label/ID assignments agree with mapping.txt and the vocabulary, and all run-group projections and stored validation sequences were independently recomputed. All eight unique recordings belong to the 161-recording training manifest. No validation/test annotation files were needed.

| Protocol | Expected instances | Native class runs | Original task-row recording | Prepared frame-label recording |
|---|---:|---:|---|---|
| 01 | 9 | 9 | P26_01_01 | P23_01_01 |
| 02 | 12 | 12 | P23_02_01 | P23_02_01 |
| 03 | 25 | 24 | P23_03_01 | P23_03_01 |
| 04 | 31 | 30 | P23_04_01 | P23_04_01 |
| 05 | 10 | 10 | P23_05_01 | P23_05_01 |
| 06 | 17 | 17 | P27_06_01 | P27_06_01 |
| 07 | 20 | 20 | P27_07_01 | P27_07_01 |
| Total | 124 | 122 | 7/7 match | 7/7 match |

Original task rows were compared in order against the full expected instance class sequence. Prepared frame labels were run-length encoded before excluding background, then compared to the projected sequence. All 14 comparisons passed. This is one representative original and one prepared sequence per protocol (six overlapping recordings), not an exhaustive audit or independent statistical cross-validation; exact label agreement does not establish compliance, temporal alignment, visual correctness or recoverability. It is possible for observed same-class runs to split on background; projection is not a rigid alignment constraint.

**Lost instance boundaries.** Protocols 03/04 steps 2 and 3 are aspiration-phase and dispensing-phase pipetting, both native class 9 (`pipetting`), following class 8 (`add_magnetic_beads`). In P23_03_01 the original class-9 intervals are 13.265–18.08 s and 18.09–31.75 s; in P23_04_01 they are 11.11–17.50 s and 17.50–24.63 s. Direct readback confirmed both interval pairs and a single corresponding class-9 run in each prepared label sequence. MS-TCN++ class-only predictions cannot recover this internal distinction independently. Preserve both expected instance IDs in T10 and use original interval labels with visibility/temporal checks for finer supervision. One predicted run does not prove both occurred; a merged run does not prove omission either. Keep expected-instance matching and native-class compatibility metrics separate.

**Semantic specificity and repetition.** Native `add_pbs` does not encode the 1 mL requirement; `place_in_magnetic_rack` does not encode the specified 1 s duration; `add_70pct_ethanol` maps to ethanol instructions in protocols 06/07 which do not themselves specify concentration; `dispense_spin_column` corresponds to discarding the column. Retain literal instructions and native labels as separate fields; label agreement cannot verify volume, concentration, duration or other parameters. The explicit published table instances contain one versus two PBS wash cycles (01/02), one versus two ethanol wash cycles (03/04), and two versus three washing-buffer additions (06/07). These are table-derived counts, not a claim about every centrifugation event or the supplement's narrative summary (which describes two versus three PBS washes and two versus three centrifugation operations). Preserve the discrepancy, use canonical table instances for expected sequences, and do not infer missing steps. Repeated operations require instance-level association and execution history, not class presence alone.

No mapping corrections were required. Error-case metadata inventory is subsequently complete (section 9.7); synchronization is partial (section 9.6) and preliminary recording/protocol distributions are complete (section 9.8); observed procedural-step distributions remain pending for data construction. No model execution or source-data edits performed during verification.

### 9.3 Native vocabularies, role semantics and label validity

Core vocabulary audit complete (transcript pp. 63–71). Consolidated machine-readable [FineBio vocabulary reference](https://drive.google.com/file/d/1i0gWYu2iy1I5kxBZYzOgIcXeD_1ka6S6/view) saved under `FineBio_data/annotations/` and verified by Drive readback. Contains full dictionaries, object crosswalks, fused decomposition, native model-head/annotation semantics, frequencies, anomalies, source URLs, Git blob IDs and SHA-256 checksums. Reconstructed fused dictionary matched its original Git blob SHA; aggregated component counts matched independently computed frequencies.

| Native namespace | Classes | IDs |
|---|---:|---|
| MS-TCN++ steps | 32 + background | 0–32 |
| ActionFormer verb | 10 | 0–9 |
| ActionFormer object | 35 + none | 0–35 |
| ActionFormer fused operation | 244 | 0–243 |
| COCO spatial object | 35 | 1–35 |

Map by source namespace and label, never integer alone (e.g. micro_tube ActionFormer 16 vs COCO 17). Preserve native identifiers; verify runtime-specific detector ID offsets. Released dictionary has 244 fused classes despite supplement reporting 224; retain discrepancy and use release for native parsing. Atomic labels represent hand-specific verb/manipulated/affected tuples; ActionFormer omits acting hand (section 5.1). Directly manipulated objects need not be tools; affected objects can be another hand, a rack, or none. Preserve compound categories such as tube_with_spin_column and 8_channel_tip. Spatial contact_state is physical contact; manipulated_left/right and affected_left/right encode roles in operations. Modified DINO hand_state describes manipulation, not necessarily physical contact. Explicit left/right triplets link annotations; preserve semantic and box validity independently.

| Audit finding | Required handling |
|---|---|
| 42 spatial triplets with affected label but no corresponding box reference | Preserve semantic label; mask unavailable localization |
| 425/915 triplets have all three linked boxes | Permit partial spatial grounding |
| 19,936 temporal operations with affected_object none | Valid semantic class, not missing data |
| Exact duplicate annotation P02_01_02 | Flag; retain original, version any correction |
| Interval extends beyond recording duration P18_05_02 | Verify timebase; flag for boundary review/censoring |
| Empty object-state list | No positive state annotation at that frame, not universal negative evidence |
| Missing contact field on non-hand object | Not applicable |
| Unmatched temporal candidate | May be unannotated, incorrect or not observable; no automatic rejection |
| Procedural background | Outside labeled step, not necessarily inactivity |

Available spatial triplet references matched image/category/manipulation-state labels; training temporal IDs matched native dictionaries. Preserve originals, use separate validity masks and avoid conflating none, unknown, unavailable, not applicable, unannotated and explicit negative.

### 9.4 Training annotation distributions and implications

From all 36,941 original hand-specific operations in the 161 official train recordings, using the released annotation bundle with recording IDs matching Drive and verb counts matching the independently prepared annotations_verb.json.

| Statistic | Value |
|---|---:|
| Mean / median / P90 duration | 0.90 / 0.73 / 1.62 s |
| Duration range | 0.05–17.19 s |
| Operations shorter than 1 s | 25,375 (68.7%) |
| Operations overlapping another | 17,473 (47.3%) |
| Right-hand operations | 67.9% |
| Fused classes with 0 / 1 / 2–4 / >=5 examples | 16 / 24 / 30 / 174 (of 244) |

Verb counts: put 6,536; take 6,357; press 4,616; release 4,390; insert 4,231; open 3,228; detach 3,134; close 3,126; eject 1,092; shake 231. Open and close occur more often with the left hand despite overall right-hand predominance. Frequent manipulated objects: yellow pipette 10,327; microtube 5,892; blue pipette 4,350; 8-channel pipette 2,330; red pipette 2,100; 8-tube stripes 1,700; tube with spin column 1,534. Spatial object-state label occurrences (not independent events): manipulated right 956, left 841; affected right 408, left 200.

Nine frames over six seconds imply about 0.75 s between samples under endpoint-inclusive uniform selection, approximately the median operation duration; this may miss brief transitions. Revisit sampling for T2/T3 and candidate neighborhoods, retaining the earlier condition as diagnostic baseline; no FPS or resolution has been approved. Preserve concurrent hypotheses and hand/object-role identity. Select examples across procedures, recordings, actors, common and rare classes, overlapping and isolated events, visible and ambiguous situations; record selection bias and retain representative evaluation. Compositional supervision may help rare operations, but this is a hypothesis. Report actor/verb/object attribute correctness and complete-event correctness separately; test against handedness priors to detect shortcut learning. Preliminary protocol/recording distributions are complete (section 9.8); actual annotated procedural step frequencies/durations remain to compute during data construction.

### 9.5 Shared data construction and remaining readiness checks

Use shared canonical reference/evidence records and derive task-specific examples instead of duplicating visual assets. Consider annotation-centered, uniform/random and CV-selected windows; declare sampling proportions and distinguish reference-guided selection during training from inference-available selection. T2 supports multiple interactions; T3 queried-event intervals and boundary masks; T5 initially consider complete corrected event lists while preserving candidate/revision metadata; T10 independent protocol context with empty or explicitly reference-derived history initially and predicted-history evaluation; T6 reliable matches/revisions with ambiguous unmatched candidates masked. These are working design considerations, not a finalized prompt/schema/loss configuration. Keep text, numerical and class targets reusable for M1/M2 with the same source IDs. Audit visibility and target completeness; annotation absence is not a negative label.

Synchronization conventions and metadata audit are complete; empirical coverage is partial (section 9.6). Defer the remaining raw-video headers/decoding, 940 anchor pixel matches and training atomic-feature NPY headers to data extraction rather than blocking other audits. Require per-example synchronization and validity before using precise temporal or cross-modal labels; standalone exact annotated JPEG supervision does not require MP4 correspondence. Runtime ID/coordinate and checkpoint/configuration compatibility remain pending.

Current readiness (not a claim of completed execution):
- [x] Inventory raw videos, official splits, temporal annotations and I3D features.
- [x] Inventory spatial train images/annotations, specialist checkpoints and existing inference notebooks.
- [x] Transcribe and verify seven independent protocols and individual files.
- [x] Confirm recording-to-protocol convention.
- [x] Audit native dictionaries, crosswalks, annotation semantics and atomic/spatial training statistics; save consolidated vocabulary.
- [x] Map protocol step instances to native procedural labels; independently verify the mapping and representative original/prepared annotation sequences.
- [x] Extract all 11 documented error cases and cross-check split assignments; retain recording-level metadata only.
- [ ] Temporal/spatial synchronization (PARTIAL): source conventions/metadata and representative checks complete; remaining video/anchor/NPY checks deferred to extraction. Runtime detector IDs and source integrity/compatibility remain open.
- [x] Compute preliminary recording/protocol distributions and expected step-instance counts; defer observed procedural step frequencies/durations to dataset construction.
- [x] Review existing specialist inference implementations, validation manifests and preliminary resource estimates (section 9.9).
- [x] Complete train-split frozen specialist inference and archive native outputs; reported receipt/checksum and identifier audit passed (section 9.10).
- [x] Agree Approach B (minimal preprocessing); defer complex fusion and additional specialist development (section 9.11).
- [x] Complete actionable diagnostic audit, correct modified-DINO vector interpretation and derive native relationship hypotheses; inspect complementarity, ActionFormer heads and sampled train/validation differences (section 9.12).
- [x] Select MS-TCN++, ActionFormer and Deformable DETR for initial Approach B. Defer both DINO variants and close specialist diagnostic phase; retain all native archives and diagnostic evidence.
- [x] Complete one-clip video-frame DETR/tracking smoke test and agree initial detector cache configuration: ~1067 x 800 at 8 FPS, retain low-score candidates; optional tracking provisionally BoT-SORT (sections 9.13.6–9.13.7).
- [x] Complete full seven-clip spatial pilot (5,040 detector prediction files, 126 tracking configurations) and sampled qualitative review of 42 scenes; reports support original-resolution 8 FPS DETR and recommend BoT-SORT at 8 FPS initially (section 9.13.6).
- [ ] Adapt runner for full recordings and generate/verify train and validation video detection caches and separate derived tracks under agreed settings; no new temporal inference, specialist retraining or further spatial pilot prerequisite. Full-recording cache completion not established.
- [ ] Define compact window-local evidence and dataset contracts for the selected three specialists, including optional predicted track IDs and unavailable spatial-evidence handling.
- [x] Agree six-family hybrid multitask scope, priorities and initial shared generative SFT (section 16.1).
- [ ] Agree shared records, per-family input/output and supervision, visual sampling, candidate matching, fixed validation references and training configuration; derive A–F examples covering T1–T10.

### 9.6 Temporal and spatial synchronization audit (partial; v2.4)

Source: `ChatGPT-Continue Project Context-20261129-0001.pdf` pp. 4–17. Saved [finebio_timebase_audit_v1.json](https://drive.google.com/file/d/1x6OvkWhu0G7MxdDqJG_giswyCrGJV7W7/view) in Columbia Drive `FineBio_data/annotations/` (schema `finebio_timebase_audit_v1.0`, 572,852 bytes, SHA-256 `7edceae0bfca53cd8c9efc5cb8bdf68993d6872854ceac65a5b7dbef625f3ce8`). Status `partial_empirical_verification_no_global_spatial_offset`. The artifact includes source IDs/checksums, per-recording records, anchor candidates and pixel MAEs, stored FFmpeg PTS checks, validation manifest consistency, exception records and limitations.

Independent verification for this revision retrieved both audit JSONs and the underlying prepared verb metadata, COCO training spatial annotations, alignment_report.csv and both temporal manifests. Verb/COCO and manifest snapshot hashes matched their recorded provenance. Recomputed the 161-recording metadata coverage, 950 anchor filenames/bounds, four alignment-report count discrepancies (29 excess labels), one prepared atomic out-of-bounds interval, and stored validation feature-rate consistency. The video decoding and pixel comparisons below were performed in the previous audit, not rerun in this revision; the stored results are reviewed evidence, not dataset-wide verification. No specialist inference or source edits.

| Check | Coverage/result | Evidence level |
|---|---|---|
| Training FPS | 161/161 report 30000/1001 | Prepared metadata |
| MP4 headers | 2/161 directly probed in prior audit | Sample only |
| Step I3D counts | 161/161 match reported frame counts | Prepared alignment report |
| Prepared step label counts | 157/161 match; four excess tails | Recomputed from alignment report |
| MS-TCN++ validation timebase | 30/30 consistent | Existing manifests |
| ActionFormer validation timebase | 30/30 consistent | Existing manifests |
| Spatial filename bounds | 950/950, 144 recordings | Metadata, both candidate conventions |
| Spatial pixel correspondence | 10/950, two recordings; 940 unresolved | Prior CPU comparison; no global origin |
| Train atomic I3D counts | 161 expected counts; actual NPY headers pending | Expected, not measured |

**Canonical conversion.** Preserve native indices, source timebase and conversion provenance. Use recording-relative seconds from decoded presentation timestamps (PTS) where available; for verified constant-rate, zero-start streams, zero-based frame i maps to i/f with f=30000/1001. P02_01_02: 3,438 frames, 114.714600 s; P22_01_02: 3,693 frames, 123.223100 s; both prior probes report this FPS and zero stream start. Nominal 30 FPS accumulates about 0.3 s error over five minutes, consequential for median 0.73 s atomic actions. Do not assume all streams are CFR or have zero start from metadata alone.

| Source | Feature convention | Conversion |
|---|---|---|
| Step I3D / MS-TCN++ | 2048 dimensions; centered 21-frame context, stride 1 | Feature run [a,b) to seconds [a/f,b/f); ~33.37 ms grid |
| Atomic I3D / ActionFormer | 2048 dimensions; 16-frame context, stride 4; center offset 8; native downsample rate 1 | u=tf/4−2; inverse t=(4u+8)/f; ~7.49 Hz, ~0.267 s center offset |
| Existing ActionFormer exports | Native inference already decodes intervals | start_s/end_s are seconds; do NOT apply center-offset conversion twice |

For all 30 stored validation comparisons, atomic count = ceil(step count/4); step-duration residual below 1 microsecond, atomic stride-duration residual approximately 0–0.1001 s (final partial stride, rounded manifests). These are representation/timebase checks, not measured boundary accuracy or full training feature verification. The prior notebook/configuration review supports the formulas; verify exact runtime/downsampling and NPY shapes when executing training inference.

**Spatial alignment is recording-specific.** In prior direct CPU checks, resized JPEG and neighboring decoded MP4 frames to 480×360, compared BGR pixel MAE, and cross-checked one anchor per recording using FFmpeg PTS/pixel comparisons. P02_01_02: all 4 anchors best at filename number n; P22_01_02: all 6 at n−1. Example P02_01_02_000402 -> frame 402, PTS 13.413400 s (alternative 13.380033 s); P22_01_02_000599 -> frame 598, PTS 19.953267 s (alternative 19.986633 s). No common zero-/one-based rule is justified; offsets beyond these samples are not excluded. The observed one-frame shift (~33.37 ms) can matter for exact spatial grounding/contact transitions. Use exact labeled JPEG with its own boxes/triplets; verify pixel correspondence before attaching those labels to decoded video frames. Store original filename number and verified decoded index separately; record unresolved/approximate status rather than assigning a false exact timestamp. Complete remaining 940 anchors in extraction, ideally alongside video decoding to minimize repeated transfers.

**Annotation tails.** Four records have excess prepared step labels at the final procedural class; the prior source-interval and label-tail inspection found original annotation endpoints beyond reported video duration. Counts independently reproduced from alignment_report.csv; duration differences recomputed from artifact endpoints and prepared metadata.

| Recording | Step feature count | Prepared label count | Excess | Source end overrun (s) |
|---|---:|---:|---:|---:|
| P14_03_01 | 6974 | 6980 | 6 | 0.231 |
| P18_05_02 | 8440 | 8445 | 5 | 0.185 |
| P18_06_01 | 6993 | 7007 | 14 | 0.494 |
| P31_02_01 | 5095 | 5099 | 4 | 0.157 |
| Total | | | 29 | |

Prepared verb metadata independently confirms exactly one training atomic event extending outside reported duration: P18_05_02, open, [280.7,281.8] s, duration 281.6146667 s (original annotation identifies right hand/centrifuge). Proposed derived support interval [max(0,s),min(D,e)), where D is verified duration, with nonpositive intervals excluded and explicit left/right censoring. Preserve original bounds. T3 endpoint regression must mask or use a censor-aware loss for unavailable endpoints, not treat the clipped time as the true end; never invent frames or silently rewrite originals. Do not discard whole recordings solely because of tail exceptions. The metadata-derived overrun is not direct MP4 evidence for these four recordings.

**Frame sampling contract.** Historical Qwen pilots recorded requested seek times, used approximate FFmpeg/OpenCV seeking and substituted exact annotated JPEG at the central position; actual decoded PTS were not guaranteed. Do not silently retrofit pilot timestamps. Proposed training frame metadata: recording_id, verified source_frame_index, source_pts, stream_time_base, absolute_time_s (recording-relative), clip_start_s, relative_time_s, requested_time_s, frame_source (MP4 decode / exact JPEG), synchronization_status, crop_xyxy_px and transform provenance. For irregular sampling preserve actual time separations and verify Qwen processor/collator support; do not assume ordered images encode elapsed seconds. Exact fields and implementation remain to agree.

**Remaining checks and gating.** Prior sequential decoding attempt timed out. Full raw-video/header/PTS checks (only 2/161 headers checked), 940 unresolved anchor matches, actual training atomic NPY headers, and per-example frame/time/coordinate compatibility remain pending. Complete these in the training/extraction environment, not via unnecessary whole-dataset transfers now. This is not a blocker for procedural distributions, specialist runtime review, or other metadata work; it is a validity gate for affected precise supervision and candidate joins. Do not promote PARTIAL to complete merely because the observed spatial shift is small.

### 9.7 Documented execution-error metadata (complete inventory; v2.4)

Saved [finebio_execution_errors_v1.json](https://drive.google.com/file/d/1XYgQCI6WfYK7l1HiapGk1o_XsYIWyj-W/view) in Columbia Drive `FineBio_data/annotations/` (schema `finebio_execution_errors_v1.0`, 7,900 bytes, SHA-256 `5494f84f14037f468f46c6e1ca9291ca266e4231f4fc823ca1a0642827fa7f5f`). Source: FineBio supplement Table 1, PDF p. 3; [saved source supplement](https://drive.google.com/file/d/1pdF8AtdE1lXRfkZ3KpEOz9CUNYqNEDg5/view), and uploaded report pp. 19–20. The prior audit checked official split lists pinned at commit `cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3`; this revision independently re-read the supplement table, checked all 11 named IDs/descriptions/severity and reproduced membership from prepared annotations_verb.json (matching source SHA-256). Three named cases are absent from the 226-recording prepared database. The supplement reports major cases retained in released data but excluded from evaluation; presence of those additional raw assets in our Drive is not established.

| Split | Named cases | Severity |
|---|---:|---|
| Training | 4 | Minor |
| Validation | 1 | Minor |
| Test | 3 | Minor |
| Excluded from official splits | 3 | Major |
| Total | 11 | 3 major, 8 minor |

| Recording | Split | Author-described issue (paraphrase) |
|---|---|---|
| P06_03_02 | Excluded | Sterile-water wash omitted, six steps |
| P11_06_01 | Excluded | Extra wash buffer, three redundant steps |
| P17_02_02 | Excluded | Extra PBS wash, six redundant steps |
| P03_03_02 | Test | Aspiration-phase pipetting absent |
| P03_04_02 | Test | Aspiration-phase pipetting absent |
| P07_04_01 | Train | Vortex omitted |
| P17_07_01 | Train | Dispense solution / spin-column transfer misordered |
| P18_02_01 | Train | Spindown omitted |
| P18_05_01 | Train | Final step missing from footage due to missing frames |
| P24_07_01 | Validation | Solution not dispensed after penultimate spindown |
| P28_06_02 | Test | Dispense solution / spin-column transfer misordered |

Publication discrepancy: the main paper footnote 2 reportedly gives four critical excluded and six minor retained, whereas the supplement names three major and eight minor; the independently read supplement explicitly gives 3/8. Use individually named table records, not inferred additional cases, and retain the discrepancy. Do not change official splits. Metadata inventory is complete, not a visually adjudicated deviation dataset. No independently verified timestamps. Unlisted recordings are unlabeled for errors, not certified negative examples.

**Interpretation caveat from verification:** P18_05_01 is missing visual evidence, not established operator noncompliance. The JSON retains the author-listed case with `error_type_derived: missing_video_evidence` and `execution_deviation_status: unresolved_due_to_missing_evidence` (confirmed in this revision); separate evidence unavailability from confirmed execution deviation in derived supervision; do not teach T10/T11 to infer a missing action from absent footage. Keep the original artifact unchanged. Train-only metadata may guide review or weak recording-level sampling, not supply oracle labels as model inputs; independently inspect evidence before assigning event-level error labels. Validation/test cases must remain in their original split, used only for permitted evaluation, with no target-conditioned training or threshold tuning on test. Excluded cases remain separate pending an explicitly approved use. Limited error coverage is not a blocker for ordinary T2/T3/T5/T6/T10 preparation. Following the subsequent discussion (Continue Project Context (2).pdf), defer dedicated deviation-detection supervision and additional error annotation work for initial M1/M2. Four named training cases, one of which is missing video evidence, with no precise error timestamps do not support a standalone deviation-learning objective. Retain metadata for future evaluation, review, and safeguards against treating expected instructions as observed execution; do not automatically exclude or relabel ordinary examples.

### 9.8 Preliminary procedural and recording distributions (v2.5)

Source: `Continue Project Context (3).pdf` p. 1. Independently recomputed from the prepared `annotations_verb.json` database (subset=training; recording ID protocol component) and the previously verified `protocol_step_mapping.json` (expected instance list length). All reported counts and rounded durations match. More precise minutes below are metadata-derived, not a fresh MP4-duration audit.

| Protocol | Training recordings | Video minutes | Expected step instances |
|---|---:|---:|---:|
| 01 | 33 | 90.24 | 297 |
| 02 | 32 | 96.98 | 384 |
| 03 | 17 | 73.38 | 425 |
| 04 | 18 | 85.38 | 558 |
| 05 | 33 | 147.61 | 330 |
| 06 | 14 | 60.74 | 238 |
| 07 | 14 | 63.80 | 280 |
| Total | 161 | 618.13 (10.30 h) | 2512 |

Expected instances = recordings per protocol × number of independent published steps in that protocol; they are NOT annotated executed steps, candidate counts, or native class runs. All seven protocols represented; 06/07 have fewer recordings than 01/02/05. Number of expected instances also varies with protocol length; naive clip/event-proportional sampling can overrepresent longer protocols and repeated operations. Consider coverage by protocol, recording and class without prescribing a sampling ratio yet. Compute actual observed procedural interval/class counts, durations, background coverage and execution-specific mismatches during dataset construction (using source annotations, not protocol multiplication). These do not block frozen specialist inference. Preliminary audit complete.

### 9.9 Specialist inference implementation review and readiness (v2.5)

Source: `Continue Project Context (3).pdf` pp. 1–2. Independently read the existing validation notebooks on Columbia Drive and both 30-recording temporal batch manifests. The notebooks confirm hardcoded validation or single-recording settings, existing raw exporters and modified DINO compatibility adaptation. The spatial notebook records completed files for 183/183 validation images per model. The DINO elapsed log is a resume run skipping all 183 images; no reliable fresh DINO or Deformable DETR full-run time was established.

| Specialist | Proposed train inputs | Prior measured basis | Extrapolated processing time |
|---|---:|---|---:|
| MS-TCN++ | 161 cached feature sequences | 135.8579 s summed elapsed over 30 validation recordings | 12.15 min |
| ActionFormer | 161 cached feature sequences | 249.7234 s summed total elapsed over 30 validation recordings | 22.34 min |
| DINO | 950 exact annotated JPEGs | Fresh run timing not established | Unknown |
| Deformable DETR | 950 exact annotated JPEGs | Fresh run timing not established | Unknown |
| Modified DINO | 950 exact annotated JPEGs | Hand-object worker 90.07 s for 180 pending validation images | ~7.9 min |

Estimates scale prior elapsed time by number of inputs and assume comparable hardware, configuration, feature lengths/image processing, I/O and throughput. They exclude environment setup; actual runtime, resource availability, GPU cost and total duration remain unknown. The ActionFormer manifest records 240,000 raw candidates across 30 recordings (8,000 each, 2,000 cap per head); unchanged settings imply up to 1,288,000 raw train candidates and approximately 0.928 GB decimal raw JSON storage (extrapolated from recorded raw_json_bytes), excluding other files. Preserve raw outputs and native postprocessing; do not equate raw candidates with unique valid events or pass all raw candidates directly to Qwen. No pruning policy or cost budget newly approved.

Notebook sources: [MS-TCN++](https://drive.google.com/file/d/1iwEjsxghd-oCQLAY4QzD4xxr-8ceRJnj/view), [ActionFormer](https://drive.google.com/file/d/19rj9Mvc-j9QmcYQzIkbXVgSEAbAWsP3b/view), [three spatial models](https://drive.google.com/file/d/1tHEGN3uztz64-O0pWtC325HoNWjgfIpk/view); [MS validation manifest](https://drive.google.com/file/d/1guS6qVKbEdmuzRyesKzlUCvcZqG_6hg_/view), [ActionFormer validation manifest](https://drive.google.com/file/d/1KTFIhECRjzbCXo5YeWm1uk9hbHgdKPZO/view).

Historical v2.5 implementation requirements (retained for reproducibility; training-split inference is now complete, see section 9.10): adapt existing notebooks to official train-only IDs and image lists; remove recording-specific assertions and validation paths/labels; keep checkpoint/config fingerprints, native labels/scores, raw output formats and postprocessing; create separate versioned train output directories; resume only matching configurations and verify complete valid outputs; validate actual feature shapes/headers/timebases and detector IDs/coordinates; retain the modified DINO PyTorch reference forward compatibility backend (numerical parity with original CUDA implementation unverified). Some resumable logic already exists in the spatial notebook, so extend or reuse rather than assume all code must be written anew. Verify train-split leakage safeguards: use metadata/IDs to select inputs but no target annotations, expected-step answers or error labels as specialist inputs.

**Historical v2.5 readiness assessment (superseded as a status report by section 9.10):** no remaining metadata-audit blocker to adapting the five frozen specialists with cached features and exact JPEGs. Actual runtime compatibility and data integrity require train-split preflight and smoke tests. Remaining video/anchor synchronization is deferred to extraction or verified on demand for affected joins; actual NPY headers are checked before consuming features. Do not require exhaustive pixel alignment before standalone JPEG inference. Scope remains 322 temporal recording results and 2,850 spatial image results; no specialist retraining or new I3D extraction planned initially. Prepare train-split notebooks and seek explicit execution approval before smoke test/full batch, then construct common records and T2/T3/T5/T10/T6 examples, validate T0, run bounded M1 T1 pilot and only then compare M2. T2/T3 may advance independently once their own source checks pass. No notebook changes, GPU runs, model training or new predictions performed in this verification.

### 9.10 Completed training-split specialist inference and prediction audit (v2.6)

Sources: the three subsequent November 29 conversation responses supplied as PDFs (`Continue Project Context(1).pdf`, 4 pp.; `Continue Project Context (1)(1).pdf`, 8 pp.; `Continue Project Context (2)(1).pdf`, 3 pp.), and the user's intervening explicit agreement with Approach B and opportunity-cost constraint. The first report independently inspected the five exported archives and matched receipt hashes and training identifiers. This roadmap revision records those reported results; it does not rerun the archive audit or specialist inference. [Archived prediction folder](https://drive.google.com/drive/u/3/folders/1RvCRr_9ymos_BohV7MjnpEbpVjPwLyOE). Run family: specialists_train_v3. Keep archived native outputs immutable; derive new representations separately.

| Specialist | Valid exported records | Receipt checksum mismatches | Archive size (reported MB) |
|---|---:|---:|---:|
| MS-TCN++ | 161/161 | 0 | 263.5 |
| ActionFormer | 161/161 | 0 | 38.2 |
| DINO | 950/950 | 0 | 12.2 |
| Deformable DETR | 950/950 | 0 | 4.2 |
| Modified DINO | 950/950 | 0 | 17.2 |
| Total | 3,172/3,172 | 0 | 335.4 |

All recording/image IDs match the official training manifest; each model has one consistent run fingerprint. MS-TCN++ archive includes frame-level score arrays. No further transfer or GPU inference required for this audit; prior recommendation was to stop the VM once exports were backed up/verified (actual VM state is not asserted). These archive sizes are compressed/exported sizes, not directly comparable to v2.5's extrapolated uncompressed JSON storage estimate.

**Procedural-context compatibility.** Comparing foreground MS-TCN++ predicted native step sequences to independently transcribed expected native class runs, 156/161 recordings (96.9%) agree exactly; aggregate edit distance 6; 2,473 predicted foreground segments versus 2,477 expected class runs. Median segment native score 0.9803. This supports using the model as preliminary procedural context, but does not establish instance-level execution, correct boundaries, detection of deviations, or score calibration. Agreement with the expected sequence is not agreement with visually verified execution.

**ActionFormer verb-head annotation agreement.** 36,941 original training atomic action annotations; exact verb agreement, temporal IoU >= 0.5, score-ordered one-to-one matching. This comparison is annotation agreement for a hand-agnostic verb head, not hand-specific or full tuple accuracy.

| Minimum native score | Retained candidates | Annotation precision | Annotation recall |
|---|---:|---:|---:|
| None | 321,738 | 10.9% | 95.1% |
| 0.1 | 167,592 | 20.5% | 93.0% |
| 0.2 | 79,195 | 41.2% | 88.4% |
| 0.3 | 46,290 | 66.9% | 83.8% |
| 0.5 | 24,823 | 94.3% | 63.4% |
| 0.7 | 10,908 | 99.2% | 29.3% |

At 0.5, eject annotation recall is 98.6%, press 34.3%, release 31.6%. A universal 0.5 threshold would remove useful evidence disproportionately. These are diagnostic thresholds, NOT adopted input selection rules. Consider compact window-local retrieval and alternative hypotheses; test selection/context budget downstream rather than exhaustive upstream threshold tuning. A native score is not a calibrated probability, and scores across different models/heads need not be comparable.

**Spatial box annotation agreement.** All 34,226 COCO training boxes over 950 annotated JPEGs; exact class, spatial IoU >= 0.5, one-to-one matching.

| Model | Minimum native score | Candidates | Annotation precision | Annotation recall |
|---|---:|---:|---:|---:|
| DINO | All | 285,000 | 11.2% | 93.6% |
| DINO | 0.3 | 35,202 | 87.8% | 90.3% |
| DINO | 0.5 | 32,461 | 91.7% | 86.9% |
| Deformable DETR | All | 95,000 | 33.3% | 92.3% |
| Deformable DETR | 0.3 | 35,131 | 88.2% | 90.6% |
| Deformable DETR | 0.5 | 33,299 | 91.2% | 88.7% |
| Modified DINO | All | 59,755 | 52.0% | 90.8% |
| Modified DINO | 0.3 | 33,962 | 85.6% | 84.9% |
| Modified DINO | 0.5 | 27,166 | 91.5% | 72.6% |

Among DINO detections >= 0.5, 98.2% have a Deformable DETR match, 81.7% a modified DINO match (same image/class, IoU >= 0.5, both scores >= 0.5). This is directional prediction agreement, not accuracy or complementary GT recovery. DINO/Deformable DETR largely overlap in this diagnostic. At v2.6 no initial detector choice had been established; v2.7 selects Deformable DETR after the completed complementarity and relationship checks (section 9.12). Modified DINO was intended to provide interactions, not merely boxes, but that intended benefit is not established for the evaluated run. Preserve all three archives; optional future downstream ablations can compare individual and combined detectors, including the previously proposed modified DINO alone, modified DINO + DINO, modified DINO + Deformable DETR, and all three. Do not require these comparisons initially; DETR alone is now the spatial baseline.

**Prediction integrity and technical exceptions.**

| Issue | Reported count | Initial handling |
|---|---:|---|
| ActionFormer degenerate intervals | 918 / 1,288,000 (~0.071%) | Preserve originals; exclude nonpositive-duration intervals from usable temporal evidence/supervision; no further investigation needed initially |
| Modified DINO out-of-image boxes | 3,285 | Preserve native coordinates; clip derived visualization/ROI coordinates |
| Zero-area spatial predictions | 0 | No correction indicated |
| Scores outside [0,1] | 0 | No correction indicated |
| Archive checksum mismatches | 0 | No correction indicated |

Example: P10_07_01 affected-head none at start=end=307.6406555 s, score 0.15385, consistent with clipping to a recording boundary. This is a technical invalidity, not a reason to retrain ActionFormer.

**Corrected modified-DINO export semantics (implementation-critical).** The archived 12 numeric fields are `x1,y1,x2,y2,score,hand_state,magnitude,unit_dx,unit_dy,manipulated_state,affecting_state,affected_state`; class stored separately. Earlier wrapper metadata incorrectly names the three vector columns `dx,dy,magnitude`. The numeric arrays were exported intact according to the subsequent source-code review. Interpret positional columns according to the native code, not the erroneous header; the four state values in these exports are already binary, not probabilities. Native magnitude is scaled by 1/1000; use FineBio's actual scale convention and coordinate transforms, not a guessed inverse or direction. FineBio's existing `util/vis_utils.py` associates predicted hand-to-object destinations with eligible manipulated object centers and analogously manipulated-to-affected objects. The wrapper exported before association. Recover native predicted links using the existing algorithm, verifying the offset interpretation and coordinate scaling on a small sample; keep source IDs/scores and original arrays. Do not present these links as verified triplets. No GPU rerun or new relationship architecture is needed merely to correct metadata. Relationship correctness sanity check was open at v2.6 and has now been completed (section 9.12). The native decoder and scale-adjusted diagnostic both failed to recover complete annotated triplets; decoded links and modified DINO are deferred from the initial Qwen input. Preserve this technical description for future investigation.

All annotation agreement above is in-sample: the released specialists were trained on the same split. It is not an independent generalization result, nor a full estimate of visual correctness. Unmatched predictions need not be false, given incomplete annotations; annotation precision/recall and agreement are explicitly named as such. No new threshold, model choice, supervision target or additional experiment is authorized merely by recording these results.

### 9.11 Agreed initial Approach B: minimal preprocessing and bounded upstream auditing (v2.6)

The most recent supplied discussion supersedes v2.1–v2.5 wording that treated extensive temporal grouping, cross-model box association or discrepancy-driven selection as immediate prerequisites. Preserve these as later research options, not mandatory initial implementation. The core research objective remains learning whether a task-adapted Qwen can use imperfect existing CV predictions, visual evidence and independent procedural knowledge to improve actual execution reconstruction. It is not independently improving each specialist or maximizing its benchmark score.

| Approach | Description | Current status |
|---|---|---|
| A | Raw window-local predictions with sampled frames; Qwen handles numerical arrays, matching and semantics | Possible comparison baseline |
| B | Basic validity checks, compact serialization, relevant-window retrieval from MS-TCN++, ActionFormer and Deformable DETR; Qwen learns semantic interpretation, verification and combination | **Agreed initial approach** (v2.7 excludes modified-DINO links; native association retained as a future option) |
| C | Additional pre-association/grouping of overlapping temporal and spatial predictions into event hypotheses | Deferred optional experiment; premature merging can destroy concurrent or rapid sequential actions |

For B: use ordinary uniform video-frame sampling initially (exact clip length, frame count, resolution and token budget remain to agree); pass relevant MS-TCN++ segment labels and native scores (full framewise scores archived, not required in initial prompt); ActionFormer window-local predictions with explicit head, interval, native label and score (fused-operation head primary, separate heads optional); Deformable DETR object hypotheses linked to actual frame evidence (no modified-DINO relationship hypotheses initially); expected protocol and prior history only as appropriate to the task. Preserve recording-relative and clip-relative timestamps, source-specific laterality availability, original labels, and native provenance. Omit checkpoint hashes and software-version strings from the model-facing compact serialization, not from underlying data. Do not fuse scores or turn overlap into semantic identity. No requirement for cross-head grouping, duplicate cross-model association or graph generation. If retaining multiple object detectors, box association is an optional efficiency intervention only if justified, not mandatory. Qwen should learn to distinguish correct and incorrect evidence and recover missing events from video, not merely repeat CV predictions or protocol expectations. Do not discard valid low-scoring evidence without a context-budget rationale; no fixed threshold has been selected. Uniform sampling provides initial discovery coverage, though its adequacy remains to evaluate. No mandate to implement later routing/bypass before training.

**Opportunity-cost constraint explicitly agreed by the user (v2.6):** approximately 20 minutes total for the then-remaining diagnostic audits, not 20 minutes per model. The audit is now closed; the recorded overrun is disclosed in section 9.12. The constraint remains a principle for any future diagnostic work. Resolve implementation errors and inexpensive findings that could change initial inputs, supervision, or resource needs. Anything materially exceeding this budget or revealing a deeper issue requires explicit justification of the downstream decision it would change and the feasible intervention. Do not reopen broad specialist benchmarking or delay Qwen training to characterize errors Qwen is intended to correct.

| Remaining check | Decision and rationale |
|---|---|
| Modified DINO native relationship association | Completed diagnostic; recovered links archived; not required for initial Qwen following v2.7 selection |
| Modified DINO relationship accuracy | Completed; state/relationship weakness identified, further debugging deferred (section 9.12) |
| ActionFormer fused versus separate head agreement | Completed sampled check; fused head primary, individual heads optional |
| DINO versus Deformable DETR complementarity | Completed train box-union check; DETR selected, DINO deferred; downstream ablation remains decisive |
| Training versus validation prediction quality | Completed sampled ActionFormer comparison; full spatial comparison deferred |
| MS-TCN++ detailed boundary accuracy | Defer; previous validation sufficient for provisional context, retain synchronization validity checks |
| Cross-head temporal grouping, detailed calibration, class-specific error characterization, complex fusion | Skip for B / defer until downstream evidence warrants |
| Specialist retraining, additional specialist inference, out-of-fold specialist prediction generation | Not required or recommended now |

The v2.6 response defined the bounded audit plan; its completed results are now documented in section 9.12. **Largest methodological concern:** same-split specialist predictions used as Qwen train inputs may be cleaner than predictions on unseen validation/test recordings, encouraging uncritical reliance. The sampled ActionFormer comparison supports this concern but cannot isolate overfitting. The earlier proposal retained video-only training/evaluation conditions; the latest agreement (section 16.2) starts with video + CV + protocol and no deliberate dropout. Reduced-input evaluation remains a diagnostic option; compare matched dropout-training runs only if excessive reliance is observed. Artificial prediction-error injection is deferred until an initial baseline justifies it, superseding the earlier proposal. No augmentation distribution or training run is newly approved. Preserve actual predictions, do not use validation/test inputs or reference substitutions for Qwen training. No costly out-of-fold specialist retraining initially.

**Revised immediate workflow (v2.7):** the specialist diagnostic checks are complete; agree model-facing input/target and missing-label contracts for the three selected specialists; construct small T2/T3/T5/T6/T10 pilot examples; inspect alignment, actual frame timing, tokenization, masks, loss and small-sample overfit (T0); train/evaluate M1 with matched video-only/CV-assisted comparisons as justified; use observed downstream failures to motivate targeted ablations and M2 auxiliary heads, retaining M2a/M2b distinction. Prioritize dataset design and training feasibility over further independent CV diagnostics. Keep broader procedural reasoning, verification, discovery, selective inspection, generalization and model development objectives. Remaining empirical synchronization remains a validity gate for affected precise joins, not a demand to complete exhaustive decoding before constructing unrelated examples.

### 9.12 Completed specialist diagnostic audit and initial model selection (v2.7)

Sources: the November 29 report `Continue Project Context (3)(1).pdf` (4 pp.), the supplied archive `labcv_specialist_diagnostic_audit_20261129(1).zip` (SHA-256 `4b48fe6e5b596d96f47719fb2c7d4abb57f297e79d515094b1ff75806c5c8d2a`), and the user's explicit subsequent decision. The archive contains `README.md`, exploratory `audit.py` and `relationships.py`, `temporal.json`, `spatial.json`, `relationships.json`, `validation_states.json`, and `native_links.jsonl`. FineBio pinned revision `cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3`. Documentation verification: archive CRC passed, all eight entries read or inspected; recomputed aggregate temporal metrics from the per-recording counts, inspected spatial coverage counts and relationship-state results, counted 950 distinct native link image records, 2,199 pairs and 63 triplets, and reproduced six-image validation state totals. This is verification of archived results and methodology, not re-execution of matching against all original prediction/annotation files. The ZIP and source PDFs are supplied conversation artifacts; no new repository or Drive artifact location is asserted.

#### 9.12.1 Spatial complementarity and selection

All 950 official train JPEGs, 34,226 annotated boxes and 2,006 distinct interaction-linked boxes (reference IDs in triplets with linked hand and manipulated object endpoints, affected endpoint included when linked). Match exact class and spatial IoU >= 0.5 by score-ordered one-to-one matching within each detector; evaluate union of matched annotation IDs across detectors, not a new fusion algorithm. Score threshold 0.3 is diagnostic, not an adopted model-facing threshold.

| Detector configuration | Matched boxes / 34,226 | Object recall | Matched linked boxes / 2,006 | Linked-object recall |
|---|---:|---:|---:|---:|
| Modified DINO | 29,064 | 84.9% | 1,576 | 78.6% |
| DINO | 30,907 | 90.3% | 1,809 | 90.2% |
| Deformable DETR | 30,992 | 90.6% | 1,833 | 91.4% |
| DINO + DETR | 31,564 | 92.2% | 1,875 | 93.5% |
| Modified + DINO | 31,429 | 91.8% | 1,829 | 91.2% |
| Modified + DETR | 31,509 | 92.1% | 1,855 | 92.5% |
| All three | 31,815 | 93.0% | 1,881 | 93.8% |

Regular DINO adds 306 matched boxes and 26 linked boxes to modified DINO + DETR; relative to DETR alone, regular DINO adds 572 boxes and 42 linked boxes. Conversely DETR recovers 657 boxes and 66 linked boxes missed by DINO. The gain is limited relative to the context/inference cost of using both. **Agreed initial choice: Deformable DETR alone** as general-purpose spatial detector. Preserve both DINO archives for potential downstream ablations; these in-sample box union measures do not establish improved Qwen performance, spatial relation accuracy, or generalization. No detector-fusion implementation is required.

#### 9.12.2 ActionFormer fused versus separate heads

Sampled seven official train recordings, one per protocol: P02_01_02, P06_02_01, P22_03_01, P02_04_01, P01_05_01, P26_06_01, P27_07_01 (1,722 annotated actions). Exact native head label, temporal IoU >= 0.5, score-ordered greedy one-to-one matching per head/recording; positive-duration predictions, original action rows with nonempty verb, reference end clipped to recording duration for this diagnostic. Fused target constructed from verb/manipulated/affected roles; no actor scoring because ActionFormer lacks laterality. Sampling was protocol-stratified based on availability, not random.

| Head | Precision @ score 0.2 | Recall @ 0.2 | Recall @ 0.3 |
|---|---:|---:|---:|
| Verb | 39.1% | 86.2% | 79.7% |
| Manipulated object | 42.8% | 82.4% | 75.5% |
| Affected object | 41.9% | 85.6% | 79.8% |
| Fused atomic operation | 33.7% | 85.7% | 77.9% |

At 0.2, fused head matches 1,475/1,722 annotations (4,380 candidates), all three separate heads independently match the corresponding fields for 1,305/1,722 (75.8%), and 194 annotations matched by the fused head are not recovered in the three-head intersection. Separate-head intersection is retrospective annotation coverage, not evidence that independently predicted fields can be assembled into a correctly localized operation. Fused operation here is the hand-agnostic native combination, not a fully hand-specific event. **Initial ActionFormer input: fused-operation head primary; individual heads archived and optional** for partial/ambiguous evidence and later ablation. Do not introduce cross-head temporal association or settle a universal threshold now.

#### 9.12.3 Modified DINO relationship decoding and failure analysis

The original association procedure was reproduced across all 950 train images using corrected vector column order (section 9.10). Native destination = bounding-box center + 1000 × magnitude × direction. FineBio's extension layer outputs direction norm approximately 0.1 (observed quantiles near 0.1); the native demo decoder does not compensate. Test a 10× displacement alternative (factor 10000) as a diagnostic, not a new approved decoder.

Reference relationships are deduplicated linked annotation IDs: 856 distinct pairs (873 pair rows before deduplication) and 425 fully linked triplets. Each predicted endpoint must match the reference class and spatial IoU >= 0.5; relationships matched greedily one-to-one by minimum endpoint detection score. Use direct relationship results in `relationships.json`, not the exploratory box-first matching in `spatial.json` (the latter yields a different pair-hit count). Decode the exported detections at their 0.1 export cutoff; tighter endpoint thresholds applied after association, not by re-decoding.

| Decode / minimum endpoint score | Predicted pairs | Correct pairs | Predicted triplets | Correct triplets |
|---|---:|---:|---:|---:|
| Native, 0.1 | 2,199 | 260 | 63 | 0 |
| Native, 0.3 | 597 | 94 | 2 | 0 |
| Native, 0.5 | 315 | 39 | 2 | 0 |
| Scale-adjusted, 0.1 | 2,199 | 256 | 104 | 0 |
| Scale-adjusted, 0.3 | 880 | 83 | 3 | 0 |
| Scale-adjusted, 0.5 | 576 | 27 | 3 | 0 |

Native pair recall 260/856 = 30.4%, annotation precision 260/2,199 = 11.8% at the export cutoff. Complete linked triplet recall 0/425 for both decoding variants. Scale adjustment alone does not recover the missing relationships.

| Binary state | Positive / evaluated detections | Fraction |
|---|---:|---:|
| Hand manipulating | 2,199/2,199 | 100% |
| Non-hand object manipulated | 57,556/57,556 | 100% |
| Non-hand object affecting | 11,635/57,556 | 20.2% |
| Non-hand object affected | 313/57,556 | 0.54% |

719/856 annotated pairs have both matching boxes and compatible state availability; 285/425 complete annotated triplets have all three matching boxes, but 0/425 simultaneously have all required predicted states. This state-availability diagnostic is an upper bound independent of association; it implicates state prediction as well as spatial localization/association. It does not isolate the cause. Six earlier validation exports from P24/P32, same checkpoint SHA-256 `e092e4ec76bef02e5c7b160e3d442f6846d5c6d2299231bd6792bbc8794b4af2` and pinned code revision, show 12/12 hands manipulating, 417/417 objects manipulated, 97/417 affecting and 0/417 affected. This confirms the issue occurs in prior exports, not only the new GCP run. It is not a representative validation relationship-accuracy estimate. A shared export, inference configuration, compatibility backend, released checkpoint or model-implementation issue remains possible; do not attribute the problem definitively to the architecture or learned weights.

All 950 native decoded hypothesis records are preserved in `native_links.jsonl`; endpoint [class,index] references the original per-class detection array, not an annotation ID or persistent object track. Preserve raw arrays and known metadata correction. **Agreed: defer modified DINO entirely from initial Qwen inputs.** This is a decision about the currently evaluated relationship predictions, not abandonment of relationship understanding. Qwen must still learn anatomical hand laterality, manipulated/affected roles, hand-object interactions, concurrent actions and grounded relationships from video, original temporal/spatial supervision and the available three-specialist evidence. Do not mask valid relationship targets simply because a specialist is absent. Future potential improvement explicitly retained: investigate the state/offset/export/configuration problem if justified by downstream failures; train/fine-tune a relationship-aware specialist (possibly modified DINO), or use a different hand-object/relationship model. Compare candidate quality, downstream correction and execution-log performance and full cost before adoption. No such debugging, retraining or replacement is authorized now.

#### 9.12.4 Sampled training versus validation prediction quality

Matched protocol subset (01,04,05,07): train P02_01_02, P02_04_01, P01_05_01, P27_07_01 (1,061 annotated actions); validation P05_01_01, P09_04_01, P24_05_01, P32_07_01 (931). Same head-level matching and score threshold 0.3.

| Head | Train hits / 1,061 (recall) | Validation hits / 931 (recall) | Difference (percentage points, validation minus train) |
|---|---:|---:|---:|
| Verb | 818 (77.1%) | 632 (67.9%) | -9.2 |
| Manipulated | 762 (71.8%) | 536 (57.6%) | -14.2 |
| Affected | 805 (75.9%) | 599 (64.3%) | -11.6 |
| Fused | 793 (74.7%) | 514 (55.2%) | -19.5 |

This is a small matched-protocol comparison across different participants/recordings, not controlled pairs or exhaustive split evaluation. The in-sample specialist train predictions appear cleaner on these examples; observed gaps cannot be attributed exclusively to overfitting or extrapolated to all recordings. The fused gap is especially relevant for Qwen evidence reliance. Assess whether Qwen can correct imperfect CV evidence. The earlier proposal to retain video-only training conditions is superseded by the full-evidence initial condition in section 16.2; reduced-input evaluation and random evidence withholding remain potential later diagnostics/interventions if excessive dependence emerges. Artificial error injection, out-of-fold retraining and full spatial train/validation audit are deferred before initial baseline. Exact augmentation, split-derived example counts and thresholds remain to agree.

#### 9.12.5 Agreed current configuration and audit closure

| Specialist | Initial status | Reason / input |
|---|---|---|
| MS-TCN++ | Retain, frozen | Preliminary native procedural segments and scores |
| ActionFormer | Retain, frozen | Fused atomic-operation hypotheses primary; individual heads optional; laterality unavailable |
| Deformable DETR | Retain, frozen | Frame-grounded object/hand labels, boxes and scores |
| DINO | Deferred, archive retained | Limited complementary object coverage |
| Modified DINO | Deferred, archive retained | Unreliable decoded relationship/state outputs in evaluated configuration; future train/fine-tune or replacement candidate |

User explicitly approved the three retained specialists. All five existing prediction archives remain usable for future comparisons. Approach B remains the initial representation strategy: relevant time-window predictions, validity filtering, compact source-specific serialization and uniform video sampling, with independent protocol context as appropriate. No extensive fusion, mandatory graph, adaptive sampling, or relationship-specialist input required initially. Spatial anchors are sparse and require verified frame correspondence for exact joins; absent detector evidence must not be treated as object absence. All five original T2/T3/T5/T6/T10 objectives remain within the current six-family scope (section 16.1); retain original role and actor labels and reference validity masks. No finalized example schema, frame schedule, threshold, task mixture or training settings yet.

The bounded diagnostic phase is **complete** for initial training. The audit exceeded the intended approximately 20-minute total budget, primarily due to file retrieval and investigation of modified DINO. Record this overrun and do not expand further diagnostics without a concrete actionable downstream rationale and approval. The archive README discloses an inadvertently retrieved test annotation P08_05_01.txt before split verification; it was excluded without parsing/scoring and no test evaluation was performed according to the report. Keep it excluded from development; verify membership before future retrieval. No new GPU inference, specialist retraining or source-prediction modification was performed in the diagnostic audit or this documentation update. Remaining exact synchronization/visibility and reference-validity checks still apply during extraction and dataset construction; they are not a reopened specialist benchmark.

Next (v2.7 status, updated by v2.8 section 9.13): discuss and agree concrete training examples (task inputs, outputs, evidence/target separation, windows, synchronization, compact serialization, supervision and validity masks, fixed validation references and small pilot composition). The new bounded spatial video-frame pilot can inform this design; it does not reopen the broad diagnostic phase. Construct T0/M1 data only after agreement, then validate training pipeline and compare video-only/CV-assisted conditions. Retain M2 auxiliary-head development and longer-term research objectives. Further investigation is driven by actual downstream failures, not a requirement to repair modified DINO or benchmark every specialist before Qwen training.

### 9.13 Sampled-video spatial detection and optional object tracking (v2.8–v2.9)

Sources: subsequent conversation responses supplied as six PDFs: `Continue Project Context(2).pdf` (coverage and training design), `Continue Project Context (1)(2).pdf` (sparse spatial coverage), `Continue Project Context (2)(2).pdf` (tracking discussion), `Continue Project Context (3)(2).pdf` (detector alternatives), `Continue Project Context (4).pdf` (optional tracker module), and `Continue Project Context (5).pdf` (resolution/rate pilot); user explicitly requests recording the extension to sampled video-frame DETR, optional tracking, and possible future DETR/YOLO comparison. The reports propose experiments, not completed pilot measurements. Retain the previous diagnostic closure and baseline specialist selection. This work package adds temporal spatial coverage and potential object-instance continuity rather than characterizing fixed specialists for its own sake.

#### 9.13.1 Existing coverage versus requested new evidence

| Specialist | Completed train | Completed validation | Test |
|---|---:|---:|---|
| MS-TCN++ | 161/161 recordings | 30/30 recordings | Not run |
| ActionFormer | 161/161 recordings | 30/30 recordings | Not run |
| DINO (deferred) | 950/950 annotated JPEGs | 183/183 annotated JPEGs | Not run |
| Deformable DETR | 950/950 annotated JPEGs | 183/183 annotated JPEGs | Not run |
| Modified DINO (deferred) | 950/950 annotated JPEGs | 183/183 annotated JPEGs | Not run |

The prior discussion reports confirming the train archives and validation outputs in Drive and not finding a test batch. Test consists of 35 official recordings; defer frozen test inference until final evaluation. No independent new Drive inventory in this revision.

The 950 train spatial anchors average about six per recording across all 161 train videos (144 recordings have anchors); many short action windows have no spatial prediction at all. Exact annotated JPEGs remain useful for direct spatial supervision and detector evaluation. They cannot be treated as dense video coverage. Running DETR on decoded sampled frames supplies hypotheses at arbitrary selected times and avoids limiting CV-assisted training to annotation-selected frames. Such predictions are not new ground-truth boxes or identity annotations. Preserve all original JPEG outputs and annotations.

Use cached temporal predictions for any window; changes in prompts, output format, tasks, clip lengths, saved-range thresholds and combinations of available predictions do not require fresh temporal inference. New spatial timestamps require new detector inference. Tracking can operate on cached ordered detections (and, where required, corresponding frames) without rerunning DETR. Qwen sampling and detector sampling can be independently specified, provided alignment and evidence provenance are retained.

#### 9.13.2 Optional multi-object tracking

Scientific question: does adding predicted object-instance continuity to the same DETR evidence improve Qwen's attribution of interactions and reconstruction of transfers among similar objects, and at what cost? Per-frame DETR boxes provide class and localization, not persistent identity. A tracker may provide approximate local IDs, trajectories and continuity across temporary missed detections. It does not itself establish hand-object relationships, object state, true physical identity, or actual liquid transfer.

| Tracker | Association | Camera motion compensation | Additional training |
|---|---|---|---|
| SORT | Motion and box overlap | No | None |
| ByteTrack | Motion/Kalman prediction, IoU, high- and low-score matching | No | None |
| BoT-SORT | Motion, overlap, optional appearance | Yes | None for initial no-appearance comparison |
| DeepSORT | Motion and learned appearance | Not explicit in base method | Optional domain-specific appearance adaptation |

Proposed comparison: ByteTrack versus BoT-SORT without appearance embeddings, with class-aware association. ByteTrack can consume existing DETR boxes/scores; no new detector or tracker neural training is necessary. BoT-SORT's camera-motion compensation is relevant to egocentric head motion and requires access to the relevant frame sequence or equivalent motion estimates, not boxes alone. Similar tubes, hand occlusion, rapid manipulations, viewpoint changes and sparse sampling can cause fragmentation, false associations or identity switches. Configure high/low score thresholds, matching thresholds and occlusion retention in time units consistent with sampling rate; record exact tracker/version/config. Retain low-score cached hypotheses within the native exporter limits, instead of imposing an irreversible high cutoff.

Keep tracking as a replaceable optional preprocessing module; compare (i) detection-only: classes, boxes, scores, timestamps and frame/source IDs; (ii) same detections plus predicted track IDs/optional trajectory information. Avoid changing the detector, window or sampled visual evidence when isolating the contribution of tracking. Retain unassociated detections and distinguish observed boxes from tracker extrapolations; track IDs are local hypotheses, not annotation IDs or globally persistent physical identities. Keep track outputs separate from raw detector exports. Use class/recording/run namespaces to avoid accidental identity conflation. No tracking prerequisite for T2/T3, nor requirement for tracking-enhanced T5/T6/T10 until the evidence design and downstream value justify it.

#### 9.13.3 Proposed bounded resolution and sampling-rate pilot

Prior DETR run configuration reported in the latest response: source frames 1920 x 1440, aspect-ratio-preserving resize limited to width 1333 and height 800, effective detector input approximately 1067 x 800; measured mean inference time on L4 82.4 ms/image in prior run. These are inherited receipt-based values, not measured video decoding/batched throughput.

| Detector resolution (W x H) | Relative pixels | Rationale |
|---|---:|---|
| ~1067 x 800 | 100% | Existing checkpoint evaluation configuration |
| 800 x 600 | 56% | Candidate speed/quality compromise |
| 640 x 480 | 36% | Candidate lower-cost setting; greater risk to small objects |

FineBio includes small pipette tips, lids and microtubes; reduced resolution may disproportionately harm these categories. Retain original-frame coordinates and resize/crop transforms. Detector resolution is independent of Qwen image resolution; no Qwen sampling schedule is fixed by this proposal.

Using the prior 82.4 ms/image latency and approximately 10.3 h of train video, the reported serial detector-only extrapolations are:

| Detection sampling rate | Approximate training frames | Estimated DETR inference |
|---|---:|---:|
| 2 FPS | 74,175 | 1.7 h |
| 4 FPS | 148,350 | 3.4 h |
| 8 FPS | 296,701 | 6.8 h |
| 30 FPS (nominal) | 1,112,627 | 25.5 h |

These are approximate counts and extrapolations, not a measured full video runtime. Actual frame counts depend on verified source duration/PTS and sampling policy; nominal 30 differs from 30000/1001. Exclude decoding, frame transfer, I/O, environment setup, tracking, serialization and batching improvements. Resolution-dependent speedup is unmeasured. Do not commit to full-split cost from these estimates alone.

**Original v2.8 pilot design (retained for provenance; smoke-test results in section 9.13.6):** approximately seven 30-second train clips, one per protocol, selected to cover rapid manipulation, small objects, camera motion, occlusion and visually similar objects. Run frozen DETR at 8 FPS at the three resolutions, cache native detections, and use time-aligned 4/2 FPS subsets for lower-rate experiments. Compare ByteTrack and BoT-SORT on the same cached detection subsets, alongside detection-only. Keep the run bounded and use actual measured end-to-end throughput, detector quality on relevant objects, missed detections, identity switches, fragmentation and brief manual inspection of annotated clips. Sparse FineBio spatial annotation does not provide dense object identity ground truth; this pilot is diagnostic, not a comprehensive MOT benchmark. Quantitative tracking accuracy claims require independently verified identity references. Preserve exact decoded frame IDs and PTS; avoid treating the anchor filename number as verified video correspondence.

Historical v2.8 starting candidate: existing frozen DETR, approximately 1067 x 800, 4 FPS, compare ByteTrack/BoT-SORT, cache native detections and store tracking separately. The subsequent smoke test and explicit user agreement supersede this provisional detector rate/resolution selection (sections 9.13.6–9.13.7). The older 2 FPS full-train/validation suggestion is also superseded. The pilot design remains useful for interpreting results; do not confuse proposed full-pilot settings with completed runs.

After the v2.9 agreement, prepare sampled-video DETR at the selected configuration for official train and validation recordings, cached per recording and configuration; runner adaptation, execution logistics and output verification remain separate work. No full-frame-rate rerun by default; no MS-TCN++/ActionFormer rerun; no new I3D extraction; no test inference until final evaluation. T2/T3 and other unaffected data-contract work can proceed in parallel. A tracking comparison should not expand into independent tracker optimization or block a detection-only Qwen baseline if its downstream benefit is weak.

#### 9.13.4 Optional future extension: DETR versus YOLO

DETR remains the current detector, with demonstrated FineBio box performance and no additional detector-training requirement. The earlier selection was based on sparse-image annotation agreement, not continuous video throughput or tracking performance. Faster YOLO variants may permit denser detection under the same compute budget, but their FineBio-specific small-object accuracy, temporal stability and downstream benefit remain untested. ByteTrack and BoT-SORT are detector-independent; adopting tracking does not require switching to YOLO.

Conditional future comparison: fine-tune a pretrained small/medium YOLO variant on the 950 official FineBio train JPEGs (34,226 boxes, 35 classes), convert COCO annotations with validated class/coordinate mapping, use the 183 official validation JPEGs for development, and keep test untouched. No training from scratch or YOLO version/variant selected. Compare on matched clips/frames and detector sampling rates, plus equal-compute settings if justified. Measure small-object/interaction-linked coverage, detection stability, identity consistency with the same tracker where feasible, latency/memory/full processing cost and downstream execution-log quality. A less accurate detector at a higher sampling rate could yield better trajectories; this is a hypothesis, not an established result.

If DETR is sufficiently fast and its tracks useful, retain it. If it is accurate but too expensive, consider YOLO. If both fail to preserve similar-object identity, investigate association/appearance only if downstream value warrants it. If tracking adds little to Qwen, defer detector optimization. Retain DINO and modified DINO archives and the deferred relationship-specialist improvements (section 9.12), without expanding the initial three-specialist architecture. YOLO evaluation/fine-tuning is optional future work, not an approved training run or current gate.

#### 9.13.5 Current status and next research decision

The existing sparse-image and temporal inference, original diagnostics, and three-specialist baseline decision remain complete. The sampled-video spatial pipeline pilot progressed from one-clip smoke test to the completed seven-clip numerical pilot and sampled visual review (section 9.13.6). Results support the agreed original-resolution 8 FPS detector cache and recommend BoT-SORT at 8 FPS initially, with camera-motion compensation enabled and appearance ReID disabled. The tracking module remains optional and its downstream value and exact model-facing serialization are untested. No further upstream pilot is recommended before Qwen training. Full-recording DETR cache preparation and training-design discussion can proceed independently. Preserve detection-only and video-only conditions and optional tracking as a separate intervention. Do not shrink the execution-log research objective or introduce a mandatory tracker, a new specialist training dependency, or a comprehensive upstream benchmark.

#### 9.13.6 Smoke-test and completed seven-clip pilot results (v2.9)

##### Initial one-clip smoke test (historical)

Source: supplied `Continue Project Context (7).pdf`, pp. 1–3. The prior analysis reports reading the uploaded pilot archives and inspecting sampled comparison-video frames. This revision transcribes the reported measurements; raw pilot archives were not supplied for independent reanalysis here.

| Output | Completed smoke test | Planned full pilot |
|---|---:|---:|
| 30-second clips | 1 (P02_01_02) | 7 |
| Frame-resolution detector prediction records | 720 | 5,040 |
| Tracking configurations | 18 | 126 |
| Comparison videos | 5 | 35 |

All three resolutions, 2/4/8 FPS tracking subsets and both trackers completed on this clip. The smoke test does not establish full-pilot completion.

| Detector resolution | Mean latency / image | Detections per frame (score >= 0.3) | Relative speed |
|---|---:|---:|---:|
| ~1067 x 800 | 68.35 ms | 34.20 | 1.00x |
| 800 x 600 | 45.87 ms | 33.95 | 1.49x |
| 640 x 480 | 38.96 ms | 34.20 | 1.75x |

Reducing resolution decreases latency but similar detection counts do not establish equivalent accuracy. Match lower-resolution predictions to original-resolution predictions by identical class, box IoU >= 0.5 and one-to-one matching:

| Class | 800 x 600 agreement | 640 x 480 agreement |
|---|---:|---:|
| All objects | 96.4% | 94.1% |
| Left hand | 98.7% | 96.6% |
| Right hand | 97.4% | 96.5% |
| Blue pipette | 89.3% | 87.3% |
| Blue pipette tip | 83.4% | 75.7% |
| Microtube | 97.3% | 93.7% |
| Cell culture plate | 100% | 100% |
| Cell culture plate lid | 9.1% | 13.6% |

Agreement is relative to original-resolution predictions, not ground truth; only 22 qualifying reference lid detections, so the lid result is especially uncertain. Small-object prediction changes motivate preserving native resolution, not a claim that native resolution is uniformly more accurate.

Tracking at original detector resolution (reported):

| FPS | Tracker | Unique IDs | Single-frame tracks | Mean visible duration | Tracking latency |
|---:|---|---:|---:|---:|---:|
| 2 | ByteTrack | 271 | 112 | 1.62 s | 17.0 ms |
| 2 | BoT-SORT | 290 | 94 | 2.25 s | 77.8 ms |
| 4 | ByteTrack | 439 | 126 | 1.43 s | 18.1 ms |
| 4 | BoT-SORT | 371 | 62 | 2.19 s | 69.2 ms |
| 8 | ByteTrack | 572 | 111 | 1.34 s | 18.7 ms |
| 8 | BoT-SORT | 404 | 51 | 2.30 s | 62.7 ms |

| Class at 8 FPS | ByteTrack IDs | BoT-SORT IDs | ByteTrack longest observed duration | BoT-SORT longest observed duration |
|---|---:|---:|---:|---:|
| Left hand | 10 | 8 | 9.25 s | 10.75 s |
| Right hand | 14 | 14 | 10.88 s | 11.00 s |
| Blue pipette | 20 | 14 | 4.75 s | 11.38 s |
| Blue pipette tip | 13 | 16 | 3.25 s | 2.88 s |
| Cell culture plate | 7 | 2 | 10.88 s | 16.50 s |

BoT-SORT produces longer mean visible durations and fewer single-frame tracks at all three rates, at approximately 3–5x tracking latency. This is consistent with usefulness of camera-motion compensation but does not isolate its causal contribution or establish correct associations. Both trackers fragment hands; dense overlapping rack boxes and fragmentation were observed in sampled comparison-video frames. Tracking evidence remains fallible; do not equate longer trajectories with verified identity, IDF1 or HOTA. Blue pipette tip results do not uniformly favor BoT-SORT. This is one protocol/one clip, not a representative tracking benchmark.

The earlier report tentatively favored 800 x 600 and unresolved 4–8 FPS; the user's later explicit configuration agreement below supersedes those preferences. The six remaining clips have since been completed and reviewed as reported below.

##### Full seven-clip pilot: completeness and provenance

Sources: `Branch · Continue Project Context.pdf` (pp. 1–4, aggregate numerical analysis and archive integrity checks) and `Branch · Continue Project Context (1).pdf` (pp. 1–3, subsequent qualitative review). Both reports read directly in this documentation update. The underlying numerical archive and review videos were not independently retrieved or reanalyzed here; the following are reported measurements/observations, not a new inference run or an independent verification of all raw records.

The prior analysis reports successful uploads to Columbia Drive (`lab-cv/spatial_tracking_pilot_full/`; selected review videos under `review_selected/`). Numerical archive 45.6 MB, review videos 374.9 MB, SHA-256 checksum file 199 bytes. Numerical archive checksum matched, and timestamps, sampling indices, detection hashes and tracker references to original detections were reported consistent.

| Output | Expected | Reported verified |
|---|---:|---:|
| Training clips | 7 | 7 |
| Unique sampled frames | 1,680 | 1,680 |
| Detector prediction files | 5,040 | 5,040 |
| Tracking configurations | 126 | 126 |
| Detector-to-tracker correspondence | 126 | 126 |

Seven 30-second clips, one per protocol; 240 sampled frames per clip at 8 FPS. Three detector resolutions yield 5,040 frame-resolution prediction records; three resolutions x three tracking sampling rates x two trackers x seven clips yield 126 tracker configurations. The initial numerical report could not retrieve the 374.9 MB review archive (stated retrieval limit 256 MiB); the subsequent report accessed all seven selected original-resolution, 8 FPS comparison videos and inspected six timestamps per clip (42 scenes). This resolves the earlier visual-review blocker without implying exhaustive inspection of all 35 planned review videos or every frame.

##### Full pilot: detector resolution and runtime

| Resolution | Mean detector latency/frame | Mean detections/frame |
|---|---:|---:|
| ~1067 x 800 | 69.18 ms | 35.60 |
| 800 x 600 | 46.11 ms | 35.43 |
| 640 x 480 | 38.52 ms | 35.84 |

All seven clips reproduce the earlier pattern: lower resolution reduces latency without greatly changing total detection count. Count similarity does not establish detection correspondence or correctness. The report compares 59,814 original-resolution detections with score >= 0.3 against corresponding lower-resolution predictions, requiring identical category and box IoU >= 0.5. The threshold and matching criterion are diagnostic, not approved training-input filtering. This is agreement with reference *predictions*, not independent annotated detection accuracy.

| Object category | Original-resolution reference detections | 800 x 600 agreement | 640 x 480 agreement |
|---|---:|---:|---:|
| All objects | 59,814 | 95.9% | 92.5% |
| Left hand | 1,658 | 98.4% | 97.0% |
| Right hand | 1,654 | 97.3% | 96.9% |
| Microtube | 19,590 | 96.7% | 90.3% |
| Yellow pipette | 1,421 | 91.1% | 83.3% |
| Blue pipette | 1,331 | 87.2% | 85.3% |
| Yellow tip | 564 | 72.3% | 62.1% |
| Blue tip | 329 | 81.2% | 73.9% |
| Red tip | 196 | 36.7% | 28.1% |

The source's p. 1 chart additionally depicts tube-strip agreement but provides no exact tabulated values; do not invent numerical values from the plotted bars. Results reinforce the concern about detail-sensitive small objects, especially pipette tips; they do not establish every original-resolution prediction is correct or that every disagreement is a lower-resolution error. Retaining the original checkpoint resolution is justified by the importance of these categories to laboratory manipulations and the reuse value of the cache. No evidence in this pilot warrants changing the earlier user-approved detector setting.

##### Full pilot: ByteTrack versus BoT-SORT and tracking sampling rate

Aggregated across all seven clips at original detector resolution:

| Tracking FPS | Tracker | Total IDs | Single-frame IDs | Mean visible duration | Active tracks/frame |
|---:|---|---:|---:|---:|---:|
| 2 | ByteTrack | 1,919 | 35.5% | 2.04 s | 18.7 |
| 2 | BoT-SORT | 1,641 | 23.6% | 3.45 s | 26.9 |
| 4 | ByteTrack | 2,664 | 21.5% | 1.90 s | 24.0 |
| 4 | BoT-SORT | 1,805 | 14.0% | 3.64 s | 31.3 |
| 8 | ByteTrack | 3,310 | 17.9% | 1.83 s | 28.9 |
| 8 | BoT-SORT | 1,818 | 8.9% | 3.90 s | 33.7 |

At 8 FPS BoT-SORT yields approximately 45% fewer distinct IDs, more active tracks per frame, roughly 2.13x mean visible duration and about half the single-frame ID fraction. This is consistent with improved continuity rather than merely dropping more detections, but does not establish identity correctness. A long track may incorrectly merge two physical objects. More active tracks may also include incorrect detections or associations. Metrics are descriptive, not IDF1/HOTA or identity-switch error rates. Compare rates using the time-aligned subsets of the same cached detector outputs; no separate full-rate detection experiment is needed to change tracking FPS.

| Category at 1067 x 800, 8 FPS | ByteTrack mean visible duration | BoT-SORT mean visible duration |
|---|---:|---:|
| Left hand | 3.92 s | 4.69 s |
| Right hand | 3.29 s | 3.35 s |
| Blue pipette | 2.07 s | 2.91 s |
| Yellow pipette | 1.94 s | 3.09 s |
| Red pipette | 2.29 s | 3.06 s |
| Microtube | 1.00 s | 2.91 s |
| Cell culture plate | 3.78 s | 7.81 s |
| Blue tip | 1.04 s | 0.95 s |
| Yellow tip | 1.53 s | 2.26 s |

BoT-SORT is especially promising for containers and instruments, but hands and small tips remain difficult; blue-tip duration is slightly worse. The pilot does not isolate the causal benefit of camera-motion compensation from other differences in the tracker implementations/configuration.

##### Full pilot: sampled qualitative identity review

The subsequent report compared DETR, ByteTrack and BoT-SORT side by side at original resolution and 8 FPS, cross-referencing the numeric outputs at six timestamps per clip:

| Recording | Reported visual findings |
|---|---|
| P02_01_02 | BoT-SORT maintains culture plate and pipette identities longer; both struggle with rapid hand movements. |
| P06_02_01 | Hands, pipettes and plates generally detected; tracking less consistent during large camera movements. |
| P22_03_01 | BoT-SORT maintains stationary equipment identities despite camera orientation changes. |
| P02_04_01 | Hand occlusion and movement toward centrifuge interrupt tracking. |
| P01_05_01 | Dense overlapping detections around PCR strips and tube racks make individual containers difficult to identify. |
| P26_06_01 | Both track major instruments reasonably well but repeatedly assign new hand IDs. |
| P27_07_01 | Both preserve centrifuge identity at sampled timestamps; BoT-SORT better maintains surrounding objects. |

Concrete sampled IDs, transcribed from the diagrams on pp. 1–2 of the qualitative report. IDs are tracker-local predictions, not ground-truth instance IDs, and numeric IDs across trackers do not establish correspondence.

| P02_01_02 culture plate | 2 s | 7 s | 12 s | 17 s | 22 s | 27 s | Distinct IDs in samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| ByteTrack | 365 | 589 | 589 | 1371 | 1631 | 1631 | 4 |
| BoT-SORT | 35 | 35 | 35 | 634 | 634 | 634 | 2 |

| P22_03_01 object / tracker | 10 s | 15 s | 20 s | 25 s | 30 s | 35 s | Distinct IDs in samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCR machine / ByteTrack | 37 | 148 | 148 | 148 | 148 | 532 | 3 |
| PCR machine / BoT-SORT | 37 | 37 | 37 | 37 | 37 | 37 | 1 |
| Pen / ByteTrack | 39 | 168 | 168 | 322 | 322 | 534 | 4 |
| Pen / BoT-SORT | 39 | 39 | 39 | 39 | 39 | 39 | 1 |

Timestamp labels are retained exactly as reported; the second example's 10–35 s span may use recording-relative time rather than clip-relative time, but the report does not specify the origin. Verify actual source PTS/clip origin before using these as precise temporal supervision. The sampled identities support potential continuity benefits for specific visibly identifiable objects, not an exhaustive tracking evaluation or a reliable identity-switch rate. Dense similar-object arrangements, occlusions and fragmentation remain major limitations. Different predicted IDs may refer to the same physical object and the same ID may incorrectly merge distinct objects; Qwen should treat them as fallible evidence, not authoritative identity. Preserve unassociated detections as well.

##### Updated compute estimates and pilot conclusion

Using full-pilot mean detector latency and approximately 10.3 h of training video, the reported selected configuration estimates are:

| Quantity (train only; original resolution, 8 FPS) | Estimate |
|---|---:|
| Sampled frames | 296,701 |
| DETR GPU compute | 5.70 h |
| BoT-SORT tracking compute | 4.81 h |
| Combined sequential compute | 10.51 h |

These extrapolate pilot performance, exclude decoding, disk I/O and transfers, and do not represent measured full-recording runtime or total GPU billing. Tracking can run separately on CPU; do not interpret the combined time as GPU hours. The prior one-clip estimate of 5.63 h remains historical. Derived detector-only planning estimates from the full-pilot mean latencies (using 296,701 frames at 8 FPS and proportional frame counts at lower rates, rounded to 0.01 h; calculations added in this documentation update, not extra measured results):

| Resolution | 2 FPS | 4 FPS | 8 FPS |
|---|---:|---:|---:|
| ~1067 x 800 | 1.43 h | 2.85 h | 5.70 h |
| 800 x 600 | 0.95 h | 1.90 h | 3.80 h |
| 640 x 480 | 0.79 h | 1.59 h | 3.17 h |

The estimated original-resolution premium over 800 x 600 at 8 FPS is ~1.90 detector GPU hours, close to the earlier 1.85 h estimate. Full-pilot findings strengthen the previous reuse/small-object rationale.

The final report recommends closing the spatial pilot and preparing the 191-recording (161 train + 30 validation) pipeline: stream decode at 8 FPS without permanent extracted frame storage; run frozen DETR at original checkpoint resolution and cache all native returned candidates in original-image coordinates; derive BoT-SORT tracks at 8 FPS initially, camera-motion compensation enabled, appearance-based ReID disabled; compressed separate raw detections and derived tracks with per-recording resumption, exact timestamp verification, source/run provenance and separate GPU detection and CPU tracking stages. Reuse cached detections and corresponding source frames to change tracking settings without repeating DETR inference. Test remains untouched until final evaluation. This is the report's recommended tracker implementation baseline, not a new mandate to supply tracking in every Qwen example; the earlier user agreement retained flexibility <=8 FPS and optional tracking. No further resolution/throughput/tracker optimization, YOLO training or new specialist training is recommended before Qwen training. The pilot is complete per the supplied reports; full-recording implementation and cache generation/verification remain pending. Output design (§16.3) is now agreed; supervision and training-example construction (§16.4) remain the next training-design priority.

#### 9.13.7 Agreed reusable detector-cache configuration (v2.9)

**Current agreement (explicit user decision):** prioritize reusable spatial evidence over minimum initial inference cost; the completed pilot reinforces this decision (section 9.13.6). This is an agreement on configuration, not a claim that the full cache already exists.

| Parameter | Current decision |
|---|---|
| Detector | Frozen FineBio Deformable DETR |
| Detector resolution | ~1067 x 800, original checkpoint resize configuration (max width 1333, max height 800; preserve aspect ratio) |
| Detection sampling | 8 FPS |
| Tracking sampling | Flexible, <= 8 FPS; latest report recommends 8 FPS initially; use time-aligned subsets of cache |
| Tracker | BoT-SORT recommended after full pilot; optional, retain detection-only and ByteTrack comparison |
| Camera-motion compensation / ReID | Recommended enabled / disabled, respectively |
| Storage | Native detections in original-image coordinates; track outputs separate; retain low-confidence candidates within native export limits |

Historical user-provided training-split detector-only estimates based on the one-clip smoke-test latency and approximately 10.3 h footage (superseded for planning by full-pilot estimates in section 9.13.6; retained for provenance):

| Resolution | 2 FPS | 4 FPS | 8 FPS |
|---|---:|---:|---:|
| ~1067 x 800 | 1.41 h | 2.82 h | 5.63 h |
| 800 x 600 | 0.95 h | 1.89 h | 3.78 h |
| 640 x 480 | 0.80 h | 1.61 h | 3.21 h |

These are rounded estimates, not full-split measurements; exclude decoding, tracking and I/O, and are not total billed VM time. Actual counts depend on decoded PTS/duration and sampling policy. At 8 FPS the original resolution costs approximately 1.85 extra detector GPU hours compared with 800 x 600, justified by small laboratory objects, observed pipette-tip disagreement at reduced resolution, reuse across later Qwen experiments, and avoiding a costly repeat full-dataset inference if lower resolution proves insufficient.

Preserve low-score detections and provenance to support offline threshold/top-K experiments, tracker algorithm and rate changes, and independent Qwen frame sampling. Subsampling supports only timestamps present in the cache; requesting different frame times or higher-rate detections may require new inference. BoT-SORT camera-motion compensation may require decoded corresponding frames. Retain native checkpoint/resize config, exact frame indices and PTS, original dimensions, boxes/scores/classes, run fingerprint and manifest; track IDs remain predictions in a separate versioned artifact. Qwen's own resolution, frame rate, clip duration, visual token budget, confidence selection and track serialization remain independent open design variables (section 16.2).

The discussion in `Continue Project Context (6).pdf`, p. 3, indicates the approved full-dataset DETR inference can proceed independently once the pilot runner is adapted to full recordings. Keep train and validation caches separate, defer test inference to final held-out evaluation. Full-pilot numerical and sampled visual results have now been reported (section 9.13.6); exact full-recording run logistics and cache completion are not supplied. No new computation is launched by this document update. YOLO fine-tuning and relationship-specialist refinement remain deferred.

## 10. Implementation and training gates

```mermaid
flowchart TD
 A[Completed original specialist runs and diagnostic audit; three specialists selected; partial synchronization] --> D[Agree Approach B data contracts and extraction checks]
 D --> I[Prepare agreed original-resolution 8 FPS DETR cache; optional tracking; derive window-local evidence]
 D --> U[Prepare focused and joint supervision records]
 I --> P[Prepare full-evidence training records and fixed validation references]
 U --> P
 P --> B[Matched frozen and CV-only baselines]
 P --> T0[Overfit sanity check]
 T0 --> T1[Small M1 supervised pilot]
 B --> T1
 T1 --> E[Evaluate learning and failure modes]
 P --> M2[Design assessment or temporal auxiliary head]
 E --> H[Bounded M2a and M2b comparison]
 M2 --> H
 H --> T2[Expanded training and diagnosed refinements]
 T2 --> L[Offline execution-log demonstration]
 L --> Z[Untouched test and external evaluation]
```

Provisional T0 32–64 examples: verify preprocessing, loss, gradient flow, checkpoint restoration and ability to overfit. T1 200–500 examples: matched frozen-vs-trained learning and validation. M2 uses same records and bounded comparison. Expanded training 1,000–5,000 then suitable full dataset if justified. Counts are suggestions, not established optimal sizes. Protocols, native step mapping and sparse spatial anchors are available, but synchronization, instance-level supervision and guided candidate availability still constrain specific examples. Begin supported objectives with explicit masks rather than inventing targets. Do not use validation predictions as train data. Do not require complete routing or all heads before training.

## 11. Decisions and open questions

Agreed: original-resolution DETR at 8 FPS with reusable raw cache, optional provisional BoT-SORT at <= 8 FPS (section 9.13.7); provisional 4B, three frozen specialists for initial training (MS-TCN++, hand-agnostic ActionFormer with fused head primary, Deformable DETR), independent protocol context, initial Approach B minimal preprocessing with uniform sampling and Qwen semantic synthesis, no mandatory two-pass or generated graph, six task families covering T1–T10 with event reconstruction primary, four understanding levels and cross-level verification, one shared QLoRA adapter with standard generative SFT/token cross-entropy initially (section 16.1). Provisional sample allocation A/B/C/D/E/F = 10/15/15/15/30/15%; exact ratios remain open. Dedicated T11/T12 training deferred. Input architecture now agreed (section 16.2): Option C focused + joint examples, one joint Qwen invocation per window, native full-frame video with task-dependent uniform sampling, independent textual specialist evidence, full compact protocol, independent windows with optional surrounding specialist context; one initial video + CV + protocol condition, no deliberate dropout. Visual settings provisional. Output design agreed (section 16.3): hierarchical graph-compatible JSON with FineBio-aligned core vocabulary and optional open descriptions, output-local references, normalized XYXY boxes, clip-relative intervals with truncation, concurrent actions, actual step occurrences separate from expected steps, categorical assessment and evidential status, and compact targets with unavailable supervision omitted/masked. Human-readable logs and graphs derived downstream. Discrepancy-driven selective inspection, extensive preliminary association and state-update machinery remain longer-term research options rather than initial training gates. The diagnostic audit is closed; record the approximately 20-minute budget and disclosed overrun (sections 9.11–9.12). Defer DINO and modified DINO; retain potential later training/fine-tuning or replacement of a relationship specialist subject to evidence and approval. Preserve anatomical left/right in Qwen targets and canonical actor fields; permit incomplete CV evidence, maintain source provenance, and defer specialist laterality retraining until downstream benefit warrants it.

Proposed: compatibility/sequence alignment, revision-based output, candidate query tokens, M1/M2 matched comparison with M2a/M2b inference variants, candidate assessment and temporal regression as prioritized auxiliary options (order to agree), compact prior execution history, stable ROI and sampling budget, bypass policy. Independent protocol transcription, recording-ID mapping, native step-instance mapping and core vocabulary audit are complete. Documented execution-error metadata inventory is complete and timebase conventions audited; remaining empirical synchronization/coordinate checks deferred to extraction. Preliminary protocol/recording distributions and specialist implementation review are complete; actual step frequencies/durations, atomic constraints, candidate-association rules, supervision masks, training mixture and hyperparameters require review. Training-split specialist inference is complete and native archives passed reported integrity checks. Bounded diagnostic checks are complete. The sampled-video DETR seven-clip pilot and 42-scene qualitative review are complete per reports (section 9.13.6); detector resolution/rate and storage are agreed (section 9.13.7). Detector-only is retained; BoT-SORT at 8 FPS with camera-motion compensation on and ReID off is the recommended tracking baseline; flexible tracking rate, thresholds and exact model-facing serialization remain open. Full-recording cache preparation and completion verification remain pending. Optional future DETR/YOLO comparison does not replace the current baseline. Input architecture is agreed in section 16.2; exact numeric settings, serialization, timing and optional track provenance require operational verification. Output representation principles are agreed in section 16.3; exact schema and supervision construction remain to operationalize. The construction, evaluation and fine-tuning proposals are documented (§16.4–16.6); confirm them and consolidate implementation. Compute is not a hard L4 constraint; select a larger VM if needed after representative feasibility measurement. Exact schema, selection/matching rules, fixed validation membership and review budget remain open.

Deferred: specialist replacement/training and comprehensive error propagation; confidence calibration; learned feature fusion; graph encoders; further heads/adapters; adaptive routing; external adaptation and streaming. Preserve scope and empirical history. This roadmap authorizes no new experiments or compute.

## 12. Sources

- [FineBio implementation](https://github.com/aistairc/FineBio), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [4B Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [4-bit inference checkpoint](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-bnb-4bit), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314). VideoMind role specialization is conceptual inspiration, not an implemented architecture.
- [Audit archive](https://drive.google.com/drive/folders/1whTwXErtped1YijEMXWuFv2onRCFN-YX), [F0 results](https://drive.google.com/file/d/1ia9arysGfO186BOSSI1gj059jo5vgzLt/view), [C results](https://drive.google.com/file/d/1XDFR-laYdPj66wukeiBRhMGwaOk-E6ev/view), [reference v0.2](https://drive.google.com/file/d/1t_R7HoyNiPTllGSnQSEH_fES0q-ghso3/view).
- November 28 data-readiness audit and protocol preparation: exported conversation `ChatGPT-1128 V2 continue-20261128-2314.pdf`, pp. 37–71; prepared source files in Columbia Drive `FineBio_data/protocol/`; [consolidated native vocabulary reference](https://drive.google.com/file/d/1i0gWYu2iy1I5kxBZYzOgIcXeD_1ka6S6/view). Laterality decision agreed in subsequent discussion, 2026-11-28. Subsequent protocol mapping: [protocol_step_mapping.json](https://drive.google.com/file/d/1WQMjXkv5yzyUsu1B8J42XOwRKqsc_MP-/view), `Continue Project Context.pdf` (pp. 1–6), independently verified as described in section 9.2.1. Later synchronization and error audit: `ChatGPT-Continue Project Context-20261129-0001.pdf` (pp. 4–20), [timebase audit](https://drive.google.com/file/d/1x6OvkWhu0G7MxdDqJG_giswyCrGJV7W7/view), [execution errors](https://drive.google.com/file/d/1XYgQCI6WfYK7l1HiapGk1o_XsYIWyj-W/view); verification scope in sections 9.6–9.7.
- [Previous roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md), [broader VLM-first plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [historical streaming plan](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md), [decision history](../../decisions/README.md), [agent rules](../../../AGENTS.md).


## 13. Targeted literature review (2026-11-28)

This section preserves the findings from the November 28 literature review and evaluates their relevance to the current design. It is a targeted review, not a systematic novelty search or a reproduction of the published experiments. Results below are author-reported on the respective datasets and hardware, not measured on our pipeline. Related methods motivate our hypotheses; none establishes that our exact hybrid architecture or 4B checkpoint will succeed. The references include papers, implementation repositories, model cards, dataset cards and framework documentation; these source types support different claims.

### 13.1 Multitask VLMs and specialized output heads

**[L1] TimeRefine: Temporal Grounding with Time Refining Video LLM.** Wang et al., WACV 2026. [Paper](https://arxiv.org/abs/2412.09601).

- Method: retains the pretrained generative pathway and introduces a refinement-token representation with an auxiliary continuous temporal regression head. Joint language token cross-entropy and L1 supervision explicitly penalize magnitude of time error.
- Evaluation: the reviewed ablation reports a 1.6 percentage-point mIoU improvement from auxiliary L1 supervision; the auxiliary head can be removed at inference while retaining the generative pathway. Consult sections 3.2.3, 3.3 and 4.4.3 for exact mechanism and comparison.
- Implication: direct precedent for T3 regression and M2a (training-only auxiliary supervision). This is stronger justification than merely assuming numeric token generation is inadequate. It also supports evaluating the same auxiliary checkpoint with and without direct head output, although our direct regression inference would be an extension, not a reproduction of TimeRefine.
- Limitation: reported temporal grounding is not equivalent to subsecond concurrent laboratory actions, dense execution reconstruction, or candidate verification. Its effect size is not a forecast of our improvement.

**[L2] VideoMind: A Chain-of-LoRA Agent for Temporal-Grounded Video Reasoning.** Liu et al., ICLR 2026. [Paper](https://arxiv.org/abs/2503.13444) · [Implementation](https://github.com/yeliudev/VideoMind).

- Method: planner, grounder, verifier and answerer roles use specialized LoRA adapters; the grounder uses a temporal feature pyramid with foreground classification and boundary regression. Verification examines localized temporal crops.
- Evaluation: reported competitive grounding/reasoning on benchmarks including CG-Bench, including a trained 2B configuration. Role-specific supervision uses large datasets (hundreds of thousands of examples across roles); these are not small-sample FineBio learning curves.
- Implication: directly supports combining language-backbone representations and discriminative temporal decoders, localized verification, smaller specialized backbones, and retaining multiple adapters as an option.
- Limitation: sequential agent calls can repeat visual/context processing; question-directed grounding does not require exhaustive execution discovery. We borrow the specialization and verification mechanisms, not the entire chain. The released code is an implementation reference for head extraction/losses, not verified compatible with our Qwen3-VL checkpoint.

**[L3] TRACE: Temporal Grounding Video LLM via Causal Event Modeling.** Guo et al., ICLR 2025. [Paper](https://arxiv.org/abs/2410.05643).

- Method: represents video events using time, saliency and semantic components, with specialized encoders and decoding heads for heterogeneous event information.
- Evaluation: evaluates temporal grounding and event-centric video understanding; inspect the event representation and decoder ablations before borrowing exact losses. No TRACE number has been reproduced by us.
- Implication: our event records could analogously separate interval, action, actor, instrument, affected object and assessment. Motivates M2c interleaved specialized decoding as a later extension, and direct structured event modeling without an intermediate generated graph.
- Limitation: TRACE's event fields, training tasks and decoding are not our candidate-based reconciliation problem. Interleaved decoding requires more engineering than a small auxiliary classifier/regressor.

**[L4] TimeExpert: An Expert-Guided Video LLM for Video Temporal Grounding.** Yang et al., ICCV 2025. [Paper](https://arxiv.org/abs/2508.01699) · [Project](https://mwxely.github.io/projects/yang2025time/).

- Method: task-specific encoding/decoding modules with dynamic mixture-of-experts routing for heterogeneous temporal, saliency and semantic inputs/outputs.
- Evaluation: authors report that removing task encoders/output heads impairs instruction-following in their configuration; training involves multiple stages and millions of samples. The project page is a supplemental architectural reference, not independent validation.
- Implication: supports differentiated task pathways, especially if our simple M2 heads prove insufficient.
- Limitation: an MoE changes internal computation, whereas an output head only reads shared features. We do not need learned expert routing or a large multistage pretraining program for the first experiment.

**[L5] LISA: Reasoning Segmentation via Large Language Model.** Lai et al., CVPR 2024. [Paper and supplementary material](https://openaccess.thecvf.com/content/CVPR2024/html/Lai_LISA_Reasoning_Segmentation_via_Large_Language_Model_CVPR_2024_paper.html).

- Method: special segmentation token whose contextual representation drives a mask prediction module; combines language generation with specialized non-text prediction.
- Evaluation: reasoning segmentation and referring segmentation, not event classification. Consult token/segmentation-decoder design for implementation precedent.
- Implication: supports using candidate/query-marker hidden states to feed dedicated output heads without forcing all predictions to be textual.
- Limitation: a segmentation token emitted in a generated response differs from a candidate marker placed in a causal input prefix. Our candidate markers must be explicitly mapped and cannot attend to later answer tokens; their representation quality is unverified.

**[L6] GLaMM: Pixel Grounding Large Multimodal Model.** Rasheed et al., CVPR 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Rasheed_GLaMM_Pixel_Grounding_Large_Multimodal_Model_CVPR_2024_paper.html).

- Method: integrates generative language with region/pixel grounding and non-text mask outputs.
- Evaluation: spatial grounding, segmentation and grounded conversation tasks provide precedent for multi-output multimodal prediction.
- Implication: reinforces the feasibility of retaining open-ended generation while adding specialized output pathways.
- Limitation: static spatial grounding does not demonstrate multi-event temporal reasoning, correct hand-object roles or external specialist fusion.

**[L7] Switching Heads and Softening Tokens: Turnkey Solutions to Visually Grounded Document QA.** Findings of ACL 2026. [Paper](https://aclanthology.org/2026.findings-acl.1818/).

- Method/evaluation: combines a language-generation pathway with continuous spatial coordinate prediction in visually grounded document QA.
- Implication: cross-domain evidence that coordinate prediction need not rely exclusively on autoregressive text; relevant to T3 and optional entity grounding.
- Limitation: document QA is static and has different targets, geometry and evaluation from video. It is supplementary evidence, not the basis for our temporal-head choice.

**[L8] TimeChat: A Time-sensitive Multimodal Large Language Model for Long Video Understanding.** Ren et al., CVPR 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Ren_TimeChat_A_Time-sensitive_Multimodal_Large_Language_Model_for_Long_Video_CVPR_2024_paper.html).

- Method: time-sensitive visual features and sliding video Q-Former, instruction tuning across temporal grounding, dense captioning and highlight detection.
- Evaluation: authors evaluate multiple temporal video tasks; supports joint instruction-conditioned learning rather than a mandatory head for every task.
- Implication: direct motivation for M1 and timestamp-aware supervision; retain native language head and varied task examples.
- Limitation: TimeChat's architecture and time representation differ from Qwen3-VL; does not establish that its performance transfers to laboratory operations or our irregularly sampled images.

**[L9] Qwen3-VL technical report.** [Paper](https://arxiv.org/abs/2511.21631) · [Official code](https://github.com/QwenLM/Qwen3-VL) · [4B model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

- Method: interleaved MRoPE, DeepStack intermediate vision-feature integration, text-based timestamp alignment.
- Evaluation: report covers general multimodal tasks; not a direct evaluation of our specialist-guided pipeline.
- Implication: reuse native multimodal capabilities before building custom feature projectors. Verify native video and individually timestamped image processing for irregular samples; frame order alone is insufficient to encode elapsed time.
- Limitation: DeepStack is integration of the model's own vision features, not a ready-made external DINO/ActionFormer feature interface. Our inference checkpoint and training configuration require independent compatibility checks.

**[L10] GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.** Chen et al., ICML 2018. [Paper](https://proceedings.mlr.press/v80/chen18a.html).

- Method/evaluation: balances multitask training by adapting loss weights based on gradient magnitudes and relative learning rates; evaluated in multitask settings.
- Implication: useful if LM, assessment and regression objectives exhibit training imbalance.
- Limitation: no need to add adaptive gradient optimization before a fixed-weight baseline; monitoring gradient competition and per-task validation is the first step.

### 13.2 Laboratory-specific VLM adaptation and benchmark resources

**[L11] LabOS: The AI-XR Co-Scientist That Sees and Works With Humans.** [Preprint](https://www.biorxiv.org/content/10.1101/2025.10.16.679418v2.full) · [LabOS-VLM-32B model card](https://huggingface.co/cong-lab/labos-vlm-32b) · [LabSuperVision dataset](https://huggingface.co/datasets/cong-lab/lsv).

- Method: Qwen-family laboratory VLM adaptation for protocol monitoring, step prediction, procedural error recognition, spatial grounding, protocol generation and laboratory video QA. Monitoring context includes expected protocol, previous execution history and current observations.
- Released 32B training configuration: Qwen2.5-VL-32B-Instruct, LoRA rank 32, alpha 64, dropout 0.05, attention and MLP projections, frozen vision tower and aligner, learning rate 5e-5, maximum sequence length 4096, MS-SWIFT, BF16, eight H100s. These are reported model-card settings, not our proposed hyperparameters.
- Evaluation: LabOS/LSV supplies direct domain precedent for domain-specific multitask LoRA and protocol/history-conditioned monitoring. Its benchmark tasks are not identical to our atomic actor/instrument/target and execution-log metrics.
- Implication: prioritize T10 and compact prior execution history alongside protocol context; frozen vision modules are a reasonable first configuration to evaluate. LabOS also establishes that laboratory Qwen fine-tuning and protocol conditioning alone are not novel contributions.
- Limitation: larger backbone and substantially different compute; FineBio training exposure must be audited before using LabOS as an independently evaluated FineBio comparator. The project, adapter card and dataset each need separate access/version/license checks.

**[L12] FineBio supplementary material and benchmark.** [Published supplement](https://static-content.springer.com/esm/art:10.1007%2Fs11263-025-02523-2/MediaObjects/11263_2025_2523_MOESM1_ESM.pdf) · [Benchmark code](https://github.com/aistairc/FineBio).

- Source finding: Tables 3–6 specify independently designed procedural step sequences for seven protocols, based on manufacturers' guidelines and biological expertise. This resolves the previous question of whether step-level protocol specifications exist.
- Protocol families: 1/2 lysis/recovery of cultured cells (two versus three PBS washes); 3/4 magnetic-bead DNA extraction (one versus two ethanol washes); 5 PCR; 6/7 spin-column DNA extraction (two versus three centrifugation operations). The later November 28 preparation transcribed the tables and verified seven machine-readable protocols, including repeated step instances (section 9.2). Native segmentation-label alignment is complete (section 9.2.1); the explicit table counts and lossy class-run projection qualify the narrative variant descriptions above.
- Evaluation relevance: FineBio distinguishes prescribed steps from variable and potentially simultaneous atomic operations; step-level protocol context is legitimate independent input if protocol identity is available. Typical atomic actions must not be treated as universally required.
- Limitation: the initial literature review retrieved the supplement's text but could not render the publisher PDF. Subsequent local supplement inspection and transcription resolved this source-access issue; seven protocol JSONs and the master were checked and saved (section 9.2). Main article and supplement differ in reported counts of major/minor erroneous trials; the named supplement cases and prepared split assignments are now verified (section 9.7). Preserve the discrepancy, do not change official splits, and distinguish recording-level author metadata from actual verified execution deviations. Protocol presence is not ground truth of actual execution. The supplement's Table 2 reports atomic detection average mAP of 31.9 (single set head), 28.3 (separate entity heads), 28.1 (separate models), and 34.1 (separate heads plus joint set head). This is domain-specific motivation for compositional supervision plus joint prediction, not direct evidence for Qwen auxiliary heads. The released ActionFormer benchmark excludes acting-hand laterality despite hand-specific source labels; retain current model initially and evaluate the benefit of laterality refinement downstream (section 5.1).

**[L13] LabProc and Tacit.** [LabProc dataset card](https://huggingface.co/datasets/LabProc/labproc) · [Tacit model card](https://huggingface.co/LabProc/tacit).

- Method: benchmark for laboratory physical states, visual transitions, procedure continuation and subtle motion distinctions; domain-adapted V-JEPA-2.1 video encoder Tacit, with vision-only, VLM and compositional approaches.
- Evaluation relevance: directly addresses distinctions between visually similar actions and state changes, which are recurring FineBio failure modes in our pilots.
- Implication: retain external evaluation and possible future specialist encoder/composition studies; it motivates actual motion/state evidence rather than relying on static semantic hints.
- Limitation: release documentation identifies NeurIPS 2026 submission status, not confirmed acceptance. AI-assisted single-annotator review and domain-specific coverage limit interpretation; verify release/license/split details, label quality and training overlap. No claim of independently reproduced performance or replacement for FineBio hand-centric labels.

### 13.3 Specialist-assisted video reasoning and selective sampling

**[L14] VideoAgent: A Memory-Augmented Multimodal Agent for Video Understanding.** Fan et al., ECCV 2024. [Paper](https://arxiv.org/abs/2403.11481) · [Project](https://videoagent.github.io/).

- Method: temporal event-description memory and object-centric identity/tracking memory, queried by an LLM with visual tools for additional information.
- Evaluation: long-form video reasoning and QA; supports heterogeneous evidence persistence and selective retrieval.
- Implication: separate event/entity/source records can be useful without learned external feature fusion or a mandatory generated graph. Borrow memory organization, not mandatory iterative tool calls.
- Limitation: QA is query-specific and can omit irrelevant events; dense execution reconstruction requires recall of unexpected actions and explicit provenance. Its iterative calls may be too expensive in our setting.

**[L15] VideoAgent: Long-Form Video Understanding with Large Language Model as Agent.** Wang et al., ECCV 2024. [Paper](https://arxiv.org/abs/2403.10517). Distinct from [L14].

- Method: iterative evidence search and frame selection driven by an LLM.
- Evaluation: reported competitive QA with mean 8.4 frames on EgoSchema and 8.2 frames on NExT-QA.
- Implication: intelligent selection may substantially reduce VLM visual input for suitable tasks.
- Limitation: these are QA frame counts, not a sufficient budget for dense event reconstruction or an end-to-end cost comparison with our four specialists. Do not adopt them as default FPS/frame counts.

**[L16] VideoTree: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos.** Wang et al., CVPR 2025. [Paper](https://arxiv.org/abs/2405.19209) · [Project](https://videotree2024.github.io/).

- Method: query-adaptive hierarchical video representation, allocating greater sampling detail to relevant regions.
- Evaluation: authors report accuracy improvements and approximately 40% inference-time reduction in their tested configuration.
- Implication: hierarchy should allocate computation, not simply append global and local views. This reinforces our decision to discontinue additive D-style inputs as the default.
- Limitation: different task, pipeline and hardware; reported speedup is not transferable to our pixel-to-log system without measuring specialist and VLM costs.

**[L17] Adaptive Keyframe Sampling for Long Video Understanding (AKS).** Tang et al., CVPR 2025. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_Adaptive_Keyframe_Sampling_for_Long_Video_Understanding_CVPR_2025_paper.html).

- Method/evaluation: adaptive keyframe selection for long-video understanding rather than uniform sampling; evaluate relevance and coverage under a limited visual budget.
- Implication: methodological precedent for candidate/discrepancy-driven temporal selection and a matched uniform baseline.
- Limitation: keyframe usefulness for long-video QA does not establish visibility of brief hand movements or dense event recall.

**[L18] LENS: Adaptive Spatio-Temporal Zooming for Keyframe Sampling in Long-Form Videos.** July 2026 preprint. [Paper](https://arxiv.org/abs/2607.25125).

- Method: allocate visual budget across temporal coverage and spatial zoom/detail.
- Evaluation relevance: directly motivates comparing selective crops and temporal coverage at controlled visual budgets.
- Implication: close conceptual precedent for choosing one appropriate spatial view per observation instead of encoding redundant streams. Use procedure and specialist discrepancy as relevance signals rather than assuming a QA query.
- Limitation: recent preprint; no verified lab-video replication. Cropping can discard actors, targets and context or distort apparent motion; stable regions and discovery coverage remain essential.

### 13.4 Procedural alignment, joint inference and discrepancy screening

**[L19] Online Mistake Detection in Instruction-Conditioned Procedural Video.** Feldman, Shimshoni and Dror, November 19, 2026 preprint. [Paper](https://arxiv.org/abs/2611.25567).

- Method: compares sequential modular action identification/localization/verification with joint VLM prediction given video, instructions and prior execution history.
- Author-reported EgoPER results:

| Metric | Modular | Joint |
|---|---:|---:|
| Step segmentation F1@0.5 | 93.6% | 92.1% |
| Binary mistake detection F1@0.5 | 80.7% | 84.1% |
| Slip recognition F1 | 37.5% | 56.4% |
| Mean model-call latency per accepted action | 7.63 s | 5.58 s |

Latency was measured on NVIDIA B200 in BF16, excluding startup and loading. These figures were reported in the prior review; consult the original tables and metric definitions before quoting in a manuscript.

- Implication: joint semantic prediction can outperform sequential VLM stages in mistake recognition while reducing model-call latency, despite a small segmentation tradeoff. Supports our preference for one joint multimodal invocation per related candidate group. Its treatment of omissions after recording completion motivates separating pending expected steps from actual omissions.
- Limitation: recent preprint, not independent replication; modular comparison is not our upstream frozen CV ensemble. Does not prove that specialist perception should be removed or that selective bypass preserves recall. No direct latency comparison to our L4 results.

**[L20] PREGO: Online Mistake Detection in PRocedural EGOcentric Videos.** Flaborea et al., CVPR 2024. [Conference paper](https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html) · [arXiv](https://arxiv.org/abs/2404.01933).

- Method: separates current-action recognition from anticipation based on prior action history and symbolic/language reasoning; disagreement indicates possible mistakes.
- Evaluation: procedural mistake detection, not exhaustive action/role execution logs.
- Implication: direct precedent for contrasting observed predictions with expectations. Our extension is using the discrepancy to allocate VLM inspection and then reconstruct detailed events.
- Limitation: recognition/anticipation disagreement is not automatically an actual mistake, particularly with incomplete specialist predictions or optional procedure branches.

**[L21] TI-PREGO.** [Paper](https://arxiv.org/abs/2411.02570).

- Method/evaluation: task-informed extension of procedural recognition/anticipation discrepancy detection.
- Implication: supports conditioning expected action reasoning on task information rather than blindly treating a universal action sequence as required.
- Limitation: not a demonstration of our four-source integration or bypass policy; verify dataset and protocol assumptions before adopting exact metrics.

**[L22] Error Recognition in Procedural Videos using Generalized Task Graph (GTG2Vid).** Lee et al., ICCV 2025. [Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Lee_Error_Recognition_in_Procedural_Videos_using_Generalized_Task_Graph_ICCV_2025_paper.pdf).

- Method: language-derived descriptions of potential errors, video-language representations and alignment to generalized task graphs for procedural segmentation/error recognition.
- Evaluation relevance: procedural alignment under alternative or erroneous executions.
- Implication: expected-procedure dependencies may assist preliminary alignment and discrepancy screening without requiring a VLM-generated observed-event graph.
- Limitation: task graph construction/optimization is a separate research problem. Start with explicit operation lists and dependencies rather than implement this graph system wholesale.

**[L23] Differentiable Task Graph Learning.** NeurIPS 2024. [Paper](https://papers.nips.cc/paper_files/paper/2024/hash/6d19163eaec3b0f0accbe462a0139466-Abstract-Conference.html).

- Method/evaluation: learn procedural dependencies in a differentiable task-graph framework; motivates alternatives to rigid total-order alignment.
- Implication: useful later if optional steps, parallel operations and repeated procedures expose limitations of simple alignment.
- Limitation: learned procedure graphs require suitable supervision and introduce complexity; no reason to make this a prerequisite for QLoRA.

**[L24] SelectiveNet: A Deep Neural Network with an Integrated Reject Option.** Geifman and El-Yaniv, ICML 2019. [Paper](https://proceedings.mlr.press/v97/geifman19a.html).

- Method/evaluation: selective prediction with an explicit coverage/risk tradeoff and reject option.
- Implication: future bypass should be assessed as selective prediction: proportion bypassed, errors among bypassed events, overall event recall, cost and uncertainty.
- Limitation: protocol agreement and uncalibrated native scores are not a trained/calibrated selection function. A separate learned reject network is not required now; bypass remains an unvalidated research option.

### 13.5 Engineering references (not performance evidence)

- [Hugging Face Qwen3-VL model documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_vl): model hidden states and multimodal processing interface. Inspect exact installed version, output shapes, processor timing and caching before implementing a head; documentation alone does not establish compatibility.
- [Hugging Face PEFT LoRA configuration](https://huggingface.co/docs/peft/main/en/package_reference/lora): additional trainable modules via modules_to_save and adapter configuration. Test save/restore of auxiliary heads and any new token embeddings; ensure quantized modules are not inadvertently trained.
- [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314): parameter-efficient and quantized adaptation foundations. Their reported memory/quality tradeoffs do not establish L4 multimodal training feasibility; verify activation memory, collator and gradients empirically.
- [Unsloth 4-bit checkpoint used in F0/D](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-bnb-4bit): inference artifact reference, not proof that this exact checkpoint can support our training wrapper.

### 13.6 Evidence synthesis and claim boundaries

| Question | Strongest precedent | Current assessment |
|---|---|---|
| Can a VLM learn several temporal and laboratory tasks jointly? | TimeChat, LabOS | Established precedent; 4B FineBio performance open |
| Can a pretrained generative VLM support non-text heads? | TimeRefine, VideoMind, TRACE, LISA, GLaMM | Direct architectural support |
| Can auxiliary losses help even without using heads at deployment? | TimeRefine | Direct reported precedent; test M2a |
| Can constrained head outputs save generation? | Specialized decoders and head literature | Plausible; measure M2b, visual encoding still costs |
| Can independent specialist outputs aid reasoning? | VideoAgent, PREGO family | System precedent; our cross-source synthesis untested |
| Can joint prediction reduce multi-stage overhead? | Instruction-conditioned mistake detection | Reported on EgoPER; not a direct test of our pipeline |
| Can protocol/history guide laboratory reasoning? | LabOS, FineBio supplement | Direct domain motivation and independent step specifications |
| Can selective sampling save computation? | VideoTree, AKS, LENS, VideoAgent | Supported for related tasks; dense event recall open |
| Does agreement justify bypass? | SelectiveNet as evaluation methodology | Not established; defer calibration |
| Is the exact proposed architecture novel? | No exact equivalent identified in this targeted review | Do not claim novelty without systematic prior-art search |

## 14. Literature-informed implementation decisions and diagram

The following diagram is an updated conceptual view of the architecture and its literature precedents. These are influences on components, not claims that the cited papers implement our whole pipeline.

```mermaid
flowchart TD
    V["Original video"] --> CV["Frozen temporal / spatial / hand specialists"]
    CV --> R["Candidate association and discrepancy screening"]
    P["Independent step-level protocol (FineBio)"] --> R
    R --> B{"Inspect or retain?"}
    B -->|Provisional bypass| K["Retain CV-supported record"]
    B -->|Inspect| X["Budgeted visual selection: VideoTree / AKS / LENS"]
    V --> X
    X --> Q["Qwen3-VL-4B multitask LoRA: TimeChat / LabOS"]
    CV --> Q
    P --> Q
    H["Compact prior predicted execution history: LabOS / VideoAgent"] --> Q
    Q --> LM["Generative LM: event reconstruction and discovery"]
    Q --> AH["Optional auxiliary heads: TimeRefine / VideoMind / TRACE"]
    AH -. M2a training supervision only .-> Q
    AH -->|M2b direct predictions| M["Validate and merge records"]
    LM --> M
    K --> M
    M --> L["Evidence-linked execution history"]
    M -. earlier accepted events .-> H
```

### 14.1 Training comparison and sequencing

```mermaid
flowchart LR
    D["Shared examples and target definitions"] --> M1["M1: generative SFT"]
    D --> M2["M2: same SFT + masked auxiliary loss"]
    M1 --> E1["Native LM output"]
    M2 --> E2["M2a: native LM output only"]
    M2 --> E3["M2b: LM plus direct head outputs"]
    E1 --> V["Matched validation: quality, evidence, cost"]
    E2 --> V
    E3 --> V
    V -. diagnosed need only .-> M3["M2c: specialized interleaved decoding"]
```

Preserve the five original objectives T2/T3/T5/T10/T6 within the agreed six-family T1–T10 scope (section 16.1) and the T0/T1 training priority. Prepare common target records with text and numeric/class fields so either auxiliary head can be derived from the same examples. Temporal regression has direct precedent and comparatively accessible annotation supervision; candidate assessment is more directly tied to our architecture but requires carefully defined labels. Choose the first head after auditing actual targets and runtime feasibility. Do not silently add both heads, multiple adapters, graph generation or more frozen-model trials. M2a and M2b share a trained checkpoint, so one training experiment can evaluate both uses.

### 14.2 Decision log: what changed and why

| Previous direction | Current revision | Rationale |
|---|---|---|
| Protocol availability unresolved | Seven independent protocols transcribed and saved; recording naming and 124 native step-instance mappings verified; 122 lossy native runs | FineBio supplement [L12] and November 28 data audit / independent mapping verification |
| Expected procedure only | Add compact prior execution history, with predicted-history evaluation | LabOS [L11], procedural joint inference [L19], VideoAgent [L14] |
| Possible atomic sequence alignment | Explicitly separate mandatory steps, dependencies and variable atomic implementations | FineBio [L12], task graphs [L22–L23] |
| Candidate assessment first, temporal regression later | Both prioritized for design; temporal head may be first if supervision is cleaner | TimeRefine [L1], VideoMind [L2] |
| M2 direct head outputs | Compare M2a training-only and M2b inference-active on same checkpoint | TimeRefine [L1]; controls for auxiliary supervision vs deployment use |
| Simple generative baseline | Retain M1 and matched comparison; original five tasks now included in six agreed families (section 16.1) | TimeChat [L8], LabOS [L11] |
| Generic timestamp handling | Verify native Qwen video vs irregular timestamped image pathway during collator development | Qwen3-VL [L9] |
| Selective inspection and grouped synthesis | Retain; measure full cost and recall rather than borrowing QA frame budgets | VideoAgent [L14–L15], VideoTree [L16], AKS [L17], LENS [L18], joint inference [L19] |
| No mandatory generated TAG | Retain; distinguish expected-procedure dependencies from observed-event graph | TRACE [L3], GTG2Vid [L22], task graph learning [L23] |
| Potential bypass | Retain as later selective-prediction research, not presumed correctness | PREGO [L20–L21], SelectiveNet [L24] |
| Specialist retraining and error propagation deferred | Retain existing checkpoints; preserve hand-specific Qwen targets and versioned optional actor evidence; laterality-aware ActionFormer deferred | Audit confirms original hand labels, class sparsity, concurrency and incomplete CV evidence; downstream benefit remains unmeasured |

## 15. Reading order, open issues and authorization

Priority reading for implementation: TimeRefine (sections 3.2.3, 3.3, 4.4.3); VideoMind (sections 3.2–3.5); TRACE (event representation/decoding); instruction-conditioned mistake detection (sections 3–5); LabOS (adaptation and monitoring); FineBio supplement (Tables 3–6); TimeExpert (section 3); LENS (budgeted spatiotemporal selection); VideoAgent (memory); PREGO (recognition/anticipation). Other references above remain relevant supporting material.

Next work: follow the ACTIVE v2.10 consolidated plan linked under §16; resolve remaining operational settings, data dependencies and feasibility gates before approved implementation. User agrees to use larger VM resources if needed rather than sacrifice scientifically relevant inputs to fit the L4. Exact schema, sampling, supervision rules and real extracted examples remain to be finalized. In parallel, adapt the runner and prepare/verify the agreed original-resolution 8 FPS DETR cache (section 9.13.7); the completed pilot recommends optional BoT-SORT at 8 FPS initially; no further spatial pilot is needed. Finalize compact Approach B input and supervision contracts before constructing the small T0/M1 pilot dataset. The original diagnostic audit and initial model selection are complete (section 9.12); modified DINO and DINO are deferred, with future relationship-specialist improvement explicitly retained. All five original frozen specialist training-split runs and reported archive integrity audit are complete (section 9.10), but the spatial runs cover annotated JPEGs only. New sampled-frame DETR inference is the separate v2.8 extension; no temporal specialist rerun or specialist retraining required. Optional YOLO comparison is deferred pending downstream and throughput evidence. Preliminary distributions and specialist implementation/runtime review are complete (sections 9.8–9.9); actual procedural frequency/duration analysis is deferred to dataset construction. Protocol mapping and error metadata inventory complete; dedicated deviation supervision deferred for initial M1/M2; synchronization remains partial with empirical checks at extraction (sections 9.2.1, 9.6–9.7). Finalize shared training records, supervision contract and fixed validation references. T2/T3 can advance in parallel where their source checks permit. Verify Qwen training-compatible checkpoint/processor, bounded T0/T1 configuration and auxiliary-head target availability/loss specification before training. No further frozen-model screening or specialist laterality retraining is required as a prerequisite.

This review does not establish novelty, guarantee 4B sufficiency, validate the exact software environment or reproduce external metrics. It does not authorize new GPU work, training, specialist inference or data edits. Preserve the pre-review snapshot and earlier raw results; update this roadmap only after explicit decisions.


## 16. Training design (living decision register)

**Consolidated plan: [ACTIVE v2.10 — Integrated Research, Evaluation and Implementation Plan](../../phases/01_multitask_training/design.md).** This is the active consolidated reference for the research design, evaluation protocol, proposed training configuration and implementation milestones. The detailed discussion and historical rationale below remain available; operational defaults and execution approvals are not implied by document publication.

Source: `Continue Project Context (6).pdf`, pp. 1–3, and current user agreement on spatial configuration. This section is the maintained location for current training design decisions. Sections 7–8 retain the architectural rationale and task framework; section 9 retains the empirical/data-preparation basis. Expand the subsections below as decisions are discussed and approved; distinguish agreed, provisional, open and deferred choices. Do not treat an illustrative alternative as a finalized configuration. The detector-cache agreement (section 9.13.7) is settled for planning; it does not settle Qwen's visual inputs.

### 16.1 Training tasks and objectives

**Status: AGREED.** Training strategy, task scope, relative priorities and initial optimization approach are settled. Six task families A–F consolidate T1–T10, with event reconstruction as the primary objective, one shared Qwen3-VL-4B-Instruct backbone/QLoRA adapter, and standard generative supervised fine-tuning (SFT). Family sampling proportions are provisional. Dedicated T11/T12 training is deferred. The subsequent §16.2 agreement settles input architecture and the focused-plus-joint example strategy; output representation principles are subsequently agreed in §16.3; exact numerical input settings, machine-readable schema/serialization, supervision, example selection and hyperparameters remain open. Next discussion is section 16.4.

**Decision provenance:** `Continue Project Context (8).pdf` (pp. 1–3) records the proposed strategy, capability hierarchy, full task inventory, six-family consolidation, illustrative input-output examples, priorities, learning-objective alternatives and deferrals. `Continue Project Context (9).pdf` (pp. 1–2) records the subsequent final agreement. The user's current instruction confirms documenting that agreement. This update remains within v2.9 as an expansion of the living training-design register. The original five-objective plan in section 7 is retained for history, not a conflicting current scope.

#### 16.1.1 Scientific objective and overall training strategy

Task selection starts from what the frozen specialist models cannot already accomplish reliably, rather than reproducing their predictions or requiring a separate training task for every desirable capability. Qwen should learn to interpret visual evidence, integrate complementary predictions, correct specialist errors, and reconstruct what actually occurred during a laboratory experiment. The end goal remains evidence-grounded execution reconstruction, with scene and object understanding, interactions, temporal events and procedural context as constituent capabilities. Our existing specialists provide useful but incomplete evidence: Deformable DETR supplies object classes/boxes/scores and optionally tracked identities; ActionFormer supplies temporal operation hypotheses, including manipulated/affected object categories but no acting-hand attribution; MS-TCN++ supplies coarse procedural context. None individually establishes an actual execution log. The task design retains actor, relationship and procedural supervision even though modified DINO has been deferred.

Three training strategies were considered:

| Approach | Training objective | Benefit and tradeoff | Decision |
|---|---|---|---|
| End-to-end | Video and specialist predictions to execution log | Directly aligned with the system goal; difficult to diagnose which individual capabilities fail | Not the sole initial training strategy; retain integrated reconstruction as the main objective |
| Task-specific | Train individual perception, localization, verification and reasoning tasks | Easier to supervise and evaluate specific capabilities; isolated training may not teach the model to combine them | Retain focused supervision within the shared model, not an independently trained adapter for every task initially |
| Multitask hybrid | Train individual capabilities alongside integrated reconstruction | Flexible supervision for constituent capabilities and their integration; requires balancing related tasks | **Agreed** |

Use one shared Qwen model to perform several related tasks, with different prompts specifying the desired output. Individual tasks provide targeted supervision and facilitate diagnosis of perception, grounding, reasoning and verification failures. Integrated event reconstruction teaches Qwen to combine those capabilities. This approach retains direct alignment with the system objective without relying exclusively on complex full-log supervision.

Agreed initial architecture:
- Shared backbone: Qwen3-VL-4B-Instruct (exact checkpoint revision, processor and training compatibility still to verify).
- Specialist inputs: frozen Deformable DETR (optional tracking), ActionFormer and MS-TCN++; retain the agreed Approach B minimal preprocessing and original-resolution 8 FPS detector-cache configuration (section 9.13.7). Specialist evidence is optional or task-dependent, not required in every example.
- One shared QLoRA adapter across all six task families initially; standard generative SFT. No mandatory independent VLM passes, graph-first generation, auxiliary heads or task-specific adapters at this stage.

#### 16.1.2 Hierarchy of understanding

The agreed capability hierarchy organizes supervision from local observations to integrated experimental interpretation. These are levels of understanding, not a mandatory serial architecture, four separate models or a requirement to run every level for each example.

| Level | Capability | Question to answer | Relevant task families |
|---|---|---|---|
| L1: Scene and object understanding | Scene understanding, object recognition, localization and spatial relationships | What objects are present? Where are they? How are they interacting? | A (T1); supports subsequent families |
| L2: Atomic action understanding | Fine-grained action recognition and temporal grounding | Who is doing what, to which object, and when? | B (T2), C (T3) |
| L3: Event reconstruction | Multi-action understanding, discovery, sequencing and reconstruction | What sequence of actions actually occurred, including simultaneous actions? | E (T4/T5/T7) |
| L4: Procedural reasoning | Experimental context, action-to-step association and procedural interpretation | What experimental step is being performed, and how does it relate to the expected protocol? | F (T9/T10) |
| Cross-level: Evidence verification | Specialist error assessment, correction and conflict resolution | Which specialist predictions are correct, incorrect, incomplete or unsupported? | D (T6/T8), operates across L1–L4 |

The hierarchy corresponds reasonably well to FineBio's available spatial, atomic and procedural annotations, but does not imply that FineBio fully supervises every capability. The design also draws on VideoMind's distinction between temporal grounding, verification and higher-level reasoning (section 13); we do not need to adopt VideoMind's multi-agent architecture. Verification is cross-cutting, rather than a fifth sequential understanding level. The level-to-family correspondence is an organizational aid; families can exercise capabilities at multiple levels.

#### 16.1.3 Complete task inventory and original priorities

Preserve all existing task identifiers for continuity with earlier roadmap revisions. The inventory and qualitative priorities below are those discussed before consolidation into the agreed six families. They identify capabilities, not twelve independently constructed training tasks. In the final agreement, family E receives the largest provisional allocation; T10 remains a primary procedural capability in the original qualitative inventory, while integrated event reconstruction is the overall primary training objective.

| ID | Task | What Qwen learns | Discussed priority | Initial family/status |
|---|---|---|---|---|
| T1 | Scene and object understanding | Recognize and locate objects; describe the visible scene | Medium | A |
| T2 | Atomic action recognition | Identify hand, verb, manipulated and affected objects | High | B |
| T3 | Temporal grounding | Locate a specified event in time | High | C |
| T4 | Action discovery | Identify actions without supplied candidates | High | E |
| T5 | Event reconstruction (including CV-assisted extraction) | Produce a complete, corrected event sequence | Primary | E |
| T6 | Candidate verification | Assess and correct specialist predictions | High | D |
| T7 | Missing-event recovery | Identify events omitted by specialists | High | E |
| T8 | Conflict resolution | Resolve conflicting predictions using visual evidence | Medium | D |
| T9 | Action-to-step association | Associate atomic operations with procedural steps | Medium | F |
| T10 | Procedure-conditioned reasoning | Interpret actual execution given an expected protocol | Primary | F |
| T11 | Protocol deviation detection | Identify skipped, repeated or incorrect steps | Later | Dedicated training deferred |
| T12 | Execution synthesis | Generate a coherent recording-level execution log | Later | Dedicated training deferred |

Several tasks overlap in the capabilities they supervise, so the final decision is to consolidate rather than construct twelve isolated datasets or independently train twelve models. The original five objectives T2/T3/T5/T6/T10 all remain, but T1/T4/T7/T8/T9 are now explicitly incorporated into the initial scope. T11 and T12 remain within the broader research program.

#### 16.1.4 Agreed six task families: intended inputs, targets, examples and rationale

The following are the full conceptual examples and task definitions discussed in the source. They are **illustrative, not actual extracted FineBio training samples**, validated descriptions, finalized schemas or finalized prompts. Input modality, evidence availability, exact target representation and supervision validity are to be operationalized in sections 16.2–16.4.

##### Family A. Scene understanding and object grounding (T1)

- **Conceptual input:** image or short video clip, optionally Deformable DETR predictions.
- **Task/target:** describe relevant objects, their locations and observable relationships.
- **Illustrative output:** the right hand holds a yellow pipette, while the left hand holds an open microtube.
- **Rationale:** preserve general visual understanding, scene context, object localization and relationships instead of restricting Qwen to reproducing the FineBio atomic-action vocabulary. Scene understanding supports interpretation of objects and interactions at subsequent levels, especially when an object category or relationship is not adequately described by specialist predictions.
- **Supervision limitation:** FineBio does not provide comprehensive natural-language scene descriptions. Limited evidence-grounded descriptions may be derived from verified annotations, but richer scene supervision requires additional annotation. Do not infer scene-wide absence, exhaustive object lists, or unsupported relationships from sparse labels. The proposed example is illustrative, not evidence that every element of such a sentence is supervised.
- **Provisional allocation:** 10% of sampled training examples.

##### Family B. Atomic action recognition (T2)

- **Conceptual input:** short video clip, optionally specialist predictions.
- **Task/target:** identify the actors, actions and associated objects, including acting-hand laterality, manipulated-object and affected-object roles.
- **Illustrative output:** right hand, insert, yellow pipette, microtube.
- **Rationale:** provide targeted supervision of fine-grained visual and interaction understanding independently of full event reconstruction. Learn who performs which action on which objects, including information ActionFormer cannot supply directly.
- **Preserved constraints:** retain the original hand-specific annotations and separate object roles rather than collapsing targets to the hand-agnostic fused ActionFormer label. Account for visible state where supported and overlapping/bimanual actions (sections 5.1, 7 and 9). Exact output fields, concurrency handling and input variant mixture remain open.
- **Provisional allocation:** 15%.

##### Family C. Temporal grounding (T3)

- **Conceptual input:** video clip and an event description.
- **Task/target:** identify when the specified event begins and ends.
- **Illustrative query:** when does the right hand insert the pipette into the microtube?
- **Illustrative answer:** 2.1–3.4 s.
- **Rationale:** isolate temporal localization from action recognition by specifying the event in the question. This makes it possible to assess whether the model can localize a given event rather than confounding localization failure with failure to recognize its semantics.
- **Preserved constraints:** distinguish simultaneous or repeated instances of the queried action; retain actual decoded timestamps, original boundaries and valid observable/censored endpoints. An action crossing a clip boundary must not be assigned a fabricated start or end. Timestamp convention, query formatting, precision, negative/ambiguous cases and regression supervision remain open.
- **Provisional allocation:** 15%.

##### Family D. Specialist prediction verification, correction and conflict resolution (T6, T8)

- **Conceptual input:** video clip and candidate specialist predictions.
- **Task/target:** retain, revise, reject or mark a prediction as unresolved; resolve conflicting hypotheses using visual evidence.
- **Illustrative case:** ActionFormer predicts insertion into a tube rack; Qwen revises the affected object to a microtube based on visual evidence.
- **Rationale:** explicitly teach Qwen to evaluate specialist outputs rather than copy them. T6 addresses whether a candidate is supported and what correction is necessary; T8 addresses conflicts among predictions. The shared family trains cross-level verification and allows uncertainty when the supplied evidence is insufficient.
- **Supervision limitation:** unmatched predictions are not automatically negative examples because FineBio annotations can be incomplete and visibility ambiguous. Preserve unresolved/masked cases and distinguish annotation correspondence from visually established correctness. Use actual imperfect specialist evidence in intended guided conditions, without substituting oracle target labels. Exact candidate representation, correspondence, attribute-level decisions versus whole-candidate decisions and the form of revision supervision remain open (sections 7, 9, 16.2–16.4).
- **Provisional allocation:** 15%.

##### Family E. Event discovery, reconstruction and missing-event recovery (T4, T5, T7)

- **Conceptual input:** video window with optional specialist predictions. T4 exercises discovery without supplied candidates; guided T5/T7 conditions exercise reconstruction and recovery beyond supplied hypotheses.
- **Task/target:** reconstruct the complete sequence of observable events within the window, including concurrent actions and events omitted by specialists.
- **Illustrative output:**

| Interval | Observable event |
|---|---|
| 0.2–1.1 s | Left hand opens microtube |
| 0.8–1.9 s | Right hand takes pipette |
| 2.1–3.4 s | Right hand inserts pipette into microtube |

The first two illustrated events overlap in time; an ordered event list need not imply nonoverlapping or strictly serial actions.

- **Rationale:** combine action recognition, temporal localization, correction and missing-event discovery. This family is the most directly aligned with reconstructing actual experimental execution and receives the greatest training emphasis. It complements targeted tasks by requiring Qwen to integrate their capabilities within an entire window. Retain unguided discovery as well as guided reconstruction so the model is not limited to enumerating or copying candidates.
- **Preserved constraints:** complete observable sequence is the intended capability, not a claim that reference annotations exhaust all events. Retain overlapping hypotheses, actor and object roles, evidence provenance, missing-label validity and uncertainty. Whether to generate corrected event lists, explicit revisions or a shared representation, and how to allocate unguided/guided examples inside E, remain open.
- **Provisional allocation:** 30%, the largest family share and primary training objective.

##### Family F. Action-to-step association and procedure-conditioned reasoning (T9, T10)

- **Conceptual input:** video window, specialist predictions and independent expected protocol. Prior execution history may be considered as appropriate later.
- **Task/target:** interpret the experimental purpose and associate observed actions with procedural steps.
- **Illustrative distinction:** distinguish aspirating supernatant from adding wash buffer despite similar pipetting motions.
- **Rationale:** connect low-level visual observations and atomic actions to laboratory-specific semantic understanding. Similar physical motions may have different procedural meanings depending on experimental context; T9 associates operations with steps and T10 interprets actual execution in light of an independent protocol.
- **Preserved constraints:** protocol expectations inform interpretation but are not observations or evidence that a step occurred. Retain instance-level step identity distinct from lossy native class runs, separate observed, inferred and expected-but-unconfirmed operations, and avoid target execution leakage (sections 4.1, 7, 9.2). Exact protocol representation, execution history availability, output structure and supervision remain open.
- **Provisional allocation:** 15%.

#### 16.1.5 Relative priorities and provisional allocation

| Family | Original task IDs | Agreed objective | Provisional share of sampled examples |
|---|---|---|---:|
| A | T1 | Scene understanding and object grounding | 10% |
| B | T2 | Atomic action recognition | 15% |
| C | T3 | Temporal grounding | 15% |
| D | T6, T8 | Specialist prediction verification, correction and conflict resolution | 15% |
| E | T4, T5, T7 | Event discovery, reconstruction and missing-event recovery | **30%** |
| F | T9, T10 | Action-to-step association and procedure-conditioned reasoning | 15% |
| Total | T1–T10 | Shared multitask training | 100% |

Event reconstruction is primary because it is closest to the actual system objective; the other families provide more focused supervision of constituent capabilities. A lower provisional allocation for scene understanding does not remove general scene comprehension from scope; it also requires care because comprehensive natural-language scene supervision is not directly available. The 15% shares are a provisional balance for targeted action, temporal, verification and procedural supervision, not measured optimal proportions.

These percentages refer to illustrative proportions of **sampled training examples**, not finalized loss weights, token proportions, gradient contributions, dataset sizes or empirically optimized ratios. They do not prescribe the split among original task IDs inside a family, video-only versus guided mixtures, oversampling policies or actual number of examples. Those decisions belong to section 16.4. With differing answer lengths and valid target counts, equal per-example shares need not imply equal optimization influence. Preserve this distinction when the sampling and loss design is finalized.

#### 16.1.6 Learning objective and initial optimization agreement

Three optimization approaches were considered, distinct from the choice of training tasks:

| Approach | Mechanism | Decision and rationale |
|---|---|---|
| Generative supervised fine-tuning | Qwen generates the desired answer using standard token-level cross-entropy | **Start here.** One shared adapter across all six families is the simplest test of whether Qwen learns complementary capabilities and integrates specialist evidence. |
| Auxiliary task losses | Additional prediction heads for timestamps, verification classes or other structured quantities | Subsequent experiment if ordinary generative training is insufficient; preserve M2/M2a/M2b methodology and matched data (section 8). |
| Separate task-specific LoRAs | Independently specialize adapters for different capabilities | Consider if shared multitask training produces interference; not an initial requirement. |

The initial experiment uses **one shared QLoRA adapter trained with standard generative SFT and token-level cross-entropy across all six task families**. Different prompts select the intended task. This is an agreement on the initial learning objective and training strategy, not approval of exact prompts, tokenization, labels, loss normalization, task weights, adapter rank/targets, learning rate, example counts, batch sizes, epochs, compute or execution. Keep the underlying dataset reusable for later explicit localization losses, verification classification or separate LoRA experiments where justified. Auxiliary heads and task-specific adapters are deferred until initial results motivate them; they are not abandoned. Retain M2a versus M2b and matched optimization/data comparison as the proposed framework if auxiliary training is pursued.

#### 16.1.7 Deferred training objectives and justification

| Capability | Current decision | Rationale and future gate |
|---|---|---|
| T11 dedicated protocol deviation detection | Defer dedicated initial training | Requires more reliable examples of actual procedural deviations, rather than treating sparse author metadata or missing visual evidence as confirmed error labels. Preserve actual deviation identification as a future research capability and keep the existing metadata (section 9.7). |
| T12 dedicated full-recording execution synthesis | Defer dedicated initial training | Establish reliable short-window event reconstruction before introducing long-range context and accumulated execution history. Full-recording log synthesis remains the near-term system deliverable and broader research objective; deferral concerns a dedicated training objective, not the deliverable. |
| Auxiliary heads / explicit localization or verification losses | Defer until initial SFT results justify them | Determine whether targeted non-generative supervision addresses observed failure modes; retain M2 design. |
| Separate task-specific LoRAs | Defer until evidence of interference justifies them | Start with shared multitask adaptation; later compare specialized adapters using the same underlying dataset where possible. |

Neither T11 nor T12 is excluded from the research scope. The short-window training focus is a staged learning strategy, not a redefinition of the final evidence-grounded execution-log objective.

#### 16.1.8 Final agreement and next design decision

| Component | Status |
|---|---|
| Training strategy (multitask hybrid, shared backbone and adapter) | Agreed |
| Hierarchy (L1–L4, cross-level verification) | Agreed |
| Task scope and priorities (six families covering T1–T10; E primary; T11/T12 deferred) | Agreed |
| Initial learning objective (generative SFT/token-level cross-entropy) | Agreed |
| Exact family sample allocation | Provisional 10/15/15/15/30/15%; revisit in dataset design |
| Input representation | Subsequently agreed at architecture level (16.2); numerical settings provisional |
| Output representation | Subsequently agreed at representation level (16.3); exact schema and supervision operationalization pending |
| Supervision and dataset construction | Pending (16.3–16.4) |
| Evaluation and ablations | Pending (16.5) |
| Training hyperparameters | Detailed proposal documented (16.6); confirmation and feasibility pending |

Final decision: adopt the six task families, with integrated event reconstruction as the primary objective and remaining families as complementary supervision; train one shared QLoRA adapter initially and preserve the option to specialize later. The conceptual input/output examples above define intended capabilities, not actual extracted data or finalized contracts. The next discussion at the time of this agreement focused on input design; its subsequent consensus is documented in section 16.2. Output design has subsequently been agreed (section 16.3); the subsequent supervision and training-example construction proposal is documented in §16.4; evaluation design follows confirmation. Exact representations, counts, sampling and loss implementation will be decided separately. This agreement authorizes documentation of the design only; no dataset generation, training or new compute is initiated by this update.

### 16.2 Model input design

**Status: AGREED input architecture and representation principles; numerical configurations provisional pending actual processor token counts and training-memory feasibility.** Initial training uses a hybrid of focused task-specific and joint reconstruction examples (Option C below), one shared Qwen3-VL-4B-Instruct/QLoRA adapter and generative SFT. Primary inference is joint multi-level reconstruction in one Qwen invocation per window. Native full-frame video, independent spatial/temporal specialist candidates, full compact expected protocol and independent windows are the baseline. Initial evidence condition is video + CV + protocol, without deliberate modality dropout. Exact prompt/serialization, frame/window budgets, thresholds and task-mixture implementation remain open. Output architecture subsequently agreed (§16.3); the construction proposal is documented (§16.4), with evaluation design next after confirmation.

**Provenance and chronology:** `Continue Project Context (6)(1).pdf` (initial input-design proposal); first intervening user message (approves native video, task-dependent windows and FPS, full-frame baseline, spatial and independent temporal evidence, full protocol, independent-window history approach and unified records; challenges overly short procedural windows, pixel retention and factorial-dropout cost); `Continue Project Context (7)(1).pdf` (reconsidered temporal scope, resolution, visual budgets and dropout); second intervening user message (questions 1 FPS and distinction between multitask, multihead and single-pass inference; chooses one full-evidence condition initially); `Continue Project Context (10).pdf` (reconciles task-conditioned and joint training, revises visual defaults, defers dropout); `Continue Project Context (11).pdf` (final consensus). The latest user decisions and final response supersede earlier alternatives, which remain recorded for rationale. No new measurements, training runs or cache completion are claimed in this update.

#### 16.2.1 Evidence sources and modular input principle

Qwen interprets video using specialist predictions as supporting evidence, rather than translating those predictions into a different format. Distinguish direct observations, specialist hypotheses, expected procedural knowledge and reference supervision.

| Source | Contents | Question addressed |
|---|---|---|
| Raw visual evidence | Native video frames, timestamps, optional future detailed crops | What can actually be observed? |
| Spatial evidence | Deformable DETR detections, class, box, score, timestamp, optional predicted track ID | Which objects may be present and where? |
| Temporal evidence | ActionFormer atomic-operation hypotheses; MS-TCN++ step segments | What operations may have occurred, and when? |
| Procedural knowledge | Full compact independent expected protocol; optional future execution history | What might these actions mean experimentally? |

Keep modular data and model-facing views so a change in one source, formatting, threshold or sampling policy does not require regenerating unrelated evidence or rebuilding the reference dataset. The original proposal allowed deliberate omissions by family; the final initial training condition uses all available video + CV + protocol evidence, with task-specific query and visual scope, not an exhaustive menu of availability combinations. Preserve genuine missingness; never invent a source or fill it with oracle annotations. The scene single-frame configuration is an explicit focused exception to video as the default, not a requirement to supplement all video examples with images.

#### 16.2.2 Multitask training, joint prediction, multihead and multistage inference

The second user message raised an architectural question: if Qwen performs multitask reconstruction in one pass, why do tasks have different input windows/FPS? Multitask learning, joint prediction, multihead architectures, multiple adapters and multistage inference are independent design axes.

| Option | Training design | Advantages and constraints |
|---|---|---|
| A. Task-conditioned multitask | Separate focused examples with task instruction and potentially different clips, resolutions and FPS update the same shared adapter via the same LM loss | Targeted supervision and flexible input budgets; no separate models/heads or sequential training stages required. If trained only on separate outputs, generating all outputs may require separate queries; joint composition is not guaranteed. |
| B. Joint multitask prediction | Shared video + DETR + ActionFormer + MS-TCN++ + protocol; generate one structured response containing scene/objects, atomic actions, boundaries, corrections, event sequence and procedural steps | Directly trains integration in one invocation, without separate architectural heads; requires sufficiently comprehensive valid supervision at multiple levels. |
| C. Hybrid of A and B | Mix focused task-specific examples and joint reconstruction examples within the same dataset and shared adapter | **Agreed.** Focused examples develop individual capabilities; joint examples explicitly teach their integration in a single response. Avoid assuming capabilities automatically compose. |

The earlier Option A illustration used atomic recognition (4 s, 8 FPS), reconstruction (16 s, 4 FPS), and procedural reasoning (60 s, 1 FPS), all with task-specific prompt + CV + protocol. These are examples of different training inputs updating the same parameters, not three separate models or sequential deployment calls; the 1 FPS procedural default has since been superseded for joint reconstruction. The language-model analogy is separately training summarization, extraction and reasoning questions while also training responses that perform all three together.

| Concept | Meaning | Initial decision |
|---|---|---|
| Multitask | Learn several capabilities | Yes, six families A–F |
| Joint prediction | Generate multiple related outputs in one response | Yes, explicitly train joint examples |
| Multihead | Additional neural prediction layers for distinct objectives | Deferred; preserve M2/M2a/M2b |
| Multistage | Repeated Qwen invocations using intermediate outputs | Deferred |
| Multi-adapter | Separate task-specific LoRAs | Deferred |

Use one shared model and one QLoRA adapter with token-level generative cross-entropy. Separate training examples may have different input scopes, but a joint example supplies one common visual/contextual input for its requested levels; do not feed six independently processed clips merely because six capability families exist. Deployment initially uses joint multi-level reconstruction in **one Qwen invocation per window**, not one call per task. Here one invocation means a single model generation request, which can still require autoregressive decoding steps; it does not mean one neural-network forward operation generates all tokens simultaneously. Long recordings may require multiple windows, not a mandatory sequential task chain. The joint output representation is agreed in §16.3; exact schema, field availability and masking remain to be operationalized during supervision design. No requirement that every joint sample has valid labels for every level.

#### 16.2.3 Visual modality and sampling

**Native video default, full-frame baseline.** User explicitly approved these choices. Compare:

| Representation | Advantages | Limitations / status |
|---|---|---|
| Native video | Retains temporal structure and native video processing/timestamp support | Must control and verify frame sampling and timestamps; agreed default |
| Multiple timestamped images | Explicit frame selection and easy spatial association | Does not use native video-specific temporal encoding in the same way; optional future alternative |
| Hybrid native video + selected high-resolution images | Combines temporal context and detailed inspection | More tokens and potential redundancy; future extension |
| Full frame | Retains both hands, surrounding apparatus and scene context | Agreed baseline |
| ROI-only crops | Magnifies local interaction | Loses context; detector failure could eliminate the evidence needed to correct the detector; not initial default |
| Full frame + local crop | Preserves context and supplies detail | Additional tokens and transforms; deferred comparison |

ROI proposals may use detected hands, manipulated-object candidates, overlapping objects or motion, but no mandatory ROI selection initially. Preserve original-resolution media and exact source frames/timestamps, actual processor resize/sample behavior and transformations. Verify the video processor does not silently resample, reorder or change timing. Qwen video/image pixel budgets are independent of DETR resize and sampling (§9.13.7).

| Sampling strategy | Advantage | Tradeoff |
|---|---|---|
| Fixed FPS | Consistent temporal resolution | Variable cost with window duration |
| Fixed frame count | Predictable input size | Longer videos lose temporal detail |
| Task-specific FPS | Matches density to capability | More configuration complexity |
| Adaptive sampling | Concentrates evidence near relevant/uncertain activities | Depends on event selection; may miss events absent from CV |
| Multiscale sampling | Global context plus local detail | Additional sampling/representation complexity |

Agreed: task-specific uniform sampling initially. Approximately 69% of training atomic operations last less than 1 s (§9.4); low rates may completely omit events. Adaptive sampling cannot rely exclusively on specialist predictions, because a missed operation could then never be visually inspected. Future adaptive strategy should retain uniform background/discovery coverage and add frames at uncertain or interaction-intensive intervals. Store actual sample times, not merely nominal FPS.

#### 16.2.4 Temporal scope, revised windows and procedural reasoning

The user challenged the initial 8–12 s reconstruction and 16–24 s procedure windows as too short, especially for coarse understanding. Distinguish temporal coverage from temporal resolution. The source discussion cites FineBio mean durations of approximately 0.91 s per atomic operation, 14.3 s per procedural step and 3.9 min per protocol; these are publication-level figures as reported in the discussion, not a new audit of observed procedural intervals. The training metadata already audited in §9.8 gives ~230 s per recording (618.13 min / 161 recordings); a 24 s window covers about 10% of a typical recording, or approximately one to two average steps. Adequate for local step recognition, not necessarily overall procedural reasoning.

| Understanding scale | Intended capability | Necessary evidence |
|---|---|---|
| Fine-grained | Hand movements, object interactions | Short densely sampled clip, e.g. 4 s |
| Intermediate | Multiple atomic operations, concurrent events and transitions | Medium-length clip, e.g. 16–30 s |
| Coarse | Experimental progress, step order, purpose | Long segments or entire recording |

A 2 s view may show pressing a pipette plunger but fail to establish aspiration versus dispensing or the source/destination container. Similar pipetting movements can have distinct procedural purposes. Consider short 16–24 s windows (detailed local evidence, weak global context); long 45–90 s windows (multiple steps/transitions, may miss earlier context); full recording at lower FPS (global context, loses rapid operations); multiscale global + detailed local evidence (more complex). The user favored broader context; whole-recording procedural examples are now retained.

Separate **observation context** from **query/output scope**: e.g., supply 0–120 s but ask to interpret only 30–60 s. This enables full-recording visual context in family F without requiring exhaustive recording-level synthesis (T12 remains deferred as a dedicated objective). Surrounding context can help interpret queried events; predicted events outside sampled visual evidence remain hypotheses, not independently verified observations. Offline temporal specialists may provide context between sampled frames, but cannot restore absent visual evidence.

The second user objection concerned 1 FPS: a 0.4 s manipulation may lie wholly between 1 s samples; 2/4/8 FPS give intervals 0.5/0.25/0.125 s respectively. The prior 1 FPS suggestion assumed exclusively coarse procedural questions. For joint atomic and procedural reconstruction that assumption fails: **1 FPS is not the default for joint prediction.** Preserve detailed 16–30 s joint reconstruction at provisional 4 FPS, with dense focused examples at 8 FPS. A global overview complements, rather than replaces, detailed local reconstruction. Future multiscale variant: sparse whole-recording overview and dense local window within the same invocation, without mandatory multiple inference passes. Do not assert that 4 FPS captures every subsecond operation; inspect actual observability and compare higher rates if justified.

#### 16.2.5 Spatial resolution, visual-token budget and feasibility

The user questioned aggressive resolution reduction. Initial choices were compute-driven; there is no evidence that 512 x 384 is sufficient for fine-grained laboratory understanding. Higher resolution for detail-sensitive tasks, lower for longer/coarser inputs is the revised strategy; keep resolution configurable instead of embedding permanently resized frames as the only source.

The source discussion describes Qwen3-VL spatial patches of 16 x 16, spatial merge factor 2 per dimension and temporal patches of two frames. Under the stated assumptions (even frame count, spatial dimensions divisible by 32, processor preserves selected frames and dimensions), the approximate LM visual token count is:

```text
N_image ≈ H W / (32 × 32)
N_video ≈ N_frames H W / (2 × 32 × 32)
N_frames ≈ window_seconds × FPS
```

This is an architectural estimate, excluding instructions, specialist text, timestamps, extra images and output tokens, not measured sequence length or training memory. Temporal padding, processor resizing and actual tokenization may alter counts. Verify exact training-compatible processor configuration and measure realized tokens and forward/backward memory before constructing large datasets. Inference memory does not establish QLoRA feasibility on L4 because training also requires activations. When memory limits arise, choose the dimension to reduce based on capability, not uniform degradation.

| Full-frame resolution | Original spatial pixels retained (1920 x 1440 source) | Approximate visual tokens per still image |
|---|---:|---:|
| 1920 x 1440 | 100% | 2,700 |
| 1280 x 960 | 44.4% | 1,200 |
| 960 x 704 | 24.4% | 660 |
| 768 x 576 | 16.0% | 432 |
| 640 x 480 | 11.1% | 300 |
| 512 x 384 | 7.1% | 192 |

960 x 704 approximates 4:3 with dimensions aligned to 32, so preserve aspect ratio/transform provenance rather than silently distort geometry. 768 x 576 retains 40% of source width and height but 16% of pixels; the quadratic area loss is real. A hypothetical 12 x 60 px pipette tip at source resolution would be approximately 8 x 40 at 1280 x 960, 5 x 24 at 768 x 576, 3 x 16 at 512 x 384. These are illustrative resized dimensions, not measured FineBio boxes. Reduced detail can obscure tip attachment, whether a tip is inside/above a tube, contact and relative motion. DETR evidence cannot reconstruct missing visual details needed to verify its predictions.

Revised resolution direction: scene stills at 960 x 704 or 1280 x 960; short detailed clips at 768 x 576; longer coarse inputs at 640 x 480; avoid 512 x 384 default without a demonstrated compute need. Window, FPS and resolution must be chosen jointly. Example budget calculations from the discussion: 24 s at 8 FPS and 768 x 576 gives 192 frames, 41,472 visual tokens, 125 ms spacing and 16% original pixels; 16 s at 4 FPS and 640 x 480 gives 64 frames, 9,600 tokens, 250 ms spacing and 11.1% pixels. These are estimated, not actual processor measurements.

#### 16.2.6 Provisional visual configurations and evolution of the proposal

**Final consensus defaults** from `Continue Project Context (11).pdf`, p. 1. These numerical settings are provisional pending feasibility checks; initial joint reconstruction is 16–30 s, not the earlier 8–12 s default.

| Training example | Window | FPS | Qwen resolution | Approx. visual tokens |
|---|---|---:|---|---:|
| Scene understanding (A) | Single frame | N/A | 1280 x 960 | 1,200 |
| Atomic recognition (B) | 4 s | 8 | 768 x 576 | 6,912 |
| Temporal grounding (C) | 8 s | 4 | 768 x 576 | 6,912 |
| Prediction verification (D) | 6 s | 4 | 768 x 576 | 5,184 |
| Joint event and procedural reconstruction (primarily E, integrating relevant other capabilities) | 16 s | 4 | 768 x 576 | 13,824 |
| Extended joint reconstruction | 30 s | 4 | 640 x 480 | 18,000 |
| Global procedural understanding (F) | Entire recording | Budget-constrained | 640 x 480 | Variable |

Global examples may use a uniformly spaced frame budget rather than fixed FPS: the earlier candidate of up to 96 frames at 640 x 480 gives ~14,400 visual tokens and ~0.42 FPS for 230 s. This is a candidate for coarse-only understanding, not a finalized frame cap or rate and not sufficient for full atomic reconstruction. Focused F local window parameters beyond the joint defaults remain open. The final report's table retains 4 FPS for temporal grounding and verification; 8 FPS for focused atomic recognition. Reconsider higher density if needed based on observed failures and memory. Retain all source data; detector cache remains 8 FPS at its original checkpoint resolution, independent of Qwen sampling.

**Historical candidate settings (superseded, retained to document the revisions):**

| Family | Initial proposed range | Initial representative setting (window/FPS/resolution/tokens) | Intermediate revised setting before final joint-inference clarification |
|---|---|---|---|
| A | Single frame or 2–4 s | 1 image / N/A / 768 x 576 / 432 | 1 image / N/A / 1280 x 960 / 1,200 |
| B | 2–4 s | 4 s / 8 / 640 x 480 / 4,800 | 4 s / 8 / 768 x 576 / 6,912 |
| C | 6–10 s | 8 s / 4 / 640 x 480 / 4,800 | 8 s / 4 / 768 x 576 / 6,912 |
| D | 4–8 s | 6 s / 4 / 640 x 480 / 3,600 | 6 s / 4 / 768 x 576 / 5,184 |
| E | 8–12 s | 10 s / 4 / 512 x 384 / 3,840 | 16 s / 4 / 640 x 480 / 9,600; possible 24–32 s or higher FPS |
| F | 16–24 s or longer | 24 s / 2 / 512 x 384 / 4,608 | Local 60 s / 1 / 640 x 480 / 9,000; global full recording / budget-constrained, up to 96 frames / 640 x 480 / up to 14,400 |

The original proposal tried to equalize approximate visual budgets while emphasizing task-dependent detail; user objections led to expanded context and increased resolution. The later clarification of joint prediction led to higher-rate detailed joint windows rather than defaulting procedural interpretation to 1 FPS. Do not promote historical candidates back into the active defaults. No additional experiment or exact final memory budget is authorized.

#### 16.2.7 Spatial specialist representation (approved)

DETR provides class, box, native score and timestamp; tracker adds tentative association across successive frames; raw video provides appearance, orientation, interaction, motion and context. Spatial specialist hypotheses should support, not replace, these observations.

| Option | Advantage | Limitation / decision |
|---|---|---|
| Boxes drawn on frames | Visually explicit | May obscure details in crowded scenes; future comparison |
| Textual detection lists | Precise, compact, filterable | Qwen must align coordinates with visual evidence; **baseline** |
| Object crops | Detailed appearance | Loses surrounding relationships; future supplement |
| Track-based representation | Efficient temporal identity/movement information | Propagates association errors; optional predicted IDs initially, richer compression later |
| Learned detector feature embeddings | Potentially richer evidence | Architecture modification and feature alignment; deferred |

Use normalized XYXY coordinates relative to the original image geometry:

```text
(x1, y1, x2, y2)_norm = 1000 × (x1/W, y1/H, x2/W, y2/H)
```

Model-facing normalized coordinates are independent of Qwen/DETR resizing when geometry is preserved; cropping or padding requires explicit transforms. Retain original pixel-coordinate native archive, dimensions and transforms; handle invalid/out-of-image boxes according to prior audit (§9.10), without altering raw predictions. Exact rounding/serialization and clipping policy for model-facing values remain to finalize. Predicted track IDs are optional, local hypotheses, not verified object identities; untracked detections get frame-local IDs rather than invented persistent IDs.

**Selection and token cost.** The one-clip smoke test yielded ~34 detections/frame at score >=0.3; an 8 s window at 8 FPS would contain over 2,000 box records if every retained prediction were serialized (34 × 64 ≈ 2,176). Many stationary objects recur. Alternatives: all detections (redundancy/cost); fixed confidence threshold (small/occluded objects lost); top-K per frame (background may dominate); interaction-focused filtering (missed CV events may be excluded); track-based compression (dependent on identity reliability). Agreed hybrid selection direction, with exact thresholds/record budgets pending inspection of actual examples:
- Retain hands and potentially relevant objects, with general scene context.
- Include DETR classes corresponding to ActionFormer candidate object categories as relevant, without treating the temporal predictions as verified or matching particular identities.
- Do not limit to predicted interactions; preserve discovery coverage.
- Select spatial records at relevant timestamps, optionally compress repeated observations with tracks.
- Keep original low-confidence/raw archive accessible; do not irrevocably prune the cache.

Illustrative model-facing list (not extracted evidence; same example as original discussion):

```text
SPATIAL CANDIDATES
Coordinates: normalized XYXY, 0–1000.
IDs are predicted track identities, not verified identities.
t=0.50s
H01 right_hand       [620,210,870,730] 0.91
P03 yellow_pipette   [510,280,710,820] 0.83
T07 micro_tube       [430,690,520,850] 0.76
t=1.00s
H01 right_hand       [590,250,840,750] 0.89
P03 yellow_pipette   [470,310,660,850] 0.85
T07 micro_tube       [425,680,515,840] 0.72
```

Predicted continuity does not prove physical identity. Retain observed detections separately from tracker extrapolation; original frame time/ID must be verified for exact joins. This choice does not require detector overlays, mandatory tracking or relationship-model retraining.

#### 16.2.8 Temporal specialist input (approved independent evidence baseline)

| Source | Temporal scale | Model-facing fields |
|---|---|---|
| ActionFormer | Atomic operations, commonly subsecond | Fused operation decomposable into verb/manipulated/affected category; interval, native score and candidate ID |
| MS-TCN++ | Procedural steps, commonly several seconds | Native step category, interval, native score and candidate ID |

**Independent versus pre-integrated predictions.** Initial Approach B: minimal validity filtering, relevant-window retrieval, formatting and independent source-labeled hypotheses. Example: ActionFormer predicts insertion 1.2–2.3 s, DETR locates pipette/tubes, MS-TCN++ predicts add wash buffer 0–18 s. Qwen integrates and verifies these sources. An alternative is to associate hand, tool, particular tube and step algorithmically before Qwen sees the video. This may reduce reasoning burden but risks introducing incorrect relationships presented as authoritative. The system specifically aims to learn such relationships. User explicitly approved independent evidence first; defer hard-coded hand-object association, cross-model event merging, explicit graph construction and learned feature fusion as later controlled comparisons to the baseline. Category-based spatial selection above is retrieval, not established semantic association.

Illustrative ActionFormer representation:

```text
ACTION CANDIDATES
A01 | 0.3–1.1s | take yellow_pipette | 0.71
A02 | 1.2–2.3s | insert yellow_pipette into micro_tube | 0.65
A03 | 1.4–1.8s | press yellow_pipette | 0.52
A04 | 2.1–2.7s | detach yellow_pipette from micro_tube | 0.48
```

Fused head primary (§9.12.2); individual verb and object heads optional supplementary evidence. ActionFormer does not predict acting-hand identity or specific object instances; Qwen must infer/verify these from available evidence. Keep overlapping candidates to preserve concurrent actions. Avoid aggressive temporal NMS across distinct categories, which could erase true simultaneous events. Thresholds, top-K and compact serialization remain configurable.

Illustrative MS-TCN++ representation:

```text
PROCEDURAL STEP CANDIDATES
S01 | -12.0–3.8s | aspirate_supernatant | 0.92
S02 | 3.8–18.1s  | add_wash_buffer     | 0.81
```

Retrieve segments overlapping the window, optionally adjacent segments for context. Negative clip-relative starts mean segments begin before the clip, not invalid source intervals. If visual observation is 0–8 s, do not mark pre/post-window portions as visually verified. Preserve absolute recording bounds and clip-relative times; use valid overlap handling and censoring. MS-TCN++ and ActionFormer were run offline on recording-level features; predictions may incorporate future context, acceptable for current offline reconstruction, not a causal real-time benchmark. Future streaming requires a separate causal-input design.

Native scores are not calibrated probabilities or comparable across models: DETR 0.8 need not equal ActionFormer 0.8 in reliability. Do not mathematically combine scores or instruct Qwen to trust the largest score as definitive. Keep native scores and source provenance; confidence calibration remains a possible future study.

#### 16.2.9 Protocol and execution context (approved)

| Expected protocol choice | Benefit | Risk / status |
|---|---|---|
| No protocol | Tests visual understanding | Hard to distinguish similar motions; later reduced-input diagnostic |
| Full expected protocol | Complete experimental context | Confirmation bias, model may reproduce expected rather than actual steps; **agreed default** |
| Retrieved relevant subset | Compact/local context | Retrieval can exclude the actual step; later optional comparison |

FineBio protocols are short enough to supply the full compact expected sequence without a separate retrieval system. Similar DNA purification motions may mean aspiration of supernatant, addition of wash buffer or ethanol; visual motion alone need not identify reagent. Explicitly label protocol as expected independent instructions; unique step-instance IDs preserve repeated steps (e.g. first vs second ethanol wash). Retain the already verified canonical protocol and native mapping (§9.2). Protocol alignment must not become oracle supervision in the input, and an expected instruction or predicted step is not proof of execution.

| Previous execution context | Benefit | Limitation / decision |
|---|---|---|
| None | Independent window interpretation | Limited long-range continuity; initial default |
| Surrounding/previous specialist predictions | Already available | May contain errors; optional context initially |
| Ground-truth prior events | Clean teacher-forced context | Unrealistic deployment and possible leakage; deferred, explicitly marked if ever used |
| Previous Qwen predictions | Matches eventual autoregressive execution history | Error propagation; deferred |

User approved independent windows with optional surrounding specialist context. Full-video/coarse observation may be used with narrower output scope; do not confuse this with accumulated Qwen-generated history. Teacher-forced history and predicted history may be compared later, but never include ground-truth events inside the queried interval as history. No mandatory accumulated state or multistage Qwen invocation initially.

#### 16.2.10 Per-family input scope, evidence availability and dropout decision

The original proposal distinguished required vs optional sources per family, as follows (historical task-relevance matrix; superseded as an initial training availability policy, not as a description of task relevance):

| Family | Visual | DETR | ActionFormer | MS-TCN++ | Protocol |
|---|---|---|---|---|---|
| A Scene | Required | Optional | Usually omit | Omit | Omit |
| B Atomic | Required | Optional | Optional | Usually omit | Usually omit |
| C Grounding | Required | Optional | Optional | Usually omit | Usually omit |
| D Verification | Required | As relevant | As relevant | As relevant | Optional |
| E Reconstruction | Required | Usually include | Usually include | Optional | Optional |
| F Procedure | Required | Optional | Usually include | Usually include | Include |

For C include the event description/query identifying the event to localize; for D include the candidate being evaluated. Focused and joint examples differ in visual scope and requested outputs. The second user message explicitly chose **one initial training condition, video + CV + protocol**, to maximize information and get a working system, instead of deliberate video-only/partial-CV variants. Therefore the matrix above must not be used to mandate initial source omission. Supply available relevant specialist evidence and full compact protocol by default; exact per-family retrieval and query/target separation will be specified when building examples. Actual source unavailability is different from a successful run returning no qualifying detections. Neither should be represented as a fabricated prediction or assumed visual absence. Family E includes T4/T7 discovery capabilities: the model should discover events beyond supplied candidates, not treat CV as an exhaustive event list. The narrower T4 no-candidate input condition and earlier optional guided/unguided mixtures are retained as later diagnostics/variants, not a requirement to train a second initial evidence condition. How to construct T4 supervision within the full-evidence baseline remains an explicit dataset-design question.

**Why dropout was considered:** sampled ActionFormer agreement was higher on train than validation (§9.12.4), suggesting possible excessive reliance on cleaner training predictions. Two alternatives: fixed input variants (some video-only, some specialist-assisted, reproducible) or stochastic evidence dropout (randomly omit sources). Earlier recommendation favored fixed variants and potentially stochastic dropout later. User raised combinatorial cost: four optional sources (DETR, ActionFormer, MS-TCN++, protocol) yield 2^4 = 16 availability combinations before FPS, resolution, window and strategy combinations. A full factorial experiment is unnecessary. Dropout is a training-data policy for a single shared adapter, not inherently one training run per combination. A future model could mix video-only, video + CV, video + partial CV and video + CV + protocol examples, then evaluate a few conditions using the same checkpoint.

**Final decision:** no deliberate modality/evidence dropout initially, no factorial experiments. Train the single full-evidence baseline. Consider reduced-input evaluations (video-only, video + CV, video + CV + protocol) on the same trained checkpoint to diagnose inference-time dependence, not as mandatory immediate runs. Such comparisons do not identify the causal benefit of dropout during training; that would require matched training runs with versus without dropout. Defer until excessive specialist reliance or generalization problems are observed. Keep artificial-error injection deferred too. This supersedes earlier proposals for mandatory video-only training examples while retaining independent visual understanding and missing-event discovery as research capabilities.

#### 16.2.11 Unified canonical input record and model-facing views (approved)

Use one canonical video-window/evidence record underlying all six families, rather than six independent dataset formats. Store source video and context/query window, exact sampled frame indices/PTS and timestamps, original dimensions and transforms, spatial predictions, atomic candidates, step candidates, independent expected protocol, provenance/model/run config, source availability and selection parameters. Derive focused and joint model-facing views from this record. Preserve reference annotations and masks in a distinct supervision component; never automatically serialize them into the prompt. Original native predictions remain unchanged and reproducible. Full provenance need not appear in model-facing text. Modular representation permits changing thresholds, window/frame settings, prompts or sources without rerunning already cached predictions (new spatial timestamps may require new detection).

Original illustrative model-facing event reconstruction input, retained in full for design provenance (not a finalized prompt, actual sample or current visual/evidence setting):

```text
SYSTEM INSTRUCTION
Reconstruct observable laboratory activities. Specialist predictions are
unverified hypotheses. Resolve disagreements using visual evidence. Do not
assume expected protocol steps were performed.

TASK
Reconstruct the atomic operations occurring within this ten-second window.

VISUAL INPUT
Native video clip
10 seconds · 4 FPS · 512 × 384
Local timestamps: 0–10 s

SPATIAL CANDIDATES
0.5s: H01 right_hand, P03 yellow_pipette, T07 micro_tube
1.0s: H01 right_hand, P03 yellow_pipette, T07 micro_tube
Bounding boxes and native scores included in actual input.

TEMPORAL CANDIDATES
A01: 0.3–1.1s, take yellow_pipette, score 0.71
A02: 1.2–2.3s, insert yellow_pipette into micro_tube, score 0.65
A03: 1.4–1.8s, press yellow_pipette, score 0.52

PROCEDURAL CONTEXT
Unavailable for this example.
```

The example illustrates modular formatting and epistemic separation; its 10 s/512 x 384 setting and missing protocol reflect the earlier proposal, superseded by the final visual defaults and full-evidence policy. Do not copy these obsolete settings into the initial training configuration. Include the full expected protocol and independent MS-TCN++ candidates in the new baseline where available. A final joint example schema will be designed in §16.3 rather than fabricated here.

#### 16.2.12 Final agreement, implementation boundaries and next decision

| Component | Agreed / current status |
|---|---|
| Backbone and learning | Shared Qwen3-VL-4B-Instruct, one QLoRA adapter, generative SFT |
| Training architecture | Option C: focused task-specific plus joint reconstruction examples |
| Inference | Joint multi-level reconstruction, one invocation per window |
| Auxiliary heads / separate adapters / multistage inference | Deferred |
| Visual modality | Native video with explicit timestamp alignment; focused scene still exception |
| Coverage | Task-dependent, including global procedure examples; joint reconstruction 16–30 s provisional |
| FPS and resolution | Task-dependent uniform sampling, 4 FPS joint, 8 FPS focused atomic, higher detail for short tasks; all numerical settings provisional |
| Spatial view | Full-frame baseline; images/crops/ROI and multiscale/adaptive evidence future alternatives |
| DETR | Timestamped text classes, normalized XYXY boxes, native scores; optional predicted track IDs |
| Temporal CV | Independent ActionFormer fused candidates and MS-TCN++ step candidates, intervals/scores |
| CV integration | Minimal retrieval/filtering/formatting; cross-specialist association, graph construction and feature fusion deferred |
| Protocol | Full compact expected protocol by default; unique repeated instance IDs; expectations distinct from observed execution |
| History | Independent windows and optional surrounding specialist predictions; accumulated Qwen/teacher-forced history deferred |
| Initial availability | Video + CV + protocol, no deliberate modality dropout or factorial experiments |
| Data organization | One canonical evidence record, focused/joint views, configurable preprocessing, preserved source predictions, separate supervision |

The agreed detector cache (original checkpoint resolution ~1067 x 800 at 8 FPS) is independent of Qwen input resolution and FPS. The full spatial pilot is complete per the supplied reports (§9.13.6); BoT-SORT at 8 FPS is the recommended optional tracking baseline, and completion of full-recording DETR inference remains unverified. Neither blocks output-design discussion. Numerical input settings, candidate filtering/limits, exact time/coordinate serialization, actual processor behavior and realized text/visual/target token budgets require representative example inspection and measured training feasibility. No exact prompt or training-data format approved by this input agreement. No new experiments, code, dataset generation or GPU execution authorized by this documentation update.

**Subsequent agreement:** §16.3 establishes hierarchical graph-compatible JSON for focused and joint outputs, with explicit cross-level references and annotation-supported target projections. Next settle supervision/example construction (§16.4), evaluation/ablations and exact training hyperparameters.

### 16.3 Output and supervision design

**Status: AGREED output representation architecture, conventions and initial target scope.** Canonical hierarchical, graph-compatible JSON; hybrid FineBio-aligned core vocabulary plus optional open-vocabulary descriptions; output-local identifiers and references; focused task projections and joint multi-level generation in one Qwen invocation; human-readable execution logs and temporal action graphs derived downstream from the same predictions. Compact initial SFT targets are limited to defensible supervision. Exact versioned machine-readable schema, key requirements/types, serialization, target projections, annotation-to-target conversion, validity masks and evaluation rules remain to be specified and verified during dataset construction. Next: §16.4 supervision and training-example construction.

**Provenance:** `Continue Project Context(3).pdf` (11 pp., complete design discussion and conceptual examples) and `Continue Project Context (1)(3).pdf` (2 pp., final agreed design and next decision). Both are supplied conversation exports. The final agreement takes precedence over earlier alternatives. No new literature review, annotation audit, schema implementation, data generation or training run is performed by this documentation update. All examples below are hypothetical, not verified FineBio observations or mandatory exact M1 schemas.

#### 16.3.1 Scientific objective and representation alternatives

The output must serve both human interpretation and machine-readable reconstruction of laboratory execution. It should express object categories and locations, observable object relationships and states, atomic actions and actors/manipulated/affected roles, temporal boundaries, concurrency and event order, procedural occurrences, relationships among understanding levels, evidence supporting claims, uncertainty and specialist corrections. FineBio directly supervises some of these dimensions but does not supply exhaustive scene descriptions, dense physical identity trajectories or a complete execution history. The broader representation should therefore remain more expressive than the immediately available targets. Do not reduce the scientific objective to reproducing a specialist vocabulary, nor manufacture labels to fill an ambitious representation.

| Representation | Advantages | Limitations |
|---|---|---|
| Natural language | Expressive, flexible, supports general scene understanding | Difficult to parse, compare and aggregate systematically |
| Flat structured JSON | Easy to parse, validate and evaluate | Limited expressiveness for explicit relationships and hierarchy if treated as independent flat records |
| Temporal action graph (TAG) | Explicit entities, actions, temporal relationships and procedural hierarchy | More complex direct generation and supervision |
| Hierarchical JSON | Multiple understanding levels with nested records and references | Requires consistent identifiers and schema design |
| Hybrid structured + natural language | Machine-readable fields and flexible semantic interpretation | Longer responses, possible contradictions between structured labels and descriptions |

**Agreed:** hierarchical, graph-compatible JSON with optional natural-language descriptions. JSON is a serialization format; a temporal action graph is a semantic representation of entities and edges. A graph can be serialized as JSON or constructed from referenced JSON records without training a graph neural network, requiring a distinct graph-generation pass or adding new output heads. Use one canonical representation, with natural language as optional descriptive fields, rather than making Qwen independently generate JSON, a graph and a prose log. This permits reproducible parsing and evaluation while preserving the option of graph-based reasoning and richer semantic outputs later. Generate the requested components autoregressively with the native LM head under the §16.1–16.2 shared QLoRA/generative SFT agreement.

#### 16.3.2 Output hierarchy and references

| Level | Component | Predicted content |
|---|---|---|
| L1 | `scene` | General description, relevant scene context and observable relationships |
| L1 | `objects` | Entities, object classes, spatial observations, states and optional instance references |
| L2 | `actions` | Atomic operations: acting hand, verb, manipulated and affected objects, temporal boundaries |
| L3 | `events` | Semantically meaningful groupings of atomic operations |
| L4 | `steps` | Actual procedural step occurrences, constituent actions/events and possible expected-step associations |
| Cross-level | `verification` | Assessment/correction of specialist predictions and unresolved discrepancies |

The conceptual hierarchy illustrated on p. 2 of the initial proposal is: object entities O01 (right hand), O02 (yellow pipette), O03 (microtube); constituent operations insert pipette (1.0–2.0 s), press plunger (2.2–2.7 s), detach pipette (3.0–3.5 s); a potential solution-transfer event; and an add-wash-buffer procedural interpretation. Cross-level evidence verification considers video, specialist predictions and independent protocol context. This is an illustration of relationships, not evidence of successful transfer or a particular reagent. The hierarchy is not a strict tree: objects may be shared, actions may overlap, events and steps may have uncertain or multiple associations, and reference availability varies. The components are logical records generated in a single response, not six neural prediction heads, six adapters or sequential inference stages.

Use output-local identifiers and typed references to connect components, avoiding repeated copies of entire object/action records. Distinguish output-generated object IDs, specialist detection/candidate IDs, predicted track IDs, source annotation IDs, and independent expected-protocol step-instance IDs. They refer to different entities and must not be conflated. The final schema must define their scope, referential validity and missing/uncertain associations. Across-window identity resolution is not established by local IDs.

#### 16.3.3 L1: Scene understanding, object states and spatial grounding

Six levels of object/scene detail were considered, all supported conceptually by the extensible representation:

| Information | Illustrative example |
|---|---|
| Object inventory | Yellow pipette, microtube, right hand |
| Spatial grounding | Yellow pipette at [510, 280, 710, 820] |
| Object-instance grounding | Pipette O02 associated with predicted track P03 |
| Object state | Microtube is open |
| Object relationship | Right hand holds yellow pipette |
| General scene description | Experimenter manipulates a pipette above a tube rack |

Illustrative object record from the discussion:

```json
{
  "id": "O02",
  "class": "yellow_pipette",
  "observations": [
    {
      "time_s": 1.0,
      "bbox": [510, 280, 710, 820],
      "track_ref": "P03"
    }
  ]
}
```

**Agreed spatial conventions:** normalized XYXY coordinates on the 0–1000 scale, matching §16.2.7; preserve original image geometry, frame/timestamp association and coordinate transform provenance in underlying records. Support both reference-based grounding (select a supplied DETR detection or predicted track) and independent bounding-box prediction (correct a supplied box or recover an object missed by DETR). Restricting grounding to supplied candidates would constrain Qwen to specialist recall and defeat missing-object recovery. Both are supported by the output design; exact reference syntax, spatial target projection and treatment of mismatched detection references remain open.

O02 is an output-local entity, while P03 is a hypothesized tracker association, not verified physical identity. Persistent identities are optional. Do not assume two different predicted track IDs denote two physical objects or that one track cannot merge distinct objects (§9.13.6). Existing annotated spatial frames supply category/box targets; spatial triplets and states supply certain relationship/state labels where valid (§9.3). Dense trajectories, persistent instance identities and richer states/scene descriptions are not generally supervised by the existing sparse annotations. Use exact annotated frames with verified correspondence where attached to video; do not use arbitrary decoded-frame DETR predictions as ground-truth boxes. No requirement to generate a full object inventory for every frame of every joint example. FineBio absence of a label is not evidence of visual absence.

#### 16.3.4 L2: Atomic action representation and hybrid vocabulary

Atomic operations are the most directly supported fine-grained target. Preserve FineBio's acting anatomical hand, verb, manipulated object, affected object and interval. The relationship illustrated on p. 4 is actor (right hand) acts on manipulated object (pipette), which affects another object (microtube), during an insertion operation (1–2 s). Do not reduce these roles to a generic subject-verb-object triple or always equate manipulated object with a tool. ActionFormer does not supply laterality; reference supervision retains it (§5.1).

Illustrative action record:

```json
{
  "id": "A01",
  "start_s": 1.0,
  "end_s": 2.0,
  "hand": "right_hand",
  "verb": "insert",
  "manipulated_object": "yellow_pipette",
  "affected_object": "micro_tube",
  "object_refs": {
    "actor": "O01",
    "manipulated": "O02",
    "affected": "O03"
  }
}
```

Semantic category/role fields remain useful when specific instance grounding is unavailable. Object references are optional where not established, rather than fabricated based on a detector hypothesis. Different attributes permit different evaluation dimensions:

| Correct predicted attribute | Capability evaluated |
|---|---|
| Verb | Action recognition |
| Verb + hand | Actor-specific action recognition |
| Manipulated object | Hand-object understanding |
| Affected object | Interaction consequence/affected-role understanding (category correctness does not itself establish a physical or biochemical consequence) |
| Temporal interval | Temporal localization |
| Specific object reference | Instance-level grounding |

Report attribute-level correctness and joint event correctness separately; an entire event need not be judged semantically worthless because one field is wrong. Exact partial-credit scoring and event correspondence are evaluation design decisions (§16.5), not settled by the output agreement.

Vocabulary alternatives:

| Approach | Advantages | Limitations |
|---|---|---|
| Closed FineBio vocabulary | Direct label alignment and reproducible annotation-based evaluation | Excludes novel objects/operations |
| Open vocabulary | Expressive and transferable across protocols/labs | Ambiguous descriptions, harder evaluation |
| Hybrid | Standardized core categories with optional flexible descriptions | Must preserve consistency between representations |

**Agreed hybrid vocabulary:** exact FineBio labels for annotated core concepts, optional open descriptions for additional supported observations; do not force an out-of-vocabulary operation into the nearest native class. Preserve native namespace/canonical mapping (§9.3); exact textual field definitions remain to be specified. Illustrative extension from p. 5:

```json
{
  "verb": "press",
  "manipulated_object": "yellow_pipette",
  "description": "The right thumb depresses the pipette plunger."
}
```

A description can add visually meaningful specificity, but only when reliable supervision exists. Automatically paraphrasing class labels cannot establish thumb identity, plunger movement or other new evidence. Detailed descriptions may be evaluated/supervised after additional review; preserve open-vocabulary support without requiring unsupported prose in initial targets.

The earlier §16.3 placeholder contained a simpler illustrative T5 target (preserved here for provenance, not an alternative finalized schema):

```json
{
  "start_s": 1.2,
  "end_s": 2.6,
  "hand": "right_hand",
  "verb": "insert",
  "manipulated_object": "yellow_pipette",
  "affected_object": "micro_tube"
}
```

#### 16.3.5 Temporal coordinates, concurrent operations and censoring

| Time representation | Example | Tradeoff |
|---|---|---|
| Recording-relative seconds | 103.2–104.5 s | Easy to aggregate across windows, requires reasoning about recording offset |
| Clip-relative seconds | 3.2–4.5 s | Simple local prediction, deterministic aggregation |
| Normalized interval | 0.32–0.45 | Independent of duration but less directly interpretable |
| Sampled frame indices | Frames 13–18 | Direct connection to sampled evidence; must map to actual timestamps |

**Agreed:** generate clip-relative times in seconds and convert programmatically to recording-relative times. For a clip starting at 100 s, t_recording = 100 + t_clip. Whole-recording examples beginning at recording time zero naturally use the same coordinate system. Keep observation/query scope separate (§16.2.4), actual sampled PTS and source timebase, and verify temporal transforms during extraction (§9.6). Numerical precision is not visual temporal precision; an output expressed to milliseconds may be poorly supported at 4 FPS. Exact rounding/interval convention and evaluation tolerance are not yet finalized.

Preserve overlapping intervals. The p. 6 timeline illustrates left-hand opening of a tube overlapping right-hand pipette retrieval, followed by insertion and pressing; distinct atomic actions can contribute to the same activity. Do not constrain the list to strictly nonoverlapping sequential events or serialize concurrent hands as if they were sequential. Temporal ordering (before, overlaps, during, after) can be computed deterministically from predicted intervals where well-defined, rather than forcing Qwen to repeat all pairwise edges. Interval-derived relations are only as accurate as the predicted bounds and do not establish causal or semantic contribution. Preserve concurrent action identities and distinguish temporally related events from functionally related ones.

Explicitly mark window-truncated boundaries rather than teach Qwen to predict unseen onset/offset as exact. Illustrative output:

```json
{
  "start_s": 0.0,
  "end_s": 1.6,
  "start_truncated": true,
  "end_truncated": false
}
```

This represents the available part of an event whose true onset precedes the clip, not proof it began at 0.0 s. Preserve original source intervals, derived observable intervals and endpoint validity/censoring in reference records; no supervision of an unavailable true endpoint as the clipped boundary (§9.6). Clip truncation and other annotation/visibility uncertainty remain distinguishable. Exact handling of requested scope, censored endpoints, target formatting and loss masks belongs to dataset design.

#### 16.3.6 L3: Atomic event reconstruction versus semantic grouping

| Reconstruction scope | Target |
|---|---|
| Atomic reconstruction | Complete time-ordered collection of observable atomic operations; overlap allowed |
| Semantic event reconstruction | Group constituent operations into meaningful experimental activities |

Both are supported by the canonical design. Initial primary E/joint target: complete supported atomic action collection. Intermediate semantic grouping is included only with valid supervision, not manufactured from class sequences. The p. 6 illustration groups pipette insertion, plunger pressing and detachment as a potential solution transfer. Useful execution logs communicate experimental activities instead of listing only thousands of hand movements, but the listed operations do not independently establish successful transfer.

Illustrative semantic event:

```json
{
  "id": "E01",
  "description": "Potential transfer of solution into a microtube.",
  "start_s": 1.0,
  "end_s": 3.5,
  "action_refs": ["A01", "A02", "A03"],
  "object_refs": ["O02", "O03"]
}
```

FineBio lacks exhaustive intermediate semantic-event labels. The representation permits event associations and descriptions without requiring them in every training example. Establish grouping validity and evidence provenance before using such targets; temporal co-occurrence alone is insufficient for functional grouping. Missing-event discovery is expressed naturally by adding a supported action without a corresponding specialist candidate, rather than requiring a special missing-event field. Complete observable action reconstruction is the objective; annotation completeness and visual recoverability must be evaluated independently.

#### 16.3.7 L4: Actual procedural occurrences versus expected steps

Independent protocols describe what should happen, while the output records what actually appears to have happened. Keep actual occurrence IDs distinct from expected step-instance IDs, even when the native procedural label is identical. Allow repeated, omitted, reordered, additional and unmatched occurrences and uncertain associations. Do not treat adherence to the prescribed order as established execution or constrain matching so deviations cannot be represented. Dedicated deviation training T11 remains deferred, not the ability to represent actual behavior.

The source p. 7 hypothetical illustration (not the actual canonical protocol mapping) contrasts these sequences:

| Expected protocol instance | Actual execution occurrence |
|---|---|
| P04_S08: add wash buffer | S01, 0–6 s: add wash buffer |
| P04_S09: pipetting | S02, 6–12 s: pipetting |
| P04_S10: vortex | S03, 12–16 s: pipetting again |

Illustrative step record:

```json
{
  "id": "S01",
  "label": "add_wash_buffer",
  "start_s": 0.0,
  "end_s": 6.0,
  "expected_step_ref": "P04_S08",
  "action_refs": ["A01", "A02", "A03"],
  "interpretation": "Actions are consistent with adding wash buffer."
}
```

Canonical expected IDs and instructions must actually come from the independent protocol files/mapping (§9.2); the hypothetical IDs above are not verified source identifiers. Preserve native class and distinct expected step-instance mappings, including repeated steps and the 124-instance/122-run granularity mismatch. Actual step class and intervals are available from original annotations; expected-instance associations are sometimes derivable but must remain uncertain/unmatched when ambiguity exists. Temporal overlap may supply a candidate action-to-step association with explicit derivation provenance, not automatically a manually verified semantic/functional association. Procedural interpretation may require surrounding context; reagent identity, specified volume or successful transfer cannot be asserted merely from matching an expected step. Expected protocol information is an input, not ground-truth actual execution. Use appropriate validation/censoring when steps cross windows. No new step-alignment algorithm or T11 labels are finalized by this agreement.

#### 16.3.8 Cross-level verification and evidential status

The two categorical concepts below answer different questions and must remain separate.

**Candidate assessment:** how should a specific supplied specialist prediction be handled?

| Assessment | Meaning |
|---|---|
| `retain` | Candidate is supported by evidence |
| `revise` | Candidate is partly correct and requires modification |
| `reject` | Available evidence contradicts the candidate |
| `unresolved` | Available evidence cannot establish candidate correctness |

Illustrative correction:

```json
{
  "candidate_ref": "AF_017",
  "assessment": "revise",
  "corrected_action_ref": "A01",
  "changed_fields": ["affected_object"]
}
```

Link the candidate to the corrected record so one can trace what was retained or changed. Missing-event recovery may generate a new action with no corresponding specialist candidate. For joint reconstruction, prioritize supported relevant corrections, not assessment of every raw candidate, because output size could be excessive. Focused D examples can query individual or conflicting candidates. Unmatched candidates must not automatically be rejected; incomplete annotations, weak localization, occlusion and differing granularity may prevent a reference match. Defensible candidate-target correspondences, attribute-level corrections and rejection labels are to be designed in §16.4.

**Evidential status:** what kind of evidence supports a claim?

| Status | Meaning |
|---|---|
| `observed` | Directly supported by supplied visual evidence |
| `inferred` | Supported indirectly by context or relationships |
| `unresolved` | Insufficient supporting evidence |

| Example claim | Possible status (depends on supplied evidence) |
|---|---|
| Right hand holds a pipette | Observed |
| Pipette is inserted into a tube | Observed |
| Liquid was successfully transferred | Inferred or unresolved |
| Liquid is wash buffer | Inferred from protocol context, not directly observed from the motion |
| Exactly 200 microliters transferred | Unresolved unless independently supported |

Use claim-specific evidence rather than promote specialist predictions, expected instructions or biochemical assumptions to direct visual observations. A candidate assessment and a claim's evidential status are not interchangeable even if both use `unresolved`. Optional sampled-frame and specialist-candidate references support traceability; generated references do not prove that Qwen actually used those inputs, and their correspondence/support must be independently evaluated. The exact granularity of evidence fields and permissible references remains open.

Confidence alternatives considered: numerical confidence (e.g. 0.87, risks apparent precision without calibration); high/medium/low categories (subjective boundaries); categorical evidential status (describes nature of evidence, not a numerical probability). **Agreed:** categorical evidential status where verifiable, numerical Qwen confidence prediction deferred. Retain native specialist scores in evidence (§16.2); this is distinct from teaching Qwen its own calibrated confidence. FineBio annotation presence/absence is not sufficient supervision for uncertainty; use independently reviewed or defensibly derived targets. No mandatory status assignment to every claim when it cannot be supervised. No calibration loss, confidence scale or uncertainty annotation procedure is approved.

#### 16.3.9 Focused and joint target projections

All six task families and joint reconstruction use compatible components of the same canonical representation, not unrelated schemas or additional neural heads.

| Training family | Requested output |
|---|---|
| A (T1), scene understanding | `scene`, `objects`: supported scene descriptions/object records and spatial grounding |
| B (T2), atomic recognition | Atomic action labels/records and optional grounded references |
| C (T3), temporal grounding | Intervals for the queried event, with truncation indicators where applicable |
| D (T6/T8), prediction verification | Candidate assessments and corrected records |
| E (T4/T5/T7), event reconstruction | Complete supported atomic action collection, optional objects and supported semantic event associations |
| F (T9/T10), procedural reasoning | Actual procedural step occurrences, contextual interpretation and associations |
| Joint reconstruction | Multiple interconnected supported components across levels in one generation |

Under Option C (§16.2), common video + CV + protocol evidence goes to the shared Qwen/QLoRA model; focused instructions request selected components, joint instructions request multiple related components. Reuse the atomic record structure in B, D, E and joint examples, enabling reusable semantic representations. Do not require all components or dense annotations in each sample. The output should be compact enough for actual training/inference budgets; exact prompts, task projections and referential validity when components are omitted remain to be settled.

The source's joint JSON example (pp. 9–10) is visibly truncated in the supplied PDF after the second action's affected-object field. The following is the visible substantive excerpt, retained as an illustration rather than a valid complete JSON training target (no missing tail reconstructed):

```text
{
  "scene": "The experimenter manipulates a pipette above a microtube.",
  "objects": [
    {"id": "O01", "class": "right_hand"},
    {"id": "O02", "class": "yellow_pipette"},
    {"id": "O03", "class": "micro_tube"}
  ],
  "actions": [
    {
      "id": "A01",
      "start_s": 1.0,
      "end_s": 2.0,
      "hand": "right_hand",
      "verb": "insert",
      "manipulated_object": "yellow_pipette",
      "affected_object": "micro_tube",
      "object_refs": {"actor": "O01", "manipulated": "O02", "affected": "O03"}
    },
    {
      "id": "A02",
      "start_s": 2.2,
      "end_s": 2.7,
      "hand": "right_hand",
      "verb": "press",
      "manipulated_object": "yellow_pipette",
      "affected object": "none"
[source excerpt ends here]
```

The last visible key is spelled with a space in the source; this is not a separate adopted field name. The preceding atomic-record example uses `affected_object`. Exact schema validation and consistent keys are still necessary. The separate event, step and verification examples above illustrate the other intended components; do not invent missing joint-example fields or treat the examples as real labeled footage.

Downstream code can convert the canonical predictions into a graph, structured database entry or human-readable time-ordered execution log, deriving deterministic temporal relations and recording-relative times. The baseline does not require Qwen to generate these redundant views independently. Derived edges and logs inherit the evidence/uncertainty limitations of the canonical predictions. Full-recording merging and identity continuity remain separate system-level work, not finalized output fields.

#### 16.3.10 What can be supervised now: availability and target validity

| Output capability | Existing supervision | Agreed initial treatment |
|---|---|---|
| Object classes | Available | Include where annotated |
| Bounding boxes | Sparse annotated frames | Include where available, verified frame correspondence |
| Hand, verb, manipulated/affected roles | Available | Core target |
| Atomic action intervals | Available | Core target with observable-boundary validity |
| Procedural classes and intervals | Available | Core target |
| Persistent object identities | Insufficient | Optional, not mandatory |
| Action-to-step association | Partly derivable via temporal overlap | Include where supported, retain provenance and distinguish temporal association from verified contribution |
| Expected step-instance mapping | Derivable in some cases | Include where unambiguous |
| General scene descriptions | Limited | Detailed descriptions require additional supervision |
| Intermediate semantic event groups | Limited | Include where supported; richer labels require additional supervision |
| Specialist verification/correction | Candidate-reference comparisons can support some assessments; visual truth not guaranteed | Include with defensible supervision |
| Candidate rejection and uncertainty | Insufficient from annotation presence/absence alone | Verified or carefully derived examples only |
| Evidence references and status | Depend on verified correspondence/support | Include where verifiable |
| Reagent identity, volume, successful liquid transfer | Often not visually established | Do not fabricate |

**Critical missing-information distinction:** an explicitly annotated affected object `none` is a valid semantic class, unlike an unknown affected object, an unannotated field, an unavailable modality or a field not applicable to the task. Unavailable supervision must be omitted or masked, not automatically set to `none`, a negative label, or `null`. Do not interpret a missing target field or empty array as evidence that no object/action exists. With generative SFT, the proposed practical route is task-specific target projections or omission of unsupported fields, with masks where operationally justified. Define how the task requests supported components and how absence/omission is interpreted before generating datasets; otherwise omission can itself teach spurious absence. Exact supervision and loss-masking implementation, canonical unknown representation and field-availability semantics remain open. Preserve original annotations and separately version derived labels. An annotated event is not necessarily visually recoverable in the sampled clip; do not silently use expected instructions as actual labels or substitute reference truth for specialist inputs.

#### 16.3.11 Output complexity and initial scope

A 30-second window can contain dozens of atomic actions, concurrent manipulations and many repeated spatial detections. Generating dense object observations, all actions, all candidate assessments and detailed procedural explanations would increase target tokens and supervision demands. The source distinguishes three output scopes:

| Scope | Contents |
|---|---|
| Core baseline | Atomic actions and roles, intervals, actual procedural step records, supported candidate corrections |
| Focused supervision | Object localization, specific temporal queries and individual verification assessments |
| Extended representation | Persistent instance grounding, semantic event groups, detailed evidence references, uncertainty, richer scene descriptions |

The extended schema remains within the research design; it is not a mandatory exhaustive target for M1. Object boxes/classes are included where annotated, and supported action-to-step/event associations and verifiable evidence may be included even in the initial baseline. Distinguish compact initial target from long-term capability, not a prohibition on richer fields. Exact output token budgets, generation ceilings, required fields, reference rules, formatting, validity checks, target sampling and metric definitions require inspection of real examples and training feasibility. Evaluate semantic correctness separately from parse/schema validity. Do not silently truncate the target or force unavailable supervision to fill the schema. The proposed joint JSON illustrates intended capabilities rather than a requirement to solve dense spatiotemporal scene graphs, verification and procedural reasoning simultaneously in every first-round SFT sample.

#### 16.3.12 Final agreement and next decision

| Design component | Current agreement |
|---|---|
| Canonical serialization | Hierarchical, graph-compatible JSON |
| Semantic hierarchy | `scene`, `objects`, `actions`, `events`, `steps`, `verification`; output-local references linking levels |
| Vocabulary | FineBio-aligned standardized labels plus optional open descriptions |
| Spatial coordinates | Normalized XYXY 0–1000 |
| Spatial grounding | Independent boxes and/or specialist detection references |
| Object identities | Optional local instances; tracker IDs remain unverified hypotheses |
| Temporal coordinates | Clip-relative seconds; deterministic conversion to recording-relative time |
| Concurrency | Preserve overlapping intervals |
| Temporal edges | Compute deterministically from intervals where possible |
| Window boundaries | Explicit truncation indicators |
| L3 reconstruction | Complete supported atomic collection initially; semantic grouping where supported |
| L4 reasoning | Actual step occurrence IDs distinct from expected step-instance IDs; uncertain associations permitted |
| Candidate assessment | retain / revise / reject / unresolved |
| Evidential status | observed / inferred / unresolved, separately represented, where verifiable |
| Confidence | No numerical Qwen confidence prediction initially |
| Traceability | Optional frame/candidate references; verify support independently |
| Focused outputs | Selected canonical components |
| Joint outputs | Multiple interconnected components in one invocation |
| Derived views | Human-readable log and temporal action graph generated from canonical predictions downstream |
| Missing supervision | Explicit absence distinct from unknown and unavailable; omit/mask unavailable targets |
| Initial scope | Compact annotation-supported targets, extensible canonical design |

**Progress:** specialist selection/detector configuration, training strategy/tasks, input design and output design are agreed at their respective design levels. §16.3 closes the representation decision, not the exact executable schema or supervision policy. Next: §16.4, convert FineBio annotations, cached specialist predictions and independent protocol data into valid focused and joint examples without leakage, biased or unjustified sampling, unsupported supervision or loss of concurrency/role semantics. Agree candidate correspondence, reference validity, visibility/censoring, task projections, actual sample allocation, fixed validation references and example inspection before scaling; subsequently finalize evaluation/ablations and training hyperparameters. Full-recording spatial cache preparation remains parallel. No experimental execution, new schema file or dataset construction authorized by this documentation update.

### 16.4 Supervision and training-example construction

**Status: DETAILED PROPOSAL documented; confirmation and operational settings pending.** Annotation-grounded programmatic construction, deterministic derived supervision and selective human review; task-dependent hybrid sampling; actual cached specialist errors; explicit target projection; shared canonical records and staged pilot datasets. Retain the full-evidence initial condition (§16.2) and canonical output design (§16.3). The final source summary asks for approval and explicitly leaves counts/proportions provisional. This documentation request does not itself authorize dataset construction or training. The subsequent evaluation and fine-tuning proposals are documented in §16.5–16.6; confirm all three before consolidating implementation.

**Provenance:** `Continue Project Context (2)(3).pdf` (13 pp., detailed discussion) and `Continue Project Context (3)(3).pdf` (2 pp., consolidated proposal, review effort and allocation). Both supplied conversation exports were read. The same 13-page detailed supervision discussion and two-page consolidated proposal were resupplied as `Continue Project Context (2)(4).pdf` and `Continue Project Context (3)(4).pdf`, respectively; retained here without duplicating their contents. The P02_01_02 examples are transcribed from the reported original annotations, not independently rechecked against source annotations or footage in this revision. No new experiments or datasets generated.

#### 16.4.1 Scientific objective and supervision sources

Use annotation-grounded supervised fine-tuning, supplemented by targeted human-reviewed supervision. FineBio should provide the main training signals but should not define the limits of system understanding. Its mock laboratory experiments and hierarchical protocol, step, atomic operation, object and manipulation-state annotations address specific recognition tasks, not comprehensive execution documentation. Reference correctness, completeness and visual recoverability are different concepts. The goal is actual evidence-grounded execution reconstruction, not reproduction of specialist predictions or expected protocol.

| Source | Examples | Reliability / limitation | Initial recommendation |
|---|---|---|---|
| Original FineBio | Atomic actions/roles, object boxes, procedural intervals | Directly annotated within dataset scope; not necessarily exhaustive or observable | Primary |
| Deterministically derived | Clip-relative timestamps, interval overlap, candidate-reference matching | Valid under explicit derivation assumptions | Include |
| Human-reviewed | Scene descriptions, specialist errors, uncertainty, relationships | Depends on review quality and visibility | Selectively include |
| Model-generated pseudo-labels | VLM descriptions, inferred events, proposed corrections | Propagates potential hallucination and model bias | Defer |

Distinguish **directly annotated**, **derived** and **human-verified** provenance throughout canonical records; preserve source IDs, assumptions and independently versioned reviewed changes. These are supervision-source categories, not Qwen's predicted evidential status observed/inferred/unresolved (§16.3.8). Never silently treat derived or model-generated claims as direct visual facts. AI assistance with review/drafting is possible, with human confirmation where visual interpretation is uncertain.

#### 16.4.2 Existing training resources and annotation effort

| Resource | Training availability (prior inventory, §9) |
|---|---:|
| Recordings | 161 |
| Video duration | ~10.3 h |
| Atomic annotations | 36,941 |
| Annotated FPV images | 950 |
| Annotated boxes | 34,226 |
| Protocols | 7 |

Extensive atomic and temporal supervision, recording-wide procedural intervals; sparse spatial frames and selected hand-object relationships; no comprehensive tracking identity truth; limited natural-language scenes and intermediate semantic-event grouping; verification and uncertainty require derived/reviewed targets. These counts support a substantial initial dataset, but do not establish the number of valid or independent examples.

| Family | Programmatic supervision | Additional review | Relative effort (qualitative) |
|---|---|---|---|
| A Scene/object grounding | Classes, boxes, annotated relationships | Rich descriptions, additional states | Moderate |
| B Atomic recognition | Hand, verb, manipulated/affected roles | Ambiguous or invisible actions | Low |
| C Temporal grounding | Annotated starts/ends | Ambiguous boundaries, repeated events | Low |
| D Verification | Match real specialist predictions to references | Unmatched predictions, corrections, contradictions | Moderate–high |
| E Reconstruction (including joint) | Collect overlapping atomic/procedural annotations | Completeness, visibility, semantic groups | Low–moderate |
| F Procedural reasoning | Actual steps, expected protocol mapping | Ambiguous associations, experimental interpretation | Low–moderate |

Most B/C/E/F examples can be generated programmatically. A and D require more targeted review, especially richer semantic supervision and defensible actual-error labels. Manual work should focus on gaps rather than build every example from scratch.

#### 16.4.3 Window-selection strategy

| Strategy | Mechanism | Advantage | Limitation |
|---|---|---|---|
| Annotation-centered | Windows around reference events | Efficient positive supervision | Guarantees a relevant action and can leak position if always centered |
| Uniform sliding | Regular windows across recordings | Representative of arbitrary-window inference | Redundant or uneventful windows |
| Prediction-centered | Windows around specialist hypotheses | Supports verification/correction | Misses undetected actions |
| Difficulty-aware | Disagreements, rare operations, complex interactions | Targets model weaknesses | Can distort training distribution or emphasize suspect annotations |

The p. 2 diagram illustrates the different regions selected by each method. Recognizing a known event is different from discovering events in arbitrary footage; exclusively reference-centered reconstruction teaches an undesirable prior that every window contains a relevant action. Proposed hybrid sampling:

| Family | Primary window selection |
|---|---|
| A | Annotated spatial frames |
| B | Annotation-centered with randomized temporal offsets |
| C | Annotation-centered with variable event positions |
| D | Actual specialist prediction-centered |
| E | Primarily uniform, supplemented by difficult/event-rich windows |
| F | Step-centered, transitions and entire recordings |
| Joint reconstruction | Uniform windows supporting multiple annotation levels |

Use provisional family-specific windows/resolution/FPS from §16.2.6. Exact strides, offsets, overlap, hard-case fractions, seeds and ratios remain open. Reference labels may select training windows but must not determine the model-facing candidate list or provide oracle targets, except information intentionally supplied in focused questions. Annotation-negative windows are not automatically negative examples.

#### 16.4.4 Family A: scene and spatial supervision

| Approach | Example | Limitation |
|---|---|---|
| Annotation-derived structured target | Annotated objects and boxes | Limited scene semantics |
| Annotation-derived text | A pipette and microtube are present | Repetitive/superficial; no new visual information |
| Human-written/reviewed description | Experimenter holds pipette above open microtube while steadying a rack | Additional effort; must verify |

Start with spatial labels and selectively add reviewed descriptions. Retain explicitly annotated hand-object relationships and states, not only inventories. Deterministic paraphrases can express existing labels, not establish new facts. Use exact original annotated JPEGs for image grounding. Prior timebase audit: only 10/950 anchors pixel-matched, 940 unresolved; no common globally verified filename-index convention (§9.6). For video/joint spatial targets, verify correspondence to a decoded frame actually included in sampled video. Do not attach boxes to a merely nearby sampled frame. Retain original dimensions, coordinates, PTS and transforms; output normalized XYXY (§16.3). Use specialist hypotheses as evidence, not dense trajectory truth. If temporal context for a JPEG cannot be aligned, mark it unavailable rather than fabricate evidence; exact availability serialization remains open. Unresolved anchors need not prevent unrelated temporal training.

#### 16.4.5 Families B and C: focused recognition and grounding

The detailed report pp. 3–4 describes actual source annotations from training recording P02_01_02 (reported, not independently revalidated here):

| Start s | End s | Hand | Verb | Manipulated | Affected |
|---:|---:|---|---|---|---|
| 1.65 | 2.42 | Right | take | blue_pipette | None |
| 2.43 | 2.84 | Left | open | blue_tip_rack | None |
| 2.85 | 3.63 | Right | insert | blue_pipette | blue_tip |
| 3.64 | 4.24 | Left | close | blue_tip_rack | None |

Preserve native label spelling/absence semantics in underlying annotations. Example observation window: recording time 0.5–4.5 s.

**B prompt:** Identify the atomic operation performed by the right hand between 2.2 and 3.2 seconds relative to the supplied clip.

```json
{
  "hand": "right_hand",
  "verb": "insert",
  "manipulated_object": "blue_pipette",
  "affected_object": "blue_tip"
}
```

Approximate query interval intentionally isolates recognition from localization. Since the hand is supplied, this example does not independently test actor recognition. Other questions may request both hands and all relevant operations. The report notes two concurrent left-hand take operations involving a culture plate and lid later in this recording. Do not assume at most one action per hand.

**C prompt:** When does the right hand insert the blue pipette into the blue tip?

```json
{
  "start_s": 2.35,
  "end_s": 3.13
}
```

Subtract clip start 0.5 s from recording endpoints 2.85/3.63. This four-second example is illustrative, not a replacement for the provisional eight-second C default.

| Task | Given | Predict |
|---|---|---|
| Recognition | Approximate interval, optionally queried actor | Action semantics/roles not already supplied |
| Grounding | Event identity/description | Start/end |
| Reconstruction | Neither reference identity nor interval | Both |

| Grounding concern | Treatment |
|---|---|
| Always-centered event | Randomize position |
| Multiple matches | Return all relevant intervals or disambiguate |
| Crosses clip boundary | Mark truncation |
| Not visibly captured | Review, exclude or mark unresolved where established |
| Query absent | Verified negatives only |

Reference timestamps may be more precise than visual sampling permits. Preserve original bounds and actual PTS, distinguish annotation validity from visibility, and avoid supervision of clipped boundaries as true onset/offset (§9.6, §16.3.5). No footage was extracted in this update.

#### 16.4.6 Family D: specialist verification/correction/conflict resolution

FineBio annotates activities rather than specialist errors, making this family methodologically demanding.

| Approach | Advantage | Limitation / recommendation |
|---|---|---|
| Automatic reference matching | Scalable/reproducible | Annotation omissions can be confused with model errors; use straightforward cases and propose review |
| Human review | Assess actual correctness and ambiguity | Expensive; target ambiguous cases |
| Synthetic corruption | Control error types | May not resemble natural errors; defer |

Use actual cached predictions and compare with reference annotations and visible evidence. The p. 5 process diagram maps candidates to retain (supported), revise (identifiable correctable error), reject (contradicted by evidence), unresolved (insufficient/ambiguous evidence). For example, an insertion of a blue pipette may be correctly localized but have the wrong affected object. A temporally aligned reference can suggest a correction; overlap with concurrent operations may make correspondence ambiguous. Matching identifies candidate supervision and review cases, not definitive visual truth. Unmatched prediction is not automatically false; annotated event is not automatically visible. Retain source IDs, correction references and defensible changed fields. Exact matching, role/IoU criteria, ties, ambiguous associations, review thresholds and negative-label rules remain to agree. No synthetic perturbation or specialist retraining initially.

#### 16.4.7 Family E: reconstruction and joint examples

| Target strategy | Assessment |
|---|---|
| Only specialist-predicted events | Unacceptable as primary strategy; excludes missing-event recovery |
| All relevant overlapping reference annotations | Proposed scalable baseline subject to valid scope/visibility |
| Independent review and augmentation | Stronger actual-execution supervision, more expensive; selected cases |

Collect relevant overlapping atomic annotations in arbitrary windows, preserving actor/roles, concurrent actions and truncation; add supported procedural labels when requested. The p. 6 illustration has specialist take/insert pipette candidates and a target with corrected timing plus missed open-tube action. Input/target discrepancy teaches correction and recovery without a separate missing-event label. Do not treat every nonannotated activity as absent or assume the reference list is exhaustive actual execution.

Joint examples combine available supervision across levels in one window. They may contain atomic actions, steps and verified object relationships without full spatial annotations or semantic groups. Request only supported components, rather than discard partially supervised examples or invent fields. Keep one full-evidence initial training condition (§16.2); discovery means recover events beyond supplied candidates, with no deliberate dropout initially. A dedicated no-candidate T4 condition remains a later variant, and exact T4/E allocation remains unresolved. Joint reconstruction is part of E, not a seventh independently balanced family.

#### 16.4.8 Family F: procedural reasoning and action-to-step association

| Source | Role |
|---|---|
| Independent full expected protocol | Input |
| Actual annotated step sequence | Target |

Do not use expected instructions, MS-TCN++ predictions or expected counts as actual reference steps. Preserve occurrence IDs and repeated/unmatched expected associations (§9.2).

| Example type | Objective |
|---|---|
| Step recognition | Identify actual step in window |
| Transition-centered | Identify step boundaries/changes |
| Global procedure | Identify and order actual occurrences across recording |

Global examples do not need exhaustive atomic predictions; local joint examples retain fine-grained reconstruction. The source proposes deriving temporal associations using action coverage ratio:

```text
r_ij = duration(A_i ∩ S_j) / duration(A_i)
```

for a positive-duration atomic interval A_i and step S_j on a common timebase. Example p. 7: action 9–11 s, procedural transition at 10 s, ratio 0.5 for each adjacent step. Preserve ambiguity rather than assign arbitrarily. Temporal overlap does not establish functional or causal contribution; mark derivation provenance. Richer semantic links require valid reviewed supervision. Thresholds, interval/clipping rules and ambiguous step-instance alignment remain open. Compute actual observed procedural distributions during dataset construction, not expected-instance counts. Retain distinction between native class runs and expected instances, and missing footage versus actual error.

#### 16.4.9 Incomplete supervision and target projection

| Situation | Treatment |
|---|---|
| Affected object explicitly absent | `"affected_object": "none"` under verified native semantics |
| Object exists but identity unknown | Unknown if established |
| Identity/location simply unannotated | Omit unsupported field |
| Prediction contradicted by evidence | Defensible explicit negative |

Every supervised answer token affects standard generative cross-entropy. The illustrative target `{"actions":[...],"objects":[],"events":[],"steps":[...]}` is misleading when objects and events are unannotated; empty arrays imply known absence. Instead use `{"actions":[...],"steps":[...]}` and a prompt requesting those components. These are schematic excerpts, not executable JSON. Canonical schema can be extensible while each training answer projects valid available supervision.

Proposed initial implementation: **task-specific target projection rather than custom field-level loss masking**, for simplicity and to avoid extra training machinery. Ordinary assistant/padding masking still applies. This refines the earlier general omit-or-mask principle (§16.3), not a ban on later auxiliary loss masks. Exact unknown representation, verified empty-set handling, request/target consistency, referential integrity after projection and executable schema remain open. Do not fabricate missing labels, negatives or inferred biochemical outcomes.

#### 16.4.10 Specialist errors and train/validation mismatch

Prior sampled ActionFormer comparison (§9.12.4; four train/four validation recordings, matched protocols, native threshold 0.3, exact class, temporal IoU >=0.5):

| Head | Train annotation recall | Validation annotation recall |
|---|---:|---:|
| Verb | 77.1% | 67.9% |
| Manipulated | 71.8% | 57.6% |
| Affected | 75.9% | 64.3% |
| Fused | 74.7% | 55.2% |

The p. 8 plot reiterates this exploratory gap; not a full-split estimate or proof of overfitting. Qwen may learn excessive reliance on cleaner in-sample predictions.

| Strategy | Mechanism / recommendation |
|---|---|
| Natural errors | Primary: actual cached predictions |
| Hard-example sampling | Moderately increase real failure representation |
| Synthetic corruption | Replace labels, shift boundaries, remove candidates; defer |
| Modality dropout | Omit sources; already deferred |
| Out-of-fold specialist predictions | Approximate unseen-recording error distribution; costly retraining, defer |

Retain video + CV + protocol initial condition. Ground truth may identify a difficult window, but must not determine the candidate list within it unless available at inference. Selecting a window containing a real ActionFormer failure is valid sampling; filtering candidates by reference correctness or replacing them with oracle values is leakage. Use inference-compatible input selection. Reduced-input evaluation/dropout and synthetic errors may be considered later if warranted.

#### 16.4.11 Balance and difficulty coverage

The p. 9 verb-frequency plot illustrates many more put/take actions than shake; see existing audit §9.4, no invented exact counts from chart bars.

| Strategy | Benefit | Drawback |
|---|---|---|
| Natural distribution | Reflects footage | Rare operations underrepresented |
| Uniform class balance | Equal class exposure | Distorts activity distribution, repeats rare examples |
| Moderated balancing | Improves rare-class coverage while preserving common operations | Requires explicit rules |
| Hard-example mining | Focuses on failure modes | May overrepresent difficult or mislabeled examples |

Recommend moderated balancing for B/C: rare verbs, uncommon object roles, protocol diversity. Preserve more natural event sequences for E/joint. Ensure bimanual and same-hand concurrent operations, occlusions, small-object interactions, step transitions and genuine disagreements. These are sampling criteria, not new tasks. Assess recording/participant coverage and avoid excessive reuse of nearly identical clips. Exact balancing weights/caps, difficulty fraction, overlap and sampling ratios remain provisional.

#### 16.4.12 Dataset scale and provisional allocation

Avoid generating all possible examples before design validation or hand-curating only a tiny unscalable dataset. Use one configurable generator for progressive construction.

| Stage | Provisional count | Purpose |
|---|---:|---|
| Stage 0: inspection | 30–60 representative examples | Verify actual visual alignment, prompts, targets, annotation validity, observability and token budgets |
| T0 | 32–64 training examples | Intentional small-set overfit; test preprocessing/loss/learning mechanics, not generalization |
| M1 | 200–500 training examples | Initial multitask learning and held-out validation |
| Expanded | 5,000+ examples | Scale validated builder and supplement supervision after pilot evidence |

The initial M1 size is a methodology pilot, not an estimate of required final training data. Illustrative allocation from final summary:

| Family | Sampled-example share | 500-example M1 | 5,000-example expansion |
|---|---:|---:|---:|
| A | 10% | 50 | 500 |
| B | 15% | 75 | 750 |
| C | 15% | 75 | 750 |
| D | 15% | 75 | 750 |
| E including joint | 30% | 150 | 1,500 |
| F | 15% | 75 | 750 |
| Total | 100% | 500 | 5,000 |

A substantial portion of E should be joint examples; exact fraction open. Counts are sampled examples, not unique recordings, loss weights or token proportions. Longer joint responses contribute more supervised tokens; inspect effective token/optimization contributions before finalizing task weights. The source considers 5,000 examples readily attainable given 36,941 atomic annotations and 950 spatial images; this is a feasibility expectation, not a verified post-filter count. Verification and richer semantic supervision are likely bottlenecks. All counts and proportions provisional.

#### 16.4.13 Canonical records, reuse, splits and leakage

Reuse shared recording/window references rather than duplicate video clips for each task. The p. 10 diagram uses P02_01_02 interval 0.5–4.5 s for recognition, grounding, verification and reconstruction views. Store video/source reference, actual sampled timestamps, CV and protocol evidence, separate reference annotations and provenance. Four queries on a clip are not four independent visual experiences. Track unique windows, recordings and participants as well as example counts; limit excessive reuse, cover the split broadly. Multiple task-specific views may use different sampling on common source footage.

| Split | Recordings | Purpose |
|---|---:|---|
| Train | 161 | SFT, train demonstrations and training-example development |
| Validation | 30 | Evaluation/configuration development |
| Test | 35 | Final held-out evaluation |

Preserve official recording/participant partition before generating windows and variants; never randomly split generated examples or redistribute overlap across splits.

| Leakage mechanism | Prevention |
|---|---|
| Overlapping clips across splits | Preserve official membership |
| Ground-truth events as specialist predictions | Separate reference targets and predicted evidence |
| Reference-based candidate filtering | Same inference-available selection algorithm |
| Actual annotated step as expected protocol | Independent expected protocol |
| Validation examples as training demonstrations | Training-only demonstrations |
| Ground-truth prior execution history | Exclude initially |

Whole-recording temporal specialist predictions are acceptable for offline reconstruction; not evidence of causal real-time operation. Keep validation review subsets separate from training and test untouched until final evaluation.

#### 16.4.14 Targeted human review priorities

Avoid large-scale manual annotation initially. Prioritize limitations not resolved by programmatic supervision.

| Priority | Activity | Rationale |
|---|---|---|
| High | Verify genuine specialist errors/ambiguity | Defensible candidate assessments |
| High | Review atomic completeness and visibility | Detect annotation-versus-evidence discrepancies |
| High | Rich scene descriptions and observable relationships | Extend beyond closed vocabulary |
| Medium | Semantic event grouping | Connect operations to execution-log activities |
| Medium | Persistent identities of selected interacting objects | Instance grounding/tracking evaluation |
| Later | Full deviations and biochemical outcomes | Require richer evidence and dedicated evaluation |

Inspect approximately 30–60 representative examples across families. Review visual evidence without initially assuming specialist correctness, reducing confirmation bias. Some training examples may become enhanced targets; others can constitute separate validation review subset, preserving official split. Maintain original sources and version reviewed annotations separately. AI assistance can identify inconsistencies and draft annotations, subject to human confirmation where uncertain. Exact manual review budget, annotation rubric/adjudication and train/validation allocation remain open.

#### 16.4.15 Scalable construction pipeline

The p. 12 pipeline:

1. Load and preserve source videos, original annotations, independent protocols, cached predictions and split manifests.
2. Synchronize decoded frame times/indices, temporal intervals, spatial anchors and coordinate systems for affected examples.
3. Select task-dependent windows using hybrid sampling; record provenance and seeds.
4. Construct canonical records separating evidence from reference supervision.
5. Generate focused/joint views: prompts, target projections and inference-compatible evidence filtering.
6. Validate and inspect schema/reference integrity, observability, alignment, target validity, leakage and actual token budgets.
7. Freeze versioned pilot dataset with source IDs, sampling seeds, configuration and reviewed reference versions.

Aim for deterministic configurable construction rather than separate bespoke datasets or repeated specialist runs. Reuse raw caches while acknowledging that new spatial timestamps may require additional detections. Preserve historical artifacts. Inspect actual processor sampling and target token counts before training. Exact schema, data materialization, matching/selection settings, implementation, fixed validation set and execution approval still pending.

#### 16.4.16 Consolidated proposal and next decision

| Decision | Proposed baseline |
|---|---|
| Primary supervision | Original FineBio |
| Additional supervision | Derived transforms/matching/overlap, targeted human review |
| Focused windows | Annotation-centered randomized offsets; exact spatial JPEGs |
| Joint reconstruction | Primarily uniform, difficult-case supplementation |
| Verification | Real prediction-centered, reference matching and review |
| Procedure | Step/transition-centered and full-recording coarse examples |
| Negative supervision | Verified negatives, not annotation omissions |
| Balancing | Moderate balancing, preserve natural sequence coverage |
| Concurrent actions | Preserve all relevant overlapping annotations |
| Missing fields | Task-specific projections |
| Spatial alignment | Exact JPEG or verified corresponding sampled frame |
| Specialist errors | Real cached predictions, moderate hard-case sampling |
| Storage | Canonical records, multiple views |
| Splits | Official 161/30/35 |
| Scale | 30–60 inspection; T0 32–64; M1 200–500; expanded 5,000+ (provisional) |
| Allocation | A–F 10/15/15/15/30/15%, E includes joint (provisional) |

Deferred: model-generated pseudo-labels, synthetic specialist corruption, modality dropout, out-of-fold specialist retraining, large-scale manual annotation, comprehensive persistent object identities and semantic-event annotation. Dedicated T11/T12 and auxiliary-head experiments retain their existing status; preserve broader research scope.

Unresolved practical dependencies: full-recording DETR cache, spatial frame synchronization, amount of human annotation. Exact sampling ratios/counts, matching rules, schema, review budget, token budgets and fixed validation reference sets still require agreement. No exhaustive synchronization gate for unrelated examples. The final supplied summary recommends the scheme and explicitly requests approval, rather than documenting final consensus. **The subsequent evaluation and training proposals are documented in §16.5–16.6. Confirm them before consolidating implementation.** No dataset builder, dataset, annotations or training run initiated in this documentation revision.

### 16.5 Evaluation and ablations

**Status: DETAILED PROPOSAL documented; consensus and operational metric definitions pending.** Primary evaluation is joint event reconstruction, using original FineBio references plus a smaller independently human-reviewed subset. Proposed primary automated atomic metric: complete-operation F1 at temporal IoU >= 0.5, accompanied by hierarchical semantic/temporal metrics, procedural segmentation, evidence verification, semantic reliability and system efficiency. Initial proposed configurations B0/B1/B2/M1 require only one new initial SFT configuration (M1, in addition to the T0 training sanity check); no factorial ablation program. Proposed fixed validation pilot: 74 examples. Exact counts, matching rules, metric priorities and review budget remain provisional. The subsequent training configuration proposal is documented in §16.6; confirm proposals before implementation.

**Provenance:** `Continue Project Context (4)(1).pdf` (10 pp., evaluation-design discussion, diagrams, examples and consolidated recommendation). Source read directly. This is an evaluation proposal, not a report of new empirical results or approval to execute experiments. Earlier comparison candidates in §10 and prior revisions remain useful for later studies; this section narrows the proposed initial comparison schedule, not the research scope. The evaluation proposal was first documented in §16.6; it is now §16.5 at the user's request, preceding fine-tuning methodology (§16.6). All evaluation content and prior decisions are retained.

#### 16.5.1 Scientific objectives and levels of evaluation

Evaluate whether the system improves actual laboratory video understanding rather than merely reproducing FineBio annotation conventions or generating parseable JSON. Earlier frozen Qwen experiments showed that strict matching, incomplete references and limited observability can complicate interpretation. Separate three complementary layers:

| Evaluation layer | Research question |
|---|---|
| Capability-level | Does Qwen improve individual perception, action recognition, localization and reasoning capabilities? |
| Integrated reconstruction | Does Qwen combine visual, specialist and procedural evidence into an accurate execution record? |
| System-level | Does the pipeline improve on constituent models at a reasonable computational cost? |

Integrated reconstruction is the primary evaluation because the system must discover both what occurred and when, rather than receive reference identities or intervals as queries. Targeted task evaluations diagnose component failures; end-to-end evaluation also includes aggregation and representation failures. No single benchmark is assumed to measure the entire scientific objective.

#### 16.5.2 Reference sources and annotation limitations

| Reference approach | Advantages | Limitations / proposed use |
|---|---|---|
| FineBio benchmark | Automated, reproducible, comparable with published methods | Limited annotation scope; primary quantitative reference |
| Independently human-reviewed visual evidence | Semantic correctness, visible unannotated events, ambiguity, actual execution | Cost and subjectivity; complementary smaller subset |
| Model-based evaluation | Scalable open-ended semantic assessment | Evaluator bias and shared hallucinations; possible review assistance, not sole factual authority |

Retain compatibility with FineBio object detection, atomic operation detection, manipulated/affected object detection and procedural step segmentation benchmarks where possible. The source attributes benchmark conventions to FineBio publication/repository; this documentation update does not independently inspect or validate their exact official evaluator implementations. Before claiming direct published comparability, verify matching criteria, confidence ranking, aggregation, label maps, background handling, timebase and metric definitions against official code. Our unranked Qwen event metrics need not equal confidence-ranked AP/mAP.

Distinguish reference agreement from actual correctness: annotation absence does not establish an event did not occur, and annotation presence does not establish visibility in supplied samples. Maintain original references and version reviewed augmentations separately. Human review should assess original video and the actual sampled model input separately. Do not use LLM judges as sole arbiters of factual support without validating them.

#### 16.5.3 L1: scene, object grounding and relationships

| Capability | Proposed metrics |
|---|---|
| Object recognition | Precision, recall, F1 by class |
| Spatial localization | Bounding-box IoU, localization recall |
| Hand-object relationships | Relationship precision, recall, F1 |
| Instance association | Correct object-instance association rate on verified examples |
| Scene descriptions | Semantic correctness, coverage, unsupported claims |

Spatial IoU is intersection area divided by union area of predicted and reference boxes. The p. 2 illustration displaces a same-size predicted box, yielding IoU 0.538 despite possible class correctness; class recognition and localization must be scored separately. Prioritize precision/recall at specified IoU thresholds for Qwen-generated boxes rather than confidence-ranked AP, since numerical Qwen confidence prediction is deferred (§16.3.8). Conventional AP remains useful for DETR's separate specialist benchmark. Exact spatial thresholds and matching/aggregation policies remain open. Evaluate boxes only on verified matching frames and valid reference geometry (§9.6, §16.4.4); no dense tracking truth implied by predicted track IDs. Relationship and instance metrics require adequate reference support; unverified cases remain unavailable rather than false. General scene descriptions need claim-level review (§16.5.9).

#### 16.5.4 L2: hierarchical atomic action correctness

The previous strict all-field matching approach is insufficient as the sole diagnostic. Hypothetical example (p. 2):

| Field | Reference | Qwen prediction | Correct? |
|---|---|---|---|
| Hand | Right | Right | Yes |
| Verb | Insert | Insert | Yes |
| Manipulated object | Yellow pipette | Yellow pipette | Yes |
| Affected object | Microtube | Microtube rack | No |

The prediction demonstrates some interaction understanding despite an incorrect affected role. Report precision, recall and F1 at each nested semantic criterion:

| Hierarchy criterion | What is established | Example above |
|---|---|---|
| Verb | Correct action category | Pass |
| Hand + verb | Correct actor and action | Pass |
| Hand + verb + manipulated object | Correct direct interaction | Pass |
| Hand + verb + manipulated + affected object | Complete atomic operation | Fail |

Retain exact complete-operation matching as a stringent primary metric, alongside role-specific accuracy and hierarchical metrics. These distinguish gains in verbs, acting hand, manipulated-object recognition and affected-object reasoning. Preserve anatomical laterality even though ActionFormer does not predict it. Semantic hierarchy metrics are not an arbitrary weighted partial-credit score. Exact denominator/matching policy for separate role accuracy, missing fields, known none versus unknown and repeated instances remains open. For focused B/C queries, distinguish supplied information from genuinely predicted fields; a hand stated in the question does not independently test hand recognition (§16.4.5).

#### 16.5.5 L2–L3: temporal grounding and observability

Evaluate temporal localization separately from semantic recognition. For predicted interval P and reference interval G:

```text
tIoU(P,G) = duration(P ∩ G) / duration(P ∪ G)
```

The p. 3 example uses reference [1,4] s and prediction [1.5,4.5] s: overlap 2.5 s, union 3.5 s, tIoU ≈ 0.71, start and end absolute errors 0.5 s each. This is illustrative, not measured model performance.

| Metric | Interpretation |
|---|---|
| Mean tIoU | Temporal overlap |
| Recall at tIoU >= 0.3, 0.5, 0.7 | Localization success at different strictness levels |
| Start/end mean absolute error (seconds) | Boundary accuracy |
| Missed-event rate | Failure to localize queried event(s) |

The source notes FineBio atomic detection uses temporal IoU thresholds from 0.3 to 0.7. Proposed thresholds above are compatible in range, not a claim that our metrics reproduce official mAP. Define whether mean tIoU and boundary MAE condition on valid matched predictions, and report misses/coverage separately so localization quality cannot be inflated by selective omission. For truncated events evaluate the observable interval and do not score unavailable true endpoints as known. Use verified clip-relative to recording-relative time transforms. At 4 FPS sampling interval is 250 ms; sparse frames may not directly support exact annotated timing. Inspect whether a failure reflects model temporal reasoning, semantic misrecognition, missing sampled evidence or ambiguous annotation. Numerical timestamp precision is not necessarily visual accuracy.

#### 16.5.6 Primary integrated event reconstruction

Unlike focused recognition/grounding, the model is not supplied reference event identities or intervals. Evaluate joint semantic and temporal correctness, completeness, concurrence and ordering.

**Matching proposal:** one-to-one bipartite matching between predicted and reference events, restricted to compatible semantic fields at the relevant hierarchy level and sufficient temporal overlap at the chosen tIoU threshold. Prefer maximum cardinality, then use tIoU to resolve competing matches. This prevents a duplicate prediction from being credited multiple times for the same reference. The matching objective is lexicographic in number of matches then temporal overlap; exact tie-breaking, edge compatibility and handling of missing labels/invalid intervals remain to specify and test. Recompute compatible matching for each hierarchy/threshold under a fixed policy, rather than silently change criteria between models. Precision = matched predictions / eligible predictions; recall = matched references / eligible references; F1 = harmonic mean. Exact zero-denominator rules, exclusion/invalid-output handling and micro/macro aggregation remain to agree.

The p. 4 six-second diagram illustrates:

| Reference events | Predicted events |
|---|---|
| Take pipette | Take pipette |
| Open tube | — |
| Insert pipette | Insert pipette |
| Press plunger | Press plunger |
| — | Close tube |

Three matched, one missed and one unmatched prediction under the illustrated criterion. The unmatched close-tube prediction needs visual review before being called a hallucination. Automated reference disagreement is not necessarily visual falsity.

| Metric | Meaning |
|---|---|
| Complete-operation F1 | Joint actor/verb/roles and temporal correctness |
| Hierarchical component F1 | Partial recognition correctness at nested criteria |
| Event recall | Reference reconstruction completeness |
| Unmatched prediction rate | Potential unsupported or unannotated events, not hallucination rate |
| Duplicate prediction rate | Redundant reconstruction |
| Concurrent-action recall | Recognition of simultaneous operations |
| Event-order accuracy | Ordering of non-overlapping matched events |

**Proposed primary automated atomic metric: complete-operation F1 at tIoU >= 0.5**, supported by precision/recall/F1 at all hierarchy levels and tIoU thresholds, role-specific accuracy and event recall. Define duplicate criteria, concurrent-reference subsets and order denominators before running comparisons. Do not force genuine overlap into strict order or assume one action per hand. Use the same windows, target semantics and scoring policy across models where capabilities match.

Evaluate at two scopes: (i) window-level, isolating Qwen outputs; (ii) recording-level, after converting time coordinates, merging overlapping windows and removing duplicates. Recording-level evaluates the execution-log pipeline including aggregation errors. Full-recording evaluation requires a defensible aggregation policy; not assumed implemented. The pilot emphasizes window-level joint examples; recording-level scope remains a system objective, not a new mandatory T12 training target.

#### 16.5.7 L4: procedural understanding

Evaluate procedural outputs independently of atomic reconstruction. The source proposes preserving FineBio-style metrics: frame-wise accuracy, segmental edit score, segmental F1 at 10%, 25%, 50%, 75% overlap thresholds.

| Metric | Interpretation |
|---|---|
| Frame-wise accuracy | Fraction of evaluated video time assigned correct actual step class |
| Segmental F1 @ 0.10/0.25/0.50/0.75 | Step occurrence identification/localization |
| Segmental edit score | Ordered step sequence correctness |
| Step-occurrence accuracy | Correct association with specific expected step instances |
| Action-to-step association accuracy | Correct attribution of actions to procedural steps |

The p. 5 diagram illustrates reference A,B,C versus boundary displacement, repeated A,B within the sequence, and omission of B (A,C). Different metrics reveal different failures; a correct sequence can have wrong boundaries, a high frame score can hide short missed or repeated steps. MS-TCN++ is already useful at procedural segmentation (see prior results); Qwen may improve semantic interpretation but degrade boundary accuracy, which is a tradeoff rather than automatically an improvement. Exact background treatment, temporal grid, overlap handling, edit normalization, occurrence and association denominators remain open. Use instance-level supervision only when defensible; native same-class runs do not uniquely identify repeated expected steps (§9.2). Compare expected protocol compliance separately from actual executed step correctness. A perfect reproduction of prescribed instructions can miss an actual deviation. Dedicated deviation detection remains exploratory until verified references exist.

#### 16.5.8 Cross-level verification and improvement over specialists

Focused verification: evaluate retain/revise/reject/unresolved with confusion matrix, macro-F1 and per-class recall, using defensible assessed examples (§16.3.8, §16.4.6). Integrated reconstruction: evaluate consequences of decisions, rather than only final F1.

| Outcome | Interpretation |
|---|---|
| Correct candidate retained | Useful specialist evidence preserved |
| Incorrect candidate corrected | Successful correction |
| Incorrect candidate rejected | Successful filtering |
| Missing event recovered | Improvement beyond specialist coverage |
| Correct candidate incorrectly modified | New Qwen error |
| Unsupported event introduced | Potential hallucination; verify evidence |

```text
Correction success rate =
  incorrect candidates successfully corrected / incorrect candidates requiring correction

Error introduction rate =
  initially correct candidates made incorrect / initially correct candidates
```

Restrict denominators to cases whose initial/final correctness can be established. Do not treat unmatched predictions as verified incorrect. Define candidate correspondence, field-level versus whole-event correction, rejection outcomes, recovered-event denominators, duplicate handling and uncertainty rules before scoring; report counts and unavailable cases. This analysis distinguishes preserving specialist strengths, recovering misses and introducing errors more directly than a final ActionFormer-versus-Qwen F1 difference.

#### 16.5.9 Human-reviewed semantic correctness and evidence support

For generated claims, distinguish factual correctness relative to available evidence from the nature of support (direct visual versus indirect context), and from the model's own predicted evidential status. Example claims (p. 6):

| Claim | Possible review assessment |
|---|---|
| Pipette inserted into tube | Visually supported |
| Liquid transferred into tube | Potentially inferred |
| Liquid was wash buffer | May be contextually inferred |
| Exactly 200 µL successfully transferred | Unsupported unless independently established |

Measure supported, contradicted and indeterminate claims and distinguish direct/indirect evidence. Agreement with expected protocol alone is not full credit. Appropriate uncertainty is not itself an error; report answer coverage alongside correctness to avoid rewarding excessive abstention. Do not conflate unsupported/indeterminate claims with verified contradictions.

| Review dimension | Question |
|---|---|
| Factual correctness | Did the described activity actually occur? |
| Completeness | Were relevant visible activities omitted? |
| Granularity | Were actions and objects sufficiently specific? |
| Temporal correctness | Are ordering and timing reasonable? |
| Procedural interpretation | Is experimental interpretation justified? |
| Evidence grounding | Are claims supported by supplied evidence? |
| Uncertainty | Are ambiguous claims qualified appropriately? |

Prefer explicit claim-level assessment over a single subjective 1–5 quality score. Source illustration contrasts eight correct, two contradicted and one indeterminate observation with a response containing just two correct observations; the latter may be more precise yet much less complete. Establish independently reviewed references on selected validation windows before comparing outputs, blind model/configuration identity where feasible to reduce confirmation bias, and inspect original video separately from the sampled frames actually given to Qwen. This distinguishes absent visual input from failure on accessible evidence. Exact claim segmentation, relevance/coverage rules, rubric, annotator agreement/adjudication, review budget and handling of uncertain references remain open. Maintain reviewed references separately from original FineBio and keep validation/test supervision out of training.

#### 16.5.10 Initial controlled comparisons

Research questions: (1) Does adaptation improve Qwen's laboratory video understanding? (2) Does the integrated system improve on frozen specialists? (3) Does supplying additional CV/procedural information help?

| ID | Model | Input | Purpose |
|---|---|---|---|
| B0 | Frozen specialists (MS-TCN++, ActionFormer, Deformable DETR) | Their original inputs; existing cached predictions | Specialist performance reference on shared capabilities |
| B1 | Frozen Qwen3-VL-4B | Video only | Native understanding baseline |
| B2 | Same frozen Qwen3-VL-4B | Video + CV + protocol | Joint benefit of extra evidence before adaptation |
| M1 | Fine-tuned Qwen3-VL-4B | Video + CV + protocol | Primary integrated system |

Only M1 is a new initial SFT configuration, excluding T0 sanity training. B0 reuses cached predictions where available; full-recording DETR cache remains pending and final test predictions deferred until held-out evaluation. B1/B2 use frozen inference. This preserves the agreed single full-evidence training condition (§16.2), not separate training runs for all modalities.

| Contrast | What it can establish |
|---|---|
| B1 vs B2 | Joint effect of CV and protocol on frozen Qwen under matched visual input |
| B2 vs M1 | Effect of SFT under matched evidence and evaluation conditions |
| B0 vs M1 | Integrated pipeline versus specialists on genuinely shared capabilities |
| B1 vs M1 | Overall improvement over native Qwen (combined evidence and adaptation effects) |

B0 lacks some capabilities: ActionFormer has no actor laterality, and conventional specialists cannot produce open-ended descriptions. Mark unsupported metrics unavailable, not incorrect. Compare shared semantic granularity (e.g. verb or hand-agnostic fused operation) and compatible temporal/spatial scopes; do not compare ActionFormer hand-agnostic output directly against hand-specific complete-operation F1 as if tasks were identical. A specialist-only reference may consist of several separate applicable metrics rather than an artificially integrated log. B1/B2 does not independently isolate CV from protocol or individual specialist contributions. B0/M1 changes architecture and available information, not one isolated factor. Retain identical evaluation windows, actual sampled visual inputs, task definitions, generation ceilings and scoring policies across comparable Qwen conditions. Use the same exact backbone/processor revision where applicable; differences in training state/evidence are the intended interventions. Optional genuine paired video one-shot demonstration comparison for frozen models on a small subset remains useful for separating prompt improvements from adaptation; demonstrations must come from train and no new run is authorized by this proposal. Exact B0 conversion/evidence selection, prompts, generation parameters and cost remain open.

#### 16.5.11 Deferred ablations and causal interpretation

| Future comparison | Question |
|---|---|
| With vs without DETR | Spatial evidence contribution |
| With vs without ActionFormer | Atomic candidate contribution |
| With vs without MS-TCN++ | Procedural prediction contribution |
| With vs without expected protocol | Independent contextual knowledge contribution |
| With vs without tracking | Predicted instance continuity benefit |
| With vs without modality-dropout training | Reliability with missing/imperfect sources |
| Independent vs integrated CV inputs | Explicit cross-specialist association benefit |
| Generative SFT vs auxiliary heads | Specialized optimization benefit (retain M2a/M2b distinction, §8) |

Select after observing actual downstream failures rather than execute Cartesian product. Removing a source from the trained M1 checkpoint is an inference-time sensitivity test, potentially distribution-shifted; it does not establish whether training without that source improves the model. Controlled training-policy comparison requires matched training runs with versus without the intervention. Earlier video-only/CV-only training comparisons are retained as future options, not required initial conditions. Tracking remains optional, and no specialist retraining, YOLO comparison or additional modality-dropout training is initiated by this proposal.

#### 16.5.12 Evaluation progression and fixed validation pilot

| Stage | Evaluation scope | Purpose |
|---|---|---|
| T0 | 32–64 training examples | Intentional overfit/sanity test, not generalization evidence |
| M1 development | Fixed validation pilot | Generalization diagnostics and B0/B1/B2/M1 comparison |
| Expanded training | Larger validation coverage | Protocol/participant-specific performance |
| Final evaluation | Untouched official 35-recording test split | Held-out performance after selection |

Proposed M1 pilot (p. 8):

| Family/subset | Provisional count |
|---|---:|
| A Scene understanding | 10 queries |
| B Atomic recognition | 10 queries |
| C Temporal grounding | 10 queries |
| D Verification | 10 queries |
| E Joint reconstruction | 24 windows |
| F Procedural reasoning | 10 local/global queries |
| Total | 74 examples |

Cover all seven protocols and multiple validation participants. Some overlapping source windows reduce duplicate preprocessing and review but are not independent samples. Joint reconstruction receives greatest emphasis because it corresponds directly to the scientific objective. Include ordinary uniformly selected windows and separately report challenge cases (rare operations, overlapping interactions, small objects, specialist failures). Do not present a difficulty-enriched subset as representative of natural distribution. Fixed validation references must be defined before comparison and remain separate from training. Exact window IDs, ordinary/challenge allocation, human-reviewed subset size, task query definitions and resource budget remain provisional. Ten examples per focused task suffice for detecting conspicuous failures, not strong statistical conclusions. This pilot does not replace expanded and final evaluation.

For expanded evaluation report micro- and macro-averaged performance, protocol-specific results, and paired uncertainty intervals using recording/participant-level resampling rather than treating correlated frames, events or multiple queries on one clip as independent. Use paired units across comparable models and retain group membership; exact resampling scheme, interval method, macro averaging unit and handling of limited group counts remain to agree. Preserve official train/validation/test 161/30/35 split. No test access for development.

#### 16.5.13 System efficiency, output validity and recovery policy

| Metric | Purpose |
|---|---|
| Inference latency per window | Local compute |
| Processing time per recording | End-to-end deployment cost |
| Peak GPU memory | Hardware feasibility |
| Input visual/text tokens | Representation efficiency |
| Output tokens | Generation cost |
| JSON parsing success | Output reliability |
| Schema validity | Structural correctness |
| Reference integrity | Resolving object/action/step IDs |

Track raw parse success, schema compliance and reference integrity separately from semantic correctness. Malformed JSON may contain a correct semantic description; valid JSON may contain false actions. Both matter for pipeline usability. Report raw parsing and semantic performance under a predefined recovery policy; do not silently repair wrong predictions. Specify parse/recovery rules, invalid output accounting, timeouts, generation truncation and denominators before comparison. Report coverage/conditional semantic metrics and end-to-end failures separately rather than exclude failed outputs invisibly. Preserve raw predictions, recovery outcomes and configs. Measure comparable hardware/settings, include specialist preprocessing and aggregation in end-to-end cost, and distinguish cached reuse from total processing time. Exact instrumentation and latency/throughput policy remain open.

#### 16.5.14 Interpretation and consolidated proposed design

Avoid a single arbitrary weighted overall score that conceals experimental failure modes. Report a compact multidimensional dashboard (p. 9):

| Dimension | Report |
|---|---|
| Atomic reconstruction (primary automated) | Complete-operation F1@0.5 and hierarchical precision/recall/F1 |
| Temporal grounding | Mean tIoU, threshold recall, boundary errors and misses |
| Procedural reconstruction | Frame accuracy, segmental F1 and edit score |
| Specialist improvement | Correction, missed-event recovery, introduced errors |
| Semantic reliability | Reviewed correctness, completeness, support, uncertainty/coverage |
| System feasibility | Latency, memory, token cost, parse/schema/reference validity |

An initial success would show M1 improvement over frozen B2 with matched inputs, useful correction/additional information beyond B0 on shared capabilities, and acceptable factual reliability. Do not set arbitrary improvement thresholds before observing baselines or claim overall superiority from an isolated metric gain. Interpret tradeoffs (e.g. semantic improvement with degraded procedure boundaries), input limitations, annotation incompleteness, sample uncertainty and compute cost. Retain both raw and reviewed reference results.

**Consolidated proposal:** joint reconstruction primary; original FineBio plus reviewed visual reference; hierarchy metrics and tIoU/boundary errors; complete-operation F1@0.5 primary automated atomic metric; independent procedural metrics; correction/recovery/error introduction and claim-level evidence review; B0/B1/B2/M1 with one new initial training configuration; 74-example provisional fixed validation pilot; final official held-out test; paired recording/participant-level uncertainty; no exhaustive individual ablations or weighted composite score initially.

**Open:** final approval, exact sample counts and membership, matching/threshold implementation, metric priorities and denominators, review rubric and budget, reference availability and recovery/aggregation policies. Dense identity references, complete semantic-event annotations and verified deviation examples remain dataset limitations. The subsequent fine-tuning proposal (§16.6) documents rank/modules, precision, batch/accumulation, LR, duration and memory management. Confirm construction, evaluation and training proposals before implementation. No evaluation code, new datasets, predictions, fine-tuning or experiments created by this documentation update.

### 16.6 Fine-tuning methodology and hyperparameters

**Status: DETAILED PROPOSAL documented; resource principle explicitly agreed; configuration confirmation and feasibility pending.** The shared QLoRA adapter and generative SFT across A–F are already agreed (§16.1). Proposed implementation: decoder-only QLoRA, frozen BF16 vision encoder/mergers, NF4-quantized decoder linear weights, rank 16/alpha 32, assistant-only token-averaged cross-entropy, staged P0 feasibility → T0 intentional overfit → M1 fresh-adapter training. **The user additionally confirms that compute should not be the bottleneck: the L4 is a starting environment, not a fixed hardware ceiling; provision a larger VM when necessary rather than compromising scientifically relevant inputs or training design solely to fit the L4.** Numerical hyperparameters remain proposed defaults, not optimized or measured settings. No VM type, GPU count, spending limit or new run is authorized by this documentation update.

**Provenance:** `Continue Project Context (5)(1).pdf` (11 pp., full fine-tuning discussion) and the user's subsequent explicit resource-policy agreement. The accompanying `Continue Project Context (4)(1).pdf` is the evaluation discussion already recorded in §16.5; no duplication. The new source concludes by requesting configuration approval before consolidating the implementation roadmap. Architecture/library-specific claims and numerical estimates below are recorded from the discussion, not independently verified against a selected checkpoint or runtime. No new GPU execution or training.

#### 16.6.1 Scientific objective and trainable modules

The initial scientific question is whether Qwen can learn domain-specific evidence integration, fine-grained laboratory understanding and structured execution reconstruction. Previous weaknesses may originate in visual feature extraction, prompting, supervision, sampling, reasoning or evaluation. Immediately adapting the vision backbone makes these explanations harder to separate. Decoder-only adaptation is a methodologically simple baseline, not a limitation imposed by GPU availability.

The source's p. 1 diagram places a frozen vision encoder and visual mergers on the video path; frozen text embeddings on the CV/protocol/prompt path; frozen pretrained decoder weights plus trainable LoRA adapters on the shared language path. Qwen3-VL also supplies intermediate visual features through DeepStack; preserve model-specific connections.

| Approach | Trainable components | Advantages | Limitations |
|---|---|---|---|
| Decoder-only LoRA | Decoder attention and feedforward projections | Efficient evidence integration and structured reasoning adaptation | Does not directly adapt visual feature extraction |
| Decoder + visual merger | Decoder and visual-to-language transformations | Domain-specific visual alignment | Additional optimization complexity |
| Decoder + vision LoRA | Decoder and visual encoder adapters | Potential adaptation to small objects and fine manipulations | More activation memory and potential overfitting |
| Full fine-tuning | Entire backbone | Maximum adaptation capacity | Expensive and unnecessary for initial baseline |

Proposed: decoder-only QLoRA, one shared adapter for six families and focused/joint examples. Freeze original weights, visual modules, embeddings, LM head and biases. Inspect actual trainable parameter names, including any DeepStack-associated merger modules. The source reports official Qwen fine-tuning code distinguishes language, vision and merger adaptation. If Qwen still confuses pipette tips, tube lids or manipulations despite adequate visual resolution, sampling and valid supervision, revisit visual merger/encoder adaptation with controlled comparisons. Do not abandon this direction merely because it needs more memory.

#### 16.6.2 LoRA, QLoRA and precision

For a frozen pretrained weight matrix W0 (d_out x d_in), the LoRA update is:

```text
W_eff = W0 + (alpha/r) B A
A: r x d_in
B: d_out x r
```

r controls update rank, alpha controls scaling, A/B are trainable. The p. 2 diagram shows the frozen matrix plus the low-rank product. Each targeted matrix adds r(d_in+d_out) trainable parameters. LoRA typically keeps frozen base weights BF16/FP16; QLoRA stores eligible base weights in 4-bit NF4 and trains higher-precision adapters, using double quantization and memory-efficient optimization in the original formulation.

| Component | Proposed precision |
|---|---|
| Eligible frozen decoder linear weights | 4-bit NF4 |
| Double quantization | Enabled |
| Matrix computation | BF16 |
| Vision encoder and mergers | Frozen BF16, unquantized |
| LoRA parameters | FP32 master parameters with BF16 computation |
| Sensitive normalization/loss operations | FP32 where appropriate |

Do not introduce additional vision quantization without evidence of need. Check actual module dtypes, quantization exclusions, adapter dtypes and trainability; generic library defaults may quantize unintended modules. Verify exact training-compatible Qwen3-VL-4B-Instruct checkpoint and processor revision; the inference artifact is not automatically trainable. Keep matched base precision and visual processing for B1/B2/M1 evaluation (§16.5.10). If a larger GPU allows BF16 LoRA, it remains an alternative, not a silent substitution that would confound comparisons.

#### 16.6.3 LoRA configuration

| Projection family | Target module names | Purpose |
|---|---|---|
| Attention | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Contextual relationships and evidence selection |
| Feedforward | `gate_proj`, `up_proj`, `down_proj` | Representation transformations |

Adapt all seven types in the **language decoder only**, rather than attention alone, to support integration, semantics and structured generation. Explicitly scope target module names; unrestricted all-linear or ambiguous suffix matching can accidentally adapt vision modules.

| Hyperparameter | Proposed value | Rationale |
|---|---|---|
| Rank | 16 | Moderate initial capacity |
| Alpha | 32 | Standard scaling alpha/r = 2 |
| LoRA dropout | 0.05 | Mild adapter regularization |
| Trainable biases | None | Preserve pretrained biases |
| Target modules | Seven decoder projection types | Broader adaptation than attention-only |

The p. 3 estimator displays rank 8, ~16.5M trainable parameters (0.41% of nominal 4B), ~63 MiB FP32 adapter storage and alpha 16. At rank 16 the source estimates ~33M trainable parameters, based on 36 decoder layers and all seven projections; FP32 adapter storage would be roughly 126 MiB by doubling the rank-8 estimate. These are approximate architecture-dependent calculations, not measured trainable counts or total memory; verify instantiated model. Rank 32 is plausible for heterogeneous tasks; defer rank sweeps until valid training and learning are demonstrated. Adapter dropout is distinct from the already deferred modality dropout (§16.2.10).

#### 16.6.4 Generative objective and assistant-only loss

Use ordinary teacher-forced autoregressive SFT with the native language-model head:

```text
L_SFT = -(1/T) sum_{t=1}^T log p_theta(y_t | x, y_<t)
```

x denotes supplied evidence and task instructions; y denotes reference response tokens. During training, prior response tokens are reference tokens; inference conditions on generated history.

| Sequence component | Loss supervision |
|---|---|
| System instructions | Masked |
| Task prompt | Masked |
| Video tokens | Masked |
| CV predictions and protocol | Masked |
| Target JSON response | Supervised |
| Response termination token | Supervised |
| Batch padding | Masked |

Masked inputs remain context: label masking is not removal from attention. The response-token loss still depends on visual and specialist evidence and can update the trainable decoder. Frozen vision weights remain frozen. Use supported target projections (§16.4.9) rather than custom auxiliary or field-specific losses initially. The p. 4 discussion notes completion-only/assistant-only loss support in Hugging Face, but multimodal support depends on versions/template. Inspect actual decoded label masks, special tokens, next-token shift, termination and padding; verify no reference leakage in input and no intended answer tokens dropped.

#### 16.6.5 Multitask loss balancing and gradient accumulation

Atomic answers can be a short action record; temporal answers a few timestamps; verification includes assessments/corrections; scene answers multiple objects; joint answers dozens of action/step records. The provisional family sample percentages are not token or gradient percentages.

| Strategy | Consequence |
|---|---|
| Token-averaged loss | Longer responses contribute more supervised tokens |
| Example-averaged loss | Equal weight per example irrespective of length |
| Explicit task weighting | Direct control of relative family influence |

Proposed token-averaged cross-entropy initially, logging valid target tokens and loss by family. Longer reconstruction responses are not inherently undesirable because joint reconstruction is primary. Investigate example normalization or explicit weighting only if focused capabilities deteriorate. No auxiliary heads, uncertainty-specific losses or separate adapters initially; retain M2/M2a/M2b in §8.

| Batch parameter | Proposed value |
|---|---:|
| Physical microbatch | 1 example |
| Accumulation | 8 microbatches |
| Effective batch | Nominally 8 examples per optimizer update on one GPU |

The p. 7 illustration shows eight forward/backward passes followed by one optimizer update without holding eight clips simultaneously. Verify loss normalization across variable-length responses and short final groups: averaging eight per-example means is not the same as dividing the sum of supervised-token losses by the group's total valid tokens. This is an implementation implication of the proposed token average, not an extra approved weighting scheme. Record actual optimizer stepping, effective batch size and token counts. Larger-memory hardware may permit a larger physical batch while retaining comparable effective batch/optimization; any change must be recorded.

#### 16.6.6 Training memory and sequence estimates

The source reports ~22.5 GiB usable VRAM on the L4. This is the initial environment, not a hard project limit. QLoRA reduces weight memory, but training memory also includes:

| Component | Primary dependencies |
|---|---|
| Frozen weights | Model size, quantization |
| Adapters | Rank and selected modules |
| Gradients and optimizer states | Trainable parameter count and dtype |
| Decoder activations | Sequence length, batch size, architecture |
| Vision processing | Frame count and resolution |
| Output logits and loss | Sequence length, vocabulary size |

Prior §16.2.6 estimates repeated on pp. 5–6:

| Example | Approximate visual tokens |
|---|---:|
| Scene image | 1,200 |
| Atomic recognition | 6,912 |
| Temporal grounding | 6,912 |
| Verification | 5,184 |
| 16 s joint reconstruction | 13,824 |
| 30 s extended reconstruction | 18,000 |
| Global procedure, illustrative 96 frames | 14,400 |

Exclude CV/protocol text, prompts and targets. Global 96 frames is an illustrative candidate, not a finalized cap. With the source's reported vocabulary size 151,936, fully materialized BF16 logits for 18,000 positions alone consume ~5.1 GiB (18,000 x 151,936 x 2 bytes / 2^30). Actual total sequence may be longer and loss buffers/upcasting add memory. This is a tensor-size estimate, not a measured memory peak. Verify architecture and realized token counts. Investigate validated memory-efficient cross-entropy that avoids projecting every masked context token into vocabulary logits, or equivalent efficient loss computation. Label masking by itself need not avoid materializing logits. Check numerical correctness and shifted target alignment. The principal technical feasibility issue is long-sequence backward activation/logit memory rather than adapter parameter count; successful inference does not establish training feasibility.

#### 16.6.7 Memory optimizations, sequence policy and agreed compute escalation

| Technique | Proposed starting configuration |
|---|---|
| QLoRA | Enabled |
| BF16 mixed precision | Enabled |
| Gradient checkpointing | Enabled, preferably non-reentrant |
| Attention backend | FlashAttention 2 if compatible; memory-efficient SDPA fallback |
| Generation KV cache during training | Disabled |
| Frozen vision gradients | Disabled |
| Gradient accumulation | Enabled |
| Sequence packing | Deferred |
| DeepSpeed/FSDP | Not initially necessary on a single GPU |
| Memory-efficient cross-entropy | Enable if validated for multimodal training |

Checkpointing recomputes activations during backward to reduce saved-activation memory. The source cites Qwen's recommendation for FlashAttention 2 on video/multiple-image workloads; actual support must be tested. Verify adapter gradient flow, visual feature preservation and measured throughput with the selected backend. No distributed training requirement; revisit if scientifically useful.

The source proposes a provisional 32,768-token **total processed sequence budget**, not a demonstrated L4 memory limit or fixed maximum scientific context. Include visual/text/target tokens. Do not blindly truncate tokenized multimodal inputs: this can remove visual placeholders, timestamps or target actions. Measure and preserve actual processed sequence lengths and validate targets.

**Explicitly agreed resource policy (user's latest clarification): compute should not be the bottleneck.** Prefer scientifically appropriate context, temporal density, spatial detail and supervision. Start feasibility testing on available hardware, measure actual peak allocated/reserved memory and forward/backward/optimizer throughput with the longest joint/global examples. If the L4 cannot support those configurations with reasonable headroom, select a larger-memory VM/GPU rather than automatically shorten windows, reduce FPS/resolution or drop supervision. Efficient preprocessing and loss/attention implementations remain worthwhile; unnecessary expense and unbounded sweeps are not implied. A larger VM may also reduce runtime or permit better batches. Compare measured feasibility and cost, document hardware/precision changes, and obtain approval for actual resource allocation. No specific larger GPU/VM or compute budget has been selected.

The source's original task-dependent fallback adjustments remain valid **optional controlled alternatives**, not mandatory responses to L4 memory pressure:

| Task | Candidate adjustment if scientifically justified |
|---|---|
| Atomic recognition | Shorten irrelevant surrounding context before reducing spatial/temporal detail |
| Temporal grounding | Reduce unnecessary spatial candidate text first |
| Joint reconstruction | Compress specialist text before considering shorter windows |
| Global procedure | Reduce frame count only while preserving necessary recording-wide coverage |

Assess whether removed information is redundant or relevant. Prefer hardware escalation over reductions that undermine observability, temporal/procedural reasoning or fair evaluation. Rebuild aligned inputs/targets if context changes, preserve source data, record configuration and obtain consensus before material modifications. Exact maximum feasible sequence length is empirical, not fixed by this document.

#### 16.6.8 Optimizer and learning rate

| Hyperparameter | Proposed value |
|---|---|
| Optimizer | Paged AdamW, 8-bit |
| Peak LR | 1e-4 |
| Adam beta1 / beta2 | 0.9 / 0.999 |
| Weight decay | 0.01 |
| Maximum gradient norm | 1.0 |
| Schedule | Cosine decay |
| Warmup | 5% of optimizer steps |
| Microbatch / accumulation | 1 / 8 |
| M1 epochs | 3 |

Newly initialized adapters are being optimized, not the pretrained weights; 1e-4 is a reasonable proposed starting LR, not an optimized value. If unstable or validation rapidly deteriorates, consider 5e-5. No initial broad LR/rank sweep. Exact optimizer epsilon, parameter grouping, decay exclusions, scheduler rounding, seed and T0-specific schedule remain open. Verify actual optimizer implementation, clipping and schedule under accumulation.

#### 16.6.9 P0: representative training feasibility

Before meaningful optimization, test 6–12 representative examples spanning A–F, including longest joint and global inputs. This is separate from Stage 0 dataset inspection (30–60 examples, §16.4.12) and T0 deliberate overfitting.

| Check | Success criterion |
|---|---|
| Multimodal processor | Correct frames, timestamps and visual tokens |
| Target masking | Only intended assistant tokens supervised |
| Trainable modules | Exactly intended adapters |
| Forward pass | Finite loss |
| Backward pass | Finite, nonzero adapter gradients |
| Optimizer update | Adapter weights change |
| GPU memory | Representative inputs fit with headroom on selected hardware |
| Checkpoint reload | Reproduce predictions under deterministic decoding, subject to backend reproducibility |

Measure actual memory and throughput by family, including complete backward and optimizer update. If feasibility requires larger hardware, escalate before sacrificing relevant evidence. Verify save/reload and full resumability where applicable. No fixed hardware ceiling, automatic context truncation or performance claim from P0. P0 results should inform resource choice and M1 runtime estimate.

#### 16.6.10 T0, M1 and expanded training

| Stage | Proposed size / configuration | Scientific purpose |
|---|---|---|
| Stage 0 | Inspect 30–60 representative examples (§16.4) | Validate data and supervision |
| P0 | 6–12 representative examples | Establish forward/backward, memory and pipeline feasibility |
| T0 | 32–64 diverse train examples, ~50–100 optimizer updates | Intentional overfit; test learnability and mechanics |
| M1 (T1 pilot in §10) | 500 examples, 3 epochs, fresh shared adapter | Initial generalization and integration experiment |
| M2 | Same backbone/data, optional auxiliary heads; M2a LM-only vs M2b LM+heads from same checkpoint | Isolate auxiliary training and inference effects |
| M3 / expanded | ~5,000+ examples after M1 evidence | Scale validated training; larger data if justified |

For T0 periodically inspect generated outputs and loss, including temporal bounds, object roles, corrections and joint reconstruction. Good performance on these same training examples establishes functionality, not generalization. M1 must initialize a fresh adapter from the original base rather than continue from deliberately overfitted T0. Source p. 8 estimator assumes physical batch one, accumulation eight, flush remaining gradients at epoch boundaries: 500 x 3 = 1,500 example presentations; 3 x ceil(500/8) = 189 optimizer updates. Actual step count depends on sampler, final-group policy and trainer implementation. The estimator also considers sample sizes 200/500/1,000/5,000, epochs 1/2/3/5 and accumulation 4/8/16; these are illustrative alternatives, not approved experiment grid. 500 examples is a proposed point within the earlier 200–500 M1 range, not proof six families can be fully learned from it. Counts and mixture remain provisional.

Expand after demonstrating learning and validation behavior. Starting from the same base with a new adapter is cleaner for a controlled dataset-size comparison; continuing M1 may be useful for efficient incremental training but changes training history. Decide later. Preserve M2 matched-data/initialization/optimization methodology, masked auxiliary losses when enabled, and M2a/M2b inference distinction. Separate task-specific adapters, auxiliary heads, vision adaptation and distributed training remain conditional extensions, not initial requirements.

#### 16.6.11 Monitoring, checkpointing and selection

| Variable | Interpretation |
|---|---|
| Train loss | Optimization progress |
| Validation loss | Teacher-forced generalization diagnostic |
| Per-family loss and supervised-token counts | Potential multitask imbalance |
| Hierarchical atomic F1 | Fine-grained semantics |
| Temporal IoU | Localization |
| Procedural segmental F1 | Step reconstruction |
| JSON/schema/reference validity | Structured generation reliability |
| Gradient norm | Optimization stability |
| GPU memory and throughput | Resource feasibility |

Save each M1 epoch checkpoint, adapter plus optimizer/scheduler/RNG state and sufficient metadata for resumption (base/processor revision, configs, data version, sampler/progress state, precision and software). Evaluate a small fixed validation subset each epoch, then the selected checkpoint on the proposed full 74-example validation pilot (§16.5). The source calls that pilot agreed; the existing roadmap still treats its exact count and membership as provisional pending explicit evaluation confirmation. Prioritize joint reconstruction while checking factual reliability and procedural understanding; do not choose exclusively by validation cross-entropy. Predefine checkpoint selection criterion and tie-breaking, preserve raw outputs and all epoch checkpoints. No test-set selection.

#### 16.6.12 Software and reproducibility

| Approach | Advantages | Limitations |
|---|---|---|
| Official Qwen fine-tuning implementation | Model-specific multimodal handling | Adapt custom evidence dataset |
| Hugging Face Transformers + PEFT + Trainer | Flexible and transparent custom supervision | Requires careful multimodal collator and loss masking |

Proposed Transformers + PEFT with a model-specific collator, using official Qwen training implementation as reference. Exact frame timing, task-specific visuals, specialist records, partial supervision and structured outputs justify direct control rather than an unverified generic wrapper. Separate Qwen training environment from working specialist environments. Pin model and processor revisions, packages/CUDA/backend, and verify compatibility, actual quantization, adapter targets, label masking and loss normalization. Match frozen baselines to M1 precision and processor (§16.5.10). No executable code or package versions newly selected by this discussion.

#### 16.6.13 Cost estimation and resource decisions

Do not extrapolate training duration from earlier frozen-Qwen inference; training entails backward, checkpoint recomputation, optimizer updates and longer input sequences. P0 measures per-family training time, including representative long inputs. The source proposes:

```text
T_train ≈ E × sum_{k=1}^6 N_k × mean_training_time_k
```

E = epochs, N_k = number of examples in family k. This estimates training compute given measured per-example time; separately account for optimizer overhead if not included, evaluation/generation, checkpointing, decoding/I/O, VM setup and other billed time. Record hardware, batch/accumulation, sequence distribution and measured memory. Estimate cost before approving M1 or expanded training. The agreed resource policy is to select adequate hardware for the scientific design, not minimize GPU spend by removing relevant visual evidence. Larger-memory VM is explicitly available as a planning option; actual instance type, availability, cost and execution approval remain unresolved.

#### 16.6.14 Consolidated proposed configuration and agreed principle

| Component | Initial proposal / current agreement |
|---|---|
| Backbone | Qwen3-VL-4B-Instruct |
| Adaptation | Decoder-only QLoRA; one shared adapter |
| Vision encoder/mergers | Frozen BF16 |
| Decoder quantization | NF4 + double quantization |
| Rank / alpha | 16 / 32 |
| Adapter dropout | 0.05 |
| Targets | Seven attention/feedforward decoder projections |
| Loss | Assistant-response-only token cross-entropy |
| Family weighting | Token averaging; monitor per-family contributions |
| Optimizer | Paged AdamW 8-bit |
| LR / schedule | 1e-4, cosine, 5% warmup |
| Microbatch / accumulation | 1 / 8 |
| Gradient checkpointing | Enabled |
| Total sequence budget | Provisional 32,768; measure actual feasibility |
| P0 | 6–12 representative examples |
| T0 | 32–64 examples; ~50–100 optimizer updates |
| M1 | 500 examples, 3 epochs, fresh adapter |
| Expanded | 5,000+ after M1 assessment |
| Checkpoints | Each epoch, resumable state |
| Hardware policy | **Agreed: compute must not constrain scientific design; use larger VM if necessary. L4 is not a ceiling.** |

Defer broad hyperparameter sweeps, vision adaptation, auxiliary heads and distributed training until baseline evidence warrants them; preserve all as research options. The proposal is not an approved final numerical configuration. The source's last page states that after approval the major research-design decisions can be consolidated into an implementation roadmap, remaining data preparation resolved, and implementation begun. Next: confirm §§16.4–16.6 proposals, settle operational contracts and feasibility plan, then consolidate approved implementation milestones. Full-recording spatial cache preparation remains parallel. No new training, instance provisioning or dataset generation authorized by this documentation update.

### 16.7 Decision sequence and status

**Phase II progress (2026-12-04 ET):** [Standalone Phase II record](../../phases/02_visual_only_training/preparation.md): after M1 and reported Phase I diagnostics, a fresh visual-only action LoRA v1 is prepared (75 B + 30 action-only E train; 34 B/E validation, fixed 22-case epoch screen; abbreviated named JSON, 3 epochs/42 updates default). The supplied package reports 13 passing CPU tests; VM preflight, GPU smoke, matched M0 and training results remain pending verification. Broader P/T/V/R adapter architecture remains proposed; this focused pilot does not replace the original v2.10 baseline or authorize further work.

**Current empirical status (2026-12-03 ET):** [Training attempt 1 results and diagnostic record](../../phases/01_multitask_training/results.md): three exploratory M1 epochs completed (425 annotation-grounded examples/epoch, D excluded; 54/108/162 updates; 74 unreleased validation cases). Epoch 3 validation recovered with 71 preserved + 3 new responses, no optimizer updates. Composite 0.619265/0.618527/0.567517; recovered joint complete-action F1@0.5 42.96/39.37/25.61%. Epoch 1 is the current composite selection; retain all three. Focused recognition/grounding improve, while object generation, joint reconstruction and verification expose reliability failures. No formal release, held-out test result or approved redesign. Prior preparation snapshots below remain historical; run-local code differs from GitHub preparation code.

The checklist below is the original design/preparation record; exploratory execution did not satisfy all planned review/release gates.

- [x] Select detector cache configuration (section 9.13.7); seven-clip spatial pilot and sampled visual review complete (§9.13.6). BoT-SORT at 8 FPS recommended, optional tracking retained.
- [x] Agree hybrid multitask strategy, four-level hierarchy plus cross-level verification, six families covering T1–T10, priorities and illustrative task examples; shared QLoRA/generative SFT; T11/T12 dedicated training deferred (16.1). Family allocation provisional; real extracted examples and exact contracts still pending.
- [x] Agree input architecture and representation principles (16.2): focused + joint examples, native full-frame video, task-dependent uniform sampling, independent CV, full protocol, independent windows, single full-evidence training condition without deliberate dropout, canonical records. Numerical settings and exact serialization provisional.
- [x] Agree output representation (16.3): hierarchical graph-compatible JSON, hybrid vocabulary, cross-level local references, normalized boxes, clip-relative intervals/censoring, actual/expected step distinction, separate assessment and evidential status, compact supported focused/joint targets. Exact executable schema and supervision conversion pending.
- [ ] Confirm documented supervision and training-example construction proposal (16.4): programmatic builder, hybrid sampling, targeted review, real cached errors, explicit projections, official splits and provisional staged counts; exact operational settings open.
- [ ] Confirm documented evaluation proposal (16.5): hierarchical metrics, joint reconstruction, one-to-one matching, human review, B0/B1/B2/M1 and provisional 74-example pilot; exact metric rules and reference membership open.
- [ ] Confirm fine-tuning proposal (16.6): decoder-only QLoRA, rank/alpha 16/32, assistant-only token loss, optimizer/schedule, staged P0/T0/M1. Numerical settings provisional.
- [x] Agree resource policy: compute should not be the bottleneck; larger VM if necessary, no hard L4 design ceiling. Specific allocation and cost require approval.
- [x] Publish the [ACTIVE v2.10 consolidated research, evaluation and implementation plan](../../phases/01_multitask_training/design.md).
- [ ] Resolve pending operational specifications; construct and manually inspect pilot datasets and fixed validation references after approval.
- [ ] P0 feasibility on representative examples including longest joint/global inputs; measure memory/throughput, select adequate hardware, then execute T0 and M1 only with approval.
- [ ] Use downstream findings to prioritize M2 and targeted refinements.

Full-recording DETR cache preparation can proceed in parallel after adapting the runner; do not make unsettled Qwen hyperparameters a prerequisite for caching spatial detections. The spatial pilot is complete per reports; do not reopen exhaustive specialist benchmarking before Qwen training. All six major training-design topics are documented (§16.1–16.6) and consolidated into the ACTIVE v2.10 plan linked under §16. Resolve remaining operational specifications and confirm provisional settings before execution. P0 feasibility informs hardware choice, not an obligation to fit the L4 at the expense of relevant evidence. Do not reopen independent specialist audits or settled task/input/output architecture without downstream justification.
