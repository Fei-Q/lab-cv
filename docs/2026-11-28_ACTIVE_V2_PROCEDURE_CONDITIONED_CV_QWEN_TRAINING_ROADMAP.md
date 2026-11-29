# [ACTIVE v2] SteMy Lab-CV: Procedure-Conditioned CV-Qwen Architecture and Training

**Date:** 2026-11-28; literature-informed revision, 22:08 ET.

**Revision:** v2.1 (status remains ACTIVE v2). This revision incorporates the November 28 targeted literature review and supersedes the [pre-review snapshot](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md). Sections 3–10 are updated in place; sections 13–15 explain the evidence, design changes and remaining uncertainty. Published results are author-reported unless explicitly identified as our measurements.

**Status:** Agreed research direction; exact implementation, training configurations and compute require separate approval.

**Supersedes:** [Pre-literature roadmap](2026-11-28_SUPERSEDED_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP_PRE_LITERATURE.md) and [Four-task FineBio audit and integration roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md).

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

This is a logical architecture, not a mandatory series of VLM invocations. Use one multimodal invocation per selected group where possible, not one per candidate or a mandatory independent full-video pass followed by reconciliation. The bypass branch is a future policy requiring validation; do not treat agreement as independent visual verification.

## 4. Procedure-conditioned selective sampling

Independent expected procedures specify operations, roles, ordering, optional branches, repetitions and dependencies where actually available. FineBio's published supplementary material, Tables 3–6, provides independent procedural step sequences for seven protocols. The source has been located; exact transcription and recording-to-protocol mapping still require validation (section 13). Target-recording execution annotations cannot be used as the expected procedure or inference-time sampling oracle. If only coarse independent descriptions exist, use those or mask the affected task. Protocol expectations are not observed events.

Preliminary alignment flags missing expected candidates, contradictory labels/roles, duplicates, unexpected operations and uncertain boundaries. Missing candidates may indicate perception failures, actual deviations or inadequate visibility. For P05, an illustrative expected transfer sequence includes retrieval/opening, insertion, press, detachment, closure and ejection. ActionFormer missed retrieval/opening and predicted release around the annotated press. Discrepancy-driven inspection could prioritize those neighborhoods, rather than inspecting every candidate boundary. This expected sequence is illustrative, not an independently verified SOP.

Select relevant times and one appropriate spatial view per selected observation instead of adding global and local duplicate streams. Group overlapping intervals; preserve concurrent hypotheses. Prefer stable padded regions over short snippets, containing actor, instrument and target. Moving crops can induce artificial motion. Use wider/global context when needed; do not propagate single-frame boxes as tracks. Preserve absolute timestamps, source frame IDs, original crop coordinates and transforms. Spatial inference beyond existing anchors requires separate work.

Retain limited discovery coverage in gaps and unexplained activity using sparse context, motion or hand-state changes. Candidate-only sampling cannot recover events outside observed intervals. Budget actual visual tokens and total cost including CV inference, preprocessing and all VLM calls.

Consistent candidates may eventually bypass further VLM processing, with CV-supported provenance. Agreement with a protocol is not proof an operation occurred. Calibrated bypass, audit of skipped intervals, thresholds and specialist error propagation are deferred; no efficiency claim until measured.

### 4.1 Protocol granularity and execution history (literature-informed revision)

Distinguish required published steps, explicitly curated preconditions/dependencies, and typical but variable atomic implementations. Atomic actions may be simultaneous, optional, repeated or completed before the current window. A missing typical action is not a protocol violation. For example, opening a tube is not required within every transfer window if the tube is already open. Preserve possible parallel orders and repeated wash/centrifugation counts. Use protocol definitions independent of target annotations; protocol ID must be available from a legitimate experimental input, not inferred from the target labels.

LabOS and instruction-conditioned procedural monitoring motivate supplying compact prior execution history alongside the protocol and current candidates. History includes earlier event IDs, object identities with uncertainty, state changes and pending expected steps, not a ground-truth history at deployment. For offline processing, record whether later observations were available; for causal processing, use only earlier available evidence. Training with oracle history is an explicitly labeled teacher-forcing condition; evaluate with predicted history to measure exposure mismatch. Do not finalize a missing step merely because it has not yet occurred; omission assessment depends on completion, ordering constraints and available evidence. Keep history bounded and relevant to prevent context growth.

## 5. Integration contract

Code parses, normalizes labels and coordinates, synchronizes timestamps, identifies exact duplicates, proposes temporal/spatial associations and validates output references. It cannot generally resolve semantic ambiguity. Qwen jointly interprets relevant candidate groups, visual evidence and expected operations. Code applies revisions and preserves unaffected predictions.

Candidate associations may use temporal intersection divided by action duration, same-frame box IoU, class compatibility, native hand states/offsets and spatial distance. Protocol-to-candidate compatibility may combine action, role, temporal and relationship scores. These are heuristic scores, not calibrated probabilities. Dynamic programming with insertion/deletion/substitution is an option for simple ordered procedures; concurrent or optional actions need more flexible partial-order matching. Keep alternatives; matching category names or overlapping intervals do not establish identity or contact. Do not build a comprehensive protocol planner before training.

Use simple typed JSON records for observations, native CV predictions, expected operations, entity/event hypotheses and revisions. Preserve original raw IDs, native scores, timebase, coordinate conventions, source provenance and uncertainty. No mandatory intermediate generated graph. A graph can be derived from event records later for querying and visualization.

Illustrative revision output:

```json
{"retain":["A01","A03"],"revise":[{"candidate_id":"A02","action":"press"}],"remove":[],"add":[],"unresolved":[]}
```

Retain raw records even when removed from accepted events. Validate that referenced observations exist, were supplied to the call, and have compatible timestamps; valid IDs do not prove semantic truth. Separate CV-supported hypotheses, visual observations, inference, expected protocol, unresolved conflicts and rejected candidates. An annotation-positive event need not be visible; an unannotated event need not be absent.

## 6. E1/E2/E3 revisions

- E1: retain typed evidence records and candidate grouping; defer graph-first generation and learned graph encoders.
- E2: abandon mandatory independent full-video extraction followed by reconciliation. Train independent and guided recognition as capabilities of the same model. Conditional independent reinspection remains an option.
- E3: group related candidates into one multimodal invocation; assess attributes separately (action, actor, instrument, target, interval, evidence), rather than binary whole-event judgments or one call per candidate.
- Defer feature-map fusion, extra specialist retraining, calibration, adaptive 2B/4B/8B routing and exhaustive frozen-model screening. Retain 8B as comparator and 2B as possible constrained-task model.

## 7. Initial training objectives

Provisionally use Qwen3-VL-4B-Instruct with QLoRA. Verify exact training-compatible checkpoint, revision and processor; the quantized inference artifact is not automatically training compatible. One shared multitask adapter initially, with the native LM head. Five endorsed objectives:

| Priority | Task | Input | Target / mechanism |
|---|---|---|---|
| 1 | T2 Hand-object interaction recognition | Selected visual snippet | Actor, action, manipulated and affected object, visible state; generative |
| 2 | T3 Temporal localization | Timestamped snippet and action query | Start/end, censoring flags; generative initially, regression candidate |
| 3 | T5 CV-assisted event extraction | Visual evidence and actual CV candidates | Corrected sequence or revisions; generative |
| 4 | T10 Procedure-conditioned reconstruction | Visual evidence, CV candidates, independent protocol | Actual execution, step association, expected-but-unconfirmed separate; generative |
| 5 | T6 Candidate assessment | Candidate group, evidence and context | Retain/revise/reject/unresolved, optional attribute judgments; classification head candidate |

T2 incorporates object recognition; T5/T10 can incorporate missing-event recovery, conflict resolution and duplicate consolidation. T3 must distinguish concurrent queried events. T10 depends on independent protocol availability. T6 annotation agreement is not visually verified support; mask unknown labels or obtain separately reviewed evidence. No automatic rejection of every unmatched candidate.

Broader tasks retained for later: T1 object recognition, T4 unguided event discovery, T7 missing-event recovery, T8 conflict/duplicate resolution, T9 action-to-step association, T11 actual protocol discrepancy identification, T12 execution-log synthesis. Real deviations and synthetic candidate errors are distinct.

## 8. M1 and M2 training architecture

### M1: Generative multitask QLoRA

```mermaid
flowchart TD
 X[Task instruction and selected visuals] --> Q[Qwen 4B frozen quantized backbone + LoRA]
 C[Optional CV candidates] --> Q
 P[Optional protocol and prior history] --> Q
 Q --> LM[Native LM head]
 LM --> T2[T2 interaction]
 LM --> T3[T3 intervals]
 LM --> T5[T5 guided extraction]
 LM --> T10[T10 procedure reconstruction]
 LM --> T6[T6 assessment]
 T2 --> L[Assistant target token cross-entropy]
 T3 --> L
 T5 --> L
 T10 --> L
 T6 --> L
 L -. gradients .-> Q
```

Standard SFT is the least invasive trainable baseline. Mask prompts and padding; verify multimodal collator, assistant target masking, EOS, gradients, checkpoint saving/restoration. Tasks need not coexist in each example. Preserve unguided examples and use real imperfect specialist predictions for guided tasks.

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

Preserve FineBio official 161/30/35 train/validation/test recordings. Train and demonstrations use train; development uses validation; untouched test for frozen final assessment. Group recordings/participants; prevent overlapping source frames across split-derived data. Inventory actual training-split specialist outputs, since validation outputs cannot train Qwen. Sparse spatial anchors may require authorized new inference. Pretrained specialist exposure to train recordings may yield cleaner training candidates; disclose distribution shift, defer out-of-fold inference and systematic error propagation analysis. Do not replace real predictions with oracle ground truth.

Version manifests for frame IDs, timestamps, crops, protocol source/version, history provenance, task prompts, native records and supervision. Verify Qwen3-VL processor handling of native video versus individually timestamped images, especially irregular sampling and actual elapsed time. Do not assume ordered images carry physical timestamps. Keep exact source times, frame indices and processor metadata; if the native video pathway assumes uniform FPS, use an explicitly verified timestamp mechanism or retain individually timestamped images. This is a collator correctness check, not another frozen-model screening requirement. Preserve original annotations and independently version visual corrections. Mask unavailable supervision, do not invent visual evidence from annotation timestamps. Declare task mixture, sample counts, resolution, token budget, adapter rank/targets, optimizer, learning rate, batch/accumulation, epochs, seed, precision and GPU budget before execution.

Broader fixed validation sample with multiple recordings, procedures, small objects, occlusion, concurrency, ambiguity and non-anchor windows. Earlier 24-clip proposal is provisional. Existing two clips remain diagnostic. Baselines: CV-only log, frozen 4B video-only, frozen matched CV-assisted 4B; trained M1 with/without guidance and procedure, M2 matched, later selective-vs-uniform and bypass comparisons. Keep 8B as reference where useful.

Separate scene semantics, object/role correctness, event precision/recall/F1, temporal boundaries/IoU, step association, unsupported claims, uncertainty, evidence references, schema validity and cost. Declare semantic matching rules before scoring. Native benchmark metrics are separate. Measure full pixel-to-log cost including specialist inference, preprocessing, visual/generation tokens, call counts, memory and latency. Audit bypass errors and missing-event recall before efficiency claims. External LabOS/LSV and LabProc remain in scope after data/license/task compatibility review. Streaming needs causal replay and emission latency, not offline throughput alone.

## 10. Implementation and training gates

```mermaid
flowchart TD
 A[Completed A B C F0 D] --> D[Agree data contracts and audit protocol availability]
 D --> P[Prepare small training set and fixed validation references]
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

Provisional T0 32–64 examples: verify preprocessing, loss, gradient flow, checkpoint restoration and ability to overfit. T1 200–500 examples: matched frozen-vs-trained learning and validation. M2 uses same records and bounded comparison. Expanded training 1,000–5,000 then suitable full dataset if justified. Counts are suggestions, not established optimal sizes. If protocol or spatial data is unavailable, begin supported objectives with explicit masks rather than inventing targets. Do not require complete routing or all heads before training.

## 11. Decisions and open questions

Agreed: provisional 4B, frozen specialists, independent protocol context, discrepancy-driven selective inspection with discovery, code for preliminary association and state updates, Qwen for semantic synthesis, no mandatory two-pass or generated graph, five initial objectives, move to supervised learning.

Proposed: compatibility/sequence alignment, revision-based output, candidate query tokens, M1/M2 matched comparison with M2a/M2b inference variants, candidate assessment and temporal regression as prioritized auxiliary options (order to agree), compact prior execution history, stable ROI and sampling budget, bypass policy. Independent step-level protocol tables have been located; exact transcription, protocol ID mapping, atomic constraints, candidate-association rules, task supervision, training mixture and hyperparameters require review.

Deferred: specialist replacement/training and comprehensive error propagation; confidence calibration; learned feature fusion; graph encoders; further heads/adapters; adaptive routing; external adaptation and streaming. Preserve scope and empirical history. This roadmap authorizes no new experiments or compute.

## 12. Sources

- [FineBio implementation](https://github.com/aistairc/FineBio), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [4B Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [4-bit inference checkpoint](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-bnb-4bit), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314). VideoMind role specialization is conceptual inspiration, not an implemented architecture.
- [Audit archive](https://drive.google.com/drive/folders/1whTwXErtped1YijEMXWuFv2onRCFN-YX), [F0 results](https://drive.google.com/file/d/1ia9arysGfO186BOSSI1gj059jo5vgzLt/view), [C results](https://drive.google.com/file/d/1XDFR-laYdPj66wukeiBRhMGwaOk-E6ev/view), [reference v0.2](https://drive.google.com/file/d/1t_R7HoyNiPTllGSnQSEH_fES0q-ghso3/view).
- [Previous roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md), [broader VLM-first plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [historical streaming plan](decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md), [decision history](decisions/README.md), [agent rules](../AGENTS.md).
