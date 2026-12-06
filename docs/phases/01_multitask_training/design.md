# [ACTIVE v2.10] Lab-CV: Integrated Research, Evaluation and Implementation Plan

> **Navigation note (2026-12-06):** Historical design or setup record; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md). Original status labels below are retained as historical context.

> **Current direction (2026-12-05 ET):** [Phase III training and execution plan](../03_execution_reconstruction/design.md) is the current reference for the agreed, deadline-constrained protocol-conditioned execution documentation objective. All three Phase II visual-only pilots are complete; further independent perception training and the A–F multitask training plan are superseded for the immediate deliverable. Phase III uses timestamped specialist evidence, a text-only provisional sequence and inspection plan, targeted visual reconciliation, sparse step-group documentation, and at most one conditional unified-task LoRA. The earlier v2.10 design and status statements below are retained as historical records. Numerical settings and resource allocation remain provisional; this documentation update does not authorize training or GPU execution.

**Version:** 2.10 (ACTIVE v2)  
**Date:** 2026-11-29  
**Project:** COMS 4991-10, Deep Learning for Computer Vision  
**Status:** ACTIVE consolidated research and implementation plan; numerical defaults, operational specifications, implementation and empirical validation remain pending.

**Phase II progress (2026-12-04 ET):** [Standalone Phase II record](../02_visual_only_training/preparation.md): after M1 and reported Phase I diagnostics, a fresh visual-only action LoRA v1 is prepared (75 B + 30 action-only E train; 34 B/E validation, fixed 22-case epoch screen; abbreviated named JSON, 3 epochs/42 updates default). The supplied package reports 13 passing CPU tests; VM preflight, GPU smoke, matched M0 and training results remain pending verification. Broader P/T/V/R adapter architecture remains proposed; this focused pilot does not replace the original v2.10 baseline or authorize further work.

**Current empirical status (2026-12-03 ET):** [Training attempt 1 results and diagnostic record](results.md): three exploratory M1 epochs completed (425 annotation-grounded examples/epoch, D excluded; 54/108/162 updates; 74 unreleased validation cases). Epoch 3 validation recovered with 71 preserved + 3 new responses, no optimizer updates. Composite 0.619265/0.618527/0.567517; recovered joint complete-action F1@0.5 42.96/39.37/25.61%. Epoch 1 is the current composite selection; retain all three. Focused recognition/grounding improve, while object generation, joint reconstruction and verification expose reliability failures. No formal release, held-out test result or approved redesign. Prior preparation snapshots below remain historical; run-local code differs from GitHub preparation code.

**Historical implementation update (2026-11-29):** Implementation snapshot (2026-11-29): the train-only builder has produced 49 unreleased inspection examples; canonical schemas, multimodal adapter, core window-level scorer, frozen-model inference and QLoRA runner are implemented and CPU-tested. The 74-slot validation plan is not a released dataset. Completed dense cache coverage, actual processor/GPU integration, scalable dataset allocation, reviewed targets, validation materialization, remaining evaluation extensions and training still require verification. See the [source and execution guide](../../../scripts/labcv_pipeline/README.md) and [data staging contracts](../../../scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md). The research design remains v2.10; this status update does not alter the experimental plan or authorize GPU execution.

## 0. Scope and decision status

This document consolidates the decisions reached in the November 29 project discussion. It complements the [ACTIVE v2.10 roadmap, §16](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md#16-training-design-living-decision-register), which retains detailed rationale, earlier alternatives and empirical audit results. It supersedes earlier proposals where they conflict with the agreed design, including narrower short-window-only training, mandatory cross-specialist association, and initial modality-dropout training. Publishing this document does not authorize new experiments or establish that any proposed configuration has already been validated.

Decision conventions:

- **Agreed:** research direction or methodological choice approved in discussion.
- **Provisional:** agreed starting configuration or working numerical default, subject to feasibility, data inspection or validation.
- **Pending:** implementation detail, empirical result or resource decision not yet established.
- **Deferred:** retained research direction, excluded from the initial baseline to preserve interpretability and limit unnecessary experimental complexity.

## 1. Research objective and questions

Develop an offline video understanding system that reconstructs what actually occurred during laboratory experiments, producing evidence-grounded, time-ordered execution records. The system should identify objects, hand-object interactions, atomic operations, temporal boundaries, event sequences and procedural steps, with explicit distinctions between visual observations, contextual inferences, expected protocol behavior and unresolved claims.

FineBio is the primary initial dataset, not the complete specification of laboratory video understanding. Exact annotation reproduction is one evaluation objective, not the sole definition of correctness.

The initial study addresses three questions:

| ID | Research question | Comparison |
|---|---|---|
| RQ1 | Does domain-specific multitask SFT improve Qwen's laboratory video understanding under matched inputs? | B2 vs M1 |
| RQ2 | Does the integrated system preserve useful specialist predictions, correct errors and recover omitted events? | B0 vs M1 on shared capabilities; candidate-level analysis |
| RQ3 | Does additional specialist and procedural context improve frozen Qwen's performance? | B1 vs B2 |

A secondary objective is to determine whether improvements are semantically grounded, rather than attributable only to improved JSON compliance, reproduction of expected protocol sequences or copying of specialist outputs. The initial comparisons do not isolate every input source, demonstrate causal reliance on particular evidence, or establish generalization to laboratories outside FineBio.

## 2. Agreed system architecture

```mermaid
flowchart TD
    V[Source video] --> D[Deformable DETR]
    V --> A[ActionFormer]
    V --> S[MS-TCN++]
    D --> T[Optional tracking]
    V --> W[Timestamped visual windows]
    D --> R[Canonical evidence record]
    T --> R
    A --> R
    S --> R
    W --> R
    P[Independent expected protocol] --> R
    R --> Q[Qwen3-VL-4B-Instruct + shared QLoRA]
    Q --> J[Hierarchical JSON predictions]
    J --> L[Deterministic validation and recording-level aggregation]
    L --> E[Execution log / temporal action graph]
```

### 2.1 Specialist configuration

| Component | Agreed baseline | Status |
|---|---|---|
| Spatial detector | Frozen FineBio Deformable DETR; native checkpoint resize approximately 1067 × 800 for 1920 × 1440 input | Approved |
| Detection sampling | Cache detections at 8 FPS, original-image coordinates, native scores and provenance | Approved; dense cache pending |
| Tracking | Optional, independent of raw detections; BoT-SORT at 8 FPS initially recommended after the seven-clip pilot, camera-motion compensation enabled, ReID disabled; flexible tracking rate <= 8 FPS; ByteTrack comparator | Recommended baseline; downstream benefit not established |
| Atomic operations | Frozen ActionFormer; fused atomic-operation head primary; independent heads available as supplementary evidence | Approved |
| Procedural segments | Frozen MS-TCN++ | Approved |
| Cross-specialist association | Minimal selection and formatting; no mandatory inferred hand-object links or pre-integrated event graphs | Approved |
| DINO, modified DINO, YOLO | Defer for initial baseline | Approved |

The dense DETR configuration preserves small-object detail and permits subsequent temporal downsampling without rerunning detection. Upsampling cannot recover detections from frames never processed. Tracking can be recomputed from the cache and source imagery at different sampling rates; motion compensation may require images. Track identifiers are hypotheses, not verified physical identities.

### 2.2 Current empirical context and data readiness

- The official FineBio split contains 161 training, 30 validation and 35 held-out test recordings. The training recordings contain approximately 10.3 hours, 36,941 atomic annotations, 950 annotated FPV images and 34,226 annotated boxes, spanning seven protocols.
- Cached MS-TCN++ and ActionFormer predictions cover the training and validation recordings; existing spatial caches cover sparse annotated FPV images, not dense video frames.
- The spatial pilot progressed from a one-clip smoke run to all seven 30-second training clips, with 5,040 detector prediction records, 126 tracking configurations and qualitative review of 42 sampled scenes, as reported in the main roadmap §9.13.6. The results support preserving detector resolution, especially for small objects, and recommend optional BoT-SORT at 8 FPS initially (camera-motion compensation enabled, appearance ReID disabled). They do not establish verified tracking identity accuracy or full-dataset throughput. The full-recording cache remains pending.
- Earlier exploratory ActionFormer results showed cleaner predictions on sampled training than validation recordings. This may reflect specialist exposure and distribution differences; it is not a causal diagnosis of overfitting.
- An earlier annotation audit identified mixed filename-to-frame indexing conventions: only ten spatial anchors were pixel-matched in two recordings. Remaining alignment must be verified before using original spatial annotations as video-frame ground truth.

These are previously reported project results, not new analyses performed for this document. The dense train/validation DETR cache is an implementation dependency. Test inference remains reserved for final evaluation; a test annotation file was inadvertently retrieved in a previous audit but excluded without parsing or scoring, as previously disclosed.

## 3. Training design and task families

**Agreed:** a hybrid of focused task-specific examples and joint reconstruction examples, with one shared Qwen3-VL-4B-Instruct decoder QLoRA adapter and standard generative supervised fine-tuning (SFT). No separate prediction heads, task-specific adapters or sequential Qwen inference stages in the initial baseline. Training on individual tasks does not require separate inference calls: joint training examples teach the model to generate multiple connected output components in one invocation per window.

| Family | Original tasks | Objective | Provisional example share | M1 (500) | Expanded (5,000) |
|---|---|---|---:|---:|---:|
| A | T1 | Scene understanding, object grounding and observable relationships | 10% | 50 | 500 |
| B | T2 | Actor, verb, manipulated and affected object recognition | 15% | 75 | 750 |
| C | T3 | Temporal localization of a queried event | 15% | 75 | 750 |
| D | T6, T8 | Specialist verification, correction and conflict resolution | 15% | 75 | 750 |
| E | T4, T5, T7 | Event discovery, reconstruction and missing-event recovery; includes joint reconstruction | 30% | 150 | 1,500 |
| F | T9, T10 | Action-to-step association and procedure-conditioned reasoning | 15% | 75 | 750 |

The shares are sampled example proportions, not optimized loss weights. Joint reconstruction is the primary task; the fraction of E assigned to joint examples remains to be fixed. Dedicated protocol deviation training (T11) and full-recording exhaustive execution synthesis (T12) are deferred. Global coarse procedural understanding remains part of F.

## 4. Input design

### 4.1 Evidence availability and representation

Initial M1 input condition: **video + CV + full expected protocol**. No deliberate modality dropout, synthetic errors or factorial training variants initially. Task-specific prompts select the requested outputs; all applicable evidence sources remain available. Naturally unavailable evidence must be explicitly distinguished from a specialist returning no qualifying predictions. A queried candidate or event description is supplied only for tasks whose definition requires it.

- Native full-frame video by default, with controlled uniform sampling and actual frame timestamps. Single-image spatial examples use the original annotated JPEG when appropriate. Supplementary crops, adaptive sampling and multiscale inputs are deferred extensions.
- DETR: timestamped class, normalized XYXY box (0–1000), native score, detection reference and optional tracker reference. Store all native candidates separately; filter or compress model-facing records without consulting ground truth.
- ActionFormer: fused verb/manipulated/affected categories, candidate ID, temporal interval and native score. Separate heads may supplement this later. It does not provide acting-hand or specific instance identity.
- MS-TCN++: step candidate label, interval and native score. Adjacent context may be included. Specialist scores are not calibrated or directly comparable across models.
- Protocol: full compact expected protocol with distinct IDs for repeated steps. No actual reference execution inside the query window is supplied as context. Accumulated Qwen history and teacher-forced history are deferred.
- Shared canonical evidence records retain source video, original frame coordinates, source indices/PTS, actual and requested times, transforms, specialist versions and selection configuration. Ground truth is stored separately. Multiple task views may share a record without duplicating source footage.

### 4.2 Provisional visual defaults

| Example | Window | FPS | Approximate processed resolution | Approximate visual tokens |
|---|---:|---:|---|---:|
| Scene grounding | Single image | N/A | 1280 × 960 | 1,200 |
| Atomic recognition | 4 s | 8 | 768 × 576 | 6,912 |
| Temporal grounding | 8 s | 4 | 768 × 576 | 6,912 |
| Verification | 6 s | 4 | 768 × 576 | 5,184 |
| Joint reconstruction (primary) | 16 s | 4 | 768 × 576 | 13,824 |
| Extended joint reconstruction | 30 s | 4 | 640 × 480 | 18,000 |
| Global procedural understanding | Entire recording | Budget-constrained uniform sampling, up to 96 frames as starting proposal | 640 × 480 | Up to 14,400 |

Estimates use two-frame temporal patches and effective 32 × 32 spatial token cells; actual processor output, timestamps, text and target length must be measured. Global procedure examples are not exhaustive atomic recognition at sparse FPS. Observation context may exceed the queried interval. The final frame budgets and filtering limits are pending P0. GPU size should accommodate research requirements; do not shrink visual detail solely to fit an L4.

## 5. Output and supervision design

### 5.1 Canonical output

Hierarchical, graph-compatible JSON with FineBio-aligned standardized labels and optional open descriptions. The components are generative output sections, not network heads.

| Level | Component | Contents |
|---|---|---|
| L1 | `scene`, `objects` | Relevant scene, classes, locations, observed relationships, optional states and local instance references |
| L2 | `actions` | Acting hand, verb, manipulated/affected object, interval, optional instance references |
| L3 | `events` | Meaningful groups of actions when semantic supervision is available |
| L4 | `steps` | Actual step occurrences, intervals, optional associations with expected steps and contributing actions/events |
| Cross-level | `verification` | Candidate references, retain/revise/reject/unresolved, supported corrections |

Use clip-relative seconds, deterministic conversion to absolute time, overlapping intervals, explicit truncation indicators, normalized XYXY spatial coordinates and output-local IDs. Derive temporal relations from intervals rather than generating redundant relations. Keep actual step occurrences distinct from expected step identities. Support independent grounding and reference-based grounding; do not fabricate persistent object identities from tracker outputs.

Candidate assessment (`retain`, `revise`, `reject`, `unresolved`) is distinct from claim evidential status (`observed`, `inferred`, `unresolved`). Neither is a calibrated probability. Frame and specialist references provide traceability but do not prove causal reliance. Detailed uncertainty, semantic events and descriptions require reliable supervision. The core M1 joint target is the annotated atomic collection plus supported procedural components and verified corrections, not mandatory dense output of every schema field.

### 5.2 Dataset construction

| Family | Selection policy | Target and supervision |
|---|---|---|
| A | Annotated spatial frames | Original object boxes/classes and linked relationships; selective reviewed descriptions |
| B | Annotation-centered with randomized offset | Actor/verb/object roles; query interval may be supplied intentionally |
| C | Annotation-centered with varied target position | Query event identity; all matching intervals or unambiguous query; boundary censoring |
| D | Actual specialist candidate-centered | Reference-matched candidates with defensible correction; review ambiguous cases, rejection and uncertainty |
| E | Primarily uniform windows; supplement with difficult/event-rich cases | All overlapping annotated actions and supported joint components, including reference events absent from specialists |
| F | Step-centered, transition-centered, recording-wide | Actual step labels and intervals, independent expected protocol, supported associations |

Primary supervision is original FineBio annotations, supplemented by deterministic derivations and targeted visual review. Maintain provenance (direct annotation, derived, human-verified). Do not introduce model-generated pseudo-labels initially. Preserve simultaneous actions, rare categories, unusual role combinations and diverse protocols; moderate balancing for focused tasks, more natural distributions for reconstruction.

Use task-specific target projection for unavailable fields. Explicit `none` means an annotated absence, not unknown or unannotated. An empty action/object array is not appropriate for a merely unannotated capability. Prompt scope must match supervised target scope; an annotation-derived exhaustive list supervises the annotated vocabulary and coverage, not all possible visual activity. Even when outputs are well formed, incomplete annotations can bias generative training; reviewed examples and evaluation are needed to assess this limitation.

For action-to-step links derived from temporal overlap, retain the overlap fraction and provenance; overlap does not prove functional contribution. For spatial targets, use exact annotated JPEGs or verify corresponding sampled frames; do not transfer labels to approximate nearest frames without validation. For candidate verification, unmatched predictions require review before being labeled false; annotation matches are not proof of visibility. Avoid teaching unresolved simply because a label is missing.

Construct 30–60 representative examples for inspection, then 32–64 for intentional overfitting (T0), followed by approximately 500 for M1 (200–500 previously considered). Scale to 5,000+ only after initial assessment. Maintain deterministic seeds, versions, unique window/recording/participant counts and reusable canonical records.

## 6. Evaluation protocol (primary study)

### 6.1 Reference sets and split integrity

| Reference | Scope and role |
|---|---|
| FineBio official annotations | Reproducible label/interval/box agreement and comparison with benchmark conventions |
| Independently reviewed validation subset | Actual visual correctness, completeness, ambiguity, open descriptions, verification errors and evidence support |
| Final official test split | Held-out evaluation after configurations, prompts, matching rules and checkpoint selection are frozen |

Use the official recording/participant split before generating windows. Training annotations may guide training-example selection but cannot influence inference-time candidate filtering. Validation is for development and checkpoint/configuration selection; demonstrations use training examples only. Test data are not used to tune thresholds, prompts, budgets or aggregation. Human review of model outputs should be blinded to configuration where feasible; reviewers first establish observations from footage without trusting CV predictions. Review original footage and the actual supplied sampled frames separately to assess observability.

### 6.2 Initial comparison matrix

| ID | Model | Inputs | Role |
|---|---|---|---|
| B0 | Frozen specialists | Original specialist inputs | Existing specialist performance reference on shared capabilities |
| B1 | Frozen Qwen3-VL-4B-Instruct | Video only | Native VLM baseline |
| B2 | Frozen Qwen3-VL-4B-Instruct | Video + CV + protocol | Matched-input pre-SFT baseline |
| M1 | Same backbone + shared trained QLoRA | Video + CV + protocol | Primary proposed system |

Only M1 requires a new substantive training run (P0/T0 are sanity checks). B1/B2/M1 use identical visual samples, task questions, applicable output schemas, decoding policies, generation limits and matched backbone precision. B1 omits external evidence rather than receiving reference answers. For tasks intrinsically requiring a candidate, B1 is not a like-for-like video-only comparison; evaluate those tasks with the shared queried candidate or mark the condition not applicable. B0 is evaluated on common fields, not capabilities it cannot predict. For example, compare ActionFormer on verb and object-role metrics without requiring hand labels, MS-TCN++ on step segments, and DETR on spatial detection. Do not assign artificial zeros or fabricate joint CV outputs.

Interpretation:

- B1 vs B2 estimates the joint effect of added CV and protocol evidence on frozen Qwen, not the individual effects of each source.
- B2 vs M1 estimates the effect of the agreed SFT under matched inputs and evaluation settings.
- B0 vs M1 assesses improvements and degradations on shared capabilities; this is not an isolated training ablation.
- B1 vs M1 measures combined pipeline improvement, not a causal decomposition of its sources.

A genuine one-shot frozen comparison with a training example is optional on a small subset; it is not an additional required baseline. No full factorial training sweep.

### 6.3 Evaluation sampling and progression

| Subset | Provisional validation pilot count |
|---|---:|
| A. Scene/object understanding | 10 queries |
| B. Atomic recognition | 10 queries |
| C. Temporal grounding | 10 queries |
| D. Verification | 10 queries |
| E. Joint reconstruction | 24 windows |
| F. Local/global procedure | 10 queries |
| **Total** | **74 examples** |

Cover all seven protocols and multiple participants; stratify ordinary windows and challenge cases (rare classes, concurrent actions, small objects, occlusion, transitions, specialist errors). Report these strata separately, not as an unbiased population estimate. Reuse source windows across tasks when useful while reporting unique windows/recordings. Freeze the validation manifest and scoring policy before comparing checkpoints; document any later revisions as a new version.

T0 is evaluated on its own training examples to establish learnability. M1 development uses a small fixed validation pilot and epoch-level monitoring; expand validation coverage before strong claims. Final evaluation uses the held-out 35 recordings after development concludes. The 74-example pilot is exploratory; ten queries per focused family are not sufficient for strong statistical inference.

### 6.4 Atomic reconstruction: primary automated endpoint

**Agreed primary automated atomic metric:** complete-operation F1 at temporal IoU ≥ 0.5 (hand + verb + manipulated object + affected object), reported for joint reconstruction with hierarchical metrics and recall. This is FineBio-reference agreement, not the sole measure of actual video understanding.

For predicted interval P and reference interval G, `tIoU = duration(P ∩ G) / duration(P ∪ G)`. At each semantic level and tIoU threshold, construct a bipartite graph of eligible predictions/references, maximize match cardinality and use total tIoU to break competing-match ties. Match at most one prediction to each reference and vice versa; retain duplicates in unmatched counts. Report P = matches / predictions, R = matches / eligible reference events, F1 = 2PR/(P+R). Define empty-denominator handling and reference deduplication before running scoring. Do not silently drop invalid outputs.

| Semantic level | Required matching fields |
|---|---|
| H1 | Verb |
| H2 | Hand + verb |
| H3 | Hand + verb + manipulated object |
| H4 | Hand + verb + manipulated + affected object |

Compute precision, recall and F1 at each level for tIoU thresholds 0.3, 0.5 and 0.7. Also report independent role correctness on a declared matched-event population, concurrent-action recall, duplicate rate and order correctness for non-overlapping matched events. Per-field correctness and event-level F1 answer different questions. Do not combine them into one arbitrary weighted score.

Unmatched reference events represent annotation-relative misses; unmatched predictions may be wrong, duplicated or unannotated genuine events. Only reviewed unsupported/contradicted claims are factual-error evidence. Clip-boundary truncation is handled over the observable interval; boundary MAE excludes censored endpoints. Score window-level predictions separately from recording-level aggregated predictions. Recording merge/deduplication rules must be deterministic and frozen before comparison.

### 6.5 Capability and system metrics

| Capability | Measures | Scope and caveats |
|---|---|---|
| L1 objects | Class P/R/F1, box IoU and localization P/R at prespecified thresholds | Exact spatial anchors; one-to-one class/IoU matching; do not assume dense identity GT |
| L1 relationships | Role/link P/R/F1, verified instance association | Only eligible annotated/reviewed endpoints; track continuity is not accuracy |
| L1 descriptions | Claim correctness, completeness, granularity, evidence support | Reviewed scenes rather than exact text matching |
| L2 focused recognition | Hierarchical label accuracy/F1, separate role metrics | Queried event identity/interval as specified by task; distinct from discovery |
| L2 temporal grounding | Mean tIoU, recall at 0.3/0.5/0.7, start/end MAE, missed query rate | Report localization conditional on matches and miss-inclusive recall; explicit truncation/visibility |
| L3 reconstruction | Primary H4 F1@0.5, hierarchy, recall, duplicates, event order, concurrent-action recall | Window and recording scopes; semantic event groups only where reviewed |
| L4 procedure | Frame-wise accuracy, segmental edit score, segmental F1@10/25/50/75 | Use benchmark-consistent background and segment conventions; freeze conflict handling for overlapping predicted step intervals |
| L4 step association | Expected step-instance association, temporal action-to-step association | Score only unambiguous or verified references; do not conflate temporal overlap with functional role |
| Verification | Four-class confusion matrix, macro-F1, per-class recall; correction, recovery, retention and introduced errors | Restrict denominators to assessable cases |
| Evidence reliability | Supported, contradicted and indeterminate claims; direct vs indirect support; coverage and uncertainty | Reviewed claims, not automatic unmatched=hallucination |
| Format | Raw parse rate, schema validity, reference integrity, truncation rate | Separate from semantic evaluation, retain malformed outputs |
| Efficiency | Latency, peak VRAM, input/output tokens, throughput, recording processing time | Report specialist-only and end-to-end timing, with cache reuse and offline setup costs identified |

For conventional AP, use ranked specialist predictions. Qwen does not initially emit calibrated confidence scores, so fixed-threshold spatial/temporal matching metrics are preferable to manufacturing rankings. Benchmark-specific exact implementations and all thresholds not already agreed are pending scorer implementation.

### 6.6 Verification analysis

Establish a candidate-level review set with actual specialist candidates. Assess whether the candidate is supported, correctable, contradicted or unresolved. Record the affected fields and match to a reference where possible; do not assume one-to-one correspondence where events overlap ambiguously.

Report:

- Correct-candidate retention: correct candidates remaining correct / initially correct candidates.
- Correction success: incorrect candidates successfully corrected / incorrect candidates requiring correction.
- Rejection success: contradicted candidates appropriately rejected / contradicted candidates eligible for rejection.
- Missing-event recovery: eligible reference events absent from specialist candidates but recovered by Qwen / eligible missing events.
- Error introduction: initially correct candidates rendered incorrect / initially correct candidates.
- Unresolved/abstention rate and answered-case correctness, with denominators and unresolved cases explicit.

These rates require a declared candidate inclusion and matching policy. In full reconstruction, a missing candidate is not automatically an explicit rejection; distinguish omission, rejection and correction. If trace links are unavailable, restrict attribution to defensibly matched cases and report the remainder separately.

### 6.7 Human-reviewed evaluation

For each selected window, first review the source footage and sampled input to establish visible events, potentially unobservable reference events and ambiguous claims. Then compare anonymized model outputs against that review. Assess factual correctness, completeness, granularity, temporal accuracy, procedural interpretation, evidence grounding and appropriate uncertainty at claim or event level. Report direct observations, justified contextual inferences, contradicted claims and indeterminate claims separately. Do not give credit to an expected step simply because it appears in the supplied protocol.

Review must include omissions as well as generated claims, so very short or overly abstaining outputs do not appear artificially reliable. Preserve original references and independently version any corrections. A second reviewer or adjudication is desirable where feasible; availability is not established. The exact reviewed subset size and annotation rubric are pending. LLM-assisted review may help organize claims but is not the sole ground-truth authority.

### 6.8 Aggregation, reproducibility and interpretation

- Report micro-averaged metrics and macro summaries by relevant category/protocol, with counts and denominators. For expanded evaluation, use paired recording- or participant-level resampling for uncertainty intervals; do not treat overlapping windows or frames as independent.
- Evaluate the same fixed manifest across applicable conditions. Record model revision, quantization, prompt, exact frame indices/timestamps, candidate selection, decoding settings, schema version, seeds and scorer version. Retain raw responses, failures and recovered parses.
- Predefine a limited syntactic recovery policy; report raw validity and recovered semantic results separately. End-to-end scoring must include failed or missing outputs as failures/omissions rather than condition only on valid JSON. The exact policy is pending.
- Choose the M1 checkpoint on validation joint reconstruction while examining procedural performance, evidence reliability and format validity; exact tie-breaking and acceptable deterioration thresholds must be specified before selection. No arbitrary numerical success threshold has been approved.
- Do not report FineBio agreement as proof of factual reliability, long-context ability, protocol deviation detection or external generalization. Offline specialist context may contain future information, so the results do not establish real-time causality.

## 7. Initial fine-tuning configuration

Agreed method, provisional numerical defaults:

| Parameter | Initial value |
|---|---|
| Backbone | Qwen3-VL-4B-Instruct, pinned revision |
| Adaptation | Decoder-only QLoRA; frozen BF16 vision encoder and visual mergers |
| Frozen decoder quantization | NF4, double quantization, BF16 compute |
| Target projections | Decoder-only `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Rank / alpha / adapter dropout | 16 / 32 / 0.05 |
| Bias | None trainable |
| Objective | Assistant-response-only token-averaged cross-entropy; include termination token, mask prompts/visual placeholders/padding |
| Optimizer | Paged AdamW 8-bit; β1=0.9, β2=0.999; weight decay 0.01 |
| Learning rate | 1e-4; cosine schedule, 5% warmup |
| Gradient clipping | Max norm 1.0 |
| Microbatch / accumulation | 1 / 8 examples |
| Memory | Gradient checkpointing, BF16, disable generation KV cache; prefer compatible FlashAttention 2 or memory-efficient SDPA; validated efficient loss if needed |
| Total sequence budget | Provisionally 32,768 tokens, no silent truncation |
| Framework | Transformers + PEFT with model-specific multimodal collation; separate pinned environment |
| Checkpoints | Each M1 epoch, including resumable optimizer/scheduler/RNG states |

P0: approximately 6–12 representative examples, including the longest inputs. Verify processor timestamps, label masks, exact trainable/quantized modules, finite loss, nonzero finite gradients, actual parameter updates, memory/throughput and checkpoint reload. Verify token-level normalization across accumulation rather than assume a framework default.

T0: 32–64 examples, approximately 50–100 optimizer updates for intentional overfitting. M1: fresh adapter from original backbone, approximately 500 examples × 3 epochs, ~189 optimizer updates under the proposed accumulation policy. Monitor loss and supervised token counts by task; longer joint targets may contribute more tokens. No architecture or hyperparameter sweep initially.

GPU policy: use L4 for preprocessing and initial feasibility where practical, move to higher-memory hardware when justified. Hardware is not a hard methodological constraint. Measure activation memory and runtime before approving M1 resource allocation. Avoid sacrificing task-relevant video detail solely to fit available VRAM.

## 8. Implementation milestones and gates

| Stage | Deliverable | Gate before moving forward |
|---|---|---|
| 1 | Dense DETR inference runner/cache for train and validation at 8 FPS | Verified coverage, frame/PTS mapping, checkpoint and config provenance, resumability and backups; track selection remains optional |
| 2 | Canonical records and deterministic task-example builder | Official splits preserved; no reference leakage; exact spatial supervision alignment; schema and IDs validated |
| 3 | 30–60 representative inspected examples | Visual alignment, prompt/target scope, candidate selection, missing-supervision policy and token budgets reviewed |
| 4 | Frozen validation manifest, scorer and B0/B1/B2 outputs | Scoring fixtures cover overlaps, duplicates, censoring, unsupported fields, malformed output; matched configs preserved |
| 5 | P0 feasibility | Valid gradients, updates, save/reload, memory and throughput; resource decision |
| 6 | T0 overfit check | Learnable outputs and correct masks; no claim of generalization |
| 7 | M1 SFT and evaluation | Fresh adapter; checkpoints; fixed validation comparison and reviewed error analysis |
| 8 | Expansion and selected ablations | Evidence-based decisions; scale dataset and evaluation coverage as justified |
| 9 | Final held-out evaluation | Freeze selected configurations, metrics and aggregation; run official test once for final reporting |

Stages may overlap when independent. For example, evaluation fixtures and the canonical builder can be developed while dense specialist inference is prepared. No stage completion is implied by this plan.

## 9. Deferred experiments and decision triggers

| Extension | When to investigate |
|---|---|
| Individual DETR/ActionFormer/MS-TCN++/protocol input ablations | When baseline errors indicate a specific source may help or harm; inference removal measures sensitivity, not training effects |
| Tracking vs no tracking; tracker choice and FPS | When reliable instance association appears relevant to errors; use same cached detections, verify identity rather than only track duration |
| Modality dropout, synthetic candidate corruption, out-of-fold specialists | If M1 overtrusts cleaner training predictions; controlled matched training run needed to isolate training effect |
| Vision encoder or merger adaptation, higher rank, auxiliary heads | If adequate visual input and supervision still yield persistent perception or localization limitations |
| Explicit cross-specialist association, graph reasoning, multistage Qwen | Compare to independent-evidence baseline after demonstrating useful reconstruction |
| Adaptive/multiscale sampling, high-resolution crops, accumulated history | If context/detail or long-range continuity limits performance |
| Large-scale human annotation, semantic-event labels, pseudo-labels | If specific supervision gaps prevent improvement; validate pseudo-label reliability first |
| Procedure deviations, full-recording exhaustive log synthesis, external datasets | After core reconstruction is validated; require verified deviations and generalization evaluation |

## 10. Pending implementation specifications

The high-level design is agreed; the following are not silently finalized by this document:

- Actual dense DETR completion and track selection; resolution and detection FPS are already approved.
- Exact candidate thresholds, text budgets, selection/compression rules, spatial alignment coverage and track IDs.
- Final task-specific sampling and generation budgets, local/global F proportions, and fraction of E that uses joint targets.
- Exact JSON schema version, supported optional fields, target projection, reviewed annotation budget and verification matching rules.
- Fixed validation manifest, scorer conventions (including empty denominators, background handling, deduplication and parse recovery), human review rubric, checkpoint selection tie-breakers, and recording-level merging policy.
- Model/software revision pins, actual quantization/module behavior, memory-efficient loss compatibility, measured GPU time and GPU choice.

**Status:** conceptual design complete. This document is the consolidated basis for implementation and evaluation, not a report of completed training or a new authorization to spend GPU resources. Version 2.10 is the active consolidated plan linked from the main roadmap; historical decisions and numerical proposals are preserved, and implementation and resource allocation remain subject to the stated gates.
