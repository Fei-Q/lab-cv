> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This historical decision is no longer an active implementation authority; its research analysis and past experiments remain preserved. The governing near-term implementation plan is **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Prior statements of ACTIVE/CURRENT status below are historical.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md). Original status labels below are retained as historical context.

---

# [SUPERSEDED] SteMy Lab-CV: Offline Video-to-VLM Protocol Recognition, Understanding, and Evidence-Grounded Logging

**Document type:** Architecture decision and research execution roadmap  
**Status:** **SUPERSEDED on 2026-11-26** (historical November 15 decision, which superseded the November 13 modular roadmap)  
**Decision date:** 2026-11-15  
**Purpose:** Define the next computer-vision/inference experiments for the COMS 4991-10 project while producing reusable components for SteMy.  
**Primary scope:** Recorded laboratory video -> recognized steps and atomic operations -> reconstructed procedural execution -> evidence-linked experiment log.  
**Later scope:** Error/mistake identification, intervention, online/causal inference, low-latency deployment, and novel equipment/protocol generalization. These remain product objectives but **are not prerequisites for a working offline system**.  
**Historical predecessor:** [[SUPERSEDED] 2026-11-13 modular temporal research roadmap](2026-11-13_SUPERSEDED_modular_temporal_roadmap.md).  
**Source of truth:** Historical only; see the [current November 26 VLM-first model-selection and delivery plan](2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md). Versioned measured experiments remain authoritative for empirical claims.

> **Archive notice (2026-11-26):** This file retains its historical filename for stable links, but is **no longer active**. The current model choice, evaluation gates, training plan and optional CV policy are defined in the [November 26 roadmap](2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md). The earlier CV checkpoints are exploratory, not architecture requirements.

> **North star:** From footage of a laboratory experiment, recover **what actually occurred**, at what times, involving which hands/objects when observable, and with what evidential support. Align those observations with a protocol without silently inventing expected steps. Produce structured execution history and accurate, inspectable laboratory notes. Real-time assistance is an eventual extension, not the first acceptance criterion.

## 0. Decision summary and scope control

### Decisions

1. **Offline-first; VLM-first.** Begin with a strong existing raw-RGB/video-language model instead of developing a new I3D/temporal backbone or a multi-module detection system. Offline processing is independently useful for upload-based procedure reconstruction and laboratory documentation.
2. **Recognize steps and atomic operations before pursuing mistake detection.** The initial three interconnected tasks are (i) step recognition and temporal localization, (ii) atomic-operation recognition and localization, and (iii) hierarchical protocol/execution-history understanding. Mistake identification is downstream and should not dominate initial datasets or evaluation.
3. **FineBio is the primary supervised training/evaluation source, in its entirety.** Preserve all 161 training recordings, 30 validation recordings, and 35 final held-out test recordings. Small *diagnostic* subsets are permitted for debugging, not substituted for the complete training/evaluation plan. Preserve participant-disjoint splits and hand-specific, potentially overlapping action intervals.
4. **Use original RGB video as input.** Convert FineBio's step/operation annotations into timestamped, machine-checkable targets. Precomputed I3D features remain an offline *reference* and are **not required** by the new VLM pipeline.
5. **Distinguish observation from expectation.** Give the model an explicit way to express unknown/partially visible evidence. Compare video-only and video+protocol settings. Do not claim a step occurred simply because it appears in the written protocol.
6. **Benchmark before fine-tuning.** Compare a few pretrained models under a fixed input/evaluation contract, then use a practical LoRA/SFT recipe on the best feasible open model. Do not conduct an exhaustive architecture search.
7. **Keep existing trained models as completed baselines.** FACT, multi-head ActionFormer, and YOLO26s provide valuable results but are not the next computational priority. No further TriDet/I3D/detector training unless a diagnosed limitation makes it worthwhile.
8. **Extend only after observing failure.** Targeted high-resolution visual reinspection, state memory, object localization/tracking, additional pretraining data, a second model, or online distillation should each require a measurable unmet need.

### Non-goals for this iteration

- Continuous live-camera assistance, minimum end-to-end latency, or on-device inference guarantees.
- Exhaustive procedural error taxonomy, correct/incorrect technique grading, or autonomous safety-critical alerts.
- Perfect open-vocabulary coverage of novel equipment and unseen protocols.
- Independent physical outcome verification: a detected plunger press is **not** proof of reagent identity, volume, or successful transfer.
- Building YOLO + tracking + temporal fusion + task graph + VLM all at once.

These are not abandoned product goals. They are sequenced *after* reliable recorded-video interpretation.

## 1. Product capability hierarchy and research questions

| Level | SteMy product capability | Inputs | Desired output | Primary current supervision |
| --- | --- | --- | --- | --- |
| L1 | Atomic-operation recognition | RGB clip/video | Time interval, verb, acting hand, manipulated/affected object **categories** | FineBio atomic annotations |
| L2 | Procedural step recognition | RGB sequence | Step class/name, start/end, ongoing/complete (where justified) | FineBio step annotations |
| L3 | Hierarchical procedure understanding | Video-derived L1/L2 events, optional protocol | Ordered execution history, action-to-step association, protocol progress, ambiguity | FineBio hierarchy; selected readable protocols |
| L4 | Automatic experiment documentation | Structured observed history, metadata | Evidence-linked log and narrative notes; verified vs inferred status | Human audit and annotation-derived checks |
| L5 (later) | Deviation/mistake identification | L1-L4 + normative protocol | Potential omission, order error, execution mistake, explanation | LSV and other error-specific corpora |
| L6 (later) | Live monitoring/intervention | Causal video stream + protocol state | Timely provisional events, warnings and guidance | New prefix/latency evaluation and distillation |

**Primary RQ1.** How accurately can pretrained and laboratory-adapted VLMs recognize and temporally localize laboratory steps and atomic operations from original RGB footage?

**Primary RQ2.** Does FineBio video-to-structured-output supervised fine-tuning improve fine-grained, hierarchical recognition beyond an otherwise matched pretrained model?

**Primary RQ3.** Can recognized events reconstruct a faithful, evidence-linked procedure history and automatically generated experiment log, without substituting the *expected* protocol for what was *observed*?

**Diagnostic RQ4.** Where do models fail: short/overlapping actions, hand/object roles, object scale, boundaries, long-horizon context, prompt-induced expectation bias, or unsupported completion claims? Which *minimal* intervention improves those failures?

Later research questions include cross-lab generalization, mistake identification, streaming memory, and teacher-student causal distillation. Their priority depends on RQ1-RQ4 results.

### What counts as a contribution?

A working upload-to-log VLM application is a useful SteMy deliverable, but it is not necessarily a novel research method. Plausible publishable questions include fine-grained operation grounding, hierarchical consistency, faithful logging, cross-protocol transfer, or an evidence-verification intervention. **Novelty must be checked against prior work and demonstrated through controlled experiments**, not inferred from adding a new wrapper.

## 2. Why this decision follows from the literature

### 2.1 FineBio supports the desired hierarchy, but its baseline architecture is not compulsory

FineBio (Yagi et al., IJCV 2025 [R1], official repository [R2]) was explicitly designed around `protocol -> steps -> atomic operations`. Its 226 trials (32 participants, 14.5 hours) include 3.5K step and ~50K atomic-operation annotations, and object boxes/states. It distinguishes constrained step order from more flexible operation ordering, which closely matches SteMy's long-term state tracking problem.

The released benchmarks use specialized models and precomputed I3D features. Their use in the original paper is *not* a requirement to use I3D in a new model. For a VLM, FineBio's original videos and annotations are valuable training/evaluation pairs. Exact step/category mappings and video-to-label synchronization must be verified against the downloaded release before generation.

**Limitation:** FineBio primarily consists of mock, mostly correct procedures under relatively standardized conditions; high accuracy there does not prove error detection or deployment transfer. The data-access agreement currently limits use to non-commercial research/development; treat video redistribution and future commercial use as separate permission questions [R2].

### 2.2 Laboratory-adapted VLMs exist and should be reproduced before building new architectures

LabOS's public `LabOS-VLM-7B` is a PEFT/LoRA adapter for Qwen2.5-VL-7B-Instruct, trained on FineBio + JoVE laboratory supervision [R3]. It handles protocol monitoring, step identification, spatial grounding, and related video-language tasks. Its card documents the base model, LoRA setup, and evaluation runner against LabSuperVision (LSV) [R4].

**Implication:** Compare the base Qwen2.5-VL-7B with the LabOS adapter using matched examples and prompts. Because LabOS used FineBio for training, FineBio evaluation of LabOS is a **seen-domain/reference** comparison, not a proof of independent generalization.

LSV provides 255 step-identification examples, 512 monitoring-advancement examples, and 246 pipette error examples [R4]. The first two are relevant to protocol understanding; mistake labels are optional later. LSV does not have identical dense event supervision to FineBio, so do not simply pool their metrics.

### 2.3 Laboratory scientific-video reasoning is not solved by high headline scores

ExpVid (ICLR 2026 [R5]) evaluates scientific-video models at fine-grained perception, procedural understanding, and scientific reasoning levels. It reports challenges in distinguishing fine manipulations, tracking state changes, and linking experimental evidence to outcomes. This supports studying **factual reconstruction**, not just fluent procedural summaries.

HoloAssist (ICCV 2023 [R6]) studies interactive instructional assistance and later error/intervention tasks. It is a relevant product-direction reference, but its instructional and error annotation format is not a direct substitute for FineBio's dense laboratory-step labels.

The proteomics multimodal-agent study [R7] shows that automatic lab records and mistake identification are feasible, while reporting imperfect mistake precision/recall. Its task metrics do not establish FineBio atomic-operation mAP or exact step-boundary quality. AXG-Reasoner (CVPR 2026 [R8]) identifies how sparse spatial-temporal cues can defeat VLM-based error understanding; it motivates **conditional** targeted evidence reinspection, not building an action graph from day one.

### 2.4 Other video models and prior work are alternatives, not mandatory components

Qwen3-VL-8B [R9] is a useful stronger, general-purpose video model with timestamp-aware capabilities. A modern video model may outperform a domain-adapted earlier backbone, or it may fail on domain-specific manipulation. Only a matched experiment resolves that.

FACT [R10], ActionFormer [R11], and the FineBio baseline [R2] remain useful *quantitative task references*. However, their video-feature interfaces and output taxonomies differ from an open-text VLM. Compare only after canonical output mapping and the same split/metric definitions.

ProTAS [R12], PREGO [R13], VideoChat-Online [R14], and online/offline teacher-student work [R15] establish relevant future options for temporal structure, error detection, streaming memory, and causal optimization. They do **not** require imposing online constraints before offline performance is established.

## 3. Inventory and completed work (preserve rather than retrain)

| Workstream | Status as of decision | Recorded outcome | Interpretation and action |
| --- | --- | --- | --- |
| FineBio object detection, YOLO26s | Completed validation run | Existing roadmap records 183 val images, 35 classes, box mAP50 0.732, mAP50:95 0.532 | Spatial detector baseline; not sufficient for procedural reasoning; archive |
| FACT step segmentation | Trained 60 epochs; validation | Prior run records best epoch 58, validation F1@50 92.15%, foreground accuracy 93.12% | Offline step-segmentation reference on I3D features; validate checkpoint/evaluation provenance before final reporting |
| ActionFormer multi-head atomic operation | Trained 85 epochs; validation | Verb avg temporal mAP 57.12%; complete-operation avg mAP@tIoU .3-.7 36.30% | Offline reference; only final checkpoint was evaluated in recorded notebook; not comparable to published test numbers as if the split were identical |
| Temporal CNN verb baseline | Two-epoch smoke and separate full-training preparation | Smoke-test 3-video val framewise AP ~20.55% | Smoke result does **not** equal temporal detection mAP; do not prioritize |
| YOLOE/open-vocabulary probe | Exploratory | Result completeness not established in this decision | Only revisit on diagnosed unseen-object failures |

**Evidence quality:** These project metrics are previously recorded *experiment outputs*, not independently regenerated here. Link final lab reports to actual configs, exact model snapshots, evaluation scripts, run logs, and split manifests. Do not claim held-out test performance unless run and documented. Avoid uncontrolled additional GPU runs merely to slightly improve these offline I3D metrics.

**Course constraint:** The course requires own-model training; existing trained YOLO, FACT, and ActionFormer experiments provide trained-model work. VLM fine-tuning is the next proposed learned component, not merely a frozen-model prompt demo. Confirm any course-specific rubric separately.

## 4. Chosen architecture: one primary VLM, structured evidence interfaces

The logical architecture does **not** imply four separate neural networks.

```text
Original RGB video(s) + timestamps                     Optional protocol text
                 |                                              |
     Video decoding / sampled windows                 Readable step definitions
                 |                                              |
                 v                                              |
       [ONE video-language model] <----- optionally conditioned on protocol
                 |
        Structured observations
          - step intervals
          - atomic operations (potentially overlapping, two hands)
          - entities/objects where visible
          - evidence timestamps, uncertainty
                 |
           Timeline reconciliation
     (merge adjacent windows; deduplicate; preserve conflicts)
                 |
       Protocol/execution interpretation
        - observed steps and operations
        - expected-but-unobserved (NOT "omitted" by default)
        - progress and uncertainty
                 |
       Evidence-linked experiment log
       (JSON + timeline + readable notes)
```

### Stage A. Raw-video ingestion and dataset conversion

**Inputs:** Original FPV RGB .mp4 (and optional TPV), full-length or time-windowed; annotation manifests.  
**Outputs:** `VideoRecord` with absolute-relative seconds, fps/duration, view, split, protocols, annotation coverage, and selected video windows.

- Decode video with timestamp synchronization; preserve original video ID; do not make step/operation timestamps from guessed frame rates.
- For model inference, start with short/medium video windows (e.g., 8-32 s, adjusted to GPU/video-token budget), timestamped and overlapping at boundaries. A later hierarchical mode may summarize full clips with a second pass.
- Retain full-resolution source videos. Benchmark a few frame rates/resolutions; short pipette manipulation may be invisible in sparse 1-FPS sampling.
- If using TPV views, ensure all synchronized viewpoints of the *same trial* remain within one split, and evaluate viewpoints explicitly.
- Use the external 2-TB research disk as bulk video storage. Google Drive may hold manifests and compact artifacts; Colab's scratch storage is ephemeral. Avoid uploading all raw videos merely to run a smoke test.
- Dataset and model licenses must be reviewed before committing files or reusing outputs commercially.

### Stage B. VLM inference for step and atomic-operation observations

**Inputs:** RGB video window; optional context (video ID, time range, protocol text depending on experiment).  
**Outputs:** One or more temporally localized **observations** in a canonical JSON format.

We begin with *one model* with two requested granularities:
1. Coarse steps: `start_s`, `end_s`, step label/description, evidence span.
2. Fine operations: `start_s`, `end_s`, verb, acting hand, manipulated/affected object **category**, evidence span, uncertainty.

An event may be ongoing, partially visible, or unresolvable. Multiple hand operations can overlap in time. A model's utterance is a hypothesis until matched to video evidence. No separate YOLO/object tracker is necessary for initial inference.

Use a constrained JSON schema and validate parse success, temporal range, valid role vocabulary (when assessing closed-set FineBio), and evidence references. Record raw generation independently of parsed predictions. Include `unknown` rather than forcing an unsupported guessed class.

**Critical design choice:** Compare `video-only` with `video + reference protocol`, not an absolute ban on protocol context. The protocol can help disambiguate steps, but it can also encourage hallucinating expected actions. A protocol-swap or deliberately incomplete-protocol diagnostic tests this expectation bias.

### Stage C. Timeline and hierarchical protocol reconstruction

**Inputs:** Model-produced step and operation observations; optionally protocol definitions.  
**Outputs:** One coherent execution timeline with step->operation links, source timestamps, conflicts, and observed/inferred/unresolved status.

Initial implementation can be ordinary Python plus optional VLM postprocessing:
- Merge duplicate predictions from overlapping windows while retaining both source intervals and model confidences.
- Align fine operations with candidate steps by interval overlap and permissible protocol structure, but preserve ambiguous matches.
- Keep an **observation ledger** separate from the **protocol expectation ledger**. A protocol action does not become observed just because it is prescribed.
- `not_observed` does not imply `confirmed_omission`, particularly under occlusion or missing footage.
- Preserve a source citation for every log entry (time span, raw model output, source video).
- Never promote assumptions about reagent identity, exact volume, or physical success to verified experiment results.

For the initial corpus, the seven FineBio protocol IDs may be represented with manually checked readable step definitions. A full protocol-parser or learned task graph is *not required* before step/action recognition works.

### Stage D. Experiment log and user-facing summary

**Inputs:** Reconciled event timeline, protocol metadata, optional user/instrument values.  
**Outputs:** Machine-readable event log and readable experimental notes, with each factual action backed by a cited time interval.

The first prototype should support:
- Ordered observed steps and actions, including concurrent left/right hand operations.
- Estimated start/end timestamps and uncertainty annotations.
- Observed/expected/unresolved distinction.
- Configurable summary verbosity and a way to navigate back to evidence.
- Fields for externally confirmed quantities, outcomes, sample IDs, and user corrections, rather than hallucinating them from visual cues.

**Acceptance:** A scientist can upload a recorded video and inspect or correct a plausible execution history. We do not need mistake alerts or live-camera assistance for this initial deliverable.

### Conditional alternative: more passes or specialist components

First compare the **one-pass** architecture to a simple **hierarchical windowed** approach. Only add targeted frame reinspection, high-resolution crops, external object detection/tracking, separate temporal models, or state-memory modules if a failure analysis supports the added compute.

**Alternative single-network design:** Fine-tune one VLM end-to-end for serialized structured step/operation output. A separate state/logging layer is still necessary for stable provenance and user corrections, but it does not need a neural network.

## 5. FineBio conversion: concrete dataset contract

### 5.1 Canonical source split and classes

- Preserve official participant-disjoint: 161 train / 30 validation / 35 held-out test videos [R2]. Test remains untouched until all prompting, model, and training choices are fixed.
- FineBio step segmentation includes 32 foreground steps plus background in the official mapping (verify release-specific mapping).
- Atomic-operation data uses 10 verb classes and a mapping of 244 defined operation combinations. Separate manipulated/affected category mappings and an acting `hand_label` are available in the original annotations; do not erase handedness merely because our prior ActionFormer config used `hands: []`.
- Atomic operations may overlap (especially across hands); do **not** coerce them into a single-label per-frame step segmentation format.
- The spatial object annotation subset is sparse relative to all video frames. Unannotated objects are not confirmed negatives.

### 5.2 Proposed manifest and event schema

Suggested repository-controlled metadata (no copyrighted videos):

```json
{
  "video_id": "P01_02_01",
  "split": "train",
  "participant_id": "P01",
  "protocol_id": "02",
  "view": "fpv",
  "video_uri": "/external-drive/FineBio/.../P01_02_01.mp4",
  "fps": null,
  "duration_s": null,
  "step_annotation_uri": "<verified source>",
  "operation_annotation_uri": "<verified source>"
}
```

`null` means "read and verify from the actual file", never silently fill with an assumed 30 FPS. Paths are examples; actual FineBio source locations and annotation keys must be verified before hardcoding.

Suggested output event:

```json
{
  "video_id": "P01_02_01",
  "event_type": "atomic_operation",
  "start_s": 12.4,
  "end_s": 13.8,
  "hand": "right",
  "verb": "insert",
  "manipulated_object": "blue_pipette",
  "affected_object": "micro_tube",
  "evidence": {"start_s": 12.1, "end_s": 14.0, "modality": "video"},
  "status": "observed",
  "raw_prediction_id": "example-only"
}
```

The example is **illustrative**, not an extracted FineBio annotation. Store raw text generation, model/checkpoint ID, source prompt, decoding settings, and time coordinate mapping separately.

### 5.3 Data construction for supervised fine-tuning

Create examples from **every training recording**, not only a handpicked subset. Several compatible formats can be generated from the same verified annotations:

| Example type | Video input | Text target | Benefit / cost |
| --- | --- | --- | --- |
| Step-window | Short clip centered on a step, with negative/boundary contexts | One/multiple steps with original-video timestamps | Simple supervision; underrepresents multi-minute context |
| Atomic-window | Short clip around one/multiple possibly overlapping operations | List of operation intervals, hands, object roles | Retains temporal overlaps and detailed motion; token-heavy |
| Multi-level window | Window containing portions of steps and operations | Hierarchical steps + associated operations | Direct SteMy target; longer JSON and difficult consistency |
| Recording-level (conditional) | Full/subsampled video or chunk summaries | Global ordered procedure reconstruction | Better long-horizon context; costly and context-limited |

**Recommendation:** Build the manifest and target formatter once; start with step-window and atomic-window diagnostics, then use multi-level outputs for SFT. Mix positive/background windows and step transitions. Preserve clip-to-global time offsets; balance rare classes and short actions without duplicating evaluation examples into training. Handle windows crossing boundaries by clipping intervals *for the input* while storing original global labels and explicit visibility/completeness flags.

A written protocol is an optional input channel, not a target for the model to reproduce verbatim. Do not make the training output simply the canonical protocol; ground targets in annotations representing what occurred.

### 5.4 Quality-control tests before training

- Complete train/val/test video ID inventory, participant disjointness, and view grouping.
- Video path, codec/fps/duration readability and annotation times within video.
- Random frame+annotation overlays and timeline plots for at least two protocols and overlapping hand operations.
- Correct step and atomic category mappings, background, simultaneous actions and absent-role conventions.
- Clip boundary offsets, global timestamps, negatives and masks.
- No GT transcripts/labels/target histories included as inference input by accident.
- Save converter version, manifest checksum, split IDs, source dataset release/version, and test cases.

## 6. Model candidates and why

| Model | Role | Why include | Caveats |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B-Instruct [R16] | Matched general baseline | Same backbone as LabOS adapter; isolates laboratory specialization | Earlier general VLM; may miss short details |
| LabOS-VLM-7B adapter [R3] | Domain-adapted reference | Existing training on FineBio+JoVE and protocol monitoring; can be reproduced without new training | FineBio may overlap training; license CC BY-NC 4.0; do not claim independent generalization |
| Qwen3-VL-8B-Instruct [R9] | Strong newer general open-model candidate | Video/time understanding and wider general pretraining | Larger or more demanding runtime; published claims not a guarantee on FineBio |
| Optional hosted high-capability video model | Upper-bound/reference | May quickly reveal whether open 7B-8B models are the bottleneck | API and video/token costs, privacy, reproducibility, uncertain training overlap |

**First comparison:** base Qwen2.5-VL-7B vs LabOS adapter on **same examples, sampling, target schema and prompts**, plus Qwen3-VL-8B if feasible. Do not evaluate dozens of models before establishing useful metrics.

**Prompt controls:** plain video-only observation; video+protocol; same video with alternative/incorrect protocol as a diagnostic for expectation-driven hallucination. Avoid requiring protocol-blind operation in the final product if empirical evidence shows that protocol conditioning helps without increasing fabricated actions.

**Training choice:** Once baselines and parsing work, fine-tune **one** open VLM with LoRA/PEFT on FineBio training examples. Reuse a compatible video processor; do not assume LabOS's model-specific prompt format transfers unchanged to Qwen3-VL. Start with frozen or partially frozen vision tower where memory demands, use low-resolution/short-window data for smoke tests, then progressively increase context and frame resolution only when justified by validation errors.

**Training safety:** Persistent `latest` and `best` checkpoints, optimizer/scheduler state, mixed-precision compatibility, full resume, config snapshots, data fingerprints, dependency versions, deterministic run IDs. Avoid expensive 85-checkpoint accumulation; retain periodic milestones and best/last after validation.

**Training criterion:** Optimizing token cross-entropy alone may produce well-formatted but poorly grounded event intervals. Evaluate recognition and temporal localization on validation every run; possibly add targeted supervision or constrained decoding only after observing errors.

## 7. Evaluation design and ablations

### 7.1 Primary metrics

| Task | Preferred evaluation | Interpretation / cautions |
| --- | --- | --- |
| Step recognition/segmentation | Accuracy over valid labeled frames, edit score, segment F1@10/25/50/75 | Use consistent timestamp-to-frame projection; background policy must match FACT/FineBio |
| Atomic-operation detection | Temporal mAP at tIoU 0.3:0.7, verb/hand/roles, complete-operation mAP where mapped | Handle overlaps and unknown/open-text outputs explicitly; complete-operation labels require valid mapping |
| Hierarchical understanding | Step order, operation-to-step association, coverage, missing/extra observed claims | Separate whether a model recognized video events versus repeated protocol expectations |
| Logging | Event-level factual precision/recall, unsupported assertions, timestamp and entity accuracy, human audit | Scientific quantities/outcomes require additional evidence; fluent prose is not evidence |
| Resource cost (record, not early optimize) | Video input minutes, frames, GPU-hours, wall time, API token/cost | Use to choose practical systems, not an initial latency gate |

Metrics should be reported **per recording, participant and protocol**, plus micro/macro aggregation and error categories. Never compare a 3-video smoke mAP against a 30-video validation mAP, or mix framewise AP with temporal detection mAP.

### 7.2 Minimal controlled matrix

| ID | Experiment | Data | Question / decision |
| --- | --- | --- | --- |
| B0 | Preserve FACT and ActionFormer results | Prior I3D FineBio results | Offline specialized baselines for context, not directly matched raw RGB architectures |
| V0 | General pretrained VLM, video only | FineBio val diagnostic subset, then full val | Can it recover observed steps/actions? |
| V1 | Same model, video + protocol | Same clips | Does protocol conditioning help or cause expected-action hallucinations? |
| V2 | Base Qwen2.5-VL vs LabOS adapter | Matched clips | What does lab-specific adaptation contribute? |
| V3 | Qwen3-VL-8B | Matched clips | Does newer general-purpose pretraining outperform adaptation? |
| F1 | FineBio LoRA/SFT using full 161 train videos | 161/30 official split | Does supervised grounding improve step/action/localization metrics? |
| H1 | Window-level predictions -> full recording hierarchy/log | Full validation recordings | Can we reconstruct a coherent executed procedure? |
| H2 (conditional) | Hierarchical or targeted reinspection | Failure clips | Does extra evidence reduce unsupported/missed actions at reasonable cost? |
| X1 (later) | LSV step/advancement + independent lab videos | External | Does recognition transfer outside FineBio? |
| X2 (later) | Error recognition datasets | LSV pipette error, HoloAssist, CaptainCook4D etc. | Dedicated error learning only after primary task works |
| S1 (later) | Streaming adaptation / distillation | Sequential prefixes | Preserve offline accuracy under future-context restrictions |

Evaluation splits must remain fixed across prompt and model comparisons. For systematic manual audit, select an annotated, *predeclared* stratified validation subset (e.g., different protocols, action lengths and hands), and keep it unchanged across methods.

### 7.3 Expectation-bias and evidential controls

- **Compare against actual labels**, not against a normative list of expected steps.
- Track `observed`, `inferred`, `unobserved`, and `unknown/unverifiable` separately. An absent annotation or camera-occluded action is not automatically a verified omission.
- Prompt-swap check: vary the reference protocol while holding the video fixed, and measure how often the claimed *visible* event list changes to match the new expectations.
- Evaluate action recall and fabricated-event rate, including transitions and near-background periods.
- If using a verifier, present independent visual evidence and neutral questions, not merely the first model's answer as a premise.
- Distinguish genuine video evidence from inferred outcomes: do not auto-record volumes, assay success, or reagent identities unless camera/instrument/user evidence supports them.

### 7.4 Fine-tuning evaluation hygiene

Choose prompts, clip lengths, frame sampling and hyperparameters using **training and validation only**. Finalize model selection and output parsing before touching the 35-video test split. Maintain a table with exact dataset versions and code hash so later numbers are reproducible.

**Important comparison limitation:** LabOS training includes FineBio; per-split provenance for that adapter may be unavailable from public documentation. Its FineBio result cannot be claimed as held-out participant generalization under our own split. Prefer independent LSV or collected lab clips for such a claim, while separately verifying whether those too overlap its pretraining.

## 8. Complementary datasets, in order of priority

| Source | Immediate/later | Annotation and intended role | Scientific limitation |
| --- | --- | --- | --- |
| **FineBio** [R1,R2] | **Now, full 161/30/35** | Dense laboratory steps and atomic operations; optional sparse boxes | Standardized mock experiments; mostly correct procedures |
| **LabSuperVision (LSV)** [R4] | **Next external laboratory evaluation** | Step identification (255), advancement (512), pipette errors (246; later) | Different benchmark tasks/output definitions; non-commercial license; possible LabOS training overlap |
| **ExpVid** [R5] | Additional diagnostic | Scientific-video perception, procedural and outcome reasoning questions | Not dense FineBio-style temporal interval labels |
| **LabProc / Tacit** [R17] | Conditional external assessment | Large lab-procedure benchmark; visual/procedural tasks and video representations | As of decision, a NeurIPS 2026 submission/preprint; evaluate annotation reliability and video availability |
| **ProBio** [R18] | Audit before use | Possible additional protocol/hand-object supervision | Do not assume compatible temporal label ontology/splits |
| **ChemEq25** | Conditional, perception-specific | Equipment variation if detector/open-vocab failure is diagnosed | Equipment detection does not necessarily improve step recognition |
| **HoloAssist** [R6] | Later assistance and mistake tasks | Interactive guidance, mistakes, interventions | Not a direct dense wet-lab step benchmark |
| **EgoPER, CaptainCook4D** [R8,R13,R19] | Later mistake/procedural generalization | Incorrect sequence, errors and procedural reasoning | Cooking/assembly domain mismatch |
| **EPIC-KITCHENS, Ego4D** [R20,R21] | Only if general action representation is the bottleneck | Large egocentric action video pretraining / transfer | Not directly aligned to laboratory-specific semantic labels |
| **Small independent SteMy recordings** | Acquire when feasible | Unseen equipment, camera and real protocol evaluation | Requires permission, annotation and privacy controls |

Do **not** naively concatenate heterogeneous datasets into one closed-set classifier. Map labels to a documented ontology; keep dataset-specific supervision/masks, source provenance and separate validation. Check all redistribution, training, and commercial-use permissions.

## 9. Milestones, deliverables and stop/go criteria

| Phase | Action | Deliverable | Gate before advancing |
| --- | --- | --- | --- |
| **P0: Dataset audit and schema** | Inspect original FineBio video+annotations, verify splits/time/hand overlaps | Versioned manifest; sample aligned timelines; JSON schema; unit tests | Video labels and timestamps match observed frames |
| **P1: VLM baseline** | Run 2-3 models on predeclared validation subset with video-only and protocol-conditioned prompts | Parsed event predictions, run logs, costs, error examples | Valid structured output and first quantitative results; no leakage |
| **P2: Full validation + model choice** | Run manageable best candidate(s) across full 30-video validation set | Step/atomic/hierarchical metrics by video/protocol/hand | Identify dominant failure; choose practical SFT candidate |
| **P3: FineBio LoRA/SFT** | Convert **all 161** train videos into safe window/hierarchical examples, train and resume | Trained adapter and config; val metrics versus same-model pretrained | Measurable improvement or informative negative result |
| **P4: Offline reconstruction demo** | Convert outputs to complete timeline and experiment log | Video upload -> grounded JSON + human-readable notes + evidence navigation | Human-audited actions match footage; missing evidence stays uncertain |
| **P5: One targeted improvement** | Choose only after error analysis: crops, higher FPS, verification, state memory, etc. | Controlled ablation and computational cost analysis | Improvement on predefined failures without unacceptable regressions |
| **P6: External laboratory evaluation** | LSV step/advancement and independent clips | Generalization report and failure taxonomy | Report limitations and any training overlap |
| **P7: Later extensions** | Dedicated mistake labels, causal streaming, distillation | Separate decision record and benchmarks | Triggered by product need and offline evidence |

### Immediate actionable checklist

- [ ] Record current FineBio release hashes and the exact FPV video locations on the external disk; verify all official recording IDs and annotation mappings.
- [ ] Build and unit-test a **single** converter: videos + step/action labels -> manifest + timestamped VLM supervision/evaluation targets. Do not create duplicate per-model converters.
- [ ] Inspect three varied recordings with synchronized step and left/right operation timelines, sample frames and annotation dictionaries.
- [ ] Define a closed-set evaluation parser that maps VLM descriptions to FineBio labels **without silently forcing unmapped words into a nearby class**; report coverage/invalid outputs.
- [ ] Run Qwen2.5-VL-7B and LabOS-VLM-7B on the same small fixed validation sample; if resources permit add Qwen3-VL-8B.
- [ ] Evaluate video-only versus protocol-conditioned predictions; note whether expected steps were reported without visual evidence.
- [ ] Expand strongest models to all 30 validation recordings, then fine-tune one candidate on **all 161 training videos**.
- [ ] Implement a timeline/report preview (step intervals, atomic intervals, source timestamps and uncertainty); later adapt it to SteMy's logging interface.

### Proposed code organization (create as needed; not claims that paths exist)

```text
docs/
  decisions/                       # active and superseded decision records
data/                               # manifests, format docs, no restricted video
configs/                            # dataset/model/prompt/training config
src/labcv/
  datasets/finebio_video.py          # source-aware loader/converter
  vlm/                               # processor, inference and SFT adapters
  formats/                           # event schema, parsing/validation
  evaluation/                        # step/atomic and evidence metrics
  protocol/                          # optional alignment, history and logging
scripts/                             # generate manifests, run, evaluate
experiments/                         # small configs and score summaries
tests/                               # split/time/schema/overlap checks
```

**Artifact contract:** Always save seed, split manifest hash, prompts, video sampling policy, source dataset revision, model/base/adapter identifiers, code commit, run config, machine/GPU, all raw predictions and parsed outputs. Write best/last checkpoints and implement reliable resume. Keep copyrighted data and large checkpoints off public Git.

## 10. Risks and methodological qualifications

| Risk | Why it changes conclusions | Response |
| --- | --- | --- |
| Protocol-conditioned hallucination | Expected steps may be reported without video evidence | Direct-observation ablation, prompt swaps, evidence citations, unsupported-claim audit |
| FineBio seen-domain contamination | LabOS adapter used FineBio; benchmark splits may not be independently held out | Report as seen-domain; use independent external data for transfer claims |
| Sparse sampling misses brief operations | 1-2 fps can skip pipette gestures | Test frame rates and targeted high-res windows; measure short-event recall |
| Long-video token/memory limits | Full recording may exceed VLM effective context | Timestamped overlapping chunks, hierarchical reconciliation and boundary checks |
| Generic vocabulary vs 244 FineBio operations | Open-text answers may be valid but unscorable under ontology | Explicit mapping, unmapped bucket and separate open-ended analysis |
| Step/action supervision is hierarchical | One step spans multiple operations, simultaneous hands | Multilabel event list; no one-label-per-timestep coercion for operations |
| Correct-order data may hide shortcuts | Model learns protocol order rather than vision | Video-only baseline, protocol swap, transition/ambiguous clips |
| Text fluency masks factual mistakes | Reports sound plausible despite wrong actions | Event precision, evidence timestamps and manual review |
| Extra data introduces ontology and licensing issues | Worse transfer or prohibited reuse | Dataset-specific evaluations, verified contracts and label masks |
| Offline accuracy != streaming utility | Future frames may resolve past ambiguity | Preserve offline product, plan causal adaptation separately |
| Training cost | Long videos and VLM LoRA can exhaust Colab GPU | Smoke tests, short windows, gradient accumulation/quantization where supported, checkpoint/resume and explicit budget gates |

## 11. How this relates to eventual SteMy deployment

**Near-term completed functionality:** User uploads video; SteMy produces a reviewable executed-step/action timeline, links each assertion to footage, and helps populate lab notes. This is a substantive independent product capability.

**Later mistake identification:** Once action/step recognition is reliable, use LSV's pipette errors and other correctly labeled error corpora to test detection of deviations, omissions and order mistakes. Normative protocols can be introduced more heavily *after* maintaining the observed-vs-expected distinction. See PREGO [R13] and AXG-Reasoner [R8] for related methods, but avoid premature retraining.

**Later online inference:** The offline VLM may use future context and expensive rescoring. A causal streaming implementation must be separately evaluated. Candidate transitions include constrained prefix inference, cached video memory (VideoChat-Online [R14]), distillation or a small online student [R15]. Some events are inherently unresolvable until later evidence arrives. Do not promise equivalent online accuracy or latency by simply reducing clip size.

**Optional specialists:** YOLO26s, hand-object tracking or detectors enter only when evidence shows they improve recognition, identity grounding, or operation coverage beyond the VLM. Existing detector checkpoints remain useful.

## 12. Reference catalog (primary paper/code or official dataset/model cards)

The summaries above interpret these sources for SteMy; citations are to the original releases or official project pages. Verify version/license changes before publication or deployment.

**Primary laboratory/procedural work**

- **[R1]** Yagi et al. (2025), *FineBio: A Fine-Grained Video Dataset of Biological Experiments with Hierarchical Annotation*, IJCV. [Paper](https://doi.org/10.1007/s11263-025-02523-2).
- **[R2]** AIST, *FineBio* official code, annotations and benchmark protocols. [Repository](https://github.com/aistairc/FineBio). Dataset license agreement and split conventions.
- **[R3]** Cong Lab, *LabOS-VLM-7B* official model card and training details. [Hugging Face](https://huggingface.co/cong-lab/labos-vlm-7b).
- **[R4]** Cong Lab, *LabSuperVision (LSV)* official benchmark, prompts and evaluators. [Hugging Face](https://huggingface.co/datasets/cong-lab/lsv).
- **[R5]** Xu et al. (2026), *ExpVid: A Benchmark for Experiment Video Understanding & Reasoning*, ICLR. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html).
- **[R6]** Wang et al. (2023), *HoloAssist: an Egocentric Human Interaction Dataset for Interactive AI Assistants in the Real World*, ICCV. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html).
- **[R7]** *Multimodal artificial intelligence agents for capturing and sharing proteomics laboratory practice* (2025), Molecular Systems Biology. [Article](https://doi.org/10.1038/s44320-025-00179-1).
- **[R8]** Lee and Elhamifar (2026), *AXG-Reasoner: Error Detection and Explanation in Long Task Videos with Vision-Language Models*, CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lee_AXG-Reasoner_Error_Detection_and_Explanation_in_Long_Task_Videos_with_CVPR_2026_paper.html).

**Video-language, recognition and future streaming methods**

- **[R9]** Qwen, *Qwen3-VL-8B-Instruct* official model card. [Model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- **[R10]** Lu et al. (2024), *FACT* step-segmentation implementation. [Repository](https://github.com/ZijiaLewisLu/CVPR2024-FACT).
- **[R11]** Zhang et al. (2022), *ActionFormer: Localizing Moments of Actions with Transformers*, ECCV. [Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/7278_ECCV_2022_paper.php).
- **[R12]** Shen et al. (2024), *Progress-Aware Online Action Segmentation for Egocentric Procedural Task Videos*, CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html).
- **[R13]** Flaborea et al. (2024), *PREGO: Online Mistake Detection in PRocedural EGOcentric Videos*, CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html).
- **[R14]** Huang et al. (2025), *Online Video Understanding: OVBench and VideoChat-Online*, CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Online_Video_Understanding_OVBench_and_VideoChat-Online_CVPR_2025_paper.html).
- **[R15]** Patel et al. (2026), *Distilling Offline Action Detection Models into Real-Time Streaming Models*, WACV. [Paper](https://openaccess.thecvf.com/content/WACV2026/papers/Patel_Distilling_Offline_Action_Detection_Models_into_Real-Time_Streaming_Models_WACV_2026_paper.pdf). Demonstrates one route from an offline transformer teacher to a causal student; its efficiency results do not establish performance on SteMy or generative VLMs.
- **[R16]** Qwen, *Qwen2.5-VL-7B-Instruct* official base model card. [Model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).

**Complementary data and potential follow-on benchmarks**

- **[R17]** *LabProc and Tacit* dataset/model benchmark. [Dataset](https://huggingface.co/datasets/LabProc/labproc). NeurIPS 2026 Evaluations & Datasets track submission status per card as of this decision.
- **[R18]** *ProBio*: protocol-guided biological procedure video dataset. [Project](https://probio-dataset.github.io/). Audit released task definitions and licensing before use.
- **[R19]** *CaptainCook4D* procedural mistakes dataset. [Project](https://captaincook4d.github.io/captain-cook/).
- **[R20]** *EPIC-KITCHENS-100* egocentric action corpus. [Project](https://epic-kitchens.github.io/2020).
- **[R21]** *Ego4D* egocentric video benchmark. [Project](https://ego4d-data.org/).

---

### Decision review triggers

Revisit this roadmap only when (i) full FineBio VLM baseline results identify an unresolved structural limitation, (ii) an actual SteMy integration need requires a new data/output interface, (iii) external lab evaluation exposes an important domain gap, or (iv) the project transitions to dedicated mistake detection or live deployment. Until then, **prioritize accurate offline video-to-protocol understanding and evidence-linked logging** over additional architecture search.
