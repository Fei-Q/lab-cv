> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This historical decision is no longer an active implementation authority; its research analysis and past experiments remain preserved. The governing near-term implementation plan is **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Prior statements of ACTIVE/CURRENT status below are historical.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-11-13_SUPERSEDED_modular_temporal_roadmap.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-11-13_SUPERSEDED_modular_temporal_roadmap.md). Original status labels below are retained as historical context.

---

# [SUPERSEDED] Lab-CV: Modular Temporal and Object-Grounded Research Roadmap

**Status:** SUPERSEDED  
**Original creation date:** 2026-11-13 (confirmed by first Git commit, `3aa9956`)  
**Last revision:** 2026-11-14 (commit `ee0e743`)  
**Archived:** 2026-11-15  
**Superseded by:** [2026-11-15 [ACTIVE] Offline Video-to-VLM Protocol Understanding and Logging Roadmap](2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md)

> Historical decision record. The content below is preserved from `docs/PROJECT_SCOPE_AND_ROADMAP.md` without substantive edits. Its modular pipeline, FACT/ActionFormer/TriDet primary-experiment priority, and early real-time integration plan are no longer the active research roadmap. Existing baseline results remain valid within their own evaluation settings.

---

# Lab-CV: Project Scope and Research Roadmap

**Project:** COMS 4991-10 Deep Learning for Computer Vision; reusable computer-vision subsystem for SteMy  
**Updated:** 2026-11-13  
**Repository:** [Fei-Q/lab-cv](https://github.com/Fei-Q/lab-cv)  
**Status:** FineBio data acquired; YOLO26s object-detection baseline trained/evaluated; temporal understanding is the next critical path.

> **North star:** Infer what happens during a laboratory experiment, when it happens, which physical objects are involved, and how much evidence supports each inference. Use these observations to support automatic protocol tracking, evidence-linked experiment/results logging, and real-time assistance. Object detection is an enabling component, **not** the product or the primary scientific objective.

This document distinguishes **completed work**, **committed near-term experiments**, **conditional research extensions**, and **longer-term SteMy capabilities**. Model selections are working choices to be validated, not claims of state-of-the-art performance on FineBio.

## 1. Scope and research questions

### 1.1 What the system must understand

SteMy needs information at distinct but related levels:

| Level | Prediction / interpretation | Example | Evidence requirement |
| --- | --- | --- | --- |
| Object detection | Visible object categories and positions | Pipette, microtube, gloved hand | Image/frame |
| Object identity and interaction | Which instances persist and interact | Hand holds pipette; pipette approaches tube 12 | Frames, tracking/association, appearance and motion |
| Atomic-operation detection | Short actions with temporal boundaries and object roles | 15.2–16.1 s: insert pipette into microtube | Video evidence; possible overlapping operations |
| Step segmentation | Current coarse procedural phase | 12–25 s: transfer sample | Temporal video/context |
| Protocol-state inference | Which written instructions may be underway or completed | Sample transfer is a candidate active step | Observed events plus protocol constraints |
| Logging and assistance | Evidence-linked records, unresolved questions, verified outcomes | Candidate transfer logged; liquid volume unverified | Provenance and, when necessary, user/instrument confirmation |

**Crucial separation:** Detecting pipette movement does not establish that liquid was transferred, that the correct reagent or volume was used, or that a step succeeded. Observed evidence, model-inferred events, protocol expectations, and verified outcomes must remain separate.

FineBio supplies labels at different granularities: **step segmentation** (coarse temporal labels), **atomic operations** (verb + manipulated/affected object categories + intervals, potentially overlapping), and **spatial manipulated/affected-object relationships** on selected annotated frames. These are related tasks, not interchangeable ground truths. A predicted object category is not a tracked instance ID, and a category-level operation triplet is not a spatially grounded association with a particular physical tube.

### 1.2 Near-term course research

**Primary question (RQ1):** Does explicit object-grounded visual information improve fine-grained laboratory atomic-operation detection beyond strong video-only temporal models?

**Secondary question (RQ2):** Does learning or incorporating coarse protocol-step information improve atomic-operation detection, or vice versa?

**Additional diagnostic question (RQ3):** Under what detector/tracker errors, object sizes, operation categories, and temporal conditions do object representations help or hurt?

The core contribution should be **controlled comparisons of strong task-appropriate models and their integration**, with error analysis, rather than merely training a new object detector or combining off-the-shelf models without measurement.

The course deliverable should demonstrate:
1. Reproducible trained models, not only frozen-model inference or unmodified published metrics.
2. At least one strong **step-segmentation** model and one strong **atomic-operation detection** model, or an explicitly justified narrower scope.
3. A matched **video-only versus video + object** atomic-operation experiment.
4. Quantitative and qualitative error analysis, including the reliability and limitations of object roles.
5. A small timeline-based demonstration connecting detections, operations, and step estimates.

**Stretch, not assumed course deliverables:** Joint multitask training, sophisticated hand-object graph learning, causal real-time performance, generalization to novel protocols, and fully autonomous result logging.

### 1.3 Longer-term SteMy objectives

A continuously running system should maintain a belief over protocol progress, link actions to evidence, detect *possible* omissions or deviations without equating absent evidence with an error, and provide context-sensitive assistance. It must also retain an explicit abstention/confirmation path and distinguish offline retrospective analysis from causal online inference.

## 2. Current progress and decisions

### 2.1 Completed: FineBio object detection

A **YOLO26s** model was fine-tuned on FineBio FPV object-detection images using a COCO-to-YOLO conversion, with persistent runs under the user's Drive `FineBio/models/` location.

**Recorded notebook results** (40-epoch training run, best checkpoint; validation only):

| Metric | Result |
| --- | ---: |
| Validation images | 183 |
| Object categories | 35 |
| Box precision | 0.834 |
| Box recall | 0.699 |
| Box mAP@0.50 | 0.732 |
| Box mAP@0.50:0.95 | 0.532 |

Performance varies widely by category. Hands and large equipment are relatively reliable, whereas tiny pipette tips, some microtubes, and rare classes remain problematic. These results are **not held-out test performance**. Published FineBio paper results and these validation figures must not be compared as if the datasets and evaluation settings matched.

**Decision:** Preserve this model as the first closed-vocabulary perception baseline. **Do not continue extensive detector tuning now.** Revisit detector training only when downstream operation/interaction experiments reveal an actual bottleneck.

### 2.2 Active architectural decisions

- **Start with Option 1: modular, independently trainable pathways.** Use strong pretrained models and official training implementations, adapting them to FineBio rather than spending time building deliberately weak baselines.
- **Run step segmentation and atomic-operation detection as independent temporal tasks first.** Neither must wait for the other. They share data infrastructure but use distinct annotation/output formulations.
- **Start a small open-vocabulary detection benchmark immediately**, in parallel with temporal-data preparation. The first candidate is **YOLOE-26s**, not a replacement for YOLO26s by default.
- **Prefer pretrained visual representations and trainable temporal heads.** Reuse FineBio's precomputed I3D features for a low-friction reference; compare a modern encoder (V-JEPA 2.1 ViT-B) if extraction cost and temporal resolution are acceptable.
- **Use established task-specific temporal architectures first** (FACT for step segmentation; TriDet/OpenTAD for atomic operation localization; DualDETR is a conditional multi-label alternative).
- **Keep interface boundaries stable.** This enables later shared-encoder multitask experiments (Option 2) and protocol-aware state estimation (Option 3) without rewriting all components.
- **Keep offline and online claims distinct.** The initial models may use future context; a later streaming version must be causal and separately measured.
- **Save checkpoints and make all training resumable**, with reproducible configuration and split metadata.

## 3. Architecture: three options and the chosen progression

### 3.1 Option 1: Modular pipeline (current implementation target)

The spatial and video pathways use the **same source recording** but process complementary evidence. Detection is upstream of tracking and spatial relationship modeling. Video features preserve motion and appearance independently of bounding boxes. Both pathways may feed the temporal action model; the coarse step model may initially be independent.

```text
Recorded FPV video (+ stable timestamps)
   |
   +-- Spatial pathway ------------------------------+
   |   YOLO26s / YOLOE-26s --> tracks (optional)      |
   |   --> hand-object candidates / object features   |
   |                                                   |
   +-- Video pathway ---------------------------------+
       I3D / V-JEPA feature encoder                    |
          |                                            |
          +--> FACT --> coarse step intervals          |
          |                                            |
          +--> TriDet / DualDETR --> atomic operations <+
                         |    verb, manipulated/affected category,
                         |    start/end, confidence
                         v
       Temporal + spatial evidence association
                         |
               structured candidate events
                         |
                protocol-state tracker
                         |
       evidence-linked logs / assistance / abstention
```

The atomic model initially receives **video features only**. Later, explicitly align and fuse predicted object features to test RQ1. The event association layer should preserve multiple candidate tracks where assignments are uncertain.

Two integration designs are possible:

- **Late decision fusion:** Match separately predicted operations, step intervals, and object tracks by time, class compatibility, motion, and candidate contact. Easy to audit, but hard decisions can propagate errors.
- **Trainable feature fusion:** Provide aligned video features and structured object tokens/features to the atomic model *before* final predictions. Supports learning which spatial cues matter; requires matched training and ablations.

Use late fusion for an early system demonstration, but **feature fusion is the more interesting RQ1 experiment**. Neither approach alone proves a correct physical outcome.

### 3.2 Option 2: Shared temporal encoder, multitask heads (research extension)

Replace the independent temporal encoders with a shared or partially shared temporal representation and task-specific decoders:

```text
video features (+ optional object features)
                  |
       shared temporal encoder
             /           \
   step segmentation   atomic operations
       decoder          localization + verb/object heads
             \           /
          common temporal context
```

Possible implementations, ordered by complexity:

1. **Concatenate** video and aggregated object features, then share temporal layers. Cheap, but pooling may obscure which hand relates to which object.
2. **Object tokens + cross-attention:** Allow the video representation to attend to individual detected instances, including their classes, boxes, confidence and appearance.
3. **Hand-object graph features:** Represent potential contact/roles as learned relations before temporal fusion.

A conceptual objective is `L = λ_step L_step + λ_op L_operation + λ_rel L_relation`; relation supervision must be **masked on frames without appropriate annotations**. Coarse steps and subsecond overlapping operations need different output heads, temporal scales, and loss definitions. End-to-end shared training may cause negative transfer; compare against independent training before retaining it.

**Decision gate:** Attempt joint step/operation training only after independent models are functioning and there is time for a matched independent-versus-shared experiment. A complex all-in-one model is not the starting point.

### 3.3 Option 3: Protocol-aware hierarchical reasoning (SteMy extension)

Maintain a procedural belief state from the observed event sequence and written protocol. The context may help interpret ambiguous operations, but **expected actions must never be treated as observed facts**.

Implementation progression:

1. **Rules/partial-order state machine:** Explicit required/optional steps and candidate completion criteria, with unknown/uncertain states.
2. **HMM/HSMM or task graph:** Probabilistic step beliefs and transition/duration structure that can tolerate missed events, repetitions, and legitimate alternate paths.
3. **Protocol-conditioned VLM/LLM:** Interpret unfamiliar written protocols, resolve difficult cases, and generate explanations from evidence-linked event records. Never accept unsupported visual measurements or completion claims from model prose alone.

Maintain two separate quantities: an **evidence-driven operation prediction** and a **protocol-conditioned interpretation**. Avoid circular confidence reinforcement when predicted step context and predicted actions originate from the same video.

**Decision:** Demonstrate a small, auditable protocol-state tracker after reliable temporal outputs exist. A full bidirectional learned system is a longer-term research direction.

## 4. Model selection: strong components, limited search

The goal is to choose strong models that fit **FineBio's labels, data volume, video duration, subsecond events, Colab hardware, and future streaming requirements**. "Newer" or a higher score on a different dataset is insufficient evidence of superiority on FineBio.

| Task | Primary candidate | Comparison / fallback | Concrete selection criterion |
| --- | --- | --- | --- |
| Closed-vocabulary objects | **Existing YOLO26s** (completed) | Published FineBio DINO results as contextual reference | Measured class-wise FineBio AP; speed |
| Open-vocabulary objects | **YOLOE-26s** (text and visual prompting, zero-shot initially) | Grounding DINO / DINO-X only if needed | Shared-ontology AP, unseen equipment, small objects, latency |
| Dense object masks/tracks | **ByteTrack/BoT-SORT** on current detections for inexpensive baseline | **SAM 3.1** on selected clips | Identity stability, small/occluded objects, cost; no blanket assumption that SAM is better |
| Video embeddings | **I3D** provided by FineBio (reference) | **V-JEPA 2.1 ViT-B** pretrained (modern feature comparison); VideoMAE family optional | Operation accuracy versus extraction cost, temporal resolution and future-context use |
| Step segmentation | **FACT** (CVPR 2024) | Published FineBio MS-TCN++/ASFormer; progress-aware online methods later | Frame accuracy, edit score, segment F1, runtime |
| Atomic operations | **TriDet through OpenTAD** | **DualDETR** for overlapping multi-label intervals; FineBio ActionFormer as reference/fallback | Temporal mAP, short-event and overlapping-event performance, adaptation difficulty |
| Hand-object roles | Predicted detection/track features + **trainable relation representation** | Separate learned hand-object model or SAM masks if justified | Correct manipulated/affected associations, not just object AP |
| Protocol inference | Explicit state machine with uncertainty | HMM/HSMM/task graph; conditional VLM interpretation | False step advances, ambiguity handling, evidence traceability |

### 4.1 Open-vocabulary benchmark: what to test

Benchmark YOLOE-26s **zero-shot first**, keeping the trained YOLO26s frozen.

- Run a representative subset of FineBio *validation* FPV images, including dense racks, tubes, pipette tips, occlusions, and multiple hands.
- Compare **text prompts**, then selected **visual prompts** for specialized apparatus. Record prompt wording, confidence thresholds, checkpoint versions, and inference latency.
- Map predictions into a **shared ontology** before computing comparable per-class AP. Generic `micropipette` and FineBio's color-specific pipettes are not automatically identical labels.
- Assess promptable generalization separately from closed-vocabulary FineBio performance.
- Do not immediately fine-tune an open-vocabulary checkpoint: some simple fine-tuning paths replace its promptable head with fixed classes. Preserve an original promptable checkpoint for deployment experiments.
- Keep SAM 3.1 as a **targeted video segmentation/tracking experiment** after identifying track or localization failures, not a mandatory component of the initial pipeline.

**Exit criterion:** Small, reproducible YOLO26s versus YOLOE-26s comparison with matched labels, per-class failures, and timing. Then stop unless there is a demonstrated downstream need.

### 4.2 Step segmentation: FACT

Train FACT on FineBio step labels and pretrained video features, using the official custom-dataset interface. Prepare `features/*.npy`, per-temporal-position `groundTruth/*.txt`, `mapping.txt`, and participant-disjoint `splits/*.bundle`, with a documented feature-index-to-time conversion.

A step-segmentation output assigns coarse labels across a recording; it **does not** by itself prove step completion or successful execution. FineBio step segmentation is easier under correct-order trials than real-world deviation monitoring.

If FACT cannot be adapted in the available environment in a reasonable effort, use the official FineBio MS-TCN++ implementation or another established step-segmentation architecture. Do **not** spend the project schedule implementing a weak custom GRU merely as an end model. Short smoke tests for validating tensor shapes and annotations are acceptable.

### 4.3 Atomic operations: TriDet/OpenTAD

Prepare continuous-video features and FineBio operation interval labels. Extend an OpenTAD temporal detector with outputs compatible with **verb, manipulated-object category, affected-object category, and temporal boundaries**. Do not assume an off-the-shelf generic action-class detector already provides FineBio's triplet outputs.

Two possible formulations:

- **Factorized heads (preferred):** Predict verb, manipulated category, and affected category with distinct losses while localizing event intervals. Supports analysis of constituent errors and some composition across categories.
- **Complete-combination labels:** Treat each observed verb–manipulated–affected combination as a class. Simpler for a conventional detector, but creates sparse classes and is less compositional.

FineBio contains simultaneous hand-centric operations. Handle overlapping intervals explicitly, and document whether the architecture supports multiple events at the same time. If TriDet struggles with these cases or the implementation cost is disproportionate, investigate DualDETR or reuse FineBio's adapted ActionFormer as a defensible comparison.

### 4.4 Video features and computation

Reuse I3D features initially **to train strong temporal heads without repeatedly processing raw video**. A strong localization architecture trained on cached features is not a weak experiment.

Compare V-JEPA 2.1 ViT-B on a manageable subset before committing to full feature extraction. Keep the model frozen at first, cache outputs, and measure GPU memory and extraction throughput. The temporal feature rate/receptive field must be sufficient for subsecond laboratory operations.

Avoid treating the video backbone and temporal detector as one indivisible selection: when comparing temporal architectures, **hold the features fixed**; when comparing backbones, **hold the temporal head/evaluation protocol fixed**.

## 5. Data strategy, alignment, and external validation

### 5.1 Primary dataset: FineBio

FineBio is the primary training and evaluation source for this course project because it provides complementary object, relation, atomic-operation, and step labels on laboratory videos.

Local working arrangement:

- Original archives: **2 TB external research drive** (authoritative bulk copy).
- Annotations and smaller artifacts: connected Google Drive, including `FineBio/annotations/`.
- Colab: temporary local caches for active training and extraction; do not assume runtime disk persists.
- Checkpoints: persistent `FineBio/models/` on Drive; version configs and metrics in Git.

Relevant material includes FPV continuous videos, action/step annotations, object-detection images/COCO labels, and precomputed I3D features. TPV may be evaluated later as camera-domain transfer; it is not required to train the first FPV temporal model.

**Before training a temporal model:**
1. Choose two or three representative FPV recordings and identify each recording's matching step and atomic-operation files.
2. Plot their step intervals, potentially overlapping left/right-hand atomic operations, and sampled frames on a **common seconds-based timeline**.
3. Verify durations, class vocabulary, no-action/background periods, annotation overlaps and missing labels.
4. Determine feature sampling rate, receptive window, and timestamp convention for each extractor. **Do not concatenate step and atomic I3D arrays by position without aligning physical time.**
5. Preserve the original participant/session train/validation/test partitions and prevent synchronized-view or nearby-frame leakage.
6. Version a manifest of recording IDs, paths, split assignment, fps, feature timestamps, label coverage, and annotation versions.
7. For relation supervision, distinguish **unannotated** from **true negative**. Sparse object frames must not be interpreted as dense ground truth.

The ground-truth-box "oracle" is possible only on supported annotated frames/instances; its scope and target leakage risks must be documented.

### 5.2 Other datasets

| Source | Possible use | Decision |
| --- | --- | --- |
| **ProBio** | Protocol-guided/hand-object transfer and independent procedure evaluation | Investigate after FineBio temporal models; audit exact labels and licensing |
| **ChemEq25** | Equipment/scene-domain generalization for perception | Evaluate only if unfamiliar apparatus is a bottleneck |
| Other chemistry/lab equipment data | Class coverage for an identified failure | Optional |
| Small external recordings | SteMy-like demonstration, temporal/domain stress test | Valuable if permissions and labels exist |

**Do not simply merge datasets.** Label ontologies, camera views, missing annotations, protocol semantics, and legal terms differ. Define equivalent/broader/narrower/unmapped mappings and report per-domain performance. Never assume improved cross-dataset detector AP implies better protocol tracking.

Do not commit restricted FineBio videos/images or redistributed checkpoints without verifying their applicable permissions and licenses.

## 6. Experiments and evaluation design

### 6.1 Core experimental matrix

Use a **participant-/session-disjoint** split, common timestamps, consistent output definitions, matched feature extractors and comparable tuning budgets. The *official test partition is for final evaluation after choices are fixed*, not repeated model selection.

| ID | Model/input | Hypothesis / purpose | Priority |
| --- | --- | --- | --- |
| D0 | Existing fine-tuned YOLO26s | Known-category perception baseline | **Done (validation)** |
| D1 | Zero-shot YOLOE-26s text/visual prompts | Test whether open vocabulary adds useful category coverage | **Now, short parallel task** |
| S0 | FACT + video features → step intervals | Strong independent coarse procedural model | **Now** |
| A0 | TriDet (or justified fallback) + video features → atomic operations | Strong independent fine-grained operation model | **Now; critical path** |
| A1 | A0 + detected object category/box/confidence features | Does explicit object grounding help? | **Core** |
| A2 | A1 + hand-object interaction features | Does explicit relationship structure help beyond generic objects? | **Conditional core/stretch** |
| A3 | A2 + persistent track identities/trajectories | Does tracking help under occlusion and repeated objects? | **Conditional** |
| J0 | Independent S0 and A0 versus shared multitask temporal model | Does hierarchical auxiliary supervision help? | **Stretch / RQ2** |
| O0 | A0/A1 with **available** GT object inputs | Sensitivity to detector error; sparse oracle | **Diagnostic, limited scope** |
| L0 | Causal replay of a selected temporal pipeline | Online accuracy, delay, throughput and memory | **SteMy bridge** |

**Priority logic:** D1 should not delay S0/A0. Run S0 and A0 independently or in parallel. After A0 works, prioritize A1 over additional detector tuning. Add A2/A3 or J0 based on available time, label coverage, and whether the previous experiment exposed a meaningful gap. Avoid a large grid of models with no clear comparative question.

### 6.2 Feature-fusion experiment specification

For each temporal position `t`:

- `z_t`: video feature vector describing sampled video context.
- `O_t`: set of detections, with class, normalized box, confidence and optional visual crop feature.
- `e_t`: an encoding of `O_t`, initially pooled or fixed top-K object features; later individual object tokens with attention.
- Input for A0: `z_t`; input for A1: `[z_t; e_t]` (or a comparable fusion layer).

**Controls:** same videos, training splits, temporal feature rate, output heads, optimizer schedule, preprocessing and evaluation. Record model parameter/compute differences so added capacity is not confused with useful object information. Keep frozen perceptual backbones when attributing effects to fusion.

Potential follow-up ablations: class-only, coordinates-only, confidence removed, appearance crops, manipulated/affected relation features, and tracked versus untracked associations. Only run those that address observed failure modes.

### 6.3 Metrics

| Target | Main metrics | Additional diagnostics |
| --- | --- | --- |
| Object detection | Box mAP50, mAP50:95, precision/recall, per-class AP | Small/occluded/rare objects; prompt taxonomy; latency |
| Step segmentation | Frame accuracy, segmental edit score, F1@10/25/50 | Boundary displacement, step confusion, novel protocol behavior |
| Atomic-operation localization | Temporal mAP across temporal-IoU thresholds, event precision/recall | Short-event recall, overlap handling, onset/end boundary error |
| Operation constituents | Verb, manipulated-object and affected-object accuracy/F1 under matched events | Joint triplet correctness and per-category failures |
| Grounded relationships | Correct track/object-role association on labeled examples | Occlusion, identity switches, false contact; annotated coverage |
| Streaming/integration | Detection delay, throughput, VRAM, false step advancement | Abstention, calibration, evidence provenance and unsupported completion claims |

Evaluate category-level operation targets separately from **instance-level spatial grounding**. A correct "pipette → tube" category combination is not proof that the correct physical tube instance was found.

Do not report oracle performance over unlabeled frames; do not feed ground-truth action/object-role *targets* back as supposedly independent object evidence.

### 6.4 Failure analysis and reporting

For every major temporal model, produce:
- A timeline showing ground-truth versus predicted **step intervals** and **atomic-operation intervals**, including overlapping hands.
- Examples of correct operation/localization, missed short operations, wrong manipulated/affected category, incorrect interval boundaries, and object-association failures.
- Side-by-side predicted objects and video where helpful, with confidence and timestamps.
- A consolidated comparison table containing architecture, video backbone, object inputs, split, temporal mAP/step metrics, runtime, and training cost.
- Per-recording results and confidence intervals or paired comparisons where feasible, to distinguish reliable gains from one-off improvements.

**A negative result is informative** if matched experiments show that explicit detections provide no value or degrade the stronger video representation. It may indicate redundant appearance cues, noisy detection, weak fusion, or inadequate interaction encoding.

## 7. Execution roadmap: milestones and decision gates

| Phase | Priority / status | Actions | Completion criterion |
| --- | --- | --- | --- |
| **P0. Data and experiment interfaces** | **Immediate** | Audit FineBio temporal labels, feature archives and timestamps; manifest/splits; inspect 2–3 timelines | One recording loads correctly with synchronized frames, steps, operations and features |
| **P1. Object perception baseline** | **Completed (validation)** | Preserve YOLO26s results/checkpoints; characterize per-class misses | Reproducible 40-epoch training and recorded validation metrics |
| **P1b. Open-vocabulary probe** | **Parallel, time-boxed** | YOLOE-26s text/visual prompts vs YOLO26s on matched images; ontology mapping | Compact metric and failure comparison; no premature fine-tuning |
| **P2. Independent temporal models** | **Next critical path** | FACT step segmentation; TriDet/OpenTAD or justified alternative for atomic operations; save and resume training | Separate validated step and operation timelines/metrics |
| **P3. Object-grounded action model** | **Core course contribution** | Export YOLO detections over sampled continuous videos; time-align; train A1 vs A0 | Matched experiment determines whether object features help |
| **P4. Relational and hierarchical ablations** | **Conditional** | A2/A3 interactions/tracking; J0 shared temporal model; limited O0 oracle | Individual benefit/harm of one added source quantified |
| **P5. Event integration demo** | **Course stretch / SteMy bridge** | Associate predictions into evidence-linked records; replay selected video; basic protocol mapping | Timestamped operation and candidate step logs with uncertainty |
| **P6. Causal deployment and generalization** | **Longer-term** | Causal features/models, external domains, ProBio/ChemEq25 audit, state estimator and selective VLM | Streaming accuracy/latency and step-error metrics under held-out settings |

**Time-allocation rule:** Do not let object-detector tuning, a large SAM installation, cross-dataset data collection, or exhaustive architecture searches displace P2–P3. Use strong pretrained models, but limit comparisons to clear hypotheses and implementation budgets.

### 7.1 Immediate next tasks

1. [ ] Inventory FineBio FPV videos, step/operation annotations, and I3D feature archive; verify available files and license restrictions.
2. [ ] Plot one synchronized recording timeline of step intervals, both-hand operation intervals, and representative frames; document temporal sampling.
3. [ ] Convert FineBio steps into FACT's dataset format and run a reproducible first FACT training/validation experiment.
4. [ ] Inspect OpenTAD's TriDet data/heads and implement a FineBio adapter; verify overlap and constituent-label handling before committing to a full run.
5. [ ] In parallel, run a *small* YOLOE-26s zero-shot benchmark against the existing checkpoint and record results.
6. [ ] Once A0 is validated, generate YOLO predictions over selected training/validation videos and implement a time-aligned A1 feature-fusion comparison.
7. [ ] Choose between relation, tracking, shared-encoder, and streaming extensions **from observed errors and remaining budget**, not from model novelty alone.

### 7.2 Minimum viable course outcome

Required target:
- Completed, reproducible YOLO26s FineBio detector with validation error analysis.
- Strong trained temporal recognition model(s) with held-out participant/session evaluation and plots.
- A controlled **video-only (A0) versus video + object (A1)** experiment.
- A coherent explanation of what object information contributes or fails to contribute, plus limitations.
- Source-controlled configs/scripts and checkpointed, reproducible results.

Desirable if feasible:
- Independent FACT step-segmentation model, allowing a coarse-step/atomic-action timeline.
- Relation or shared-encoder ablation with a clear hypothesis.
- An evidence-linked demonstration replaying one recording.

Do **not** claim accurate protocol compliance monitoring, realtime operation detection, universal lab generalization, or results verification solely from FineBio offline benchmarks.

## 8. Reproducibility, code organization and compute

### 8.1 Artifact and interface conventions

Suggested structure, **not an assertion these directories already exist** (create incrementally):

```text
lab-cv/
├── docs/
│   └── PROJECT_SCOPE_AND_ROADMAP.md
├── configs/                   # versioned experiment configs
├── data/
│   └── README.md              # dataset access, paths, manifests; no restricted raw files
├── src/labcv/
│   ├── detection/             # closed/open-vocab adapters
│   ├── tracking/              # optional track adapter
│   ├── video/                 # feature extraction and temporal alignment
│   ├── steps/                 # FACT step segmentation
│   ├── actions/               # temporal localization + object/role heads
│   ├── interactions/          # object relation features
│   ├── fusion/                # object-grounded temporal experiments
│   └── protocol/              # event schema and later belief-state inference
├── experiments/              # configs, summaries, figures (small files)
├── scripts/                  # reproducible dataset conversion and evaluation
└── tests/                    # labels, timing, schema, splits, leakage checks
```

Recommended stable interfaces:

- `VideoFeatureSequence`: recording ID, timestamp array, feature matrix, encoder config.
- `ObjectObservation`: recording ID, timestamp, class, bounding box/mask, confidence, optional track ID.
- `AtomicOperationPrediction`: interval, verb, manipulated/affected **categories**, confidence, optional grounded object associations.
- `StepPrediction`: step class, interval, confidence.
- `ProtocolEvent`: evidence links, candidate status, source model and version, explicit confirmation state.

Do not silently substitute missing classes, treat absent annotations as negatives, or infer model-produced track IDs are ground-truth identities.

### 8.2 Training contract (all models)

- Save **best and last checkpoints**, optimizer/scheduler/epoch state where supported, plus periodic backups for long Colab runs.
- Implement explicit resume-from-last logic and separate run names/configs for resumed versus newly initialized experiments.
- Log code commit, data manifest hash/version, split IDs, model checkpoints/pretrained source, seed, optimizer/hyperparameters, dependency versions, GPU type, training time and metrics.
- Store persistent checkpoints under the designated Drive `FineBio/models/` path; use local Colab scratch for fast reads/writes and sync artifacts.
- Pin compatible environments; do not casually install incompatible older MMDetection dependencies into a shared Python 3.13 Colab runtime.
- Keep restricted raw data, licensed video, unapproved screenshots and large checkpoints outside public Git. Confirm model weights and dataset redistribution conditions separately.
- Restrict hyperparameter tuning to training/validation partitions; use test only after model-selection decisions are frozen.

### 8.3 Compute strategy

- Start with cached I3D features for FACT/TriDet to reduce GPU use during initial task adaptation.
- Extract/benchmark V-JEPA 2.1 on a small representative sample, then decide whether full extraction is justified.
- Cache YOLO and modern encoder outputs **once per configured run** where possible, with exact frame timestamps.
- Measure both isolated model throughput and end-to-end sequential pipeline latency; sample frequency, asynchronous processing, batch size, and buffering affect live feasibility.
- A T4 GPU can be used for selected feature-based temporal training, but memory/installation compatibility must be tested before committing to heavy encoders or SAM 3.1.

## 9. Risks, unresolved questions, and decision criteria

| Risk/question | Why it matters | Planned decision rule |
| --- | --- | --- |
| Sparse spatial relation annotations | Cannot directly train/evaluate dense per-frame role supervision | Mask missing annotations; consider small audited subset |
| Similar or tiny laboratory objects | Detector identity/role errors can dominate fusion | Examine downstream failure before higher resolution/retraining |
| Multiple simultaneous operations | One-label-per-time segmentation is insufficient for atomic events | Use multi-instance temporal detection and retain hand distinction |
| Feature timestamp mismatch | Step and operation encoders use different receptive windows/strides | Align on physical seconds and verify against rendered video |
| Overfit to FineBio protocols | High step score on correct-order trials may not detect deviations | Keep out-of-domain/deviation claims separate; external validation later |
| Object vocabulary mismatch | Generic text prompts and color-specific detector classes differ | Explicit ontology and open-vocabulary evaluation protocol |
| Architecture negative transfer | Joint training may hurt short actions while improving long steps | Compare independent and shared models under matched conditions |
| Offline–online mismatch | Future frames inflate claims for live predictions | Causal ablation with onset delay and throughput |
| Protocol feedback hallucination | Expectations can be mistaken for observations | Preserve evidence-only predictions and abstain/confirm |
| Restricted datasets or weights | Public code repo cannot necessarily redistribute inputs/models | Verify FineBio and each model's license before release |

Open methodological decisions, to resolve in this order: **(1)** exact temporal labels and timestamps; **(2)** best available action-localization implementation for overlapping FineBio triplets; **(3)** detector-to-action feature representation; **(4)** whether joint step supervision helps; **(5)** what evidence supports step-completion claims; **(6)** external/generalization and causal deployment requirements.

## 10. Selected literature and implementation references

**FineBio and task structure**
1. [FineBio: A Fine-Grained Video Dataset of Biological Experiments with Hierarchical Annotation (IJCV 2025)](https://doi.org/10.1007/s11263-025-02523-2). Dataset and distinct step, atomic-operation, object and relation benchmarks.
2. [FineBio official code](https://github.com/aistairc/FineBio). Annotation and evaluation conventions.
3. [ProBio dataset](https://probio-dataset.github.io/). Potential later cross-protocol data; verify exact compatibility first.

**Detection and object representations**
4. [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26). Existing trained detector family.
5. [YOLOE-26 documentation](https://docs.ultralytics.com/models/yoloe). Text/visual prompting, validation and deployment tradeoffs.
6. [SAM 3 / SAM 3.1](https://github.com/facebookresearch/sam3). Optional promptable video segmentation and multi-object tracking.
7. [ByteTrack (ECCV 2022)](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php). Detection-based tracking baseline.
8. [Egocentric Action Recognition by Capturing Hand-Object Contact and Object State (WACV 2024)](https://openaccess.thecvf.com/content/WACV2024/papers/Shiota_Egocentric_Action_Recognition_by_Capturing_Hand-Object_Contact_and_Object_State_WACV_2024_paper.pdf). Auxiliary interaction/state representations.
9. [VideoOrion (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/html/Feng_VideoOrion_Tokenizing_Object_Dynamics_in_Videos_ICCV_2025_paper.html). Video and object-dynamics tokens.

**Temporal models**
10. [FACT (CVPR 2024)](https://github.com/ZijiaLewisLu/CVPR2024-FACT). Step segmentation; [custom dataset guide](https://github.com/ZijiaLewisLu/CVPR2024-FACT/blob/main/DATASET_SETUP_GUIDE.md).
11. [OpenTAD](https://github.com/sming256/OpenTAD). Common feature-based temporal detection training and evaluation implementations, including TriDet.
12. [TriDet (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Shi_TriDet_Temporal_Action_Detection_With_Relative_Boundary_Modeling_CVPR_2023_paper.html). Temporal boundary modeling.
13. [DualDETR (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Zhu_Dual_DETRs_for_Multi-Label_Temporal_Action_Detection_CVPR_2024_paper.html). Multi-label temporal action detection.
14. [ActionFormer (ECCV 2022)](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/7278_ECCV_2022_paper.php). FineBio's adapted atomic-operation baseline.
15. [V-JEPA 2 / 2.1](https://github.com/facebookresearch/vjepa2). Modern self-supervised video features; 2.1 ViT-B checkpoint.

**Protocol progress and streaming**
16. [Progress-Aware Online Action Segmentation (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html). Causal procedural modeling and progress estimation.
17. [OpenHOUSE (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/html/Kang_Open-ended_Hierarchical_Streaming_Video_Understanding_with_Vision_Language_Models_ICCV_2025_paper.html). Hierarchical streaming video events.
18. [ProVideLLM (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/html/Chatterjee_Streaming_VideoLLMs_for_Real-Time_Procedural_Video_Understanding_ICCV_2025_paper.html). Streaming procedural video and long-term memory.

---

**Scope-control principle:** Use strong existing components from the outset; invest new training and engineering in the **object-to-operation and operation-to-protocol interfaces** where performance and scientific contributions can be measured. Do not optimize detector AP, chase leaderboard rankings on unrelated datasets, or claim verified laboratory outcomes without corresponding evidence.
