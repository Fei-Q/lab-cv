# Lab-CV: Project Scope and Roadmap

**Project:** COMS 4991-10 Deep Learning for Computer Vision; reusable computer-vision subsystem for SteMy  
**Status:** Working roadmap, 2026-11-13  
**Repository:** [Fei-Q/lab-cv](https://github.com/Fei-Q/lab-cv)

> **North star:** Build an evidence-grounded visual inference system that can support automatic laboratory protocol tracking, experimental activity/results logging, and context-aware real-time assistance. Object detection is a supporting perception task, not the final objective.

## 1. Motivation and scope

SteMy is intended to help researchers follow, document, and reason about laboratory protocols while experiments are underway. It should infer *what happened, when, involving which objects, and with what uncertainty*, then connect those observations to the current written protocol. A successful system must distinguish:

- **Observed evidence:** Objects, motion, interactions, visible state changes, and measured/readable values.
- **Inferred events:** Candidate atomic operations, their temporal boundaries, participants, and confidence.
- **Protocol state:** Expected and observed steps, possible omissions/deviations, and next relevant actions.
- **Logged results:** Verified or explicitly confirmed experimental measurements and outcomes, with provenance.

An object detector that identifies pipettes, tubes, and hands does **not** establish that a liquid transfer occurred, that it succeeded, or that a protocol step was completed. The CV system must preserve that distinction.

### 1.1 Course-project contribution (near term)

**Primary research question:** Does explicit object-grounded information improve fine-grained laboratory operation recognition beyond video features alone, particularly when detections and tracking are imperfect?

The COMS 4991 work should deliver a reproducible, quantitatively evaluated **object-grounded temporal operation recognition pipeline**, emphasizing:

1. A working laboratory object detection baseline and its error analysis.
2. Video representations for fine-grained atomic-operation recognition.
3. Object/hand relationships and short-term tracking as complementary signals.
4. Controlled ablations quantifying each signal's downstream contribution.
5. Inference-latency measurements and a small evidence-linked demonstration.

A detector model comparison alone is **not** the main deliverable. The course project need not implement a complete interactive assistant or prove reliable autonomous protocol compliance checking.

### 1.2 SteMy integration (longer term)

Extend the CV output into **causal, streaming protocol-state estimation**, structured experimental event logging, and selective real-time interpretation/guidance. This requires additional evaluation of state errors, evidence quality, latency, and human confirmation workflows, beyond ordinary action-recognition metrics.

## 2. System architecture

```text
Camera / recorded laboratory video       Written protocol + expected objects
             |                                        |
             v                                        |
   Frame sampling + timestamps                        |
             |                                        |
       +-----+----------------+                       |
       |                      |                       |
       v                      v                       |
 Object detection       Video feature encoder         |
 (YOLO26s baseline;     (appearance + motion)         |
 optional YOLOE)               |                       |
       |                       |                       |
       v                       |                       |
 Association / tracking        |                       |
       |                       |                       |
       +----------+------------+                       |
                  v                                    |
       Object-grounded temporal model                  |
       (objects, hands, relations, motion, video)      |
                  |                                    |
                  v                                    |
       Atomic operations + participants                |
       + start/end times + uncertainty                 |
                  |                                    |
                  v                                    v
          Evidence-linked observations ------> Protocol-state inference
                  |                                    |
                  +------------------+-----------------+
                                     v
                     Event / results log + guidance
                     (with evidence and confirmation)
```

**Architectural principles**

- **Use video and structured objects together.** Bounding boxes alone lose appearance, contact cues, and motion; video-only representations may lose exact object identities/roles.
- **Keep modules interchangeable.** Detector, tracker, video encoder, temporal model, and protocol reasoner should have stable interfaces.
- **Separate class, identity, and role.** `pipette` (category), `object_17` (track identity), and `transfer tool for step 4` (contextual role) are different quantities.
- **Be causal for live inference.** Models that require future frames can be used as offline baselines but cannot substantiate real-time latency claims.
- **Retain provenance and uncertainty.** Predictions must link to timestamps/frames; protocol expectations must not be presented as directly observed facts.
- **Treat VLMs as optional interpreters.** They may contextualize event records and written instructions, but should not be the sole unverified source of fine-grained detections or measurements.

### 2.1 Proposed intermediate record

Use a structured observation/event representation (schema to be finalized) with fields such as:

```json
{
  "video_id": "recording_id",
  "start_s": 12.3,
  "end_s": 13.1,
  "operation": "candidate_operation",
  "participants": [
    {"track_id": 7, "category": "pipette", "role": "candidate_manipulated"}
  ],
  "confidence": 0.72,
  "evidence": [{"timestamp_s": 12.6, "frame_id": 378}],
  "status": "model_prediction"
}
```

A `model_prediction` is not a confirmed completed protocol step or a measured experimental result. A later protocol layer can retain competing hypotheses, request confirmation, or mark an event as verified.

## 3. Data strategy

| Dataset | Main use | Decision |
| --- | --- | --- |
| **FineBio** | Main training/evaluation source for object detection, hand-object roles, atomic operations, and protocol steps | **Primary dataset** |
| **ProBio** | Later protocol-conditioned action/HOI modeling and cross-dataset validation | **High relevance after FineBio temporal baseline** |
| **ChemEq25** | Unseen laboratory environments, equipment types, and label-vocabulary stress tests for detection | **Secondary; do not merge blindly** |
| **Other chemistry equipment datasets** | Additional independent visual-domain tests, if an identified failure warrants them | **Optional** |
| **Independent lab clips** | Small, genuinely external deployment-like evaluation and demonstration, with permission and consistent annotation | **Optional but valuable** |

### 3.1 FineBio prerequisites

- The existing YOLO conversion covers **selected, object-annotated images**. These are sufficient for still-image detector training.
- **Temporal operation recognition and tracking need the underlying continuous videos** or consistently extracted frame sequences, aligned with interval/step annotations.
- Audit annotation formats, camera views, timestamp alignment, and coverage of hand/object IDs before choosing downstream modeling details.
- Keep participant-/session-disjoint train, validation, and test partitions. Synchronized views and frames from a held-out recording must not leak into training.
- When comparing a ground-truth-object oracle with predicted detections, account explicitly for sparse object annotations. Do not silently assume dense frame-level ground truth.

### 3.2 Cross-dataset policy

Do **not** initially concatenate FineBio, ChemEq25, ProBio, and other sources into one detection training set.

Reasons: differences in object taxonomies, annotation completeness, camera distribution, class specificity, licensing, and evaluation populations. Unannotated objects can be incorrectly treated as background; `pipette` and `blue_pipette` may not denote interchangeable labels.

Use external datasets sequentially:

1. Audit class names, visual overlap, labeling completeness, and license terms.
2. Create an explicit mapping: **equivalent**, **broader/narrower**, **unmapped**.
3. Evaluate the existing FineBio detector **out of domain** before further training.
4. Introduce transfer learning or harmonized training only to address demonstrated failures.
5. Report accuracy separately by source, compatible class group, camera setting, and known/unseen category.

Because SteMy's main target is procedural inference, prioritize **ProBio's action/protocol relevance** over accumulating purely equipment-detection datasets.

## 4. Object detection: bounded role

### Current baseline

- **Model:** YOLO26s initialized from COCO-pretrained weights, fine-tuned on FineBio first-person object-detection annotations.
- **Dataset cache:** `/content/finebio_yolo/` in Colab (temporary); persistent annotations under `FineBio/annotations/yolo_annotations/` on Drive.
- **Run path:** `FineBio/models/yolo26s/`.
- **Checkpoint contract:** Save `best.pt` and `last.pt` plus periodic checkpoints; support interruption recovery and separate runs for additional fine-tuning.
- **Status as of this roadmap:** FineBio YOLO26s training initiated; final evaluation not yet recorded.

### Required evaluation

- Validation and final held-out test **mAP50**, **mAP50:95**, precision, recall, and **per-class AP**.
- Small-object/occlusion error analysis, especially pipettes, tips, and tubes.
- Qualitative false positives, missed objects, and misclassifications.
- Export timestamped object predictions for the downstream pipeline.
- Measure inference latency and GPU usage on the intended hardware.
- Preserve training configuration, seed, package versions, dataset manifest, split, and model checkpoint.

### When to spend more effort on detection

Increase detector work only if downstream experiments identify an actionable bottleneck, such as missed manipulated objects, persistent category confusion, failure under occlusion, or camera/domain shift.

**Model alternatives:** Evaluate **one** open-vocabulary detector (e.g., YOLOE) as a complementary baseline for unfamiliar equipment. Avoid exhaustive YOLO11/YOLO26/RF-DETR/DINO architecture searches unless a clear accuracy/latency or downstream question demands one.

**Open vs. closed vocabulary:** A closed-vocabulary model can be efficient on familiar equipment; an open-vocabulary model can accept novel category prompts but still requires validation for specialized apparatus. Neither alone infers experimental roles or protocol actions. Do not mistake broader object-name coverage for procedure understanding.

## 5. Central research: object-grounded temporal understanding

### 5.1 Baselines and ablations

Train/evaluate the **same atomic-operation target** on consistent FineBio splits:

| ID | Inputs | Question |
| --- | --- | --- |
| A | Video features only | What can a temporal model infer from motion and appearance alone? |
| B | A + detected object classes/locations | Does explicit object grounding help? |
| C | B + hand-object relation features | Does modeling manipulation improve action recognition? |
| D | C + object trajectories / temporal identities | Does tracking improve fine-grained operation inference? |
| E | A + available ground-truth object/interaction annotations (oracle) | How much do perception errors constrain downstream performance? |

Implement A first, then add one source of information at a time. Use matched data partitions, comparable temporal context, and a documented compute budget. If sparse labels make E infeasible at full frame rate, restrict it to valid annotated instances or explicitly mark it as partial/oracle analysis.

**Candidate implementation:** Pretrained video representations (e.g., I3D features or VideoMAE embeddings), a lightweight temporal model/localization head (ActionFormer-style offline baseline or causal TCN/GRU/Transformer for streaming), and a fusion path for object/hand interaction representations. These are options, not yet frozen implementation decisions.

### 5.2 Tracking and interaction representation

- Begin with ByteTrack as a reproducible tracker baseline; inspect identity switches, fragmentation, temporary occlusion, and visually similar objects.
- Represent candidate hand-object relationships with relative positions, contact/proximity cues, object movement, and available visual features.
- Separate **manipulated** from **affected** object roles where labels permit.
- Compare geometric relations with learned features only when warranted by annotation coverage and time.
- Evaluate predicted-object input against an oracle to quantify error propagation.
- Full tracking metrics (e.g., IDF1/HOTA) require suitable ground-truth object identities; if unavailable, annotate a small evaluation subset or limit claims.

### 5.3 Success metrics

**Operation-level:** Temporal detection mAP across temporal-IoU thresholds; event-level precision/recall/F1; label accuracy and boundary error; action onset detection delay in streaming mode.

**Object-grounded:** Correct manipulated/affected object association; operation–object tuple/triplet accuracy; differences between oracle and predicted detections.

**Operational:** End-to-end latency, throughput, memory, failure under occlusion or domain shift, and confidence calibration where practical.

Report *absolute* results and *paired differences* across ablations. A better detector mAP is not evidence of better protocol tracking unless downstream experiments demonstrate it.

## 6. SteMy-facing protocol inference and logging

The CV subsystem should export **evidence-linked candidate operations**, not directly mutate a protocol step to `completed`.

Longer-term design:

1. Parse the protocol into an ordered or partially ordered set of steps, expected actions, entities, and constraints.
2. Maintain a **belief state** over current and completed steps using observed events, timing, and context.
3. Associate candidate operations with protocol steps while retaining alternative explanations.
4. Detect possible omissions, ordering deviations, and ambiguous states without claiming certainty from absence of evidence.
5. Produce a timestamped execution log with links to supporting clips; distinguish model-inferred events, user-confirmed events, and machine-read measurements.
6. Use a VLM/LLM selectively for interpreting ambiguous evidence and producing explanations, not as an unchecked source of ground truth.
7. Evaluate step advancement accuracy, false advancement rate, missed events, detection delay, and logging provenance on independently annotated sequences.

**Results logging constraint:** Do not infer numeric readings, reagent identity, quantities, or experimental success unless visible and reliably extracted or confirmed by the researcher/instrument. Keep placeholders or explicit uncertainty instead of fabricated values.

## 7. Roadmap and milestones

| Phase | Priority | Deliverables | Exit criteria |
| --- | --- | --- | --- |
| **P0. Reproducible repository and data audit** | Immediate | Code structure, environment/configs, FineBio manifest and splits, video/annotation alignment check | Can reproduce data conversion, locate corresponding video clips, and run evaluation |
| **P1. Detector baseline** | In progress | YOLO26s checkpoint, train/validation curves, per-class AP, prediction export, qualitative error gallery | Detector evaluated on held-out FineBio data with reproducible settings |
| **P2. Temporal baseline** | Next critical path | FineBio full-video preprocessing and **video-only** operation recognizer (A) | Reports operation classification/localization and failure cases on a held-out split |
| **P3. Object-grounded fusion** | Core course contribution | Inputs B/C; optional D and oracle E; controlled ablation table | Demonstrates whether object/interaction information helps, hurts, or has no effect |
| **P4. Streaming and integration demo** | Course stretch / SteMy bridge | Causal inference loop; evidence-linked event JSON; timing benchmark; small protocol mapping demonstration | Can replay a recording and output timestamped operation hypotheses with traceable evidence |
| **P5. Deployment generalization** | Later | YOLOE/other detector comparison; ChemEq25 domain audit; optional ProBio transfer; external test clips | Reports domain-specific failures and whether adaptation improves downstream utility |
| **P6. Protocol-state and results logging** | Longer-term SteMy | Belief-state inference, deviation monitoring, confirmation workflow, structured logs, VLM-assisted interpretation | Validated step-level and logging metrics with uncertainty and provenance |

**Scheduling rule:** Complete P2 early enough to leave time for P3. Detection tuning and cross-domain benchmarking must not consume the period needed for the core temporal-model experiments.

### Minimum viable course outcome

- Reproducible FineBio YOLO26s detector and quantitative analysis.
- At least one credible **video-only temporal operation baseline**.
- At least one controlled **video + object** comparison.
- A documented error-propagation or interaction analysis.
- Results, limits, and a replayable inference demonstration if feasible.

Tracking, full causal operation localization, oracle experiments, protocol-state reasoning, and open-vocabulary/cross-domain training can be scoped according to available videos, annotations, and compute.

### Longer-term SteMy outcome

Streaming object-grounded operation hypotheses + protocol-context inference + verified, timestamped documentation, with uncertainty, operator confirmation, and measurable false step-completion/error-alert rates. This outcome is **not claimed** as complete by the course project.

## 8. Reproducibility and repository organization

Suggested layout (create incrementally, not all upfront):

```text
lab-cv/
├── README.md
├── docs/
│   └── PROJECT_SCOPE_AND_ROADMAP.md
├── configs/
├── data/
│   └── README.md                # manifests and access instructions; no raw datasets
├── src/labcv/
│   ├── detection/
│   ├── tracking/
│   ├── interactions/
│   ├── video/
│   ├── actions/
│   └── pipeline/
├── experiments/                # experiment configs, results tables, analysis scripts
├── scripts/
└── tests/
```

- Keep raw videos/images, large model checkpoints, and sensitive recordings **out of Git**.
- Save model artifacts to persistent Drive storage or another designated artifact store.
- Version scripts, schemas, config files, splits/manifests, metrics, environment lockfiles, and small diagnostic examples.
- Every experiment should record **data version/splits, model weights, hyperparameters, training seed, code commit, hardware, metrics, and output path**.
- For fair final model comparison, select hyperparameters on validation data and reserve the test split until the evaluation protocol is frozen.

## 9. Decisions and open questions

### Current working decisions

- **FineBio first** for object-grounded operation inference.
- **YOLO26s is the starting detector**, not the centerpiece or necessarily the final detector.
- **Use continuous video**, not only sparse object JPGs, for tracking and temporal recognition.
- **Combine video and explicit object features**, then justify components through ablations.
- **Keep detection, protocol inference, and logging separable.**
- **Prioritize an action-recognition baseline before extensive cross-dataset detection training.**
- **Persist checkpoints and support resume** for every training workflow.

### To resolve after P0–P2

1. Exact temporal targets and class hierarchy: atomic verbs, operation tuples, step segments, or a staged combination?
2. Which FineBio recordings and dense frame/object annotations are actually accessible and correctly aligned?
3. Best video feature extractor for a small Colab budget; causal versus offline baseline evaluation.
4. How should detection identities, hands, and manipulated/affected roles be encoded for temporal fusion?
5. What can be meaningfully evaluated on ProBio given its annotation conventions?
6. Is unfamiliar equipment a major demonstrated failure requiring YOLOE or other open-vocabulary detection?
7. What level of annotation/confirmation is needed for reliable protocol-state and results-log evaluation?

## 10. Initial reading list

1. [FineBio: A Fine-Grained Video Dataset of Biological Experiments with Hierarchical Annotation](https://doi.org/10.1007/s11263-025-02523-2), IJCV (2025). Dataset hierarchy, object roles, atomic operations, step benchmarks.
2. [ActionFormer: Localizing Moments of Actions with Transformers](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/7278_ECCV_2022_paper.php), ECCV (2022). Temporal localization baseline.
3. [ProBio: A Protocol-guided Multimodal Dataset for Molecular Biology Lab](https://probio-dataset.github.io/), NeurIPS (2023). Protocol-guided video and interactions.
4. [Egocentric Action Recognition by Capturing Hand-Object Contact and Object State](https://openaccess.thecvf.com/content/WACV2024/papers/Shiota_Egocentric_Action_Recognition_by_Capturing_Hand-Object_Contact_and_Object_State_WACV_2024_paper.pdf), WACV (2024). Object state and contact cues.
5. [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php), ECCV (2022). Tracking baseline.
6. [YOLOE: Real-Time Seeing Anything](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_YOLOE_Real-Time_Seeing_Anything_ICCV_2025_paper.html), ICCV (2025). Promptable detection for unfamiliar equipment.
7. [VideoMAE: Masked Autoencoders Are Data-Efficient Learners for Self-Supervised Video Pre-Training](https://arxiv.org/abs/2203.12602), NeurIPS (2022). Alternative video features.

---

**Scope-control reminder:** Optimize for **reliable, evidence-grounded operation and protocol inference**, not detector leaderboard performance. Treat added datasets, open-vocabulary recognition, tracking algorithms, and VLMs as hypotheses to test against this central goal.
