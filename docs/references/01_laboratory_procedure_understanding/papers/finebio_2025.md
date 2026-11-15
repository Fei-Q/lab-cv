# FineBio (Yagi et al., IJCV 2025): hierarchical laboratory video annotations and benchmarks

**Bibliographic status:** Peer-reviewed, International Journal of Computer Vision 133 (2025), pp. 7352–7367; published 22 July 2025. [Full article](https://doi.org/10.1007/s11263-025-02523-2); [code, annotations, usage terms](https://github.com/aistairc/FineBio).  
**Primary contribution:** A multi-view, densely annotated benchmark of actions in mock biological protocols, plus four specialist recognition baselines. **It does not introduce a general VLM laboratory assistant.**

## 1. Task, inputs, outputs

A trial follows a *protocol* (objective and ordered instructions). Each protocol contains **steps**, and each step contains zero or more **atomic hand operations**. The official evaluation tasks differ:

1. **Step segmentation:** input untrimmed video features; output a category for every temporal position, among 32 foreground steps plus background. Frame accuracy, edit score and segmental F1 assess different qualities.
2. **Atomic-operation detection:** input untrimmed temporal features; output a *set of intervals* `(start, end, verb, manipulated object, affected object)`. Multiple atomic operations may overlap. The dataset annotates a left/right acting hand, but the published atomic-operation detector deliberately disregards that hand identity for simplicity.
3. **Object detection:** input a selected still image; output boxes for hands and laboratory objects. Spatial annotations are on a **selected subset of frames**, not continuous ground-truth tracks for all video frames.
4. **Manipulated/affected object detection:** input annotated frames; output which detected objects are being manipulated or affected by the action.

A step is not interchangeable with an atomic operation: a step such as adding buffer comprises several brief hand-tool actions, while an operation such as pressing the pipette plunger has no unique semantic interpretation absent context.

## 2. Data collection and annotation

- 226 trial recordings from **32 participants**, totaling **14.5 hours** (mean trial ~3.9 minutes). The authors report **seven protocols** based on four broader experimental procedures.
- **3,541** annotated steps, average step length ~14.3 s; roughly 50K atomic operations (mean duration ~0.9 s), and **71,548** boxes on **1,935 selected frames**. The object box frames were deliberately sampled for challenging/novel situations; they cannot represent an exhaustive random frame sample.
- One egocentric and five synchronized third-person viewpoints are available for the multi-view acquisition, with recording exceptions noted by the authors. Baseline quantitative results focus principally on the egocentric viewpoint.
- Official split is by **participant**, 22 train / 5 validation / 5 test participants; the project's downloaded version uses 161/30/35 videos. Note the distinction between participant counts and video counts.
- Authors used **mock procedures**, without real reagents and with some wait times removed. They explicitly state that a trained model is not immediately applicable to verifying real laboratory contents, reagent quantities, reaction outcomes, or the scientific objective.

## 3. Model architecture and training, explained

### Step task

The authors first preprocess original RGB frames and optical flow into **precomputed two-stream I3D features**. Optical flow is produced by pretrained RAFT, and I3D is pretrained on Kinetics. Step models such as **MS-TCN++** and **ASFormer** receive a time-ordered feature sequence. The visual encoder is fixed; the temporal step classifier is trained on FineBio.

A temporal segmentation model labels each time point. It does not inherently output an evidence-grounded natural-language report or verify reagent transfer.

### Atomic-operation task

The authors adapt **ActionFormer**, a temporal action localizer. It predicts candidate action intervals and classification scores. Here it has three entity heads for **verb**, **manipulated object**, and **affected object**, followed by an operation-combination head over **244 predefined combinations**. The published baseline uses 16-frame I3D clips at stride four, with two-stream visual features; ActionFormer uses a multiscale local-attention temporal encoder and interval-boundary regression.

This is a **closed-set detector** on precomputed features, not a raw-video-to-open-text VLM. It does not track stable physical object identities or produce protocol records.

## 4. Evaluation and meaning of published outcomes

Step segmentation uses framewise accuracy, edit score (sequence-label ordering after collapsing repeated labels), and F1@10/25/50/75 (segment matches at progressively stricter temporal-overlap thresholds). The authors report high edit and F1@10/25 for the specialist baselines but a pronounced drop in F1@75. **Interpretation:** broad step order/category can be easier than exact transition timing. It does *not* show the model independently discovers correct laboratory completion.

Atomic detection uses **temporal mAP** at varying tIoU: a prediction is correct only when its interval overlaps the ground truth sufficiently and its class matches. For complete atomic operations, all three entity labels must match. Published ActionFormer complete-operation average mAP over .3–.7 is **34.1% on its test setting** (see official repository benchmark). This number is not directly comparable to a step F1 score.

Project-specific context: our separately trained ActionFormer reported **36.30% validation** average operation mAP, and verb mAP **57.12% validation** after 85 epochs; these are **our validation results**, not an improvement over the paper's held-out test set. Our FACT step model is a separate benchmark whose numbers also require its exact split/metric statement.

## 5. Failure analysis and causal interpretation

The paper documents missed steps, false detections, incorrect step boundaries, and confusion between visually similar procedure steps involving different buffers. For atomic operations, object-role predictions are difficult when similar tools/containers are manipulated. Because the temporal detector receives global I3D vectors and does not explicitly use object boxes, the authors suggest spatial interaction evidence could help.

That last explanation is a **plausible mechanism**, not a controlled demonstration that adding object detections yields a specified improvement. Separately, high step segmentation accuracy is facilitated by the dataset's constrained step ordering and its exclusion of trials with incorrect order in evaluation.

## 6. Relevance and actionable tests for SteMy

**Directly reusable now:** official participant splits; step and hand-conditional atomic intervals; ontology and evaluation conventions; video-to-label alignment; a quantitative baseline for temporal recognition.

**New raw-RGB VLM experiment:** convert source videos and the *observed* intervals to timestamped structured event targets. Predict both step intervals and overlapping atomic events, retaining left/right hand identity where visible. Compare video-only and video+protocol; ask whether protocol conditioning corrects ambiguity or merely repeats expected sequence.

**Known gaps:** little true error supervision, mock setup, limited participants/protocols, spatial boxes only on sparse frames, known operation vocabulary, and no direct evidence for actual reaction/volume. These justify later transfer/uncertainty evaluations, not rejection of the dataset.

**Primary source sections checked:** §§2–5, especially §3.3 (hierarchy and hand labels), §3.3.4 (sparse boxes), §3.3.6 (splits), §4.1 (step baselines), §4.2 (ActionFormer), §5 (practical limits). [Article](https://link.springer.com/article/10.1007/s11263-025-02523-2).
