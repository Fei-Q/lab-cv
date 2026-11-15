# 04. Hand–Object Perception & Interaction

**Literature review | November 15, 2026**  
**Purpose:** Explain and critically compare methods for detecting hands and laboratory equipment, recognizing *which* objects a hand interacts with, tracking objects through a procedure, identifying contact or object-state changes, and supporting fine-grained action recognition.  
**Scope:** RGB hand/object perception; open-vocabulary localization; video masks and identity tracking; hand–object relations; selected 3D manipulation research. Full video temporal models, general VLM prompting, and procedural error reasoning are treated in [Topics 02](./02_video_action_temporal_models.md), [03](./03_video_language_models_grounding.md), and 05 (planned). For laboratory-specific benchmarks see [Topic 01](./01_laboratory_procedure_understanding.md). This is a **research reference**, not a decision to add a multi-model perception pipeline. The [active SteMy roadmap](../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) remains offline-first and VLM-first.

**Central distinction:** Detecting a **pipette** is different from recognizing that the **right hand holds it**, that its **tip touches a tube**, that **liquid was dispensed**, or that **20 µL of the correct reagent actually transferred**. Each higher-level statement requires additional evidence or assumptions. Good object-detection AP or segmentation IoU cannot establish that a laboratory operation occurred.

A useful hierarchy of visual observations is:

```text
RGB frame                 → objects/hands: category + box (+ hand side)
RGB frame + mask prompt   → boundaries: pixel masks
Multiple RGB frames       → tracks: object identity and trajectories
Hand/object observations  → spatial relations: contact, holding, motion
Video + temporal context  → operations: hand, verb, manipulated/affected object
Observed operations       → procedure steps and evidence-linked experiment log
```

These can be **separate modules, shared representations, or capabilities inside one video VLM**. This review investigates what the specialist literature actually demonstrates, to decide later whether any additional component earns its integration cost.

## 1. Papers at a glance

This is the **table of contents**. Each title links to its paper summary, and the adjacent external link points to the original study or official release. Output types differ, so the reported metrics are **not a common leaderboard**.

| Paper / release | Year, status | Main predicted output | Key method/evidence | SteMy relevance |
| --- | --- | --- | --- | --- |
| [100 Days of Hands (100DOH)](#100-days-of-hands-2020-contact-and-active-object-localization) ([paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Shan_Understanding_Human_Hands_in_Contact_at_Internet_Scale_CVPR_2020_paper.html)) | 2020, CVPR | Hand box, side, contact, contacted object | Contact-class prediction + hand-to-object offsets | **High**: explicit hand→object evidence |
| [EgoHOS](#egohos-2022-interacting-hand-and-object-segmentation) ([paper](https://arxiv.org/abs/2208.03826)) | 2022, ECCV | Hand/active-object masks, direct/indirect relation | Pixel-level contact boundaries and compositional augmentation | **High**: active versus merely visible equipment |
| [VISOR](#visor-2022-object-masks-and-hand-relations-across-long-video) ([paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/590a7ebe0da1f262c80d0188f5c4c222-Paper-Datasets_and_Benchmarks.pdf)) | 2022, NeurIPS D&B | Masks and active hand–object relations over time | Sparse annotations, interpolations, VOS and provenance tasks | **High**: temporal identities and state changes |
| [Hand–object contact and state learning](#hand-object-contact-and-state-learning-2024-supervision-for-recognition) ([paper](https://openaccess.thecvf.com/content/WACV2024/papers/Shiota_Egocentric_Action_Recognition_by_Capturing_Hand-Object_Contact_and_Object_State_WACV_2024_paper.pdf)) | 2024, WACV | Improved clip action label | Contact-focused paired training + framewise state supervision | **High**: tests if interaction supervision helps action accuracy |
| [Fine-grained Hand–Object Dynamics / HOD](#fine-grained-hand-object-dynamics-2025-training-a-video-encoder) ([paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6dd91fec726dbed8915a1fbadd91d1d2-Abstract-Conference.html)) | 2025, ICLR | Better video/action representations | Detector + LLM-produced detailed HOI text, motion adapter | **High**: feasible supervised/perception bridge |
| [SL-HOI](#sl-hoi-2026-open-vocabulary-human-object-interaction-detection) ([paper](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Streamlined_Open-Vocabulary_Human-Object_Interaction_Detection_CVPR_2026_paper.html)) | 2026, CVPR | Human–object pairs + unseen interaction verbs | Frozen DINOv3 visual/text features with trainable HOI head | Medium: open action–object composition, but **static human-level** |
| [Ego4D Hands & Objects](#ego4d-hands--objects-2022-object-state-change-keyframes) ([benchmark](https://ego4d-data.org/docs/benchmarks/hands-and-objects/)) | 2022, benchmark | PRE/PNR/POST state-change frames; target boxes | Temporal/spatial annotations around object transformations | **High**: evidence for state changes |
| [HOI4D](#hoi4d-2022-category-level-4d-interactions) ([paper](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_HOI4D_A_4D_Egocentric_Dataset_for_Category-Level_Human-Object_Interaction_CVPR_2022_paper.html)) | 2022, CVPR | 3D object/hand pose, segmentation, action intervals | Multi-category RGB-D 4D annotations | Medium: richer geometry, additional sensor requirement |
| [ARCTIC](#arctic-2023-two-hands-and-articulated-objects) ([paper](https://openaccess.thecvf.com/content/CVPR2023/html/Fan_ARCTIC_A_Dataset_for_Dexterous_Bimanual_Hand-Object_Manipulation_CVPR_2023_paper.html)) | 2023, CVPR | 3D bimanual pose, object articulation and contact | Dense synchronized hand/object meshes | Medium: manipulating hinged equipment |
| [HaMeR](#hamer-2024-monocular-three-dimensional-hand-mesh) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Pavlakos_Reconstructing_Hands_in_3D_with_Transformers_CVPR_2024_paper.html)) | 2024, CVPR | 3D hand mesh from cropped RGB | Large ViT and scaled annotated hands | Medium: finger state; no object identity/action |
| [HOT3D](#hot3d-2025-three-dimensional-hand-and-rigid-object-tracking) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Banerjee_HOT3D_Hand_and_Object_Tracking_in_3D_from_Egocentric_Multi-View_CVPR_2025_paper.html)) | 2025, CVPR | 3D hand/object/camera trajectories | Synchronized headset views and mocap ground truth | Medium: strong 3D reference, different sensors |
| [HD-EPIC](#hd-epic-2025-long-term-object-movement-and-3d-grounding) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Perrett_HD-EPIC_A_Highly-Detailed_Egocentric_Video_Dataset_CVPR_2025_paper.html)) | 2025, CVPR | Fine actions, object movements, gaze/hand masks | Dense unscripted task and object histories | **High**: what existing VLMs miss in realistic scenes |
| [OWL-ViT](#owl-vit-2022-detection-from-text-and-visual-exemplars) ([paper](https://research.google/pubs/simple-open-vocabulary-object-detection-with-vision-transformers/)) | 2022, ECCV | Open-vocab text-conditioned object boxes | Contrastively pretrained ViT adapted to detection | Medium: unfamiliar equipment nouns |
| [Grounding DINO](#grounding-dino-2024-text-guided-grounded-object-boxes) ([paper](https://mlanthology.org/eccv/2024/liu2024eccv-grounding/)) | 2024, ECCV | Boxes matching words/phrases | Image–text feature fusion and region grounding | **High**: targeted evidence retrieval, not action completion |
| [YOLO-World](#yolo-world-2024-efficient-open-vocabulary-detection) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.html)) | 2024, CVPR | Open-vocab boxes | Region–text contrastive training, reparameterized inference | Medium: efficient label expansion |
| [YOLOE](#yoloe-2025-text-visual-and-prompt-free-detection) ([paper](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_YOLOE_Real-Time_Seeing_Anything_ICCV_2025_paper.html)) | 2025, ICCV | Text-, visual-, prompt-free boxes/masks | Prompt embedding alignment and efficient dense prediction | **High**: existing SteMy open-vocab probe |
| [YOLO26](#yolo26-2026-closed-vocabulary-detection-and-deployment) ([official documentation](https://docs.ultralytics.com/models/yolo26)) | 2026, official release / benchmark | Closed-set boxes; optional other task heads | Small-target training, optional NMS-free head | **High**: our completed FineBio detector |
| [SAM 2](#sam-2-2025-prompted-video-mask-propagation) ([paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html)) | 2025, ICLR | Prompted object masks over video | Visual memory and interaction corrections | High if object outlines or track-based evidence needed |
| [SAM 3](#sam-3-2026-concept-prompted-detection-segmentation-and-tracking) ([paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html)) | 2026, ICLR | All instances matching a noun/exemplar across time | Shared perception model, concept presence and memory tracking | **High**: newer unified open-vocab alternative |
| [XMem](#xmem-2022-multi-timescale-video-mask-memory) ([paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/568_ECCV_2022_paper.php)) | 2022, ECCV | Mask tracking through long video | Sensory/working/long-term feature memory | Medium: long occluded object identities |
| [Cutie](#cutie-2024-object-level-video-mask-memory) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html)) | 2024, CVPR | Video object masks | Object-query memory + pixel details | High if identical lab tools cause tracking confusion |
| [SAM2Long](#sam2long-2025-long-horizon-mask-hypotheses) ([paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_SAM2Long_Enhancing_SAM_2_for_Long_Video_Segmentation_with_a_ICCV_2025_paper.pdf)) | 2025, ICCV | Longer video masks | Multiple memory hypotheses / training-free tree | Medium: correct drift after occlusions |
| [ByteTrack](#bytetrack-2022-associating-even-low-confidence-boxes) ([paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php)) | 2022, ECCV | 2D tracked box identity across frames | High/low-score detection association | High if instance identity matters; benchmark is people |
| [CoTracker](#cotracker-2024-joint-point-trajectories) ([paper](https://co-tracker.github.io/)) | 2024, ECCV | Tracked pixel trajectories and visibility | Joint point correlations, optional online mode | Medium: fine motion cues without semantic object class |

## 2. Individual paper summaries and evaluation

### 100 Days of Hands (2020): Contact and active-object localization

**Question and output.** Shan et al. ask whether a model can infer from an RGB frame **where each hand is**, **which side** it belongs to, **whether it contacts something**, and **which object it touches**. This is more informative than a conventional object detector that merely lists `hand` and `pipette` boxes.

**Method.** The dataset comprises about **100,000 contact-annotated images** sampled from extensive internet footage (approximately **131 days** of source recordings). A CNN-style detector predicts hand boxes, left/right labels, contact-state classes, and a **relative vector from the hand to the contacted object's center**, which is used to associate the hand with an object box. The contact-state taxonomy distinguishes no contact, self-contact, other-person contact, fixed-object contact and portable-object contact. The vector helps resolve *which* nearby object is active rather than assuming the nearest visible object is being handled.

**Evaluation.** The CVPR 2020 paper evaluates hand detection and interaction localization on its annotated frames, including the ability to retrieve the contacted object. These **framewise** predictions do not state whether a temporal action such as *aspirate* or *dispense* occurred, and camera perspective and annotation source are far from a gloved molecular biology bench.

**SteMy assessment.** A particularly useful conceptual baseline for mapping `hand → contacted laboratory object`. In a scene with two adjacent microtubes, proximity alone may attach the right hand to the wrong tube. A contact classifier and object association model could provide extra evidence **if** FineBio VLM evaluations reveal role errors. It should not be required before testing direct VLM recognition. [Paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Shan_Understanding_Human_Hands_in_Contact_at_Internet_Scale_CVPR_2020_paper.html); [100DOH dataset](https://fouheylab.eecs.umich.edu/~dandans/projects/100DOH/).

### EgoHOS (2022): Interacting hand and object segmentation

**Problem.** Two tools can overlap or be adjacent in an egocentric view. Rectangle boxes often include distracting pixels, and a generic segmentation model may not distinguish **active** objects from background equipment.

**Data and architecture.** EgoHOS supplies **11,243 labeled egocentric frames** with pixel masks for hands and objects interacting with the left hand, right hand or both; it also annotates **direct contact versus indirect interaction** and detailed boundaries between hand and object. Its baseline uses multi-stage semantic segmentation and hand–object context, with **context-aware compositional augmentation** that places realistic hand-object pairs into different backgrounds to improve out-of-distribution behavior. It includes a separately sampled YouTube out-of-domain set for testing.

**Results and limits.** The ECCV 2022 study reports better contact-aware segmentation than comparison systems and qualitative/quantitative benefit for hand-state and action applications. Metrics are **pixel segmentation IoU/related mask measures**, not verb/affected-object accuracy in FineBio, and its annotations are selected frames rather than uninterrupted track identities.

**SteMy assessment.** Relevant if a VLM repeatedly confuses a hand with nearby tools or picks the wrong active tube. Contact-boundary supervision gives more precise spatial evidence than whole-frame classification. But even an accurate mask of a hand holding a pipette cannot establish that a plunger was depressed or that liquid transferred. [Paper](https://arxiv.org/abs/2208.03826); [code and annotations](https://github.com/owenzlz/EgoHOS).

### VISOR (2022): Object masks and hand relations across long video

**Research question.** How can a system identify and follow **the same physical objects** through a long egocentric task while recording changes in object state and hand contact?

**Data.** The NeurIPS Datasets & Benchmarks paper extends EPIC-KITCHENS with about **271,600 manually labeled masks** over **50,700 frames**, **9.9 million interpolated masks**, **67,000 hand–object relations**, **257 semantic object classes** and **36 hours from 179 videos**. Sparse manual masks are supplemented by automatic interpolation; **interpolated labels are not equivalent to independently checked human masks**. The project separately evaluates video object segmentation (VOS), single-frame hand–object segmentation and a long-term provenance task ("where did this come from?").

**Mechanism.** In VOS an initial set of object masks specifies the identities to follow through later frames. Hand–object segmentation requires naming which visible objects interact with each hand; a provenance question tracks identity and transformation over longer sequences. The masks attach an action narrative to **physical instances**, which is different from recognizing only the class `tube` in each frame.

**Evaluation and transfer.** VISOR provides mask-based overlap and interaction measures; success does not imply correct biochemical outcome or manipulation type. Its source is **home kitchen footage**, including transformations (e.g., flour to dough) unlike many lab containers. Its data release uses **CC BY-NC 4.0** as listed by the data repository.

**SteMy assessment.** A strong reference for future *sample/tube identity continuity*: the red-capped tube handled at 00:30 should remain distinct from a different red-capped tube at 02:00, even if their detector labels match. If this matters for logs, tracking needs a verified instance-level evaluation; plain class AP is insufficient. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/590a7ebe0da1f262c80d0188f5c4c222-Paper_Datasets_and_Benchmarks.pdf); [official dataset](https://epic-kitchens.github.io/VISOR/).

