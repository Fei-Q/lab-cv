> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28) as an implementation-planning authority.** This literature review remains a usable historical research reference, **not an obsolete factual source**. Current approved architecture: **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](../archive/historical_decisions/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Paper findings and source citations below are preserved.

---

# [SUPERSEDED] 04. Hand–Object Perception & Interaction

**Literature review | November 15, 2026**  
**Purpose:** Explain and critically compare methods for detecting hands and laboratory equipment, recognizing *which* objects a hand interacts with, tracking objects through a procedure, identifying contact or object-state changes, and supporting fine-grained action recognition.  
**Scope:** RGB hand/object perception; open-vocabulary localization; video masks and identity tracking; hand–object relations; selected 3D manipulation research. Full video temporal models, general VLM prompting, and procedural error reasoning are treated in [Topics 02](./02_video_action_temporal_models.md), [03](./03_video_language_models_grounding.md), and 05 (planned). For laboratory-specific benchmarks see [Topic 01](./01_laboratory_procedure_understanding.md). This is a **research reference**, not a decision to add a multi-model perception pipeline. The [active SteMy roadmap](../archive/historical_decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) remains offline-first and VLM-first.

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
| [Hand–object contact and state learning](#handobject-contact-and-state-learning-2024-supervision-for-recognition) ([paper](https://openaccess.thecvf.com/content/WACV2024/papers/Shiota_Egocentric_Action_Recognition_by_Capturing_Hand-Object_Contact_and_Object_State_WACV_2024_paper.pdf)) | 2024, WACV | Improved clip action label | Contact-focused paired training + framewise state supervision | **High**: tests if interaction supervision helps action accuracy |
| [Fine-grained Hand–Object Dynamics / HOD](#fine-grained-handobject-dynamics-2025-training-a-video-encoder) ([paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6dd91fec726dbed8915a1fbadd91d1d2-Abstract-Conference.html)) | 2025, ICLR | Better video/action representations | Detector + LLM-produced detailed HOI text, motion adapter | **High**: feasible supervised/perception bridge |
| [SL-HOI](#sl-hoi-2026-open-vocabulary-humanobject-interaction-detection) ([paper](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Streamlined_Open-Vocabulary_Human-Object_Interaction_Detection_CVPR_2026_paper.html)) | 2026, CVPR | Human–object pairs + unseen interaction verbs | Frozen DINOv3 visual/text features with trainable HOI head | Medium: open action–object composition, but **static human-level** |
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

**SteMy assessment.** A strong reference for future *sample/tube identity continuity*: the red-capped tube handled at 00:30 should remain distinct from a different red-capped tube at 02:00, even if their detector labels match. If this matters for logs, tracking needs a verified instance-level evaluation; plain class AP is insufficient. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/590a7ebe0da1f262c80d0188f5c4c222-Paper-Datasets_and_Benchmarks.pdf); [official dataset](https://epic-kitchens.github.io/VISOR/).


### Hand–Object Contact and State Learning (2024): Supervision for recognition

**Research question.** Can an action classifier learn **what the hand touches** and **how the object changes** instead of relying on irrelevant scene appearances that correlate with the action label?

**Method.** Shiota et al. propose two complementary training strategies. **Hand–Object Contact Learning (HOCL)** trains a normal video classifier collaboratively with a companion classifier trained on video emphasizing hands and interacting objects. Their paired supervision encourages the RGB model's features to attend to physical manipulation. **Object State Learning (OSL)** adds a framewise auxiliary prediction task about the contacted object's state (e.g., open versus closed). The action network is still trained to predict the **clip-level action class**; the extra losses influence its representation rather than automatically generating a contact graph or an event log.

**Results.** WACV 2024 reports **up to 2.24 percentage-point** action accuracy improvement on EGTEA, **3.97 points** on MECCANO and **1.49 points** on EPIC-KITCHENS-100 using SlowFast or Video Swin test configurations. These are improvements against matched baselines on **those domains**, not predicted gains for FineBio. The contact/state training is jointly changed, so the result does not justify attributing every gain exclusively to hand segmentation quality or a specific detector architecture.

**SteMy assessment.** This is particularly relevant to the question **whether explicit hand–object evidence genuinely improves action recognition**. It suggests useful *auxiliary supervision* without requiring a separate inference-time tracker: teach a shared model to recognize contact and before/after state, then test whether FineBio verb and object-role accuracy improves. We should first benchmark the raw-video VLM; any subsequent contact auxiliary objective needs **matched training, input frame budget, and role-specific accuracy measurements**. [WACV paper](https://openaccess.thecvf.com/content/WACV2024/papers/Shiota_Egocentric_Action_Recognition_by_Capturing_Hand-Object_Contact_and_Object_State_WACV_2024_paper.pdf).

### Fine-Grained Hand–Object Dynamics (2025): Training a video encoder

**Problem.** Large video representations are often trained with short narrations like "someone makes tea", which omit the small movements and object relations needed to distinguish *take, move, insert, dispense*.

**Architecture and training.** Pei et al. (ICLR 2025) introduce a **Hand–Object Dynamics (HOD) data generation pipeline**. A hand–object detector supplies object/hand localization information; an LLM produces detailed descriptions of how hands and objects move or interact. The resulting *automatically generated* supervisory text teaches **EgoVideo**, a video model with a **lightweight motion adapter** that emphasizes hand–object dynamics, through joint training with broader egocentric supervision. This is **training a video representation**, not directly reconstructing an experiment protocol with observed intervals.

**Evidence.** The authors report gains of **6.3% in EPIC-KITCHENS-100 multi-instance retrieval**, **5.7% in EPIC-KITCHENS-100 classification**, and **16.3% in EGTEA classification** in stated zero-shot settings relative to their compared models. These figures reflect their task-specific metric improvements and baseline choices; they are not FineBio temporal mAP or proof that each LLM-generated motion description corresponds to independently verified hand manipulation. Detector mistakes and generated-label hallucinations can propagate through the HOD data pipeline.

**SteMy assessment.** This supports the hypothesis that specialized **motion/interaction supervision** can enhance otherwise semantic video features. The low-compute analogue would be to use **verified FineBio atomic-operation annotations** as training targets for a selected video VLM, not generate a second synthetic dataset without checks. Consider a motion adapter only if model errors concentrate on fine manipulation after increasing available frame density. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6dd91fec726dbed8915a1fbadd91d1d2-Abstract-Conference.html).

### SL-HOI (2026): Open-vocabulary human–object interaction detection

**Question.** Can a model locate a human–object pair and recognize an **unseen interaction description** without training every verb–object combination as a separate class?

**Method.** SL-HOI (CVPR 2026) uses **DINOv3** as a shared source of (a) visual backbone features useful for localization and (b) text-aligned visual representations useful for open-vocabulary interaction categories. The model introduces learnable **interaction queries** to represent candidate human–object pairs and feeds queries together with backbone visual features into the pretrained model's vision head, reducing the mismatch between separately trained detectors and text encoders. Most DINOv3 parameters remain frozen; the learnable overhead focuses on HOI-specific adaptation.

**Evaluation.** The authors report improvements on **HICO-DET and SWiG-HOI** including held-out/unseen interaction categories. These are **single-image human–object interaction** benchmarks, typically returning boxes for a person and object plus an interaction label. They do not provide FineBio's time interval, **which hand**, 3D contact geometry or verified object-state transition.

**SteMy assessment.** Useful conceptual evidence that a **shared visual representation** can localize objects and learn compositional interaction semantics without bolting a large standalone VLM onto a separate detector. But a standing person's relation to a bicycle in an image is not the same as distinguishing left-hand pipette plunger motion in video. Use it to motivate *future open-vocabulary atomic-operation transfer*, not to replace the currently planned timestamp-supervised VLM experiment. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Streamlined_Open-Vocabulary_Human-Object_Interaction_Detection_CVPR_2026_paper.html).

### Ego4D Hands & Objects (2022): Object state-change keyframes

**Task.** Recognize **when manipulation changes an object's state**, rather than only the identity of an action. The Ego4D benchmark defines three related tasks: **object state-change classification (OSCC)**, **point-of-no-return (PNR) keyframe localization**, and **state-change object detection (SCOD)**.

**Annotations.** For an annotated state-change event, labelers identify a **PRE** frame showing the object before the transition, a **PNR** frame marking the onset of irreversible state change in the benchmark's operational definition, and a **POST** frame after it. Hand/tool/object boxes in these frames indicate which object changed. The videos contain many kinds of activity, such as cleaning, carpentry, baking and crafting. The dataset includes both changing and nonchanging clips for classification; not every ordinary contact or movement causes a labeled state change.

**Method/evaluation.** The benchmark provides baseline models and tests **binary state-change classification accuracy**, **PNR frame distance/time localization**, and **object bounding-box localization**. These measures are complementary: one can locate the correct moving tube but miss whether its cap ended up closed. PNR is not necessarily identical to a FineBio atomic-operation onset, and its physical irreversibility concept is task-defined rather than a universal chemical notion.

**SteMy assessment.** An evidence framework for logging **before/after physical state**: cap open→closed, tip absent→attached, tube absent→present in rack. This is more informative than recognizing that a hand approached the equipment. However, a visually changed state is still not proof of the correct sample contents or volume. It is a sensible later evaluation/auxiliary supervision source if SteMy's operation descriptions systematically overclaim completion. [Official task definitions and annotation schema](https://ego4d-data.org/docs/benchmarks/hands-and-objects/); [Ego4D paper](https://openaccess.thecvf.com/content/CVPR2022/html/Grauman_Ego4D_Around_the_World_in_3000_Hours_of_Egocentric_CVPR_2022_paper.html).

### HOI4D (2022): Category-level 4D interactions

**Research problem.** Recover an egocentric scene as objects and hands **move through 3D space**, including object orientation, per-frame hand pose, segmentation and actions. RGB video alone provides ambiguous 2D projections; paired depth and camera calibration can constrain physically plausible 3D configurations.

**Dataset and tasks.** HOI4D contains **2.4 million RGB-D frames**, about **4,000 sequences**, **nine participants**, **800 different object instances** from **16 categories**, and scenes across **610 indoor rooms** (published CVPR 2022 version). It provides framewise action segmentation, 3D hand pose, object pose, 4D point-cloud/semantic annotations and object meshes. Its benchmark tasks include category-level object pose tracking, point-cloud semantic segmentation and action segmentation. The participant figure in an earlier arXiv draft differs; use the **published paper's nine**.

**Interpretation.** A method that predicts a 3D object orientation with low angle error is not necessarily correctly naming the operation, and a low action segmentation error does not ensure a stable physical instance ID across occlusion. Ground truth is supported by **RGB-D input and 3D annotations**; training or running an RGB-only SteMy model cannot inherit all this sensor evidence.

**SteMy assessment.** A valuable future **geometric reference**, especially if an overhead or headset camera configuration allows stronger pose inference. But engineering a full RGB-D 4D reconstructor for FineBio would substantially expand scope beyond the primary offline step/action/logging goal. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_HOI4D_A_4D_Egocentric_Dataset_for_Category-Level_Human-Object_Interaction_CVPR_2022_paper.html); [project](https://hoi4d.github.io/).

### ARCTIC (2023): Two hands and articulated objects

**Question.** How do **both hands** manipulate an articulated object whose configuration changes (e.g., scissors opening, a laptop lid rotating)?

**Method and outputs.** ARCTIC records synchronized bimanual manipulation with accurate **3D hand meshes, object pose and articulation**, and dynamic contact information across roughly **2.1 million frames**. Its model benchmarks reconstruct hand/object geometry from images while encouraging **contact-aware and physically consistent** hand-object configurations. Hand meshes use parametric geometry and meshes rather than simple left/right image boxes. Articulation models degrees of freedom such as the opening angle of a hinged instrument.

**Evaluation and limitations.** The published CVPR paper evaluates 3D reconstruction, contact consistency and object articulation under its captured objects/sensor configurations. Those measures do not prove semantic action classification, object content or procedure completion. Many disposable laboratory tools are small, transparent or deformable and may violate the dataset's object-model assumptions.

**SteMy assessment.** Particularly relevant to future surgical scissors, hinged centrifuge lids or hand manipulations requiring object-state reasoning. For current FineBio atomic labels, full bimanual 3D mesh reconstruction is **not justified before testing 2D video-VLM recognition**. It could become useful if repeated errors depend on distinguishing contact configurations that 2D crops cannot resolve. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/html/Fan_ARCTIC_A_Dataset_for_Dexterous_Bimanual_Hand-Object_Manipulation_CVPR_2023_paper.html).

### HaMeR (2024): Monocular three-dimensional hand mesh

**Input and task.** HaMeR estimates a **3D parametric hand mesh** from an **RGB hand crop and a known/estimated left/right hand side**. The output includes joints and a MANO-style mesh; it does not inherently produce a pipette bounding box, contact relation or verb.

**Architecture.** A large pretrained **vision transformer** encodes the hand image, and a regression head estimates the parameters of the articulated hand model. Training scales across multiple 2D/3D hand datasets, with annotations suited to occluded and in-the-wild images. The released project reports that independent per-frame inference often yields visually smooth sequences, but **temporal smoothness is not a learned guarantee of persistent hand identity**.

**Results.** CVPR 2024 reports improvements over prior monocular 3D hand-pose baselines and includes an in-the-wild keypoint test set (HInt). The model's qualitative examples include gloves and occlusions. Nevertheless, glove appearance and tool occlusion can still degrade per-joint accuracy, and a 3D pose estimate is ambiguous in scale/depth under monocular perspective.

**SteMy assessment.** Use only if a failure study establishes that **finger posture or plunger motion** is critical and not recoverable with ordinary video resolution or VLM crop inspection. A hand pose head could supply motion features to a temporal model, but a plausible 3D hand mesh is not equivalent to proving contact or reagent transfer. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Pavlakos_Reconstructing_Hands_in_3D_with_Transformers_CVPR_2024_paper.html); [model](https://geopavlakos.github.io/hamer/).

### HOT3D (2025): Three-dimensional hand and rigid-object tracking

**Research question.** Can vision models maintain physically consistent **3D trajectories of hands and manipulated objects** through an egocentric video rather than merely identifying which object class appears?

**Dataset.** HOT3D contains over **833 minutes (about 13.9 hours)**, **3.7+ million multi-view images**, **19 participants**, and **33 rigid objects**. It provides synced Project Aria/Quest 3 streams, camera calibration, gaze/point-cloud signals, 3D hand/object poses and scanned object meshes. A marker-based motion-capture system supports ground-truth hand/object poses. The paper and benchmarks address both reconstruction/pose and persistent object tracking.

**Evaluation.** This is a high-quality 3D physical tracking benchmark, but its output **3D coordinate or rotation error** cannot be compared with FineBio 2D object AP, step segmentation F1 or atomic-operation mAP. Its rigid-object assortment is not specifically scientific laboratory equipment; accurate 3D pose may be difficult to generalize to transparent tubes and consumables.

**SteMy assessment.** A resource for eventual instance-level **sample container history** or camera-placement research. It does not justify buying additional sensors or training a full rigid-body pose pipeline before having an accurate offline laboratory procedure recognizer. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Banerjee_HOT3D_Hand_and_Object_Tracking_in_3D_from_Egocentric_Multi-View_CVPR_2025_paper.html); [project](https://facebookresearch.github.io/hot3d/).

### HD-EPIC (2025): Long-term object movement and 3D grounding

**Research problem.** Evaluate fine-grained activity and physical object history in **unscripted real environments**, not short staged clips. The benchmark specifically ties actions, physical movement, gaze, sounds and kitchen steps to a 3D scene representation.

**Dataset and assessment.** HD-EPIC contains **41 hours**, around **59,000 fine-grained actions**, **19,900 object movements**, many hand/instance masks, and a **26,000-question** video-QA benchmark. It is recorded in **nine kitchens** with 3D digital-twin reconstructions. Movements have temporal intervals and beginning/end boxes, including put-down and pick-up events, offering a closer proxy to the physical-history requirements of laboratory sample tracking.

**Results and limitation.** In CVPR 2025, the authors report **37.0% VQA accuracy** for a strong Gemini Pro long-context model in their setup, demonstrating difficulty even with large-scale video understanding. On its long-term VOS test, the paper reports **SAM 2 overall J&F 47.4** and **Cutie 48.6**, but hand masks are much easier (**SAM 2 J&F 89.1**) than object masks (**27.0**). Those percentages are **mask segmentation quality** on a different dataset, not object-detection AP and not FineBio operation recognition. The benchmark remains kitchen-based, so its data does not demonstrate zero-shot laboratory correctness.

**SteMy assessment.** Among the best empirical reasons to treat **persistent object identity as a distinct hard problem**. SAM 2 can track hands reasonably while losing small/occluded objects under long horizons. If SteMy logs "the same tube was transferred twice", that statement requires instance tracking or other verifiable evidence, not merely a `micro_tube` category repeated in two frames. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Perrett_HD-EPIC_A_Highly-Detailed_Egocentric_Video_Dataset_CVPR_2025_paper.html); [dataset](https://hd-epic.github.io/).


### OWL-ViT (2022): Detection from text and visual exemplars

**Question.** How can a detector recognize object categories described by **arbitrary text phrases**, rather than only the 80 COCO categories it was trained to classify?

**Architecture.** OWL-ViT starts from a **contrastively pretrained vision–text transformer**. Image patches produce spatial features, while text phrases such as "pipette" or "transparent tube" produce text embeddings. A lightweight detection head predicts object **boxes** and compares each object's representation against the requested text labels. A second usage mode can specify an object using a **reference image exemplar**. Training includes image–text pretraining and then box-supervised detection adaptation. Importantly, an "open" vocabulary still relies on the semantic and visual concepts represented in pretraining; it does not guarantee recognition of obscure lab devices.

**Evaluation.** ECCV 2022 tests **zero-shot** text-conditioned and **one-shot** image-conditioned detection and analyzes scaling. Performance is measured as **box AP or recall on chosen datasets and noun categories**, not FineBio verb accuracy or temporal contact state. Larger models and broader pretraining can improve open-vocabulary coverage but increase resource cost.

**SteMy assessment.** Relevant if the FineBio detector's **35 categories** are too restrictive and the VLM can name an unseen object but cannot locate it. A reference image of a specialized tool can sometimes be more discriminative than an ambiguous name. However, a text prompt "microcentrifuge tube containing reagent A" cannot visually verify invisible reagent identity simply by detecting the tube. [ECCV publication](https://research.google/pubs/simple-open-vocabulary-object-detection-with-vision-transformers/); [code](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit).

### Grounding DINO (2024): Text-guided grounded object boxes

**Task.** Grounding DINO detects **bounding boxes corresponding to provided nouns or referring expressions**. Unlike an object detector with a fixed list of outputs, its categories may be expressed as natural language; unlike a general VLM that says "pipette", it returns a spatially localized candidate.

**Architecture.** The model combines DINO-style transformer detection with **three image–text fusion stages**: a cross-modal **feature enhancer** (align image and words), **language-guided query selection** (choose candidate locations relevant to the phrase), and a cross-modal **decoder** that refines boxes and matches them with text tokens. Pretraining combines labeled boxes, referring-expression grounding and caption data. Inference requires a query or candidate label set; it does not autonomously decide which procedural event was performed.

**Evaluation.** The ECCV 2024 paper reports **52.5 box AP on COCO under its zero-shot protocol** and **26.1 mean AP on the ODinW zero-shot evaluation**, explicitly defining zero-shot as not training on the test dataset's training split. These scores use general categories and image detection benchmarks; zero-shot within COCO is not proof of unseen equipment robustness in FineBio. In particular, thin pipette tips, reflective glass and overlapping hands are difficult cases for standard box localization.

**SteMy assessment.** A useful tool for **evidence retrieval or weak annotation**: given a suspected operation, locate relevant tools in higher-resolution frames. Its value should be measured by whether grounding the image **improves VLM manipulated/affected object classification or reduces unsupported claims**, not by replacing a production model with a second detector by default. [ECCV paper](https://mlanthology.org/eccv/2024/liu2024eccv-grounding/); [code](https://github.com/IDEA-Research/GroundingDINO).

### YOLO-World (2024): Efficient open-vocabulary detection

**Research problem.** Large image–text detection transformers can recognize varied categories but may be computationally expensive for frequent camera-frame analysis. YOLO-World asks whether open-vocabulary classification can be combined with a fast YOLO-style detector.

**Method.** The network uses a **reparameterizable vision–language feature pyramid (RepVL-PAN)** to combine image feature maps with text embeddings. **Region–text contrastive training** moves the representation of a region closer to its true category text and farther from competing descriptions. For a fixed chosen vocabulary, text features can be prepared/reparameterized for efficient inference, reducing repeated text-encoder overhead. The output is a collection of class scores and 2D boxes, not temporal identity or physical contact.

**Results.** CVPR 2024 reports **35.4 AP on LVIS** at **52 FPS on one V100**, under the paper's stated model and inference environment. AP here measures open-vocabulary instance/object detection with text label choices; FPS excludes laboratory-video decoding and any downstream procedure analysis. Comparing this number directly to Grounding DINO's **COCO** AP is meaningless because datasets and categories differ.

**SteMy assessment.** A plausible open-vocabulary alternative when detector portability matters, especially if we need efficient detection of new microscope or reagent-container categories. First compare against **a fixed FineBio held-out object set** and unseen-equipment clips with the *same labeling and AP metric*. Open vocabulary can still produce many false positives when prompts share nouns ("tube", "test tube", "microtube") or the visual differences are subtle. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.html); [code](https://github.com/AILab-CVC/YOLO-World).

### YOLOE (2025): Text, visual and prompt-free detection

**Problem.** Open-vocabulary detection from text alone can fail on categories that are hard to describe precisely. An experimenter may instead provide **an exemplar crop**, or may not know in advance what object categories exist in a scene.

**Architecture.** YOLOE (ICCV 2025) extends a YOLO family detector with three inference modes: **text prompts**, **visual exemplars**, and a **prompt-free** mode. A **reparameterizable region–text alignment (RepRTA)** module adjusts text embeddings during training yet keeps inference efficient. A visual prompt encoder matches image examples to regions, while a semantic branch supports prompt-free discovery/segmentation of objects. These mechanisms modify *category/region localization*, not recognition of which hand performed an atomic operation.

**Evaluation.** The paper evaluates open-vocabulary detection and segmentation across standard visual object datasets, assessing both accuracy and inference efficiency under its selected prompt modes. The benchmarks cannot be treated as evidence of correct **manipulated/affected object roles** or temporal action intervals in FineBio. Performance must be compared under identical vocabulary/exemplar selections; querying ten very specific tool descriptions is not equivalent to prompting "all laboratory equipment."

**SteMy assessment.** We already ran a preliminary **YOLOE open-vocabulary probe** in our earlier experiments; those exploratory results should be retained but **not treated as a full standardized comparison** unless their prompt lists, evaluation data and metrics are documented. YOLOE is most relevant for future **equipment category generalization** without retraining a closed-set detector for every lab. It is not necessary for the first offline VLM step/action benchmark. [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_YOLOE_Real-Time_Seeing_Anything_ICCV_2025_paper.html); [official usage documentation](https://docs.ultralytics.com/models/yoloe/).

### YOLO26 (2026): Closed-vocabulary detection and deployment

**What it actually does.** YOLO26 is a family of **image object detectors**, with additional variants for segmentation, classification and pose. Given one image, the closed-vocabulary detector predicts labeled boxes and scores. Its network comprises a **backbone** (spatial features), **feature fusion neck**, and **detection head** at several scales. It does **not** by itself connect an observed pipette to a person's right hand or infer a step timeline.

**Training and inference.** The 2026 Ultralytics release introduces a lighter head, direct box regression without Distribution Focal Loss, and a training recipe including **small-target-aware assignment**. It offers both a traditional **one-to-many detection head** (default inference with non-maximum suppression, NMS) and an optional **one-to-one head** that can run without NMS using `nms=False`. A claim that YOLO26 is always NMS-free would therefore be inaccurate. The family also has **YOLOE-26** open-vocabulary versions, which are distinct from the ordinarily closed-set `yolo26s.pt` checkpoint.

**Benchmark interpretation.** Ultralytics reports **YOLO26s box AP50:95 48.6 on COCO** and **~2.5 ms T4 TensorRT inference** at 640 px in its stated optimized environment. This is a **vendor-provided release benchmark**, not an independent biological detector experiment and not full video-system latency. Its implementation and some weights are **AGPL-3.0 or commercial enterprise licensed**, so future product integration needs a license review.

**SteMy results.** Our earlier FineBio YOLO26s run reported approximately **box mAP50 0.732**, **mAP50:95 0.532** on **183 validation images** for its **35 hand/equipment classes**. Those are **existing local experiment results in the active roadmap**, not newly reproduced here; they require checkpoint, data split and category breakdown verification before publication. High average object AP can conceal missed transparent pipette tips or similar vessels. The next experiment should ask **whether this spatial detector improves FineBio step/atomic action predictions**, not spend more GPU hours marginally improving box AP. [Official YOLO26 documentation and provenance](https://docs.ultralytics.com/models/yolo26); [technical report](https://arxiv.org/abs/2606.03748).


### SAM 2 (2025): Prompted video mask propagation

**Problem.** A user can identify a relevant object on one frame, but drawing an accurate mask on every subsequent frame of a long recording is impractical.

**Architecture.** SAM 2 receives a **point, box or mask prompt** for a target object, extracts image features and predicts a pixelwise mask. In video mode it adds a **memory module** containing encoded information about the object from earlier prompted/predicted frames; subsequent frames attend to this memory to propagate the object's segmentation and identity. A scientist can correct a mask on a later frame, and the updated memory informs other frames. The model is **promptable**: unlike a class detector, it does not inherently identify and name every tool in a frame from natural-language categories.

**Training and evaluation.** Initially released in 2024 and published at **ICLR 2025**, SAM 2 introduces a large video mask dataset and a human-in-the-loop annotation/data engine. The authors report stronger video segmentation while requiring **three times fewer human corrective interactions** than compared systems, and image segmentation with **sixfold faster inference** than the original SAM in their tested setup. The interaction comparisons depend on task and user protocol, and neither metric is FineBio action accuracy.

**SteMy assessment.** Useful for **offline high-quality object annotations** or following a selected tube/pipette through a short sequence, especially when a VLM can identify the interval needing reinspection. It does not directly identify action verbs, distinguish physically identical object instances after long occlusion with certainty, or verify transferred liquid. Extra segmentation should be added only if it improves a diagnosed recognition/logging failure. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html); [code](https://github.com/facebookresearch/sam2).

### SAM 3 (2026): Concept-prompted detection, segmentation and tracking

**Question.** Can a single promptable system find **every instance of a specified visual concept** and follow them across video, instead of requiring a manual click on each object or separately linking a detector to a mask tracker?

**Architecture.** SAM 3 extends the SAM family from *promptable visual segmentation* to **promptable concept segmentation (PCS)**. It accepts **short text phrases**, exemplar images, and spatial prompts, and predicts **all matching object instances**, their masks and identities over time. An image-level detector and a **memory-based video tracker** share a visual backbone. A **concept-presence head** explicitly estimates whether the described concept is present, reducing false positive matching when similar text phrases are offered. Its SA-Co dataset/benchmark includes extensive hard-negative concepts and videos.

**Evidence.** The paper appeared at **ICLR 2026** after a late-2025 research release. The authors report about **2× accuracy relative to compared systems** on the new promptable concept segmentation benchmark, with code and checkpoints released. This comparison is on **SA-Co's task and category distribution**, not FineBio or a full procedural tracking system. Open-vocabulary noun segmentation does not imply grounding of action verbs, contact state or unseen laboratory *reagent identities*.

**SteMy assessment.** SAM 3 is a more integrated **2026 alternative** to a hand-built Grounding DINO → SAM 2 → tracker stack for locating and following new tools. If object identity/evidence is the observed bottleneck, compare SAM 3 *directly* against such a pipeline, YOLOE and our existing YOLO26s on the same laboratory frames. Its broader vocabulary may help with novel equipment, but cannot resolve two physically identical tubes after a complete tracking interruption without further contextual evidence. This review does **not** recommend replacing the VLM-first action model with SAM 3. [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html); [code](https://github.com/facebookresearch/sam3).

### XMem (2022): Multi-timescale video mask memory

**Research problem.** Video object segmentation may require following an object for many minutes, but a naive memory that stores features for every frame eventually exhausts memory or contains too many redundant exemplars.

**Architecture.** XMem distinguishes **sensory memory** (immediate recent frames), **working memory** (selected reliable spatial details), and **long-term memory** (compressed historical features). A **memory potentiation** or consolidation process promotes informative examples into longer-term storage while discarding redundancy. Future frame masks are inferred by reading correspondences between the current frame and these stored object features. This makes memory growth more manageable than retaining all prior frames.

**Evidence.** ECCV 2022 reports stronger long-video mask-tracking performance against contemporaneous VOS methods while maintaining short-video competitiveness. The masks are defined by an **earlier annotated/prompted object**, not automatically assigned a correct laboratory object category, chemical identity or procedure role.

**SteMy assessment.** Relevant to **same-object continuity across long experiments**. However, memory drift is a known issue: if a mask wrongly switches from tube A to similar tube B, later masks may preserve the wrong association. A plausible track is not proof of physical identity. For offline logging, the system could retain the original footage and request human correction instead of silently carrying forward an uncertain ID. [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/568_ECCV_2022_paper.php); [project](https://hkchengrex.github.io/XMem).

### Cutie (2024): Object-level video mask memory

**Problem.** Pixel-to-pixel mask propagation can mistake one object for a visually similar neighbor, particularly under occlusion and clutter. A model needs to remember **which object** it tracks rather than only which pixels look alike.

**Method.** Cutie stores a small set of learned **object queries** as high-level identities and reads them into high-resolution pixel features through an **object transformer**. It retains local mask detail while adding object-level semantic consistency, and uses foreground/background masked attention to distinguish tracked objects from distractors. This is still **video object segmentation**, not proof of a specific hand contact or action.

**Evidence.** The CVPR 2024 paper reports **+8.7 J&F on MOSE versus XMem**, with comparable running time, and **+4.2 J&F versus DeAOT**, while running approximately three times faster in the latter comparison. `J&F` averages region intersection-over-union and contour quality for propagated masks, not an object identity certification or action label correctness. Different VOS benchmarks (MOSE, DAVIS, HD-EPIC) differ greatly in occlusion and distractors; one published gain is not universal.

**SteMy assessment.** One possible tracker if a key issue is linking a manipulated tube across brief occlusions; the **HD-EPIC** findings above show that even Cutie and SAM 2 can struggle with real long-term object tracks. Test on visually similar laboratory vessels, not only well-separated foreground objects. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html); [code](https://hkchengrex.com/Cutie/).

### SAM2Long (2025): Long-horizon mask hypotheses

**Problem.** In a greedy mask tracker, the **best-scoring mask in the current frame** becomes the memory input for later frames. A temporary mistake can therefore accumulate: after a hand occludes the tube, its mask may jump to a different tube and stay there.

**Method.** SAM2Long adds a **training-free memory tree** to SAM 2 that preserves **multiple candidate histories** rather than committing immediately to one. It uses an **uncertainty-aware memory selection** mechanism to reduce the effect of unreliable frames, and favors globally plausible sequences across time. The underlying visual encoder does not need to be retrained for this method.

**Evidence.** The ICCV 2025 paper reports improvements on challenging **long-term video segmentation** benchmarks relative to base SAM 2. It does not measure whether the learned temporal identity matches a sample barcode or correct laboratory experiment record. The extra candidate histories also incur inference/memory overhead compared with one greedy path.

**SteMy assessment.** Useful *only if* our evidence ledger needs persistent physical object instances and we observe mask drift after occlusion. It motivates preserving **uncertainty over identity**, rather than converting a confident-looking VOS track into an absolute scientific claim. [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_SAM2Long_Enhancing_SAM_2_for_Long_Video_Segmentation_with_a_ICCV_2025_paper.pdf).

### ByteTrack (2022): Associating even low-confidence boxes

**Task.** A standard detector yields independent boxes on each frame. Multi-object tracking must decide whether a new box represents **the same physical instance as one seen earlier**. This is an association problem and does not by itself infer how the object was manipulated.

**Method.** ByteTrack forms short tracks from detector outputs and uses **two-stage association**: high-confidence boxes are associated first, then low-confidence boxes are considered to recover genuine detections partly hidden by occlusion. A track's motion/geometric consistency helps reject background detections. This counters the common failure of dropping all low-score boxes, which fragments a track when an object becomes less visible.

**Evidence.** ECCV 2022 reports **MOTA 80.3, IDF1 77.3 and HOTA 63.1 on MOT17**, about **30 FPS on a V100** in the paper's implementation, plus results on other multi-person tracking datasets. The principal evaluation is **people tracking**, not many small, visually identical tubes. MOTA emphasizes false/missed detections and identity errors; IDF1 assesses identity consistency; HOTA balances detection/association. Those values cannot be transferred numerically to FineBio.

**SteMy assessment.** If we retain YOLO26s or YOLOE, ByteTrack can assign provisional IDs to boxes across nearby frames with little additional model training. But identical tubes undergoing prolonged occlusion can still **swap IDs**. A persistent tracker ID is a hypothesis, not verified sample identity. In the initial offline protocol model, only introduce it if event-level conclusions depend on distinguishing *which* tube was handled. [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php); [code](https://github.com/FoundationVision/ByteTrack).

### CoTracker (2024): Joint point trajectories

**Research question.** Can we track the same **image surface points** across video, including through partial occlusion, by reasoning about multiple points jointly rather than independently?

**Architecture.** CoTracker uses a transformer-like architecture to update many **2D point trajectories and visibility predictions simultaneously**. Correspondences between points constrain one another; joint updates and virtual tracks improve matching, especially when motion is complex. The official ECCV 2024 implementation also supports an online approximation, and later CoTracker3 updates use improved pseudo-labeling, but these are not the same version as the original study.

**Evidence.** The project compares **point tracking metrics** on TAP-Vid/DAVIS-type benchmarks, where a predicted location is correct only when close to an annotated trajectory and the visibility status matches. This is **not** object-category AP or operation accuracy. A tracked point on the hand and another on a tube can move together without establishing actual grasp, pressure or liquid transfer.

**SteMy assessment.** Useful for microscopic motion cues (e.g., slight pipette plunger displacement) if visual inspection shows the VLM loses the temporal signal. A point tracker does not need a noun vocabulary but requires careful selection of object/hand points and may fail under reflections, transparency or camera motion. A dense point-flow system is a **possible specialist diagnostic**, not the default action model. [ECCV project/paper](https://co-tracker.github.io/); [implementation](https://github.com/facebookresearch/co-tracker).


## 3. Overall comparison and evaluation

### 3.1 What the methods actually solve, how they differ, and where they fail

The reviewed approaches are best compared as **different levels of evidence**, not competing versions of a universal "hand–object understanding" model.

| Problem | Input → output | Representative methods | Valid native evaluation | What it does **not** establish |
| --- | --- | --- | --- | --- |
| **Closed-set object detection** | Frame → boxes + known classes | YOLO26 | Per-class box AP, AP50, AP50:95, small-object recall | Contact, temporal identity, action or sample contents |
| **Open-vocabulary grounding** | Frame + noun/text or exemplar → boxes | OWL-ViT, Grounding DINO, YOLO-World, YOLOE | Open-vocab box AP, zero-shot/novel-class AP | Unknown text phrase correctly describes the object, correct use or condition |
| **Promptable masks/segmentation** | Image/video + object prompt → pixels and identities | SAM 2, SAM 3, XMem, Cutie, SAM2Long | Mask Jaccard IoU (`J`), boundary `F`, `J&F` | Chemical identity, contact force, verb class |
| **Instance and point tracking** | Sequence of boxes/masks/points → trajectories and identities | ByteTrack, CoTracker, HOT3D | IDF1/HOTA, mask `J&F`, point accuracy, 3D pose error | A persistent ID is necessarily the same physical sample after full occlusion |
| **Contact/interaction detection** | Frame(s) + hand/object features → interacting pair/hand side/contact | 100DOH, EgoHOS, VISOR, SL-HOI | Hand/contact AP, pair/HOI mAP, interaction mask IoU | Pipette action, sequence of operations or outcome |
| **Object-state recognition** | Before/after/transition frames → state-change presence/type and PNR | Ego4D FHO, contact+state learning, HOI4D | Binary state-change accuracy, PNR deviation, state/category accuracy | Precise reagent volume or scientifically successful assay |
| **3D hand–object geometry** | RGB or RGB-D + hand/object priors → pose/articulation | HaMeR, ARCTIC, HOT3D, HOI4D | Joint error, 3D translation/rotation error, physical contact fit | Object semantics, procedure text and real-world outcome |
| **Representation learning for actions** | RGB + contact/HOI supervision → action features/predictions | Shiota et al., EgoVideo/HOD | Trimmed action accuracy, retrieval scores and ablations | Full-video FineBio step or atomic event recall |

**A concrete laboratory example:** At 42 s a right hand moves toward two microtubes, grips one, inserts a pipette tip and presses the plunger.

- **Box detection:** "right hand", "pipette", "microtube", "microtube" at positions. It does not tell which microtube was acted upon.
- **Instance/mask tracking:** one object is `tube_17`; the track can help connect handling across adjacent frames but could switch identity during occlusion.
- **Contact model:** right hand contacts pipette; pipette may touch `tube_17` (subject to resolution). It does **not** know whether the plunger moved.
- **Motion/action model or VLM:** candidate `right, dispense, pipette, tube_17, [42.1,42.8]`. It still needs temporal evidence for the press.
- **Experiment log:** "pipette operated above tube_17" can be visually grounded if visible; "20 µL of buffer A dispensed successfully" is **not supported** unless additional camera/instrument/user evidence establishes amount, chemical identity and successful delivery.

This example captures the core SteMy principle: every component can **reduce ambiguity at a particular layer**, but later scientific claims require additional observations, not merely more model certainty.

**A. Why detection AP is insufficient for action recognition.** Box AP measures whether boxes of the *right class* overlap reference boxes at thresholds. The correct detections `right hand, pipette, tube` could remain identical for *take*, *hold*, *insert*, *withdraw* or *press*. A detector cannot distinguish those solely from its static predictions. Existing FineBio YOLO26s validation results are useful but do not demonstrate actual event localization or experiment logging.

**B. Why tracking is different from repeated detections.** Detection provides `(frame, category, box)`; tracking attempts `(track_id, frame, box/mask)` across time. Tracking identical containers may require geometry, appearance and motion history; brief occlusion or removal can invalidate confidence in identity continuity. On HD-EPIC, tracked **hands** yield substantially better mask scores than **objects**; this is direct evidence that easy hand masks do not imply reliable sample histories. Contact and physical object identity should have separate evaluation.

**C. What an open vocabulary does and does not buy.** OWL-ViT, Grounding DINO, YOLO-World, YOLOE and SAM 3 expand the set of noun phrases or exemplars usable for localization. Their ability to detect new nouns depends on pretraining, prompt wording and actual visual discriminability. **Open vocabulary does not mean unseen *physical states*, *interaction verbs* or *laboratory sample identities***. For example, detecting `transparent tube` cannot distinguish which unlabeled tube contains which clear solution. Nor does a natural-language query "tube with serum" make the serum visually observable.

**D. Why contact is useful but insufficient.** 100DOH, EgoHOS and VISOR train a relation between a hand and an object. This can resolve the difference between *near* and *actively held*, but "contact" is a state or relation, not an action sequence. Some operations are indirect (a pipette contacts a tube while a hand touches only the pipette). Some visually similar operations differ in the timing/direction of motion. Distinguishing `manipulated_object` from `affected_object` may require **relations across two object levels**, not just hand→nearest object.

**E. Does interaction supervision improve actions?** Shiota et al. and EgoVideo/HOD provide **positive evidence on egocentric recognition benchmarks** that emphasizing contact, object-state changes or motion improves action classification/representation. They do not establish that adding YOLO/SAM/hand meshes to a Qwen VLM improves the FineBio *atomic triplet*, or that a larger modular pipeline is cheaper than VLM fine-tuning. The central research question is therefore **whether specific spatial evidence provides a measurable incremental gain in SteMy's event-level outputs**.

**F. How much 3D geometry do we need?** HOI4D, ARCTIC, HOT3D and HaMeR offer precise mechanisms for reconstruction, including multi-view/depth sensors or object meshes. This is justified for manipulation/pose/robotics tasks. For a product initially answering which laboratory step occurred from one ordinary RGB camera, requiring 3D poses for every hand and object adds a sensor and labeling dependency that has not been shown necessary. Consider 3D only when observed errors depend on contact depth, articulation or stable 3D sample history.

**G. A 2026 architectural alternative: one specialist rather than three.** A traditional open-vocab tracking chain is `Grounding DINO → SAM 2 → VOS/ByteTrack`, with separate visual representations and error propagation. SAM 3 provides **concept-prompted image detection + video tracking/segmentation with a shared backbone**. This may simplify a future object-evidence stage, but it still has an object-centric output rather than a verified laboratory action ledger. Its 2× benchmark gain applies to **SA-Co promptable concept segmentation**, not a guarantee about new tubes or small tools.

**Comparison hygiene:** The headline **52.5 AP** of Grounding DINO is on **COCO** under the paper's zero-shot definition; **35.4 AP** for YOLO-World is on **LVIS** at a specified V100 speed; **48.6 AP50:95** for YOLO26s is a *vendor COCO* result; **0.532** for our YOLO26s is *FineBio image AP50:95*; **47.4 J&F** for SAM 2 is *HD-EPIC VOS*; **80.3 MOTA** for ByteTrack is *MOT17 pedestrian tracking*. None are directly rankable without a common dataset, annotation type and evaluation pipeline.

### 3.2 Evidence limitations, research opportunities and SteMy implications

**Evidence quality and dataset limitations**

| Evidence source | What it uniquely provides | Limitation for our actual question |
| --- | --- | --- |
| FineBio (Topic 01) | Laboratory step and hand-specific atomic intervals; sparse object boxes and manipulated/affected categories | Box subset does **not** provide continuous ground-truth instance tracks/contact states; mock setup and restricted equipment |
| 100DOH / EgoHOS / VISOR | Hand sides, contacted/in-hand objects, contact boundaries, masks and active-object relations | Internet/kitchen domains; per-frame or selected-frame labels not necessarily aligned with FineBio verbs |
| Ego4D FHO / HD-EPIC | Object state transitions, before/after frames, object movement periods and long identity histories | Nonlaboratory tasks and distinct outcome definitions |
| HOI4D / ARCTIC / HOT3D | Calibrated 3D hand/object poses and geometry | Depth/mocap/object-mesh assumptions absent in ordinary RGB lab uploads |
| Open-vocabulary image detectors | Noun-level or exemplar-level object localization across broad categories | Text/caption priors, rare equipment and prompt selection create unverified category shifts |
| SAM 2 / SAM 3 / VOS methods | Pixel masks, selected object continuity and possible interactive correction | Strong masks do not certify actions or invisible sample content |

**Reproducibility and rights:** Check each original release and model card before training or redistribution. VISOR's data repository lists **CC BY-NC 4.0**; HOI4D and CoTracker releases also have noncommercial restrictions in their stated terms. Ultralytics YOLO26 is offered under **AGPL-3.0 or an enterprise agreement**. SAM-family model weights/checkpoints have their own distribution and access terms. A permissively licensed research paper does **not** establish commercial rights to the original videos, model checkpoint or derived annotation files. Preserve participant/trial-disjoint splits, especially if one physical action appears in synchronized egocentric and third-person videos.

**Metrics and interpretation for a controlled SteMy comparison**

| Question we need answered | Evidence needed | Appropriate metric / counterfactual |
| --- | --- | --- |
| Are small laboratory objects detected? | Held-out equipment image boxes, per-class size labels | AP50:95, small-object AP and false positives by category; not only pooled mAP |
| Which hand touches/handles what? | Annotated left/right-hand→object pairs | Contact-state precision/recall; correct pair AP, not just separate hand/object boxes |
| Which objects are manipulated and affected? | FineBio atomic intervals with hand, verb and role labels | Per-role precision/recall or mAP and complete operation correctness; include overlapping two-hand events |
| Can object identity survive occlusion? | Manually verified per-instance video tracks, independent identity labels | IDF1/HOTA or video mask J&F; identity-switch rate; explicit track-uncertain status |
| Did an object change visible state? | Before/after reference images with agreed state labels | State transition classification/PNR localization; distinguish expected from observed state |
| Does spatial evidence improve step/action models? | **Same FineBio clips**, same temporal task/labels, same VLM base and split | Difference in atomic mAP / role accuracy, with cost and uncertainty; no unpaired model comparisons |
| Can the model generalize to unseen equipment? | Separate genuine new categories/brands/viewpoints and verified labels | Novel-class AP/recall plus downstream event correctness, prompt-sensitivity ablation |
| Are logged experiment quantities correct? | Independent instrument, barcode, user or physically measurable evidence | Factual error rate; abstention when unavailable. **Object AP alone is irrelevant.** |

**Why the obvious next experiment is not another full object detector training run.** We already have a FineBio YOLO26s checkpoint and exploratory YOLOE outputs. The current untested capability is **using original RGB video to recognize timed steps and atomic operations**, reconstruct a faithful observed history, and generate evidence-backed notes. Better detector mAP on selected sparse frames may not improve this output. Consequently, the **smallest valid next experiment** remains the active roadmap's base Qwen2.5-VL / LabOS 7B / Qwen3-VL comparison, then one FineBio VLM SFT run.

**If failures emerge, choose interventions by mechanism:**

| Observed error in primary VLM | First cheap intervention | Additional specialist to test **only if needed** | Why it might help / risk |
| --- | --- | --- | --- |
| Detects broad step but misses short plunger press | More sampled frames around action; high-res hand crop | HaMeR / CoTracker / hand-motion adapter | Retains fine movement; extra models can overfit camera/view |
| Correctly sees pipette but confuses adjacent tubes | Targeted object crop and explicit visual evidence query | Grounding DINO / YOLOE / SAM 3 | Better active-instance localization; detection ≠ successful transfer |
| Labels manipulated and affected objects incorrectly | Explicitly ask hand→tool→recipient relation, with unknown option | 100DOH/EgoHOS relation head or interaction SFT | Spatial relations may reduce role swaps; requires pair labels |
| Claims a tube contains a specific reagent unsupported by pixels | Mark identity unverified; use explicit barcodes/metadata when available | OCR / instrument integration, **not** merely object segmentation | Physical content may be unobservable |
| Forgets whether the same tube appeared earlier | Review timestamp-linked clips and event history | SAM 3, Cutie, ByteTrack, SAM2Long | Maintains provisional identity; identical samples can still swap |
| Novel equipment not named by closed set | VLM open-text recognition and exemplar images | OWL-ViT, YOLOE, SAM 3 | Expand noun localization, no guarantee for new operations |
| Needs physical before/after state | Show aligned before/after images | State-change head using Ego4D-style supervision | Tests visible state evidence instead of inferring completion from protocol |
| Long online continuous intervention later | Preserve raw video and event schema; measure causal-prefix performance | Efficient detector/tracker, cached memory, 3D when justified | Extra design constraint belongs to a later phase |

**A fair downstream ablation rather than isolated AP contests.** If one specific error is frequent, freeze the *same* fine-tuned VLM and compare **(A) RGB only; (B) RGB + ground-truth object boxes on available annotated frames (oracle); (C) RGB + predicted YOLO26s boxes; (D) RGB + object/relation descriptions from a new specialist**. Match video windows, training labels and evaluation. The **oracle** estimates the maximum value of this kind of spatial evidence under the selected prompt/interface; it is not a deployable system and must not include ground-truth action/step labels masquerading as object observations. If oracle boxes add no benefit, a better box detector alone is unlikely to help through that interface. If oracle helps but predicted detections hurt, focus on spatial error and confidence handling. If only relations help, collecting correct hand→object pairs may matter more than another round of generic detection training.

**Potential research contributions, with clear novelty caveat**

1. **Which spatial signals causally help laboratory event recognition?** Test boxes, contact pairs, object identities and visible state before/after under controlled intervention. Similar hand/contact supervision is **already studied** (Shiota, HOD, EgoHOS); novelty would require a new laboratory question, reliable quantitative finding or method improvement.
2. **Faithful instance-aware experiment histories.** When does object tracking provide evidence that two events concern the *same sample vessel*, and when must the logger abstain? VISOR, HD-EPIC and SAM 3 study object continuity; an experimentally grounded laboratory log is a distinct downstream application but the tracking mechanism itself is not new.
3. **Open equipment transfer without inventing actions.** Evaluate category-generalized grounding across FineBio and new lab tools, then measure whether it improves the *observed operation* rather than merely retrieving the correct noun. Open-vocab detection alone is not new, and protocol-consistent guesses must be penalized when visually unsupported.

**Overall recommendation.** Treat hand/object/contact models as a **conditional evidence layer** for SteMy, not as the primary architecture. The literature supports their capability to improve localized recognition in selected contexts, but it does **not** prove that an extensive modular chain improves FineBio-to-log accuracy over a strong directly fine-tuned video VLM. The immediate goal remains **observed step and atomic-operation reconstruction from raw laboratory video**, followed by protocol understanding and accurate logging. Save the completed YOLO baseline, investigate specialist perception **only when the VLM's specific measured failures justify it**, and reserve continuous tracking and procedural mistake intervention for later project phases.

**Source provenance and limitations:** All main claims are drawn from the primary publications, official model documentation or named data releases linked above, with author-reported metrics attributed to their benchmark settings. We have not rerun the full set of released models. Device speed measurements and licenses are release-dependent; check again before deployment. Cross-domain scores from kitchens, offices, pedestrian MOT or open-vocabulary general datasets are **not** predictions of molecular laboratory performance.
