> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28) as an implementation-planning authority.** This literature review remains a usable historical research reference, **not an obsolete factual source**. Current approved architecture: **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](../archive/historical_decisions/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Paper findings and source citations below are preserved.

---

# [SUPERSEDED] 06. Datasets, Evaluation & Generalization

**Literature review | November 15, 2026**  
**Purpose:** Identify which video datasets can actually train or test SteMy's core capabilities, distinguish incompatible annotation and evaluation designs, assess benchmark contamination and domain shift, and define credible evidence for recognizing **what occurred** in a recorded experiment.  
**Scope:** Laboratory and adjacent procedural datasets; supervision granularity; ground-truth provenance; train/validation/test grouping; temporal/action and factual logging metrics; external transfer and reproducibility. Model architectures and detailed laboratory product systems are covered in [Topics 02](./02_video_action_temporal_models.md), [03](./03_video_language_models_grounding.md), and [01](./01_laboratory_procedure_understanding.md). The [active SteMy research roadmap](../archive/historical_decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) determines implementation priorities.

**Central distinction:** **A dataset is useful only for the task its annotations actually support.** A thousand video clips labeled with a protocol name are not a thousand densely segmented execution histories. A high question-answering score does not imply exact event localization; a high event-localization score does not establish faithful experiment notes, sample identity, or correct physical outcomes. More source videos can improve domain coverage while adding label noise, leakage, unclear rights, and unreliable evaluation.

**Evidence status:** Paper-specific data below are author- or maintainer-reported, cross-checked against original studies and public dataset/model cards where available. This review does **not** claim to have downloaded or independently audited every video or reconstructed every published metric. A late-2026 submission remains a submission until acceptance is verified.

## 1. Papers and datasets at a glance

This table is the document's **table of contents**. The "usable labels / evaluation" column describes the benchmark's *native task*, not what one might hypothetically generate by reannotating its videos.

| Study / primary source | Year / status | Scale and native supervision | SteMy role and main limitation |
| --- | --- | --- | --- |
| [FineBio](#finebio-2025-dense-hierarchical-laboratory-ground-truth) ([IJCV](https://doi.org/10.1007/s11263-025-02523-2), [release](https://github.com/aistairc/FineBio)) | 2025, peer-reviewed | 226 trials, 14.5 h; 3,541 steps, ~50K hand-specific atomic intervals, sparse object boxes | **Primary train/val/test source** for observed steps and atomic operations; standardized mock protocols |
| [ProBio](#probio-2023-protocol-context-and-transparent-solution-ambiguity) ([NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81c7202dbd3cd3006b35a58a076195c0-Abstract-Datasets_and_Benchmarks.html), [release](https://probio-dataset.github.io/)) | 2023, peer-reviewed | 180.6 h collected; separate 9.64 h MultiAR and 1.05 h TransST subsets | Complementary **protocol-conditioned classification/liquid tracking**; not FineBio-dense labels |
| [BioVL](#biovl-2021-biochemical-video-instruction-alignment) ([ICCV Workshop](https://openaccess.thecvf.com/content/ICCV2021W/CLVL/html/Nishimura_Egocentric_Biochemical_Video-and-Language_Dataset_ICCVW_2021_paper.html)) | 2021, workshop | 16 unedited videos, ~1.6 h; instruction-to-video alignments | Small historical alignment benchmark; limited diversity |
| [LabSuperVision, LSV](#labsupervision-lsv-2025-prompt-based-monitoring-and-pipette-errors) ([official card](https://huggingface.co/datasets/cong-lab/lsv)) | 2025 release, dataset card | 255 step-ID, 512 advancement and 246 pipette-error **items** | External wet-lab **prompt-based** evaluation; no universal dense action intervals |
| [LSV confounding audit](#xu-and-hu-2026-why-context-only-baselines-matter) ([journal](https://doi.org/10.1007/s10791-026-10512-3)) | 2026, peer-reviewed | 361 usable LSV source videos; grouped splits; rare issue labels | Example of **metadata shortcut** and positive-class scarcity |
| [LabProc and Tacit](#labproc-and-tacit-2026-structural-video-benchmarks-and-label-auditability) ([official card](https://huggingface.co/datasets/LabProc/labproc)) | 2026, **NeurIPS submission** per current card | 1,037 videos, 159.8 h; six physical-state/motion reasoning tasks, structured frame annotations | Relevant external science videos; single annotator and upstream video licensing |
| [ExpVid](#expvid-2026-scientific-video-question-answering) ([ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html)) | 2026, peer-reviewed | Expert-validated scientific-video questions on perception, procedure, scientific reasoning | External **reasoning** probe; not interval-label test |
| [CREOLab](#creolab-2026-paired-decoy-interventions-for-procedure-captions) ([paper](https://doi.org/10.1039/D5DD00542F), [release](https://github.com/ToyotaCRDL/CREOLab)) | 2026, peer-reviewed | 65 short videos, 13 scenarios × 5 distractor conditions; procedural captions | Controlled **action hallucination / object-prior** test |
| [EgoPER](#egoper-2024-observed-steps-with-normal-and-incorrect-executions) ([CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html)) | 2024, peer-reviewed | 386 videos, 28 h; normal/error labels and action annotations | Later execution-quality benchmark; everyday/cooking context |
| [CaptainCook4D](#captaincook4d-2024-deliberately-recorded-procedural-errors) ([NeurIPS](https://papers.nips.cc/paper_files/paper/2024/hash/f4a04396c2ed1342a5d8d05e94cb6101-Abstract-Datasets_and_Benchmarks_Track.html)) | 2024, peer-reviewed | 384 videos, 94.5 h; 5.3K steps and 10K actions, deliberate mistakes | Later supervised errors; controlled cooking differs from wet lab |
| [HoloAssist](#holoassist-2023-guidance-error-and-intervention-context) ([ICCV](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html)) | 2023, peer-reviewed | 166 h; 350 performer–instructor pairs; action/dialogue/intervention labels | Later interactive assistance, not dense lab annotations |
| [EPIC-KITCHENS-100](#epic-kitchens-100-2022-unscripted-verbnoun-actions-and-domains) ([project](https://epic-kitchens.github.io/2020-100)) | 2020 release, IJCV 2022 | 100 h; ~90K action segments; verbs/nouns, kitchens | Transfer/verb-object representation; unscripted cooking |
| [VISOR](#visor-2022-annotated-active-object-masks-and-identity) ([project](https://epic-kitchens.github.io/VISOR/)) | 2022, NeurIPS D&B | 36 h derived from EPIC; sparse manual and auto-interpolated masks; hand/object relations | Object continuity test, not operation correctness |
| [HD-EPIC](#hd-epic-2025-fine-grained-action-and-object-history) ([CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Perrett_HD-EPIC_A_Highly-Detailed_Egocentric_Video_Dataset_CVPR_2025_paper.html)) | 2025, peer-reviewed | 41 h; ~59K fine actions and 20K object movements; 26K VQA | Factual object history and fine-grained actions; kitchen domain |
| [Ego4D](#ego4d-2022-broad-egocentric-activity-and-state-changes) ([official](https://ego4d-data.org/docs/)) | 2022, CVPR | ~3,600+ h, narrations and several specialized benchmarks | Large transfer/diagnostic corpus; uneven task annotation coverage |
| [Ego-Exo4D](#ego-exo4d-2024-synchronized-viewpoints-and-skilled-activity) ([CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Grauman_Ego-Exo4D_Understanding_Skilled_Human_Activity_from_First-_and_Third-Person_Perspectives_CVPR_2024_paper.html)) | 2024, peer-reviewed | 1,286 h aggregate, 5,035 takes, synchronized ego/exo | View transfer and skilled actions; not lab native |
| [Classic segmentation datasets](#gtea-50salads-and-breakfast-standard-step-segmentation-evaluations) ([MS-TCN benchmark](https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html)) | 2010s datasets | GTEA 28, 50Salads 50, Breakfast ~1,712 videos; dense frame steps | Metric and model-control references; no pipette actions |
| [OpenTAD](#opentad-2025-controlled-comparisons-of-temporal-detectors) ([CVPR Workshop](https://openaccess.thecvf.com/content/CVPR2025W/PVUW/html/Liu_OpenTAD_A_Unified_Framework_and_Comprehensive_Study_of_Temporal_Action_CVPRW_2025_paper.html)) | 2025, peer-reviewed workshop | Standardizes 16 temporal detectors / 9 datasets | Fair comparison of features, training, postprocessing and metrics |
| [Random-walk timestamp supervision](#random-walk-supervision-2024-annotation-boundaries-and-uncertainty) ([WACV](https://openaccess.thecvf.com/content/WACV2024/html/Hirsch_Random_Walks_for_Temporal_Action_Segmentation_With_Timestamp_Supervision_WACV_2024_paper.html)) | 2024, peer-reviewed | Point-annotated temporal steps; uncertain boundaries | Explains weak labels and boundary disagreement |
| [SSTDA](#sstda-2020-cross-performer-and-setting-domain-adaptation) ([CVPR](https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_Action_Segmentation_With_Joint_Self-Supervised_Temporal_Domain_Adaptation_CVPR_2020_paper.html)) | 2020, peer-reviewed | Unlabeled target-domain videos for step segmentation | Measured domain-shift mitigation, not evidence of universal transfer |
| [Video-MME](#video-mme-2025-long-video-evaluation-and-sampling-confounds) ([CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Video-MME_The_First-Ever_Comprehensive_Evaluation_Benchmark_of_Multi-modal_LLMs_in_CVPR_2025_paper.html)) | 2025, peer-reviewed | 900 videos, 2,700 multiple-choice QA; differing input policies | Model-selection diagnostic, not executed-event truth |
| [TempCompass](#tempcompass-2024-time-order-and-motion-negative-controls) ([ACL Findings](https://aclanthology.org/2024.findings-acl.517/)) | 2024, peer-reviewed | Controlled changes in video order/speed/motion | Visual-temporal shortcut check |
| [VidHalluc](#vidhalluc-2025-hallucinated-actions-and-temporal-sequences) ([CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Li_VidHalluc_Evaluating_Temporal_Hallucinations_in_Multimodal_Large_Language_Models_for_CVPR_2025_paper.html)) | 2025, peer-reviewed | 5,002 videos; counterfactual action/sequence claims | Grounding/fabrication diagnostic; not dense action enumeration |

## 2. Individual dataset and evaluation studies

### FineBio (2025): Dense hierarchical laboratory ground truth

**What is recorded?** FineBio contains **226 trials from 32 participants** totaling **14.5 hours of unique experiment execution**. The experiments simulate seven laboratory protocols grouped into four broader biological procedures. The dataset also contains synchronized camera views, so counting every camera stream as a separate trial would artificially inflate the number of independent executions. Recordings are **mock experiments** with standardized equipment and simplified timing, and the authors deliberately retook some incorrectly ordered or unrecoverable executions. This selection limits naturally occurring mistakes.

**Labels and what they mean.** The paper defines **32 step categories** with 3,541 start/end annotations (average duration about 14.3 s), and about **50K atomic operations** (mean around 0.9 s) with **verb, manipulated object, affected object and hand** assigned to intervals. An operation can overlap another operation, particularly across hands. Spatial supervision consists of **71,548 object boxes on 1,935 deliberately selected frames**, including challenging interactions; the box set is neither uniformly sampled nor a dense object-track annotation for all video frames. The published atomic-action benchmark predicts combinations from a fixed operation ontology, whereas step segmentation typically predicts one category at a time.

**Split and evaluation.** Official data partitions separate **22 / 5 / 5 participants** for training/validation/test; the current project manifest uses **161 / 30 / 35 FPV trials**, respectively. Use the **actual released split file**, not participant IDs inferred from contiguous numbering. All synchronized views of one trial must stay together. Native step metrics include **frame accuracy, edit score and segment F1@10/25/50/75**. Atomic operations use **temporal detection mAP at tIoU 0.3 through 0.7**. The released I3D/MS-TCN++ baseline reports **step F1@50 93.5 and F1@75 73.4**; the I3D/ActionFormer complete-operation baseline reports **average mAP 34.1** on its published evaluation. These numbers use **different tasks** and should not be described as a single system score. [Paper](https://doi.org/10.1007/s11263-025-02523-2); [official baselines](https://github.com/aistairc/FineBio).

**Critical assessment for SteMy.** This is the most suitable **immediate supervised corpus** because both steps and operations were annotated as **observed intervals**, rather than reconstructed from a normative protocol. It is not sufficient alone for verifying liquid identity/quantity, reaction success, realistic mistakes or new equipment/protocol generalization. Before fine-tuning a VLM, audit timestamp/frame conversion, left/right overlap, unknown roles, optional background, label vocabulary, and participant/group split integrity. The official repository explicitly records a **2024 correction to missing object annotations** and a **September 2026 license-agreement update**. Do not treat an old image annotation copy, an MIT-licensed *code repository*, and the separately access-controlled **noncommercial videos/annotations** as legally or scientifically interchangeable.

### ProBio (2023): Protocol context and transparent solution ambiguity

**Native tasks.** ProBio studies **MultiAR**, protocol-conditioned multimodal activity recognition, and **TransST**, transparent-solution object/status tracking. It describes **180.6 h collected across 13 biological experiments**, with **3,724 practical experiment instructions**, **37,537 human-object interactions**, and separate benchmark subsets of **9.64 h for MultiAR** and **1.05 h for TransST**. The full corpus size is **not** the duration of densely timestamped steps that can be dropped into FineBio SFT without conversion.

**How evaluation works.** MultiAR asks for a class/activity interpretation of video under varying amounts of written protocol information. ProBio compares video-only and multimodal classifiers and includes human experiments; on the **hard split**, human top-1 accuracy was reported as **93.94% with protocol versus 51.51% without**. This illustrates semantic ambiguity in similar-looking actions, not the correctness of an entire video-derived execution history. TransST tracks transparent lab containers and tests solution status/category, sometimes using the protocol to narrow possible labels. The visual presence of a container is not direct evidence of the identity of a transparent liquid.

**SteMy role.** A complementary **protocol-context/generalization** study after the FineBio event pipeline works. A valid transfer experiment must preserve what the ProBio label actually tests: classification of selected activities or solution tracking, **not** FineBio temporal detection mAP. An external protocol can help interpretation while also encouraging expected-action hallucinations, so compare video-only and protocol-conditioned outputs against verified observed events wherever possible. The dataset project specifies **CC BY-NC-SA**; confirm the detailed agreement before mixing it into a publicly redistributed training set. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81c7202dbd3cd3006b35a58a076195c0-Abstract-Datasets_and_Benchmarks.html); [dataset/licensing](https://probio-dataset.github.io/).

### BioVL (2021): Biochemical video-instruction alignment

**Native supervision.** BioVL consists of **16 unedited egocentric laboratory videos**, approximately **1.6 hours across four protocols**, with text instructions aligned to video events. Its tasks are **instruction-to-event retrieval** and **instruction-to-video alignment**, rather than detecting all possible hand operations without a supplied instruction.

**Method and measurement.** Video and instruction embeddings are compared to locate the most plausible interval matching a particular instruction. Retrieval accuracy or temporal alignment quality tests how often the chosen interval matches a reference event. This is different from **open-ended discovery**: a model told "eject pipette tip" might return some frame even if the person never ejected it. Without a negative/no-match ground truth, forced retrieval can appear successful despite unsupported events.

**SteMy assessment.** Provides a historical precedent for aligning protocol text with filmed steps. Its size and early-model evaluation are not suitable as a statistical basis for current model rankings. It does support an essential **annotation contract**: a protocol step may be *unmatched or unobservable*, and missing alignment is not necessarily proof of omission. [ICCV Workshop paper](https://openaccess.thecvf.com/content/ICCV2021W/CLVL/html/Nishimura_Egocentric_Biochemical_Video-and-Language_Dataset_ICCVW_2021_paper.html).

### LabSuperVision LSV (2025): Prompt-based monitoring and pipette errors

**What is distributed?** The official Cong Lab release includes egocentric XM-glasses, DJI third-person and synchronized multiview wet-lab recordings with protocol metadata and **three specific benchmark manifests**: **255 step-identification examples**, **512 step-advancement/monitoring examples**, and **246 correct/error pipette-manipulation examples**. These are **evaluation items**, not a uniform set of 1,013 independent full experiments or 1,013 densely labeled action timelines. Some step-window evaluations use **640 px** video mirrors even when higher-resolution source videos exist.

**Benchmark contract.** Step identification asks a model to name the visible protocol step in a short window; monitoring asks whether the protocol state has advanced given **a supplied state/history JSON**; pipette mistake detection asks multiple-choice correct/error/type questions. Crucially, the official **Error Detection** report **collapses all non-`CORRECT` pipette predictions into binary `ERROR`**. Binary detection accuracy/F1 cannot be reinterpreted as correct *mistake type classification*, and neither task implies the model localized all step boundaries. The official runner tracks **parse success**, since an unparseable output can lower measured accuracy independently of semantic recognition.

**Provenance risks.** Multiple camera views or evaluation items can represent the same execution, so split/group by underlying recording/trial before claiming independence. The released **LabOS-VLM-7B adapter** was trained on **FineBio + JoVE**. Its training overlap with FineBio official split and any JoVE-derived external evaluation must be audited. Do not presume that "different benchmark name" means training-independent footage. LSV is **CC BY-NC 4.0**, and its card disclaims safety-critical clinical/laboratory use.

**SteMy assessment.** Strong **external lab-domain diagnostic** for step semantics and next-step state, using its **native prompt tasks**. It is not the primary source for FineBio-style interval-SFT. Evaluate the 255 and 512 manifests separately; postpone 246 pipette-error items to the later mistake phase or use them as diagnostic only. [Official LSV card, evaluator, limitations and license](https://huggingface.co/datasets/cong-lab/lsv); [LabOS adapter](https://huggingface.co/cong-lab/labos-vlm-7b).


### Xu and Hu (2026): Why context-only baselines matter

**Study design.** Xu and Hu conduct a **group-aware evaluation** of frozen visual features on the public LSV source recordings. After file/metadata normalization, they retain **361 usable source videos**: **127 DJI**, **145 multiview-phone**, and **89 XM-glasses** recordings. Their fixed split contains **291 training / 36 validation / 34 test videos**, while group-aware cross-validation provides a broader estimate. Only **41 videos** have an issue label and **three positive examples** appear in the fixed test, making test-only binary-issue conclusions highly unstable.

**Native outputs.** For the **six classes with at least ten videos**, they predict one operation class per recording; for the full vocabulary there are **68 normalized operation labels**, most rare. A separate task predicts **binary issue risk** from metadata or frozen ResNet50, R3D-18, VideoMAE or TimeSformer features. The issue target comes from an **"Issue (if any)" metadata field** and is **not a manually temporally localized sequence of definite mistakes**. The authors include a **source/operation-only** predictor as a negative control: it can exploit that certain operations or recording sources have a higher observed positive rate.

**Results and interpretation.** On one grouped frequent-six-class protocol, pooled ResNet50 features achieve **0.9730 ± 0.0167 accuracy** and **0.9341 ± 0.0764 macro-F1**; performance on the full long-tailed label set is much weaker. For issue-risk group cross-validation, the R3D-based visual classifier yields **AP 0.2440 ± 0.1529**, while **metadata-only AP 0.2584 ± 0.1129**. Wide variation across folds prevents claiming that metadata is strictly better or that video contains *no* relevant information, but these values demonstrate that **contextual leakage is a serious alternative explanation** for apparently impressive issue scores. Frozen VideoMAE/TimeSformer improve AP in some settings but do not resolve the scarce-positive problem.

**SteMy assessment.** This is a useful **evaluation-control study**, not a neural architecture to reproduce. For step recognition, compare video+protocol against protocol-only; for future error detection, compare visual evidence against protocol/source/group context and report the positive prevalence, precision and false-alert frequency. Do not treat high six-class clip accuracy as evidence of fine-grained atomic roles or skill assessment. [Peer-reviewed Discover Computing article](https://doi.org/10.1007/s10791-026-10512-3).

### LabProc and Tacit (2026): Structural video benchmarks and label auditability

**Dataset composition.** The official LabProc card describes **1,037 videos, 159.8 hours**, from organic purification, PCR and Western blot procedures across five upstream platforms and nine or more languages. It includes a manifest of source-video URLs, perceptual hashes, per-frame labels, controlled vocabularies, audit traces and separate evaluation harnesses. **Source videos are not redistributed** and remain subject to upstream platform/author terms; the **annotations and harnesses are CC BY 4.0**, which is not a license covering all original footage.

**Tasks and their actual inputs/outputs.** LabProc's six task families are deliberately heterogeneous:

| Task from official release | Items | Assessed capability | Distinction for SteMy |
| --- | ---: | --- | --- |
| **PSC**, physical state classification | 240 | Identify a static state from an image/context | Image-state semantics, no operation timeline |
| **TED**, transition error detection | 244 | Select correct explanation of visual/textual deviation, four-choice | Multimodal candidate selection, not full recorded error discovery |
| **CCR**, causal continuation reasoning | 288 pairs / 20 groups | Compare possible continuation and ordered states | Some answers can follow procedure priors |
| **VSD**, visual state discrimination | ~97 | Distinguish states including motion-dependent conditions | Separate static-language from motion-only conditions |
| **TED-Visual** | 46 hard / 33 strict hard | Compare candidate motion transitions with same nominal state | Useful for whether motion is truly perceived |
| **Same-State CCR** | 46 groups, **v2 pilot** | Order frames within a nominally unchanged state | Not yet a complete released checkpoint benchmark |

The last task is explicitly a **pilot specification**; its card says full evaluation of the Tacit adaptation and leading VLMs on that task is deferred and that adaptation reduced some within-state temporal structure held by the base V-JEPA-2.1. This is a **negative finding** about that adaptation, not a completed comprehensive transfer result.

**Annotation provenance.** Frame labels cover **58 state**, **40 substance**, **25 action**, and **50 equipment** controlled values. Annotations were created by **one AI-assisted human annotator**, with released per-frame audit trails rather than independent multirater agreement. The authors acknowledge systematic model-specific label bias and prioritize multi-annotator validation in a future release. For task comparisons they emphasize structural ground truth where feasible, but a label audit remains necessary for any FineBio-style reuse.

**Status and SteMy role.** As of this review, the public card still calls the associated paper a **NeurIPS 2026 Evaluations & Datasets submission**, even though its metadata includes a proposed proceedings citation; do not call it peer-reviewed acceptance without checking conference records. It is promising for testing **laboratory motion, physical states and protocol variation**, but it does not contain a verified equivalent of FineBio's complete hand-specific atomic interval annotations for all 159.8 hours. Its publication/rights/recording availability need explicit audit before a training mixture. [Official data card](https://huggingface.co/datasets/LabProc/labproc).

### ExpVid (2026): Scientific-video question answering

**Benchmark question.** Can video models recognize small apparatus and manipulations, follow an experiment's **procedure**, and reason about its published scientific conclusions? ExpVid uses videos associated with scientific publications and questions validated by domain experts. It introduces three levels: **fine-grained perception**, **procedural understanding**, and **scientific reasoning**.

**Evaluation.** Its **ICLR 2026** conference paper evaluates **20 video-capable multimodal models** and reports that coarse recognition is generally easier than fine manipulation, object-state tracking and scientific interpretation. The benchmark is built from curated **published/edited scientific videos**, and its questions test answers to particular prompts. Whether the full experimental protocol was performed, and whether every moment was shown in the published video, are different questions. The model may also exploit domain knowledge embedded in a question or its pretrained language model.

**SteMy relevance.** ExpVid is a suitable **external reasoning diagnostic** after the primary FineBio VLM has learned event recognition. It cannot report temporal mAP on untrimmed FineBio atomic operations without new labels. Carefully avoid claiming that correct scientific-outcome QA means the model **visually verified** that outcome. Use it to identify which questions need fine-grained perception and whether the model confuses *documented conclusions* with video evidence. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html).

### CREOLab (2026): Paired decoy interventions for procedure captions

**Why it matters.** A VLM may interpret equipment from learned typical uses and produce a plausible procedure even when the person uses the tools unusually. CREOLab makes that failure testable by holding an unusual operation **approximately constant** while adding irrelevant **but contextually plausible equipment** to the scene.

**Experimental design.** There are **13 scenarios × five decoy levels (0–4) = 65 videos**, with **three development scenarios (15 videos)** and **ten evaluation scenarios (50 videos)**. Human captions describe the visible operation sequence, and object labels/coordinates support manual-object and automatically detected-object conditions. A multi-stage captioning pipeline slices short videos, identifies tools, writes segment descriptions, integrates them into a procedure, then uses an evaluator checklist for **missing steps, wrong order, irrelevant additions, incomplete or incorrect object terms**. The official release includes the evaluation code and per-scenario split.

**What scores mean.** Under the paper's GPT-5 manual-object condition, checklist score declines from **81.8 (zero decoys)** to **67.4 (four decoys)**. This is **not** the percentage of laboratory actions correctly detected; it reflects deductions from a bounded rubric and potential evaluator bias. The controlled decoy manipulation gives evidence of object-prior susceptibility under the tested model/pipeline, but the 13 scenarios cover short, deliberately creative tool uses rather than whole biomedical trials.

**SteMy assessment.** Strong candidate for a **factuality negative-control evaluation**. Test false reported actions and changes in reported events under irrelevant object additions. Do not use the same ten scenarios to repeatedly select prompts *and* claim independent final performance. The authors' dataset/code are expressly for **noncommercial research**, and their precomputed generated logs have additional stated usage restrictions. [Peer-reviewed article](https://doi.org/10.1039/D5DD00542F); [official release](https://github.com/ToyotaCRDL/CREOLab).

### EgoPER (2024): Observed steps with normal and incorrect executions

**Data and tasks.** The EgoPER benchmark records approximately **386 egocentric videos, 28 hours** of ordinary procedural tasks with both normal and erroneous execution. Unlike FineBio, it deliberately labels mistake situations, including actions that have the **correct step name but abnormal physical execution**. Relevant annotations include steps, active-object boxes and error/normal intervals or frames, with a multimodal egocentric acquisition setup.

**Methodological distinction.** The paired paper introduces **EgoPED**, a normal-only execution-error model that learns visual prototypes from normal actions and flags atypical step behavior. The benchmark's error detection metrics (such as EDA/AUC) evaluate **normal versus mistake**, not merely segmenting the step label. A correct classification of "cut vegetable" is compatible with a wrongly executed cut.

**SteMy assessment.** A good *later* error-detection dataset, but its cooking and everyday activity distribution is not a surrogate for wet-lab pipetting mistakes. A model might learn that unfamiliar gloves or camera angles are abnormal even when work is correct. For independent generalization, split participants/sites/equipment where possible and report false-positive performance on unseen **normal** executions as well as recall on mistakes. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html); [released implementation](https://github.com/robert80203/EgoPER_official).

### CaptainCook4D (2024): Deliberately recorded procedural errors

**Data and native tasks.** The NeurIPS 2024 Datasets & Benchmarks paper presents **384 egocentric recordings (94.5 hours)** of participants following or intentionally deviating from kitchen recipes. It includes about **5,300 annotated steps** and **10,000 atomic/fine action annotations**. Its official tasks include **supervised error recognition, zero-shot error recognition, multistep localization**, and learning the procedure. Example mistakes include wrong ingredient quantities, incorrect tool use, wrong order and improper technique.

**Interpretation.** Unlike FineBio's largely correct mock trials, CaptainCook4D provides explicit negative executions. However, the **error** labels can come from the controlled task design and may not always be inferable from RGB frames alone: measuring a difference in ingredient amounts or identifying a wrong material can require the original instruction. Intentionally injected errors may be more salient than naturally occurring mistakes.

**SteMy assessment.** Relevant to the **deferred** mistake phase, not the primary biological action vocabulary. A model trained only on these cooking errors would still need laboratory validation and realistic positive prevalence before providing alerts about pipette operations. Its public repository states an **Apache 2.0 dataset license** and consent/IRB documentation; verify media/derivative obligations at use time rather than extrapolating that license to every external video or third-party checkpoint. [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2024/hash/f4a04396c2ed1342a5d8d05e94cb6101-Abstract-Datasets_and_Benchmarks_Track.html); [code/annotations and license](https://github.com/CaptainCook4D/CaptainCook4D).


### HoloAssist (2023): Guidance, error and intervention context

**Data and supervision.** HoloAssist captures **166 hours from 350 unique instructor–performer pairs**. A performer carries out practical manipulation tasks wearing a mixed-reality headset while a remote instructor watches the egocentric stream and provides spoken help. The recordings combine several synchronized sensor channels with annotations for **physical actions, dialogue, mistakes, interventions and hand-related outcomes**.

**What is evaluated.** HoloAssist benchmarks include **mistake detection, intervention type prediction and hand forecasting**. Unlike an offline step-recognition benchmark, a live assistant may need to make a decision before the mistake is complete, under limited visual evidence and within a useful time window. A classifier's retrospective mistake score therefore need not measure the usefulness or timeliness of the actual assistance. Narration from an instructor is privileged contextual information relative to a silent SteMy user upload.

**SteMy assessment.** Useful in the **later interactive-assistance phase** for measuring whether an intervention was appropriate and how much preceding evidence was available. It is not the immediate dataset for training FineBio laboratory operations. Its paired human conversations are additional supervision not present in most lab recordings and should be treated as a separate modality. [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html); [project](https://holoassist.github.io/).

### EPIC-KITCHENS-100 (2022): Unscripted verb–noun actions and domains

**Data design.** EPIC-KITCHENS-100 includes **100 hours** of unscripted egocentric kitchen recordings across **45 kitchens and four cities**, approximately **90,000 narrated action segments**, **97 verb categories** and **300 noun categories**. Wearers narrate actions with a pause-and-talk annotation interface, and the corpus supports recognition, anticipation, temporal detection and domain-transfer tasks. It differs from FineBio's **scripted mock laboratory protocols**, even though both represent actions through verbs and involved objects.

**Annotation mechanism and limits.** Narration identifies meaningful activities (e.g., "open drawer"), often as a **verb–noun pair** with time spans. Such a label does not necessarily specify the complete hand–tool–recipient relation or both hands' simultaneous microactions. Camera wearers, kitchens and recording conditions are intertwined; an unseen-kitchen test is a harder domain-transfer question than a random within-kitchen clip split.

**SteMy assessment.** Potential supplementary **video representation pretraining or cross-domain action transfer**, not a drop-in biological action benchmark. A model predicting a cooking label such as `put plate` does not imply it learned pipette manipulation. If it is used for pretraining, keep explicit source/dataset identifiers and measure whether **FineBio atomic-role performance actually changes**. EPIC's **data-use terms** should be checked separately from papers and annotations. [Dataset release and annotation overview](https://epic-kitchens.github.io/2020-100); [project family](https://epic-kitchens.github.io/).

### VISOR (2022): Annotated active-object masks and identity

**Data.** VISOR extends EPIC-KITCHENS with **about 271K manually annotated masks covering 36 hours**, automatic mask interpolations for denser video segmentation, **67K hand–active object relations**, and long-term object-provenance questions. The current project landing page reports **14.9M automatic interpolations**, while some paper/repository versions describe fewer (e.g., ~9.9M). These are **release/version-dependent counts**, not independent manual labels. Always specify whether an analysis uses original hand-reviewed masks or automatically propagated ones.

**Task distinction.** Its evaluated problems include **video object segmentation**, **hand–object segmentation/contact**, and **long-term provenance** ("where did this come from?"). Mask IoU and tracking consistency measure how well object pixels and identities are followed; they do not measure whether a **pipette press** occurred or whether a recipe step was correctly executed. A tracker can confidently follow the **wrong physical instance** after an occlusion if annotations and identity association are wrong.

**SteMy assessment.** Useful later if the experiment log must preserve the identity of particular tubes, pipettes or containers across actions. Its link to EPIC means it is **not a fully independent additional source dataset** when evaluating an EPIC-pretrained model. Do not conflate number of interpolated masks with number of independent video trials. [Official VISOR release](https://epic-kitchens.github.io/VISOR/); [paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/590a7ebe0da1f262c80d0188f5c4c222-Abstract-Datasets_and_Benchmarks.html).

### HD-EPIC (2025): Fine-grained action and object history

**Data and labels.** HD-EPIC provides **41 hours** of egocentric recording from **nine kitchens**, including about **59K fine-grained actions**, **20K object movements**, **51K sound events**, and **37K masks lifted into 3D**, alongside environmental reconstructions. A **26K-question** video-QA benchmark probes fine actions, object motion, recipes and spatial understanding. Relative to many video QA datasets, this combination better supports connecting a noun such as *cup* to the history of a **particular physical instance**.

**Evidence.** Its CVPR 2025 paper reports a strong Gemini long-context model achieving **37.0% accuracy on the HD-EPIC QA benchmark**, under the paper's model and input configuration. The paper also evaluates long-term segmentation with SAM 2 and Cutie. Neither the QA result nor object-mask `J&F` measures FineBio's action-interval mAP. The large annotation density does not create laboratory-specific chemical-identity ground truth.

**SteMy assessment.** A practical **transfer/diagnostic source for physical-object provenance**, especially when a video model refers to "the same container" after many manipulations. It should not be appended to FineBio's dense step labels without a task/ontology mapping. When comparing methods, split the underlying recording **before** extracting many QA questions, crops or point tracks. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Perrett_HD-EPIC_A_Highly-Detailed_Egocentric_Video_Dataset_CVPR_2025_paper.html); [project](https://hd-epic.github.io/).

### Ego4D (2022): Broad egocentric activity and state changes

**Scale and evaluation families.** The official Ego4D site reports **3,600 hours and counting** from **926 camera wearers, 74 locations and nine countries** under the broader dataset project. The corpus contains narrations, long-term activity clips and various benchmark-specific annotations, including **episodic memory, hands/objects, audio-visual diarization, forecasting** and related tasks. **Not all hours possess the same action intervals or object-state labels.**

**Relevant annotation definition.** Ego4D's Hands & Objects benchmark distinguishes **object state-change classification (OSCC)**, the **point-of-no-return (PNR) frame** where a state transition occurs, and **state-change object detection (SCOD)**. Its PRE/PNR/POST context helps establish that an object's state visibly changed. Those endpoints are different from a FineBio atomic operation's verb/object interval: *pressing a plunger* and *visibly changing liquid state* are not interchangeable events.

**SteMy assessment.** Useful as broad visual pretraining or for a carefully mapped **state-change diagnostic**, not directly comparable step/atomic temporal mAP. Large-scale pretrained models may already have seen Ego4D, so an Ego4D test is not a guaranteed zero-shot independent evaluation. Follow the official access and participant-consent conditions; avoid using sensitive personal streams in unnecessary training or public exports. [Official dataset and access documentation](https://ego4d-data.org/docs/); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/html/Grauman_Ego4D_Around_the_World_in_3000_Hours_of_Egocentric_CVPR_2022_paper.html).

### Ego-Exo4D (2024): Synchronized viewpoints and skilled activity

**Data.** Ego-Exo4D contains **1,286 hours of aggregate egocentric + exocentric video** across **5,035 skilled activity takes**, **740 participants**, **123 sites** and **eight broad domains**, with aligned camera views, language descriptions and some multimodal geometry/pose. Counting synchronized cameras as independent actions would overstate sample size.

**What is evaluated.** Its benchmark suite addresses **fine-grained activity understanding, proficiency estimation, cross-view translation and 3D hand/body pose**. Expert commentary can describe what an action *should* look like; performance may depend on the view and annotations supplied. A lab camera does not automatically receive all the depth, expert narrative or external camera evidence present in this benchmark.

**SteMy assessment.** Relevant to eventual **camera-view transfer and skill assessment**, particularly since FineBio records both first- and third-person views. The correct study isolates which camera is available at inference while keeping all synchronized views of a trial in the same partition. More camera viewpoints may reduce occlusion, but they may also make training/test leakage especially easy if grouped incorrectly. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Grauman_Ego-Exo4D_Understanding_Skilled_Human_Activity_from_First-_and_Third-Person_Perspectives_CVPR_2024_paper.html).

### GTEA, 50Salads and Breakfast: Standard step-segmentation evaluations

**Why they matter.** These datasets define much of the literature on **dense temporal action segmentation**, but they are not biological laboratory datasets. In commonly used evaluations, **GTEA** has **28 videos from four people** carrying out kitchen activities, **50Salads** has **50 long videos from 25 people**, and **Breakfast** has roughly **1,712 recorded cooking videos from 52 subjects** and many locations. Their fixed action vocabularies and standard cross-validation folds underlie comparisons of MS-TCN, MS-TCN++, ASFormer, FACT-related methods and weak-label learning.

**Native evaluation.** Methods predict **one step label at each temporal position** and are evaluated by **frame accuracy**, **segment edit score**, and **segmental F1@10/25/50**. Official splits commonly group subjects rather than randomly mixing adjacent frames. A model can achieve excellent edit score yet approximate boundaries poorly. These datasets do not normally represent **two simultaneous per-hand operations** through independent interval labels.

**SteMy assessment.** Good to understand accepted metric definitions and temporal-model design, but not a prerequisite for our VLM training because FineBio already supplies task-specific intervals. We should not treat a breakfast-making step sequence as evidence that a model recognizes a lab tool or that a high classic TAS F1 predicts FineBio atomic-role mAP. [MS-TCN benchmark and datasets](https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html); [dataset-specific folds in temporal-domain work](https://openaccess.thecvf.com/content/CVPR2020/html/Chen_Action_Segmentation_With_Joint_Self-Supervised_Temporal_Domain_Adaptation_CVPR_2020_paper.html).

### OpenTAD (2025): Controlled comparisons of temporal detectors

**Methodological question.** Published temporal action detectors may differ in **video features, feature sampling, training duration, detection architecture, NMS/postprocessing and evaluation code**. A claim that Model A outperforms Model B can therefore reflect differences in its **inputs or benchmark implementation**, not the proposed temporal module.

**Approach.** OpenTAD provides a **unified codebase of 16 temporal action detection methods and nine datasets**, with modular feature-based and end-to-end pipelines. Researchers can standardize feature extractors, model heads, training schedules and detector evaluation to measure which architectural component actually helps. This is an **evaluation and reproducibility intervention**, not a new wet-lab dataset.

**Evidence.** The CVPR 2025 Workshop study reports component-level comparisons and shows that controlled combinations of established building blocks can change detection rankings. It cannot certify a model's original published test performance if the unified reproduction uses different visual features or code settings. In particular, a 2048-D I3D feature file is not equivalent in inference cost or visual information to a raw-RGB VLM prompt.

**SteMy assessment.** This motivates a rigorous comparison of **FineBio raw-video VLMs versus archived FACT/ActionFormer results**: report the **actual input representation**, label space, split and temporal metric; do not declare one superior by comparing validation and test or step F1 with atomic mAP. Archive configurations and model revisions. [CVPR Workshop paper](https://openaccess.thecvf.com/content/CVPR2025W/PVUW/html/Liu_OpenTAD_A_Unified_Framework_and_Comprehensive_Study_of_Temporal_Action_CVPRW_2025_paper.html); [toolbox](https://github.com/sming256/OpenTAD).

### Random-walk supervision (2024): Annotation boundaries and uncertainty

**Problem.** Dense manually marked start/end times are expensive, and **human raters may disagree about exactly when one action ends and another begins**. This creates measurement uncertainty even when the action label is unambiguous.

**Method.** The WACV 2024 study treats temporal segmentation as a **graph segmentation problem**. Video positions are nodes connected according to feature similarity and temporal proximity, and **a few labeled timestamps** anchor the class identities. **Random-walk probabilities** spread class evidence over nearby nodes, producing pseudo-labels for unannotated positions. Ambiguous transition regions can receive less decisive predictions rather than pretending a single exact boundary is objectively known.

**Results and caution.** Experiments on **GTEA, 50Salads and Breakfast** support timestamp supervision as a cheaper training alternative to exhaustive frame labels. The published segmentation scores depend on the point-label sampling scheme and evaluation masks. A one-timestamp-per-step annotation does **not** identify two simultaneous hand actions without adapting the graph or output representation.

**SteMy assessment.** We currently have dense FineBio temporal annotations, so sparse labeling is not the first need. The study is useful for **boundary quality assurance**: when a VLM predicts a step transition 0.4 seconds later than one rater's mark, determine whether that difference reflects an observable error or genuine annotation ambiguity. For new laboratory videos, timestamp-only labeling could reduce annotation cost but would not automatically support subsecond atomic mAP. [WACV paper](https://openaccess.thecvf.com/content/WACV2024/html/Hirsch_Random_Walks_for_Temporal_Action_Segmentation_With_Timestamp_Supervision_WACV_2024_paper.html).

### SSTDA (2020): Cross-performer and setting domain adaptation

**Research question.** Action models trained on one set of people or environments may learn irrelevant appearance cues (backgrounds, kitchen layouts, actor identity) and perform poorly in a different setting. Can **unlabeled target-domain videos** improve transfer without labeling every new step?

**Method.** Self-Supervised Temporal Domain Adaptation (SSTDA) aligns **local and global temporal feature representations** across source and target videos using auxiliary domain prediction tasks. A **binary domain discriminator** and a **sequential domain prediction** task encourage temporal representations to become less tied to source-versus-target identity while retaining step-relevant information. The method is evaluated within supervised temporal segmentation, where the class vocabulary and action meaning remain sufficiently aligned across domains.

**Evidence.** CVPR 2020 reports F1@25 changes such as **59.6% → 69.1% on Breakfast**, **73.4% → 81.5% on 50Salads** and **83.6% → 89.1% on GTEA** in its specified transfer settings. It also reports comparable performance with **65% of labeled training data** under studied conditions. These are **not cross-biological-lab results**. Domain invariance cannot recover actions absent from source vocabulary, and it might remove genuinely important lab-specific material information if indiscriminately applied.

**SteMy assessment.** A technical example of **generalization through unlabeled target videos**. Only relevant after we measure a particular shift, such as FineBio FPV to a real hood camera or one pipette brand to another. First report the zero-shot transfer drop with source and target held apart; then test whether adaptation reduces it without sacrificing original-domain performance. [CVPR paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_Action_Segmentation_With_Joint_Self-Supervised_Temporal_Domain_Adaptation_CVPR_2020_paper.html).

### Video-MME (2025): Long-video evaluation and sampling confounds

**Dataset/task.** Video-MME has **900 videos, 2,700 multiple-choice questions** across a range of lengths and domains, with settings that may use **video-only, video + subtitles or video + audio**. It evaluates understanding of specifically asked facts, not exhaustive video action timelines.

**Key evaluation issue.** The released CVPR comparisons use **different frame budgets across models**. For example, reported settings include **384 input frames for one GPT-4o setup**, **eight for Video-LLaVA** and **32 for LLaVA-NeXT-Video**, while other services vary their duration-based frame choices. Consequently, a headline QA ranking measures the model **plus its input policy**, visual features and other available modalities. It does **not** isolate a hypothetical architectural advantage at fixed frames/resolution.

**SteMy assessment.** Useful for choosing a broad video VLM and testing long-context limits, but FineBio event precision must be measured separately. We should run two clearly labeled comparisons: **controlled-input** (same actual frame timestamps, reasonable matched spatial detail) and **practical-policy** (each model's best feasible processor settings with cost/latency reported). An audio transcript or protocol description can improve QA while encouraging a model to answer from text rather than observed hand motion. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Video-MME_The_First-Ever_Comprehensive_Evaluation_Benchmark_of_Multi-modal_LLMs_in_CVPR_2025_paper.html); [official benchmark](https://video-mme.github.io/home_page.html).

### TempCompass (2024): Time order and motion negative controls

**Research problem.** A video QA model may answer from **static object co-occurrence** or typical action order, even when the current video actually shows a different temporal sequence.

**Design.** TempCompass creates **paired/controlled video variants** whose static appearance is similar but whose **movement direction, speed, order or temporal conditions** differ. It asks video models whether the change occurred, using multiple-choice, yes/no and caption-type responses. Because the task alters **the temporal evidence itself**, a model that gives the same response to both variants can be exposed as relying on static image features or sequence priors.

**Interpretation.** ACL Findings 2024 shows weaknesses among the evaluated video models on these temporal aspects. The scores measure the benchmark's questions and answer parsing, not dense biological event localization. In a lab setting, simply reversing a clip can also create physically impossible motion, so transformed diagnostic examples need clearly stated semantics.

**SteMy assessment.** An excellent **negative-control design principle**: use verified near-matched clips showing `take` versus `put`, `insert` versus `withdraw`, or opposite action orders. Check whether the VLM's verb, hand and source interval predictions respond to the actual motion. A protocol-only baseline must not score as if it recognized visually distinct operations. [ACL paper](https://aclanthology.org/2024.findings-acl.517/).

### VidHalluc (2025): Hallucinated actions and temporal sequences

**Task.** VidHalluc evaluates whether multimodal models **assert actions that are absent or temporally contradictory**. Its **5,002 videos** include visually related examples across action, order/sequence and scene-transition hallucination dimensions, creating stricter tests than simply asking whether a video contains a pipette or person.

**Evidence.** The CVPR 2025 authors evaluate several video-capable models and a spatial attention reweighting approach, **DINO-HEAL**, reporting improvements in the benchmark's hallucination measures. Their work shows that a plausible narration can ignore temporal evidence, but the reported benchmark improvement cannot be directly converted to the percentage of unsupported laboratory log statements prevented.

**SteMy assessment.** This is directly relevant to **factual video-to-log evaluation**. A strong log should count each claimed event against source footage, not merely score its textual similarity to a protocol. Additional negative cases can be created by **protocol swaps, omitted/cropped action intervals, near-identical motion variants and occlusion labels**, but a deleted video segment represents missing evidence rather than a physically omitted step. Define false claims using the **ground-truth execution or verified visible content**, not the protocol's expectations. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Li_VidHalluc_Evaluating_Temporal_Hallucinations_in_Multimodal_Large_Language_Models_for_CVPR_2025_paper.html); [project](https://people-robots.github.io/vidhalluc).

## 3. Overall comparison and evaluation

### 3.1 What the datasets can substantiate, and why rankings often mislead

**A. First match the question to the available ground truth.** The principal conclusion of this review is that **no single currently reviewed benchmark covers all of SteMy's desired capabilities with independently verified ground truth**. In particular, laboratory video corpora vary along at least five axes: *scripted versus unscripted behavior*, *ordinary versus erroneous performance*, *video-level versus interval-level labels*, *physical identity/quantity observability*, and *held-out persons/equipment/protocols*. Dataset size, alone, is a poor substitute for these distinctions.

| SteMy capability or claim | Closest existing evidence | What can be evaluated now | What remains unsupported without new labels |
| --- | --- | --- | --- |
| **Recognize broad observed lab steps** | FineBio dense steps; LSV step windows | Frame/segment step correctness and LSV window classification | Unseen real lab protocols or completion of camera-hidden steps |
| **Recognize overlapping hand-level atomic operations** | FineBio verb/hand/manipulated/affected intervals | Event coverage, temporal localization and role correctness | New instrument/verb ontology beyond annotated operations |
| **Use protocols to disambiguate activity** | ProBio; LSV protocol-state prompts | Controlled video-only versus video+protocol changes | Whether text-supported but unobserved facts actually occurred |
| **Reconstruct what happened over a full session** | FineBio intervals, BioVL alignments, new human-audited SteMy video logs | Observed event order/coverage and evidence timestamps | Complete scientifically verified experiment history without visibility/instrument data |
| **Know which physical tube/sample persists** | VISOR, HD-EPIC and selected new lab annotations | Object identity/track continuity where instance labels exist | Chemical identity or same-container continuity after unobservable swap |
| **Distinguish real procedural mistakes** | LSV PMD, EgoPER, CaptainCook4D | Native binary/type recognition on their labeled clips | General wet-lab compliance or skill, low false-alert rate across real normal sessions |
| **Understand scientific mechanisms and outcomes** | ExpVid, LabProc | Expert-validated QA/state/transition questions | Verified reaction success or quantities not observable in footage |
| **Avoid hallucinated operations** | CREOLab, TempCompass, VidHalluc, manual claim audit | Fabricated claims under controlled video and prompt changes | Universal absence of hallucination on novel real experiments |
| **Generalize across cameras/people/labs** | FineBio participants/views; ProBio, LSV, Ego-Exo4D | Specific held-out group or cross-dataset evaluations | New protocol/action recognition unless target ontology and coverage permit scoring |

**B. Annotation *unit* determines what is identifiable.** Consider four records involving the same 10-second pipette clip:

- `clip_label = "pipetting"` establishes only a coarse video class.
- `step = transfer_buffer, [0,10]` locates a long procedural phase.
- `atomic = (press, right, pipette, tube), [4.2,4.7]` locates a particular hand-tool relation and its time.
- `volume = 20 μL` requires a volume reading, instrument metadata, direct measurement or verified protocol-linked state, **not** merely the press.

Each record supports a different evaluation. No conversion can automatically create verified subsecond boundaries, new objects, chemical identities or mistake labels from the first two. A VLM can generate candidate annotations, but **automatically generated labels are hypotheses until their factuality is checked**.

**C. The number of independent experiments is not the number of extracted examples.** A single FineBio trial can yield dozens of overlapping clips and hundreds of frame/atomic labels. LSV presents hundreds of *prompt examples*, potentially referencing the same source recording. LabProc publishes multiple sampled windows from common source videos, and CREOLab repeats the same operation with different distractors. Adjacent frames share tools, participants, lighting and sequence, so randomizing **windows or frames** between train/test leaks the same physical execution into both sides.

Use the **underlying experimental unit**, generally participant or trial (and all synchronized views), to group splitting and uncertainty. For CREOLab, group all five decoy variants of one scenario. For LabProc or public video corpora, use source URLs/video identifiers and perceptual hashes to find reuploads, near duplicates or excerpts. A different file name, crop, camera or resolution does **not** establish an independent test sample.

**D. Dataset/source overlap complicates VLM benchmarking.** General VLMs may have encountered footage or derived captions in broad multimodal pretraining that is not fully documented. The released LabOS 7B adapter **explicitly trained on FineBio and JoVE**, creating identifiable overlap risk with a FineBio or JoVE-based test. These are *different* forms of contamination:

1. **Known supervised overlap:** the same labeled recording or trial appears in adaptation and evaluation. Detect by exact IDs/hashes and exclude, or label results as seen-domain.
2. **Possible pretraining exposure:** a foundation-model corpus may contain the video or captions; the exact overlap is unknown. Do not claim clean zero-shot transfer without provenance, but also do not declare a leak proven from model competence alone.
3. **Selection/evaluation contamination:** repeatedly testing prompts on the final 35-video FineBio test set effectively trains the decision process on that set even if no model gradients are updated.
4. **Contextual shortcut:** protocol name, source camera or clip label predicts the answer without requiring relevant video evidence, as shown concretely by the LSV context audit.

**E. Cross-domain transfer has multiple meanings.** A participant-disjoint FineBio test shows performance on **new performers under similar protocol/equipment conditions**. It does **not** show generalization to new equipment, new camera sites, different experimental materials or truly unseen protocols. Distinguish:

| Generalization claim | Required holdout unit | Valid question | Why it is different |
| --- | --- | --- | --- |
| New recording/window | A different trial, all crops grouped | Does this model work on a new take? | The same person/equipment/protocol can persist |
| New participant | Participant (FineBio official split) | Does recognition transfer to unseen hands/performance styles? | Protocol and lab appearance largely unchanged |
| New physical viewpoint | All views of a held-out trial; optionally unseen camera positions | Does a model trained FPV work on TPV or vice versa? | View shift, not necessarily task-domain shift |
| New site/equipment | Distinct site/bench/instrument family | Does equipment appearance disrupt recognition? | FineBio's standardized equipment underrepresents this |
| New protocol | **Protocol**, with all videos withheld and a testable output ontology | Can it follow previously unseen procedural instructions? | Closed-set step IDs may be undefined for unseen protocols |
| New laboratory domain | Independent recording source, dataset and procedures | Does learned action/event semantics transfer? | Label definitions and video capture conditions may change |
| Unseen mistake type | Error category and its training examples withheld | Can a checker detect a new deviation? | Cannot be inferred from normal step recognition alone |

A **leave-one-protocol-out** test is meaningful for an **open-text VLM** or text-conditioned label formulation, but a detector with 32 learned step categories may literally lack the classes it must predict. Such a comparison must specify whether target step descriptions are provided at inference, whether the class vocabulary overlaps, and whether the task is **closed-set recognition** or **open-vocabulary generalization**. Reporting a lower closed-set score without these facts would be scientifically uninterpretable.

**F. Benchmark quality also depends on annotator evidence.** FineBio supplies expert/structured hierarchical labels but has intentionally sampled image boxes and discrete boundary decisions; ProBio adds protocol-conditioned annotations; LabProc supplies AI-assisted single-annotator labels; CREOLab uses human procedure captions and an LLM-based checklist; ExpVid uses expert-validated questions. A label can be systematically wrong if the annotator knows the *expected protocol* and fills in unseen actions. For a small independent lab evaluation, collect **at least two independent event annotations for a diagnostic subset**, adjudicate disagreements and explicitly distinguish:
- an event not present in the footage,
- a physically plausible action whose evidence is obscured,
- an event partially observed,
- a visible action whose precise semantic role is unresolved.

Do not turn **lack of an annotation** into a confidently labeled negative if the source only annotated selected steps or frames.

### 3.2 Evaluation contract, confidence and next research priorities for SteMy

**The following is a proposed reproducible evaluation design, not a completed SteMy experiment.** It retains the active roadmap's staged approach: **FineBio first; external laboratory evaluation next; mistake-specific benchmarks later**.

**I. Establish one immutable data and label contract.** Use original FineBio FPV videos for the initial video-VLM comparisons, preserving participant-disjoint **161 training / 30 validation / 35 final test recordings** and the official step/operation ontologies. For each recording retain:
- original source file ID, participant, protocol, view, trial ID and source checksum;
- video duration, decoded timestamp map, native FPS/resolution and selected input-frame times;
- each **step interval** `(start_s,end_s,step_id)`;
- each **atomic interval** `(start_s,end_s,verb,hand,manipulated,affected)`, preserving overlaps;
- whether a field is missing, visually uncertain or **unannotated due to dataset coverage**;
- original annotation revision, mapping version and split manifest hash.

**Do not** create a single one-label-per-frame ground truth for atomic operations: the left/right-hand actions may overlap. For step segmentation, create a frame-grid label stream only as a **derived evaluation view**, with a documented background convention and a mapping from seconds to the actual decoded frames.

Illustrative machine-readable prediction, **not a FineBio observation**:

```json
{
  "video_id": "illustrative_trial",
  "split": "val",
  "event_type": "atomic_operation",
  "start_s": 12.2,
  "end_s": 12.7,
  "hand": "right",
  "verb": "press",
  "manipulated_object": "pipette",
  "affected_object": "tube",
  "evidence": {
    "video_id": "illustrative_trial",
    "start_s": 12.1,
    "end_s": 12.9
  },
  "observation_status": "observed",
  "confidence": null
}
```

A `null` confidence explicitly means no calibrated rank score was supplied. A downstream benchmark must **not invent arbitrary AP ranking scores** and call them comparable to a detector's confidence-ranked mAP.

**II. Match each output to its metric.**

| Output | Primary evaluation | What the measure actually counts | Critical guardrail |
| --- | --- | --- | --- |
| **One step label per time point** | Frame/feature accuracy; segmentation edit | Time spent in correct categories; sequence order after collapsing runs | Specify frame grid and background inclusion |
| **Step intervals** | Segmental precision/recall/F1 at tIoU .10/.25/.50/.75 | One-to-one matched segments with sufficient overlap | Correct names but shifted boundaries fail stricter F1 |
| **Atomic operation intervals** | AP/mAP over tIoU .30–.70, when scored confidence exists; fixed operating-point event P/R/F1 | Correct verb and required object/hand roles **and** overlap | Handle simultaneous actions, duplicates and class mapping |
| **Role predictions** | Verb/hand/manipulated/affected precision/recall; complete-triplet accuracy | Which attribute is wrong on a matched event | Report unscorable or unknown classes separately |
| **Step-to-operation hierarchy** | Event-to-step association, order consistency, coverage | Which observed operations belong to the correct observed steps | Protocol text cannot be used as the target execution |
| **Laboratory note facts** | Human-audited claim precision/recall, contradiction/unsupported claim rate and timestamp validity | Whether each asserted fact is visibly or independently supported | Do not use fluent prose or model self-grading as ground truth |
| **Mistake alarms (later)** | Precision, recall, PR-AUC/AP, error-type confusion; alarms/hour | Whether a visible, annotated deviation was detected with tolerable false positives | Report positive prevalence and whether real error type is visible |
| **Real-time intervention (later)** | Causal-prefix event score, recognition delay, missed events, false alarms/hour | What could be known **before** the action completes | Never compare directly to an offline hindsight model as equal information |

**Metric mechanisms, with concrete examples.**

- **Temporal intersection over union (tIoU):** for predicted event interval `[12,18]` and reference `[10,20]`, overlap = **6 s**, union = **10 s**, hence **tIoU = 0.60**. A correctly named step can match at F1@50 but not F1@75. For atomic operations, matching also requires the relevant class/role label.
- **Segmental precision and recall:** after a one-to-one interval matching at the threshold, `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, and `F1 = 2PR/(P+R)`. A repeated duplicate event yields an extra **false positive**, not two true positives for one reference.
- **Temporal mAP:** for each class, sort predictions by a **defined confidence/ranking score**, count threshold-matched true and false positives and integrate the precision–recall curve to obtain AP; average AP across the specified supported classes and IoU thresholds. With **no rankable confidence** from a generative VLM, fixed-threshold event precision/recall can still be valid, but a nominal mAP computed from arbitrary order is misleading. Report any confidence extraction/calibration rule explicitly.
- **Edit score:** collapse consecutive identical step labels into a sequence and compare edit operations. A model may achieve good edit even when all boundaries are imprecise. It cannot alone measure whether an unobserved reagent transfer was faithfully omitted from a note.
- **Mistake precision and prevalence:** 70% recall can be clinically or operationally insufficient when almost all true experiments are correct. At low prevalence, even a modest false-positive rate can generate many false alarms. For SteMy, report **precision and false alerts per normal experiment-hour** rather than accuracy alone.

**III. Evaluate factual experiment notes as *claims*, not prose style.** An automatic report may look detailed but contain incorrect facts. Split each note into an auditable set of typed assertions:
- **Action claim:** who performed which verb, at which interval, using what visible object?
- **State claim:** what visible change occurred (cap closed, tube placed into rack)?
- **Identity/quantity claim:** is the sample ID or transferred amount backed by a visible label, instrument record or scientist correction?
- **Protocol comparison:** was a listed step **visibly supported**, **not observed**, **ambiguous**, or shown to contradict a verified requirement?

For each claim store `source_video`, `start/end`, **evidence type** (`video`, `audio`, `instrument`, `user_confirmed`, `protocol_prior`) and uncertainty. Count **unsupported positive assertions** separately from true errors and unresolved claims. An annotation derived from the protocol alone should never become independent video ground truth. For inter-rater reliability, report disagreement by class/boundary/visibility rather than treating a single reference narrative as infallible.

**IV. Keep experimental choices off the held-out test.** The initial FineBio test has **35 videos from only five held-out participants**, so treating hundreds of sampled frames as independent statistical replicates would produce unjustifiably narrow uncertainty intervals. Select prompts, frame rates, windows, class mapping, model checkpoint and threshold from **training/validation only**. For variability:
- report **per-participant, per-protocol, per-video** results and the aggregate;
- use **cluster bootstrap** or a similar resampling procedure at the **participant/trial level**, not individual frames, for paired confidence intervals; with only five final participants, interpret intervals cautiously;
- report micro and macro scores where class imbalance is strong, including counts of **rare operations** and per-class support;
- maintain **identical evaluation examples and frame policies** for controlled comparisons (or clearly label default-policy comparison);
- include **protocol-only and source-only negative controls** to detect contextual prediction shortcuts.

Use confidence intervals to describe the repeatability of scores under the stated evaluation population, not as a guarantee of transfer to new laboratory equipment or unseen procedures.

**V. Make generalization a sequence of explicit claims.**

1. **Internal FineBio performance:** participant-disjoint steps and atomic operations, no claim of novel protocols.
2. **Same-domain external:** LSV step/advancement on its own native labels, checking LabOS/FineBio/JoVE overlap before describing anything as independent.
3. **Different laboratory settings:** ProBio, independently authorized footage or LabProc tasks with verified video availability, ontology and consent; do not pool incompatible metrics.
4. **Visual prior/factuality controls:** CREOLab paired decoys, TempCompass temporal pairs, manually audited SteMy deviations in a small diagnostic set.
5. **Unseen laboratory protocol/equipment:** explicitly recruit or collect authorized recordings with new protocols and **human-verified event intervals**, or construct a carefully separated ontology-compatible holdout. Preserve *source* domain and test policy.
6. **Mistake-specific evaluation (later):** LSV PMD, CaptainCook4D/EgoPER, and new laboratory mistakes with known occurrence, visibility and allowed protocol variations. Correct normal videos remain essential for precision assessment.

**Prioritized next actions, conditional on the active roadmap (not a new architecture proposal):**

- **Now:** Verify all FineBio video paths, participant-disjoint splits, labels, timestamp mapping and the corrected object-annotation revision. Build **one** annotated-video-to-structured-event converter, including test fixtures for concurrent hands and clipped windows.
- **Then:** Compare pretrained Qwen2.5-VL, its LabOS adapter and a feasible stronger general VLM on a **predeclared validation subset**, with video-only and optional protocol context. Record raw output, parsed events, sample times and compute.
- **Then:** Fine-tune **one selected VLM** on the entire **161-video FineBio training partition** (using windows without reassigning trials across splits); evaluate on 30 validation videos before final 35-video held-out testing.
- **Then:** Construct full-session execution timelines and evidence-linked notes, including explicit unknown/non-observed statuses. Audit fabricated/missed action claims in real footage.
- **After actual failures are measured:** Introduce a new dataset, higher sampling resolution, targeted object grounding, supplementary supervision or a protocol graph only when it addresses a particular deficit with a task-consistent comparison.

**Dataset rights and auditability are engineering constraints, not footnotes.** FineBio's data-use agreement is limited to noncommercial research/development (its **MIT code license does not cover the videos**); ProBio is **CC BY-NC-SA**; LSV is **CC BY-NC**; LabProc's **CC BY** annotation license does not license upstream source videos; CREOLab restricts use to noncommercial research; other corpora have their own access/consent obligations. Record provenance for each training clip and do not commit restricted video, unpublished lab work, potentially identifiable participants, licensed checkpoints or proprietary protocol content to a public repository. Before a product deployment or paper release, recheck the **current** exact release files and license terms rather than assuming a copied citation is sufficient.

**Overall assessment.** The reviewed evidence supports using **FineBio's full hierarchically annotated collection as the immediate primary supervised dataset**, because it matches SteMy's observed step/action task. **LSV and related laboratory datasets are essential external checks**, but they test different outputs and cannot be combined into one inflated accuracy number. Generalization must be described with its actual holdout unit, and high scores must survive controls for protocol/source context, clip duplication, model-pretraining overlap and annotation uncertainty. The core scientific test remains **whether the model reconstructs what occurred in the video and records only supportable facts**, not whether it writes a plausible version of the protocol.

**Source and reproducibility statement.** References above link to primary publications or official dataset/evaluation resources. Numbers are attributed to their releases, which can change through versioned revisions; this review has not reproduced all published experiments, inspected all restricted media, or established that any model/dataset pair is training-independent. Benchmark tasks with generated or AI-assisted labels require independent annotation checks before they are used as high-confidence ground truth.
