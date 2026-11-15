# 01. Laboratory Procedure Understanding & Assistance

**Literature review | Updated November 15, 2026**  
**Purpose:** What has computer vision and multimodal AI established about recognizing laboratory steps and hand-level operations, understanding executed protocols, and documenting experiments? Which results are comparable, which limitations matter, and what remains worth testing for SteMy?

**Scope:** Laboratory video and protocol understanding, including relevant scientific-video and human-guidance studies. Detailed video backbone algorithms, object detection, VLM training methods, and streaming systems belong in their respective later topic reviews. The [active SteMy research roadmap](../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) contains implementation priorities, not this document.

**Central distinction:** Recognizing the *expected procedure* is not the same as reconstructing *what actually occurred*. Video can support an observed action at a timestamp, whereas protocol text supplies expectations and context. Their relationship must be evaluated, not assumed.

## 1. Papers at a glance

The table is also a table of contents. Each paper's main methods, exact evaluated task, results, limitations, and relevance to SteMy are explained below. **Status** distinguishes peer-reviewed research from preprints or submissions.

| Paper and link | Year / status | Central task | Method or contribution | Why read it for SteMy |
| --- | --- | --- | --- | --- |
| [BioVL: Egocentric Biochemical Video-and-Language Dataset](#biovl-2021-egocentric-biochemical-video-language-alignment) ([paper](https://openaccess.thecvf.com/content/ICCV2021W/CLVL/html/Nishimura_Egocentric_Biochemical_Video-and-Language_Dataset_ICCVW_2021_paper.html)) | 2021, ICCV Workshop | Align video events with written protocols | First-person biochemical clips and instruction–event retrieval | Historical basis for video-to-protocol correspondence |
| [ProBio](#probio-2023-protocol-guided-biological-experiment-recognition) ([paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81c7202dbd3cd3006b35a58a076195c0-Abstract-Datasets_and_Benchmarks.html)) | 2023, NeurIPS D&B | Protocol-conditioned activity recognition; solution tracking | Hierarchical protocols, video–text recognition, visual tracking | Why textual context helps and when it only *infers* invisible facts |
| [HoloAssist](#holoassist-2023-interactive-guidance-during-physical-tasks) ([paper](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html)) | 2023, ICCV | Human instruction and intervention during physical tasks | Paired performer–instructor egocentric recordings | Future assistance interfaces; not a lab-specific step model |
| [FineBio](#finebio-2025-hierarchical-steps-and-atomic-operations) ([paper](https://doi.org/10.1007/s11263-025-02523-2), [code](https://github.com/aistairc/FineBio)) | 2025, IJCV | Step segmentation, atomic-operation localization | Dense hierarchical action labels; specialized temporal baselines | **Primary** supervised source for SteMy step/action recognition |
| [LabOS](#labos-2025-laboratory-specialized-vlm-and-assistance-system) ([preprint](https://www.biorxiv.org/content/10.1101/2025.10.16.679418v2.full), [7B adapter](https://huggingface.co/cong-lab/labos-vlm-7b)) | 2025, bioRxiv preprint | Lab video monitoring, procedural feedback, guidance | Domain-specialized Qwen-VL plus context and XR interface | Closest VLM-centered laboratory-system reference |
| [Multimodal AI agents for proteomics practice](#proteomics-laboratory-agents-2025-video-to-protocol-and-lab-notes) ([paper](https://doi.org/10.1038/s44320-025-00179-1)) | 2025, Molecular Systems Biology | Generate protocols and lab notes; flag deviations | General VLM orchestrated with protocol, knowledge and QC tools | Direct precedent for SteMy's **offline experiment documentation** |
| [ExpVid](#expvid-2026-scientific-experiment-video-understanding) ([paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html)) | 2026, ICLR | Scientific-video question answering and reasoning | Benchmark across fine perception, procedure, scientific inference | External assessment of model understanding beyond object naming |
| [CREOLab](#creolab-2026-procedure-captioning-and-object-bias) ([paper](https://doi.org/10.1039/D5DD00542F), [code/data](https://github.com/ToyotaCRDL/CREOLab)) | 2026, Digital Discovery | Video-to-procedure captioning under distractors | Controlled irrelevant-object variations and factual checklists | Whether VLMs report **visible actions** versus likely tool uses |
| [Xu & Hu: LSV context audit](#xu--hu-2026-operation-recognition-versus-context-shortcuts) ([paper](https://doi.org/10.1007/s10791-026-10512-3)) | 2026, Discover Computing | Operation recognition and clip-level issue risk | Frozen visual features, grouped evaluation, metadata-only controls | Why high accuracy can conceal shortcuts and label imbalance |
| [LabProc / Tacit](#labproc-and-tacit-2026-laboratory-procedure-benchmark) ([dataset](https://huggingface.co/datasets/LabProc/labproc)) | 2026, submission / preliminary | Laboratory perception, motion, procedural understanding | Larger lab-video benchmark and adapted visual representations | Conditional external data; confirm release and review status |

## 2. Individual paper summaries and evaluation

### BioVL (2021): Egocentric biochemical video–language alignment

**Question.** Can unedited first-person laboratory footage be related to the text instructions scientists follow? This is more specific than generic video classification: a model must decide which observed interval corresponds to an instruction and where it occurs.

**Data and method.** Nishimura and colleagues assembled **16 egocentric biochemical-experiment videos**, about **1.6 hours** across **four protocols**, with annotations linking instructions to observed intervals. Their benchmark evaluates **instruction-to-event retrieval** and **temporal instruction–video alignment**, primarily using zero-shot video/text embedding approaches available at the time. In retrieval, a model ranks candidate video regions for a text instruction. In alignment, it must construct a temporally sensible mapping between an ordered instruction list and the recording. The paper does **not** claim to train a generative laboratory VLM.

**Evidence and assessment.** The dataset demonstrates that laboratory protocol alignment is a measurable video-language problem, but its size limits model training and broad statistical conclusions. A forced alignment system can always return a candidate moment for a requested step, even when that step was not executed. The paper's basic alignment setup should not be mistaken for an omission detector or factual full-video reconstruction system.

**Relevance.** BioVL is useful historical context for associating SteMy's video events with written steps. Its strongest conceptual lesson is to represent an instruction and the video event as **separate objects**, allowing the possibility that an instruction has no verified filmed occurrence. Its methods are not contemporary performance baselines for modern large VLMs.

### ProBio (2023): Protocol-guided biological experiment recognition

**Question.** How can a model distinguish visually similar biological operations when their meaning depends on the protocol? For example, transferring liquid between transparent tubes may look the same even if the contents and scientific objective differ.

**Data.** ProBio records **180.6 hours across 13 biological experiments**, with **3,724 practical instructions** and **37,537 human–object interactions (HOIs)**. Importantly, the main benchmarks do not densely label every second of all 180.6 hours. The paper identifies a **9.64-hour top-down subset** for protocol-level multi-granularity action recognition (**MultiAR**) and a **1.05-hour nearby-view subset** for transparent-solution tracking (**TransST**). Its object/verb vocabulary and liquid-state annotations differ from FineBio's ontology.

**MultiAR method.** A video backbone encodes appearance and motion, while a text encoder represents brief or detailed protocol information. The model predicts the activity category associated with the observed video and available procedural context. The authors compare video-only and protocol-assisted conditions with existing architectures such as I3D, SlowFast, MViT/MViTv2 and video–text methods. **The output is primarily an activity label**, not a complete timeline of hand-specific atomic events.

**Quantitative interpretation.** Human top-1 recognition on the benchmark's **hard split** is reported as **93.94% with protocol context versus 51.51% without** (Table 4). This is a strong controlled indication that procedure text disambiguates visually ambiguous activities in that task. It is a human classification result, not a VLM temporal mAP and not proof that reading the protocol reliably reconstructs what happened. The method comparison also depends on how text/video representations and input conditions are constructed, so it should not be treated as a universal claim that every VLM prompt benefits equally from protocol text.

**TransST method.** The benchmark initializes tracking of a transparent object and its known or hypothesized solution, evaluates visual object tracking, and considers protocol-based constraints on possible solution labels. The critical separation is between **where the tube is** (potentially observable) and **what solution it contains** (often not visually distinguishable). Protocol information can change the probability assigned to a solution identity but cannot make it directly visible.

**Evaluation for SteMy.** ProBio makes a compelling case for **testing video + protocol**, not excluding text from the system. Equally, it motivates labeling inferred reagent identity as **inferred**, not observed. The collection could later complement FineBio with real protocol text and additional laboratory settings, but its MultiAR classification labels must not be pooled with FineBio's temporal intervals without an explicit ontology and task conversion. [Original paper PDF](https://papers.nips.cc/paper_files/paper/2023/file/81c7202dbd3cd3006b35a58a076195c0-Paper-Datasets_and_Benchmarks.pdf).

### HoloAssist (2023): Interactive guidance during physical tasks

**Question.** What information must an AI assistant recognize to guide a person performing physical work, and when should it speak or intervene?

**Data and method.** HoloAssist provides approximately **166 hours** of egocentric interactions involving performer–instructor pairs and synchronized multimodal data. A human instructor guides a performer through practical tasks; the corpus records dialogue, physical actions and interaction events suitable for anticipation, instruction and intervention benchmarks. This is principally a **dataset and task suite**, not one model demonstrating solved physical assistance.

**Evaluation and limitations.** Task annotations support evaluation of action understanding, conversation and assistance in ways that ordinary video action datasets do not. However, its activities and intervention criteria are not the same as wet-lab protocols, and assistance quality cannot be summarized by clip classification accuracy. The presence of an instructor also creates contextual signals absent from SteMy's unattended video logging scenario.

**Relevance.** Defer HoloAssist-specific work until SteMy adds live user guidance and feedback. It establishes useful concepts for intervention timing and human-centered interaction but is not required to train the initial offline video-to-procedure VLM. [Official project](https://holoassist.github.io/).

### FineBio (2025): Hierarchical steps and atomic operations

**Question.** Can computer vision recover the hierarchy of a biological experiment from **untrimmed** video: broad procedural steps, individual hand operations and the physical objects involved?

**Data.** FineBio contains **226 trial videos**, about **14.5 hours**, from **32 participants** executing **seven protocols** associated with four broader experimental procedures. It has **3,541 annotated steps**, approximately **50,000 atomic operations** (average duration around **0.9 seconds**), and about **71,500 object boxes** on roughly **1,935 selected frames**. Steps average around **14.3 seconds**. Step classes are more constrained in their order than operations, and two hands can perform **overlapping** operations. Each atomic operation includes a verb, manipulated-object category, affected-object category and acting-hand annotation. The experimental setting uses mock procedures with simplified timing and no real reaction outcomes.

**Architecture.** FineBio benchmarks separate tasks, rather than one end-to-end assistant:

1. **Step segmentation:** a time-ordered feature sequence is passed to temporal models such as MS-TCN++/ASFormer. The output is the predicted step label for each temporal position; contiguous labels create step segments.
2. **Atomic-operation localization:** ActionFormer accepts temporal I3D representations, proposes action intervals, predicts verbs and object roles, and can combine these into one of **244 defined operation classes**. These are *closed-set* temporal detections. They need not be adjacent or exclusive in time.
3. **Object detection:** selected RGB frames are annotated with boxes for laboratory objects/hands. These sparse boxes are not continuous ground-truth identities across entire videos.

The released baseline extracts features using pretrained I3D (including RGB and optical-flow processing) before temporal modeling. The **representation is a design decision of the published baseline**, not a constraint on how SteMy may use FineBio's raw videos.

**Evaluation.** Step segmentation reports frame accuracy, edit score and segmental F1 at several temporal intersection-over-union (tIoU) thresholds. For an annotated step spanning 10–20 seconds, a prediction spanning 12–23 seconds has imperfect overlap even if its class is correct. Thus F1@75 is stricter than F1@10. Atomic-operation detection reports **temporal mAP**, which ranks predictions and checks both class agreement and overlap. The published multi-head ActionFormer complete-operation test average mAP over tIoU **0.3–0.7 is about 34.1%**, whereas our separately trained model achieved **36.30% on validation**, not an interpretable improvement over a different test split.

**What the results establish.** Specialized models can identify broad ordered steps, but strict boundaries and object-role distinctions remain difficult. The paper reports confusion between visually similar operations involving different laboratory objects and notes the absence of explicit spatial box information inside its global I3D atomic-action representation. This suggests a plausible bottleneck; it does **not** demonstrate that adding a detector will necessarily improve recognition.

**Limitations and relevance.** FineBio is our **primary training/evaluation source** because it provides dense observed step and action intervals, not because its ActionFormer architecture must be copied. For VLM training, convert original video clips to explicit observed step/operation outputs while preserving absolute timestamps, left/right hands, overlapping events, official participant-disjoint **161 train / 30 validation / 35 test** recordings, and unknown/missing evidence. FineBio cannot alone validate real reagent identity, volumes, reaction success, free-form error detection or cross-laboratory generalization. [Dataset and code](https://github.com/aistairc/FineBio).

### LabOS (2025): Laboratory-specialized VLM and assistance system

**Question.** Can a multimodal foundation model, adapted to laboratory examples and given procedure context, monitor a scientist and provide step-related feedback through an interactive interface?

**Architecture.** LabOS combines a digital scientific agent environment with a **physical laboratory assistant**. Egocentric smart-glasses imagery is sampled into short video segments (described as roughly **5–10 seconds** at around **4 frames/s**), supplied alongside relevant protocol context to a domain-adapted Qwen-VL family model, and returned as structured JSON for a visual guidance interface. The orchestration may include planning, knowledge and tool services, but these are not all separately trained visual perception networks. The **physical** and **digital** components support different claims and evaluation tasks.

**Model adaptation.** The preprint describes supervised fine-tuning (SFT), parameter-efficient **LoRA** adaptation and further group-relative policy optimization (GRPO) within a family of models of different sizes. LoRA learns small weight updates while much of the pretrained backbone remains fixed; GRPO uses relative reward feedback to increase preference for outputs scoring better on the authors' criteria. Neither procedure alone guarantees that statements are factually visible.

A **public 7B adapter** exists for **Qwen2.5-VL-7B-Instruct**. Its official model card documents FineBio + JoVE training, LoRA configuration (rank **32**, alpha **64**, dropout **0.05**) and a two-epoch SFT setup with frozen vision components. It should be distinguished from the full family of models, and there is insufficient basis to assume every large-model training or performance result applies to the released adapter. [Adapter card](https://huggingface.co/cong-lab/labos-vlm-7b).

**Evaluation.** The preprint introduces **LabSuperVision (LSV)**. Its benchmark artifacts include **255 step-identification items**, **512 monitoring/advancement items** and **246 pipette-use correct/error items**. These are different tasks and are not 1,013 independent long experimental recordings. In the paper, expert assessors rate general VLM protocol and issue outputs using **0–5 quality rubrics**; reported protocol-quality scores for leading general models are on the order of **2–3/5**. The authors report **over 90% error-detection accuracy for a much larger 235B model** on a specified held-out evaluation. That figure cannot be attributed to the 7B adapter or treated as FineBio atomic mAP. The XR demonstration is not the same as a standardized per-event latency or fine manipulation recall benchmark.

**Assessment.** LabOS is the closest application-level precedent for a VLM-first SteMy. Its released adapter is especially valuable because comparing **Qwen2.5-VL-7B base versus LabOS 7B on identical videos/prompts** helps isolate the benefit of laboratory specialization. But its training used FineBio; overlap with SteMy's official validation/test recordings must be audited. FineBio performance of this adapter should be considered a seen-domain or potentially contaminated reference unless disjointness is verified. The released adapter/LSV have noncommercial license terms, affecting future product use. LabOS is a **2025 bioRxiv preprint**, not evidence of independently peer-reviewed performance.

### Proteomics laboratory agents (2025): Video-to-protocol and lab notes

**Question.** Can generative multimodal assistants capture practical experimental know-how from video, produce written protocols and identify departures from a reference procedure?

**Architecture.** The paper uses a **Gemini 2.5-based multi-agent system**, coordinated with Google's Agent Development Kit. A **Protocol Agent** generates instructions from video/audio of a demonstration; a **Lab Note Agent** compares another execution with a reference; other agents retrieve documentation, instrument status or QC history. These modules are **specialized tool workflows**, not five independent computer-vision models whose errors must all be trained or benchmarked. Video is analyzed alongside language, documents and sometimes instrument information.

**Training and outputs.** The main system is an application of existing multimodal models and tools, not a newly trained dense step detector. Generated outputs include human-readable procedures, laboratory notes and suspected mistakes. A written protocol is useful context for checking deviations but can also cause the model to report *expected* steps even if video evidence is missing.

**Evaluation.** For **ten protocols**, human experts rated produced instructions at approximately **4.1/5** averaged over criteria such as coverage, correctness, order, safety and presentation. This is a useful quality judgment, but it is not an event-level visual accuracy or timing score. For **70 deliberately introduced mistakes across 28 experiments and 421 steps**, mistake detection yielded **recall 0.74** and **precision 0.41**. Recall was highest for omissions (**91%**) and lower for execution mistakes (**53%**) and step-order mistakes (**38%**). Precision 0.41 means many alerts did not correspond to annotated mistakes; it would not justify unattended high-confidence corrective intervention. The authors reported **a little over two minutes** to generate one lab note under their evaluation conditions, which is compatible with offline review but not a real-time guarantee.

**Observed limitations.** The paper highlights visually similar instruments, small or partially occluded objects, missed brief events with approximately **1-Hz video sampling**, and hallucinated actions. These mechanisms are directly relevant to SteMy: fluent procedure text cannot substitute for localized visual evidence.

**Relevance.** This study already demonstrates the value of **upload-video → formatted notes**, so SteMy should not claim that workflow itself is novel. A stronger differentiator would be a **timestamped, inspectable execution log** with event-level precision/recall, uncertain states, visible evidence and corrections, compared against the real execution rather than only document-rater satisfaction. The initial implementation does not need to copy the five-agent orchestration. [Article](https://doi.org/10.1038/s44320-025-00179-1).

### ExpVid (2026): Scientific experiment video understanding

**Question.** Do modern multimodal models understand scientific experiments beyond listing visible instruments and generic actions?

**Data and task.** ExpVid (ICLR 2026) compiles scientific experiment videos and expert-validated questions covering **fine-grained perception**, **procedural understanding**, and **scientific reasoning**. The conference version reports evaluating **20 multimodal models**; earlier drafts sometimes state a different count. The tasks ask whether a model can identify apparatus/actions, follow the logic and order of operations, and relate observed procedure to experimental outcomes.

**Method and evaluation.** This is primarily a **benchmark of existing VLMs/MLLMs**, not a new fine-grained temporal action detector. Models answer questions about the footage; responses are graded against expert-prepared answers. The study finds that identifying coarse actions can be easier than handling fine manipulations, state changes and experiment-specific scientific implications. Such findings are relevant to lab understanding, but **question-answering accuracy cannot be equated with timestamped step segmentation** or automatically generated notes.

**Relevance and limitations.** ExpVid broadens evaluation beyond FineBio's standardized protocols and can test whether a candidate VLM understands scientific apparatus or evidence. However, publication-style edited scientific videos may differ from uninterrupted lab-camera recordings, and QA prompts may reveal details not requested in free-form logging. Use ExpVid as **complementary external evaluation**, not as a replacement training corpus for dense temporal operations. [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html).

### CREOLab (2026): Procedure captioning and object bias

**Question.** When asked to write a procedure from laboratory video, does a VLM describe observed actions or infer what someone probably does with familiar equipment?

**Controlled data.** CREOLab uses **13 creative laboratory tool-use scenarios**, each captured with **five levels of irrelevant objects**, yielding **65 short videos**, typically around 10–60 seconds. The same operation is presented with changing decoys. Three scenarios are used for prompt development and ten for evaluation. Ground truth includes human action captions and object locations, allowing controlled study of whether distractors cause the model to hallucinate additional actions.

**Pipeline.** The evaluated systems split videos into roughly **six-second chunks**, associate detected object names/positions (manual or automatic) with each chunk, ask a VLM to caption it, and then integrate segment descriptions into a numbered procedure. A checklist-oriented evaluator compares that text with human reference requirements, paying attention to missed or invented steps rather than surface word overlap. This is a procedural-caption **evaluation setup**, not a newly trained end-to-end lab action network.

**Results.** Under a GPT-5 manual-object condition, the authors report a checklist **overall score of 81.8 with zero decoys, falling to 67.4 with four decoys**. In the automatic-object condition, corresponding scores are about **73.7 → 62.1**. These are checklist quality scores, **not** percentages of completely correct procedures or atomic-operation detection accuracy. The controlled paired manipulation supports a causal effect of adding irrelevant objects **under the evaluated model/setup**, but not an equal effect size for every VLM or all scientific protocols.

**Assessment.** This paper makes an actionable research point for SteMy: even correct visual object recognition may encourage *wrong action inference* when the model relies on typical tool affordances. When evaluating video-to-log systems, check for **fabricated actions and missing genuine actions**, especially when equipment clutter changes. Existing code and paired videos provide a reproducible diagnostic, while the relatively few deliberately unusual operations limit immediate generalization to long biomedical experiments. [Paper and dataset](https://doi.org/10.1039/D5DD00542F).

### Xu & Hu (2026): Operation recognition versus context shortcuts

**Question.** How well can ordinary pretrained visual features recognize operations in released laboratory videos, and do clip-level issue labels reflect actual physical errors or contextual shortcuts?

**Data and method.** The authors prepare **361 usable LSV-related recordings** and compare frozen image/video encoders (ResNet50, R3D-18, VideoMAE, TimeSformer) with relatively simple downstream classifiers. A **metadata-only baseline** receives operation/source context without the actual visual evidence. They group correlated recordings and viewpoints during cross-validation to reduce train/test contamination.

**Two distinct evaluations.** On the **six sufficiently frequent operation classes**, their original grouped cross-validation reports **0.9730 ± 0.0167 accuracy** and **0.9341 ± 0.0764 macro-F1**, using **183** video examples. It is a restricted frequent-class benchmark, not accurate recognition of arbitrary laboratory procedures. Under the authors' separate unified encoder-comparison protocol, reported top-six accuracy is lower, roughly **0.8687–0.8899**, so the two settings should not be merged into a single leaderboard.

For **binary issue-risk screening**, an R3D-based visual classifier yields cross-validated **average precision ~0.244 ± 0.153**, while the metadata-only source/operation baseline obtains **~0.258 ± 0.113**. Sparse positives and wide uncertainty mean these are not decisive statements that visual evidence has zero value. Instead, **metadata can predict issue labels about as well as that visual baseline**, warning that labels may be confounded by which experiment or source produced them.

**Assessment.** The negative-control design is more transferable than the headline accuracy. A SteMy experiment should compare video, protocol-only/context-only, and combined inputs, with participant/trial grouping and per-class results. If protocol-only information predicts events almost as well as the video, a high aggregate score is inadequate evidence of visual understanding. [Article](https://doi.org/10.1007/s10791-026-10512-3).

### LabProc and Tacit (2026): Laboratory procedure benchmark

**Research question.** Can video models generalize to varied laboratory procedures with tasks extending from equipment recognition to motion- and procedure-dependent understanding?

**Reported corpus and approach.** An associated 2026 NeurIPS **submission / preliminary release** describes approximately **1,037 laboratory videos totaling 159.8 hours**, with several tasks ranging from static object recognition to motion-intensive and procedural reasoning. The project also discusses an adapted video representation model, sometimes labeled Tacit. These figures come from the released submission description rather than an independently reproduced audit.

**Evaluation limits.** This work's evaluation format differs from FineBio dense interval supervision and ExpVid question answering. At the review cutoff, peer-review acceptance, exact dataset/annotation availability, usage permissions, and cross-dataset overlap should be checked before treating it as an established benchmark or committing data to SteMy training.

**Relevance.** Potentially useful for later domain transfer or pretraining if the videos and step labels can be accessed and audited. It is **not needed for the first FineBio RGB baseline**. [Dataset landing page](https://huggingface.co/datasets/LabProc/labproc).

## 3. Overall comparison and evaluation

### 3.1 What existing methods solve, and what remains unproven

The literature clusters into four useful capabilities, not a single “laboratory understanding” scoreboard.

| Capability | Representative evidence | Strongest supported conclusion | Gap relevant to SteMy |
| --- | --- | --- | --- |
| **Protocol / step recognition** | BioVL, ProBio, FineBio, LSV context audit | Video can support instruction alignment, activity classification and temporally localized steps; written instructions can disambiguate tasks | Recognition and exact boundaries of short/overlapping hand operations, new equipment and unedited complete sessions |
| **Laboratory VLMs and assistance** | LabOS, HoloAssist | A VLM can be specialized for lab tasks and integrated with protocol context and guidance interfaces | Stable long-horizon state, validated short-event recall and independent generalization at the publicly released model scale |
| **Procedure reconstruction and documentation** | Proteomics agents, CREOLab | Video-to-text protocols and notes are useful, but outputs may omit visible actions or invent plausible steps | Evidence-linked *actual execution* records with objective event-level accuracy rather than only prose ratings |
| **Scientific state and reasoning** | ProBio TransST, ExpVid, LabProc submission | Video and context can inform object/solution and scientific reasoning, but physical observability limits what can be verified | Reliable separation of observed actions from inferred contents, volumes, outcomes and procedural expectations |

**No reviewed work directly establishes an open, reproducible, high-accuracy system that performs FineBio-style step+hand-specific atomic event localization and then emits a fully evidence-grounded longitudinal experiment log across unseen laboratories.** This is a statement about the scope of the works reviewed, **not proof that no such system or competing unpublished implementation exists**.

**Modular versus one-model tradeoff.** FineBio's specialist temporal models are tailored to well-defined closed-set intervals and efficient head-level training, but depend on fixed upstream I3D features and do not generate notes. LabOS and the proteomics system accept richer raw video/context and generate flexible text; neither's published aggregate headline establishes precise temporal operation detection. A **single VLM with a structured output schema** is therefore a rational first SteMy baseline. Adding a detector, graph model or multiple VLM calls should follow a demonstrated failure and controlled comparison, not architectural preference.

### 3.2 How to interpret reported results and choose the next experiment

Metrics in these papers measure different things. **FineBio temporal mAP** tests ranked intervals with correct action labels at prescribed overlap thresholds; **ProBio top-1 accuracy** tests classification of a selected activity; **LSV operation accuracy** tests frequent clip classes; **proteomics human rubric scores** assess overall generated-document quality; **LabOS error accuracy** applies to its particular model scale and evaluation; **CREOLab checklist scores** assess procedural-caption requirements under distractors. They cannot be compared numerically as if 90% from one were better than 74% from another.

Three particularly consequential methodological controls follow from the research:

1. **Video evidence versus protocol expectation.** Test video-only and video-plus-protocol predictions on identical clips; compare against **observed intervals**, and include a plausible but incorrect-protocol diagnostic. Protocol conditioning can genuinely help (ProBio), yet also pull descriptions toward expected or typical operations (CREOLab, proteomics).
2. **Temporal granularity and visibility.** A model can describe a step lasting ~14 seconds while missing a hand operation under one second. Report both step segmentation and atomic temporal precision/recall or mAP, stratified by duration and visible/occluded conditions. Treat missing visibility as unknown, not confirmed omission. Sampling and resolution are part of the evaluated inference system.
3. **Split integrity and benchmark provenance.** Use FineBio's official **161/30/35** video splits, grouped by participants and trial views. LabOS's 7B adapter trained on FineBio, so FineBio validation is **not automatically independent of its training data**. Include metadata-only and protocol-only baselines where context may explain labels. Distinguish held-out test numbers from validation and do not conflate different task-specific scores.

**What I recommend for SteMy now (research implication, not another architecture decision):** Construct a raw-video-to-structured-event FineBio evaluation with timestamps, both step and hand-specific atomic operations, and a stable output parser. Benchmark a pretrained VLM versus a domain-specialized one, video-only versus video+protocol, before fine-tuning. Then train **one** model on the full FineBio training split and evaluate whether it increases *observed event accuracy*, not merely produces more convincing protocol prose. Only after step/action reconstruction works should we add dedicated mistake identification, sophisticated verification modules, or streaming optimization. The [active roadmap](../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md) specifies implementation milestones.

---

**Reading and source note:** This review synthesizes published papers, official dataset/model cards and clearly labeled preprints. It does not claim to have executed every released model. Paper-specific metrics have their original populations and evaluation definitions; numerical results are paraphrased from their sources. The former nested Topic 01 notes are preserved in this repository's Git history but are not needed to read or use this document.
