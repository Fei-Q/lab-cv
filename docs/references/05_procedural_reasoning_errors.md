> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28) as an implementation-planning authority.** This literature review remains a usable historical research reference, **not an obsolete factual source**. Current approved architecture: **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](../archive/historical_decisions/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Paper findings and source citations below are preserved.

---

# [SUPERSEDED] 05. Protocol Reasoning, State Tracking & Mistake Detection

**Literature review | November 15, 2026**  
**Purpose:** Critically examine methods that transform recognized video events into a *procedural execution history*: how steps relate to one another, which actions are prerequisites versus optional, what has been completed, how unexpected behavior is handled, and when evidence supports a mistake or an explanation. Evaluate these methods against SteMy's **primary offline use case, accurate step/action reconstruction and experiment documentation**, with mistake identification and live intervention as later extensions.

**Scope:** Video-to-procedure alignment, task/flow graphs, progress/state tracking, planning versus observation, normal-only anomaly modeling, video mistake detection/recognition/explanation, and transfer to unseen procedures. FineBio temporal segmentation and video VLM architectures are detailed in [Topics 02](./02_video_action_temporal_models.md) and [03](./03_video_language_models_grounding.md); laboratory systems in [Topic 01](./01_laboratory_procedure_understanding.md). Implementation remains governed by the [active SteMy roadmap](../archive/historical_decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md); **this review does not authorize a premature task-graph or mistake-detection architecture**.

**Core distinction:** A **procedure** specifies allowed or intended actions; an **execution** describes what occurred. A **plan** predicts actions that could achieve a goal, whereas an **observer** must infer evidence-supported actions from video. A task-graph path can be *valid* and still be an **incorrect reconstruction of the recording**.

For clarity:

- `P`: protocol requirements, optional steps, dependencies and permitted repetitions.
- `O`: observations tied to frames/timestamps (e.g., right hand presses pipette plunger).
- `H`: hypothesized executed steps and their ordering, derived from `O`.
- `S`: evolving procedural state (what is confirmed, unknown, repeated or in progress).
- `D`: deviation hypothesis, defined relative to `P` and supported by `O`/`S`, **not** inferred from `P` alone.

An experimentally sound record preserves the distinction `P ≠ H` when the data do not support a perfect execution.

## 1. Papers at a glance

This table is the **table of contents**. The studies are grouped conceptually: procedural alignment/graphs, state/progress, and mistake understanding. The paper link leads to a primary publication or clearly labeled preprint. Native benchmark tasks and metrics differ substantially.

| Paper / source | Year, status | Research task / output | Core method | Why it matters for SteMy |
| --- | --- | --- | --- | --- |
| [CrossTask](#crosstask-2019-compositional-step-discovery-from-narrated-video) ([paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhukov_Cross-Task_Weakly_Supervised_Learning_From_Instructional_Videos_CVPR_2019_paper.html)) | 2019, CVPR | Step detection/localization with weak supervision | Text/narration + ordered step constraints + shared action/object components | How procedure text can assist event alignment without dense labels |
| [Dual Dynamics Networks](#dual-dynamics-networks-2020-planning-is-not-execution-reconstruction) ([paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1340_ECCV_2020_paper.php)) | 2020, ECCV | Start/goal images → plausible action plan | Learned state/action latent dynamics | Distinguish **planning** from video observation |
| [EgoProceL / CnC](#egoprocel-2022-learning-steps-across-egocentric-executions) ([paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1886_ECCV_2022_paper.php)) | 2022, ECCV | Discover steps/order across demonstrations | Self-supervised temporal correspondences | Flexible timing and individual execution variation |
| [Graph2Vid](#graph2vid-2022-aligning-a-partially-ordered-procedure-with-video) ([paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/6132_ECCV_2022_paper.php)) | 2022, ECCV | Step localization using a procedure flow graph | Partial-order graph + graph-to-video dynamic alignment | Handle valid alternative step orders |
| [P3IV](#p3iv-2022-probabilistic-planning-with-weak-supervision) ([paper](https://openaccess.thecvf.com/content/CVPR2022/html/Zhao_P3IV_Probabilistic_Procedure_Planning_From_Instructional_Videos_With_Weak_Supervision_CVPR_2022_paper.html)) | 2022, CVPR | Start/goal → uncertain plausible plans | Transformer, memory, generative latent variation | Multiple valid futures are not observed history |
| [Video-Mined Task Graphs](#video-mined-task-graphs-2023-empirical-step-transition-structure) ([paper](https://papers.neurips.cc/paper_files/paper/2023/hash/d62e65cfdba247e0cd7cac5964f9fbd9-Abstract-Conference.html)) | 2023, NeurIPS | Infer graph; improve keystep localization | Mine probable dependencies from how-to videos | Avoid a single rigid script |
| [OPEL](#opel-2024-aligning-videos-without-fixed-step-timing) ([paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6e4b14e76d0d4f42a9dff031a7a8417b-Abstract-Conference.html)) | 2024, NeurIPS | Discover shared steps from multiple executions | Optimal transport with temporal priors | Repeated/variable-duration execution |
| [ProTAS](#protas-2024-causal-action-progress-and-task-graphs) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html)) | 2024, CVPR | Current step/progress in streaming video | Causal segmentation, progress estimates, transition graph | Eventual live state tracker |
| [KEPP](#kepp-2024-graph-conditioned-procedure-planning) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Nagasinghe_Why_Not_Use_Your_Textbook_Knowledge-Enhanced_Procedure_Planning_of_Instructional_CVPR_2024_paper.html)) | 2024, CVPR | Start/goal → plan with knowledge | Weighted procedural knowledge graph | How priors regularize *plans*, not evidence |
| [Task Graph MLE](#task-graph-mle-2026-learning-partial-order-constraints) ([paper](https://doi.org/10.1109/TPAMI.2026.3689721)) | 2026, TPAMI | Learn prerequisites/optional steps; support QA | Differentiable edge-weight maximum likelihood | Formal representation of allowed procedure variability |
| [EgoPER / EgoPED](#egoper--egoped-2024-normal-only-error-detection) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html)) | 2024, CVPR | Detect execution errors after learning normal examples | Step prototypes + hand–object relations | Distinguishes action recognition from execution quality |
| [PREGO](#prego-2024-online-step-versus-expected-step-mismatch) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html)) | 2024, CVPR | Online procedure mismatch alarm | Recognized current action versus LLM next-step forecast | Risk of treating valid unexpected steps as mistakes |
| [CaptainCook4D](#captaincook4d-2024-labeled-procedural-errors) ([paper](https://proceedings.nips.cc/paper_files/paper/2024/hash/f4a04396c2ed1342a5d8d05e94cb6101-Abstract-Datasets_and_Benchmarks_Track.html)) | 2024, NeurIPS D&B | Mistake recognition; multistep localization; procedure learning | Normal/error recordings + step and atomic annotations | Future error supervision with explicit task definitions |
| [AMNAR](#amnar-2025-several-valid-actions-can-come-next) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Modeling_Multiple_Normal_Action_Representations_for_Error_Detection_in_Procedural_CVPR_2025_paper.html)) | 2025, CVPR | Detect deviations in action *execution* | Multiple possible normal next-action feature representations | Important control against rigid-next-step false alerts |
| [GTG2Vid](#gtg2vid-2025-graph-alignment-that-can-reject-frames) ([paper](https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Error_Recognition_in_Procedural_Videos_using_Generalized_Task_Graph_ICCV_2025_paper.html)) | 2025, ICCV | Joint segmentation + error localization/type | Generalized task graph, frame/node dropping, VLM-generated error features | Graph alignment must **allow unexpected actions** |
| [MistSense](#mistsense-2025-combining-order-and-physical-execution-errors) ([paper](https://openaccess.thecvf.com/content/ICCV2025/html/Patsch_MistSense_Versatile_Online_Detection_of_Procedural_and_Execution_Mistakes_ICCV_2025_paper.html)) | 2025, ICCV | Online order and execution mistakes; explanation | RGB + hand-pose temporal model; LLM explains flags | Different visual evidence for error subtypes |
| [TI-PREGO](#ti-prego-2026-anticipation-prompts-and-evaluation-imbalance) ([paper](https://doi.org/10.1016/j.cviu.2025.104613)) | 2026, CVIU | Improved online one-class mismatch | CoT/ICL/LoRA next-step anticipation, temporal aggregation | Error alerts depend on forecasting and recognition errors |
| [AXG-Reasoner](#axg-reasoner-2026-fine-subactions-and-evidence-focused-vlm-reasoning) ([paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lee_AXG-Reasoner_Error_Detection_and_Explanation_in_Long_Task_Videos_with_CVPR_2026_paper.html)) | 2026, CVPR | Detect and explain subtle long-video errors | Normal-video subaction graph + selected keyframes + frozen VLM | Why focused evidence may beat whole-video prompts |
| [MD-VQA / Video Mistake Post-Training](#md-vqa-2026-video-mistake-post-training-for-unseen-procedures) ([preprint](https://arxiv.org/abs/2608.28406)) | 2026, **preprint** | Did a described step occur correctly? | VLM post-training with instruction–video discrepancy rewards | Future new-protocol mistake generalization |
| [EgoIntent](#egointent-2026-what-why-and-next-before-the-outcome) ([preprint](https://arxiv.org/abs/2603.12147)) | 2026, **preprint** | What/why/next in video prefixes | Truncate footage before decisive result | Clean separation of anticipation from hindsight |
| [EgoProceVQA](#egoprocevqa-2026-key-step-centric-procedural-questions) ([preprint](https://arxiv.org/abs/2607.13792)) | 2026, **preprint** | Previous/optional/future/key steps QA | 3,600 generated+audited questions, agentic skill selection | External diagnosis of procedural state reasoning |
| [PIE-V](#pie-v-2026-mistake-and-recovery-data-construction) ([paper](https://openaccess.thecvf.com/content/CVPR2026W/EgoVis/html/Loginova_How_to_Correctly_Make_Mistakes_A_Framework_for_Constructing_and_CVPRW_2026_paper.html)) | 2026, CVPR Workshop | Synthetic mistakes and recoveries | Error/correction planner + generated video clips | Synthetic error-label realism and artifact audit |
| [Procedural Activity Understanding: An Execution-Centric View](#execution-centric-survey-2026-task-taxonomy-and-evidence-limits) ([survey](https://www.comp.nus.edu.sg/~dinggd/projects/pau/pau.html)) | 2026, **survey preprint** | Survey task taxonomy | Distinguish procedure and particular execution | Cross-checking field scope; not a new benchmark result |

## 2. Individual paper summaries and evaluation

### CrossTask (2019): Compositional step discovery from narrated video

**Research question.** Can a model find instructional *step occurrences* in a long video without someone labeling the start/end of each step? The supervision is intentionally weaker than FineBio's manually verified intervals.

**Method.** CrossTask uses narrated how-to videos, a task-specific **ordered list of steps**, and weak signal from narration/cross-video regularities. A compositional visual-text representation shares **action components** (for example "pour") and **object components** ("egg") across several tasks rather than treating each complete step name as an unrelated label. Learning searches for visually plausible moments under step-order constraints and encourages consistent recognition across related tasks. It is a video-to-step localization approach, not an autoregressive lab notebook generator.

**Evidence and interpretation.** CVPR 2019 introduces the CrossTask benchmark and evaluates step localization using held-out videos. The authors find sharing action/object components improves weakly supervised localization and helps unseen task combinations. Because **ordered steps are given as a prior**, alignment scores alone cannot establish that the model can discover an omitted or unexpected action. A model that aligns a reference step to some frame may simply be forced to select the least implausible time.

**SteMy relevance.** A useful historical precedent for splitting laboratory actions into **verb + objects** and connecting video with protocol text. FineBio already contains verified temporal event labels; we need not replace them with weak supervision. When observing a new protocol with no annotations, CrossTask-style transfer could help, but must allow an unmatched step. [Primary CVPR paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhukov_Cross-Task_Weakly_Supervised_Learning_From_Instructional_Videos_CVPR_2019_paper.html).

### Dual Dynamics Networks (2020): Planning is not execution reconstruction

**Task.** From an image depicting a **start state** and another depicting a **desired goal state**, predict a plausible sequence of actions connecting them. This is planning, not annotating a complete recorded execution.

**Method.** Dual Dynamics Networks (DDN) learn a latent space in which **states and actions** have linked transition dynamics. A state encoder compresses visual observations; learned forward/inverse dynamics predict how action choices change state and which actions plausibly connect successive states. Planning searches for action sequences likely to reach the visual goal, relying on learned transition regularities.

**Evidence.** ECCV 2020 compares DDN with prior planning methods on instructional-video-derived action sequences and shows improvements on its goal-conditioned planning benchmarks. The predicted steps are **possible plans**, not necessarily events shown in a held-out experiment video. Results cannot be interpreted as temporal action detection or experiment-documentation accuracy.

**SteMy relevance.** Important mainly to prevent a category error. SteMy may later use a planner to suggest **what should happen next**, but it should not automatically write a planner's output into an **observed-action log**. A legitimate future state `S_{t+1}` is a hypothesis until video or an independent sensor confirms it. [ECCV paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1340_ECCV_2020_paper.php).

### EgoProceL (2022): Learning steps across egocentric executions

**Question.** Can procedure structure emerge by comparing *several recordings of the same task*, even when the performer varies pace, viewpoint and exact action timing?

**Data and method.** Bansal et al. introduce **EgoProceL**, approximately **62 hours of egocentric videos from 130 subjects performing 16 tasks**. Their **Correspond and Cut (CnC)** approach discovers temporal correspondences among action patterns across demonstrations without assuming that steps occur at the same normalized video time or last equally long. The method uses these cross-video matches to identify repeated keystep structure and avoid background sequences.

**Evaluation.** ECCV 2022 evaluates procedure-learning/step-discovery F1 on EgoProceL and established datasets, reporting improvements of **5.2% on ProCeL** and **6.3% on CrossTask** relative to the authors' chosen baselines. Those are procedure-learning scores, **not** FineBio step segment F1@50 or complete atomic-operation mAP. They assume multiple demonstrations are available and contain enough shared structure.

**SteMy relevance.** Useful when comparing repeated recorded experiments to infer a common skeleton, optional actions and typical step duration variation. But a frequent pattern across normal trials does not prove a specific action occurred in an individual video. For the current model, keep FineBio's actual step/operation labels authoritative. [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1886_ECCV_2022_paper.php); [project](https://sid2697.github.io/egoprocel/).


### Graph2Vid (2022): Aligning a partially ordered procedure with video

**Problem.** A written procedure may list steps in a preferred order, but several orders can be valid. For example, a technician may label tubes before preparing the rack or afterward, while both must precede a later transfer. A method that forces **one exact transcript** can misidentify valid alternative executions.

**Formal idea.** Graph2Vid represents the generic procedure as a **directed flow graph**. A path through the graph specifies a permissible sequence of step labels, and the edges encode a **partial order** rather than a single fixed sequence. The model computes an alignment score between visual features and each potential step label; **dynamic programming** then searches for a path and sequence of time assignments that maximize visual correspondence subject to the graph. It predicts **which path through the graph best fits the video** and **where those steps occurred**. The graph can come from manual instructions or parsing, and no video-specific step-order transcript need be supplied at test time.

**Evaluation.** ECCV 2022 augments **CrossTask** with procedure flow graphs and compares step localization under weaker supervision with methods that require additional annotated sequence order. The authors report competitive localization and lower annotation requirements. The evaluation assumes a graph of legitimate steps exists, which means invalid/unmodeled actions can be forced into the closest valid node unless the alignment formulation explicitly provides skip/background/unmatched choices.

**SteMy assessment.** This is the foundational argument **against equating protocol understanding with fixed-order matching**. Optional/reordered actions should be represented as possible paths. But our main task is **reconstructing the observed sequence**, not finding the graph's most plausible canonical path. We should keep a video-derived observation list distinct from the graph alignment and flag ambiguous matches, rather than silently filling expected actions. [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/6132_ECCV_2022_paper.php); [official implementation](https://github.com/SamsungLabs/Graph2Vid).

### P3IV (2022): Probabilistic planning with weak supervision

**Question.** If we know the current and goal images but lack the intervening actions, can a model propose **several plausible plans** and represent their uncertainty?

**Method.** P3IV uses a **transformer-based action sequence planner with memory** plus a **probabilistic generative module** that produces alternative intermediate action sequences. Its supervision comes partly from natural-language instructions, rather than dense temporal labels identifying every intervening visual step. Training encourages plans to be compatible with start/goal observations and procedural structure; at inference, sampled plan sequences provide alternatives instead of pretending there is a unique inevitable path.

**Evidence.** CVPR 2022 evaluates planning success and sequence correctness on three instructional-video benchmarks and reports gains over compared fully supervised planning methods in the authors' setting. The task provides **a desired goal** and scores plausible action plans, not what an untrimmed video actually shows. Generation diversity is valuable for planning but should not be confused with calibrated posterior confidence over physical events.

**SteMy assessment.** A clear rationale for maintaining multiple **possible next steps** and not flagging every deviation from the single most likely transition. It provides no direct evidence of better observed-action extraction from FineBio clips, so probabilistic planning is a *future* protocol aid, not a near-term learning objective. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/html/Zhao_P3IV_Probabilistic_Procedure_Planning_From_Instructional_Videos_With_Weak_Supervision_CVPR_2022_paper.html).

### Video-Mined Task Graphs (2023): Empirical step-transition structure

**Problem.** A hand-written linear instruction list can be too restrictive and may not describe how people perform a procedure in real recordings. Can valid sequence variability be **learned from demonstrations**?

**Method.** Ashutosh et al. construct a **probabilistic task graph** from collections of how-to videos. The graph contains keystep nodes and directed edges reflecting likely transitions/ordering, estimated from recurring sequences rather than assuming every video follows the identical list. For a new video, an initial **zero-shot vision–text keystep score** measures correspondence between visual features and candidate step descriptions. The discovered graph then regularizes this sequence of local scores toward plausible global execution paths. The paper also uses graph-informed learning to improve representations.

**Evidence.** NeurIPS 2023 reports gains in **zero-shot keystep localization** and video representation learning on multiple how-to datasets relative to models without its learned graph. Its learned graph reflects **frequency in the training data**, not a scientifically verified list of required step preconditions. A rare valid execution may receive low probability, and a consistently omitted step in training could incorrectly appear optional.

**SteMy assessment.** A useful mechanism for learning which sequences *typically* occur, especially when the next recording uses a familiar protocol. But the model must not turn a high-probability edge `aspirate→dispense` into evidence that dispensing happened. Preserve confidence and raw visual event citations separately. [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2023/hash/d62e65cfdba247e0cd7cac5964f9fbd9-Abstract-Conference.html).

### OPEL (2024): Aligning videos without fixed step timing

**Research question.** Can common step sequences be discovered across recordings of the same activity when performers vary the timing, repeat activities or include background actions?

**Method.** OPEL casts cross-video correspondence as an **optimal transport (OT)** problem. Frames from two recordings are represented as feature vectors; a **transport matrix** specifies how much mass from each frame in one video should match frames in the other. Standard optimal transport seeks low-cost pairings based on feature distance. OPEL adds (1) a regularizer favoring temporally and semantically plausible local correspondences, and (2) a **KL-divergence** penalty toward an exponentially decaying temporal prior. Unlike rigid monotonic dynamic time warping, this permits more flexible matches while still discouraging arbitrary temporally distant pairings.

**Evidence.** NeurIPS 2024 reports average improvements over the authors' procedure-learning baselines, including **22.4% in IoU and 26.9% in F1 on EgoProceL**, and **46.2% in F1** averaged across the evaluated third-person ProCeL/CrossTask settings. These are **reported relative improvements**, not necessarily percentage-point increases. Comparisons depend on data split and metric definitions for automatically discovered keysteps.

**SteMy assessment.** Potentially useful when studying *repeated experimental runs* and their common structure without full manual annotation. It does not inherently distinguish a legitimate extra step from an erroneous insertion and is not a direct supervised alternative to FineBio's dense labels. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6e4b14e76d0d4f42a9dff031a7a8417b-Abstract-Conference.html).

### ProTAS (2024): Causal action progress and task graphs

**Task.** At each time `t` of a **live video**, predict the current procedural action using only frames/features **at or before t**; optionally estimate how far the current step has progressed. This differs from our current offline reconstruction, which may use later context.

**Method.** ProTAS converts a temporal action segmentation architecture into a **causal** model, then adds an **action-progress prediction module** and a learned **task-transition graph**. Progress estimates help distinguish a step just beginning from one nearly finished and disambiguate uncertain transitions. Graph transitions regularize the predicted sequence to avoid implausible short labels and oversegmentation. Training uses labeled procedure videos; inference predicts from a prefix rather than the full recording.

**Evidence.** CVPR 2024 evaluates on **GTEA, EgoProceL and EgoPER** and shows that naively running offline-trained segmentation models on streaming prefixes can substantially reduce accuracy, while progress and graph constraints improve causal segmentation on their benchmarks. A causal model is not inherently calibrated to *physical step completion*; progress targets are operational annotations/normalized segment position, not a sensor measurement of reagent transfer.

**SteMy assessment.** This is an especially relevant **later streaming extension** and shows why we should not assume offline performance directly transfers to online intervention. Yet graph smoothing can also conceal optional or repeated valid actions. Our offline log should preserve observed step intervals and mark completion when supported, rather than force a graph path to be smooth. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html); [code](https://github.com/Yuhan-Shen/ProTAS).

### KEPP (2024): Graph-conditioned procedure planning

**Research question.** Does a planning model benefit when it can consult structured **training-domain procedural knowledge** instead of predicting each step from only the start and goal images?

**Method.** KEPP (*Knowledge-Enhanced Procedure Planning*) extracts a **directed weighted graph** from demonstrated task plans. Nodes correspond to steps/actions, while edges encode frequencies or probabilities of procedural transitions. A goal-conditioned planner combines image representations and this graph prior to produce a plausible **future sequence**. The graph behaves like a limited learned instruction manual: it restricts or favors sequences observed in training, without requiring the model to deduce all causal preconditions directly from images.

**Evidence.** CVPR 2024 evaluates procedure planning on **three standard instructional-video datasets** under varying sequence lengths and supervision, reporting improvements over its compared planning baselines. Those are **plan-generation results** in a known task space, not frame-level step recognition or error detection. A frequent procedure is not necessarily the only permissible or scientifically correct procedure.

**SteMy assessment.** Reinforces the potential utility of a structured protocol for *future suggestions*, but also the distinction between a goal-conditioned plan and a historical experiment log. Add graph priors to observation alignment only with an explicit option for unexpected/unknown actions. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Nagasinghe_Why_Not_Use_Your_Textbook_Knowledge-Enhanced_Procedure_Planning_of_Instructional_CVPR_2024_paper.html).

### Task Graph MLE (2026): Learning partial-order constraints

**Problem.** A graph showing only one path through a protocol cannot capture **independent steps, optional operations and several valid future steps**. Hand-authored graphs can be expensive and may not represent actual variation across users.

**Method.** Seminara, Farinella and Furnari introduce a differentiable **maximum-likelihood estimation** approach for a task graph's **directed edge weights / adjacency matrix** using observed step sequences. Instead of inferring each prerequisite using an ad hoc pairwise counting heuristic, the model updates graph parameters to make training executions likely under a probabilistic graph model. They also consider generating a graph from **visual or textual step embeddings**, so it can serve new tasks. The result describes *allowed or likely procedural relations*, not proof of actual completion in any specific video.

**Evidence.** TPAMI 2026 evaluates graph learning with additional graph annotations for **CaptainCook4D, EgoPER and EgoProceL**, reporting **+14.5%, +10.2%, +13.6% F1 improvements** over compared graph baselines for those datasets. Downstream evaluation includes **Ego-Exo4D questions** on previous, optional, missing and future steps; authors report relative gains ranging from about **0.10% to 15.16%** depending on the question type. The paper also reports improved online procedural mistake benchmarks. Graph-edge F1 and downstream QA should be distinguished from false-positive rates for an actual laboratory log.

**SteMy assessment.** One of the strongest formal precedents for representing **multiple valid steps**. A graph can inform whether a currently observed sequence is *permissible* while still leaving uncertain whether a camera-hidden action happened. However, estimating a graph requires enough representative executions or an expert-verified protocol; a graph learned only from scripted FineBio trials may simply reproduce FineBio's narrow order regularities. It should be evaluated when SteMy begins comparing multiple protocols, **not required for the first raw-video VLM baseline**. [TPAMI article](https://doi.org/10.1109/TPAMI.2026.3689721); [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/42081426/).


### EgoPER / EgoPED (2024): Normal-only error detection

**Question.** Can a model identify an **unusual or incorrect execution** of a recognized procedural step without having seen examples of every mistake during training? This is distinct from simply detecting a step in the wrong order.

**Data.** The CVPR 2024 paper introduces **EgoPER**, containing **386 untrimmed egocentric cooking videos (28 hours)** from five tasks, split into **213 normal and 173 erroneous executions**. The collection includes RGB, depth, gaze, audio and hand tracking with annotated steps, active-object boxes and error/normal frames. Its five reported error types are **omission, addition, modification, slip and correction**. Evaluations also consider HoloAssist and another procedure benchmark. An erroneous step can carry the **correct step name**, which defeats a method that checks only sequence order. An evaluated method's group splits and error-label definitions must be inspected before claiming unseen-protocol generalization.

**Architecture.** The proposed **EgoPED** system combines (a) a temporal **action segmentation** model, (b) graph-convolutional **relations among detected hands/active objects** and holistic frame features, and (c) **contrastive step prototype learning** from normal execution examples. Each step may have **multiple normal feature prototypes** to represent legitimate performance variation. At inference, a visual segment's distance/similarity to appropriate normal prototypes is an **error score**. No labeled examples of a specific failure type are required to fit the normal prototypes, although the model still requires knowledge of the expected step classes and normal training data.

**Evidence.** The published experiments report improvements in error-detection metrics over prior video anomaly methods, as well as smoother action segmentation. Their evaluation includes **error detection accuracy (EDA)** and **area under ROC (AUC)**. EDA is a benchmark-defined classification measure and should not be compared to temporal detection mAP or mistake-alert precision. A low prototype similarity can indicate viewpoint change, unknown equipment or a legitimate alternative technique, **not necessarily an error**.

**SteMy assessment.** An important demonstration that **visual execution quality** may differ despite a correct recognized step. This is not our immediate target: first recover the operation and evidence accurately on FineBio. If later evaluating pipetting technique, a normal-only model could be compared with dedicated mistake-labeled models while checking cross-person/equipment false positives. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html); [official repository](https://github.com/robert80203/EgoPER_official).

### PREGO (2024): Online step versus expected-step mismatch

**Research question.** Can an online assistant flag an unexpected procedural action using only examples of **correct action sequences** rather than enumerating every possible mistake?

**Architecture.** PREGO has two branches. A **causal action recognition** module converts video frames observed so far into a current action label. An **LLM-based symbolic anticipation** module receives a history of recognized actions and example correct sequences, and predicts the next expected action. A mismatch is a **mistake candidate**. It is one-class classification in the sense of learning normal sequences, not a visual detector that recognizes arbitrary unknown incorrect tools. The alarm depends on both modules: if vision mislabels an action or the anticipator fails to include a legitimate branch, the mismatch can be false.

**Data and metrics.** CVPR 2024 adapts **Assembly101** and **EPIC-Tent** to online error benchmarks, named **Assembly101-O** and **EPIC-Tent-O**. The original paper reports, for example, **F1 41.8%, precision 27.8%, recall 84.1%** on Assembly101-O in its *random-token prompt representation* ablation (Table 3). This is **a particular prompt/setup**, not a universal PREGO score; it illustrates high recall with many false alarms. The paper's tested systems operate on causal action features, whereas arbitrary full-recording retrospective analysis is a different information setting.

**SteMy assessment.** The clearest caution against treating `predicted next action ≠ detected current action` as a confirmed error. Real scientific protocols have optional orderings, retries, corrections and off-camera actions. The action detector can also be wrong. If we later use next-step prediction, it should represent a **set of allowed next actions**, an explicit `unknown` outcome, and independent visual evidence for any alert. This approach is a *later* mechanism, not a reason to train an LLM anticipator before reliable observed-action recognition. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html); [code](https://github.com/aleflabo/PREGO).

### CaptainCook4D (2024): Labeled procedural errors

**Research goal and data.** CaptainCook4D provides a richer benchmark of **actual executions containing normal or intentionally introduced errors**. NeurIPS 2024 Datasets & Benchmarks reports **384 egocentric recordings (94.5 hours)** of people executing cooking recipes, **5.3K step annotations** and **10K fine-grained action annotations**. Unlike predominantly normal FineBio protocols, the dataset intentionally includes variants of the same recipe with errors.

**Error taxonomy and tasks.** The project distinguishes **technique** errors (e.g., spilling ingredients during mixing), **measurement** errors (wrong quantity), **ordering** errors and other procedure deviations, with annotated step contexts. Its benchmark tasks include (1) **error recognition** (including supervised and zero-shot settings), (2) **multi-step localization**, and (3) **procedure learning**. These tasks evaluate different outputs: correct/incorrect decision for a segment, temporal step localization, or learning the shared procedural sequence.

**Evaluation and caveats.** The paper includes baseline results on its own recipes and participants. A multi-step localization score on cooking clips cannot be directly compared with FineBio atomic-operation detection mAP, even if both use IoU. Intentionally injected errors may differ from rare natural lab mistakes in severity, visibility and frequency. For measurement errors, the ground truth often comes from the controlled experimental script, not solely what is apparent from a single image.

**SteMy assessment.** A strong *future* error benchmark because normal and mistaken instances can share the same higher-level step label. The annotation structure can inform a SteMy distinction between `step recognized` and `step executed correctly`, but the dataset's cooking vocabulary and setup do not substitute for actual laboratory labels. [NeurIPS paper](https://proceedings.nips.cc/paper_files/paper/2024/hash/f4a04396c2ed1342a5d8d05e94cb6101-Abstract-Datasets_and_Benchmarks_Track.html); [project](https://captaincook4d.github.io/captain-cook/).

### AMNAR (2025): Several valid actions can come next

**Problem.** Normality is **multimodal**: after completing some steps, a person may correctly choose among several next actions, and even the same action can be executed through different valid motions. A single "normal action prototype" or one expected next label can create false alarms.

**Method.** **Adaptive Multiple Normal Action Representation (AMNAR)** conditions on past observed steps and predicts **all plausible next-action classes**, then reconstructs a corresponding **normal feature representation for each possible action**. The ongoing action's actual visual features are compared with these expected normal alternatives. It uses action-segment modeling and a task-graph/sequence prior to determine which normal representations are relevant, rather than treating unexpected class labels alone as conclusive. This combines **sequence permissibility** with **appearance/execution normality**.

**Evidence.** CVPR 2025 evaluates on procedural mistake benchmarks such as **EgoPER, CaptainCook4D and HoloAssist**, reporting improvements in error-detection measures over compared baselines. In the paper's ablations, a reported hybrid-training condition reaches **EDA 64.4% and AUC 68.5%**, while training solely on provided ground-truth action segments can yield **EDA 69.3% but AUC 51.4%**. These are **within-method configurations with differing data assumptions**, not an external benchmark leader board. The difference matters: a condition can improve a single operating-point accuracy while harming ranked discrimination.

**SteMy assessment.** The most relevant result for eventual protocol checking is the principle: **do not collapse several permissible next steps into one expected step**. We can represent alternative orders in a simple protocol schema before training an AMNAR-like model. Only when mistake labels are available should we evaluate whether a learned normal representation catches execution errors beyond sequence constraints. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Modeling_Multiple_Normal_Action_Representations_for_Error_Detection_in_Procedural_CVPR_2025_paper.html); [code](https://github.com/iSEE-Laboratory/AMNAR).

### GTG2Vid (2025): Graph alignment that can reject frames

**Problem.** Standard graph-to-video alignment tends to assign video moments to **correct graph nodes**, even when a person performs an erroneous action or irrelevant background behavior. This artificially makes an execution appear protocol-conforming.

**Method.** GTG2Vid extends Graph2Vid to a **Generalized Task Graph (GTG)** containing correct step nodes and background/task-irrelevant behavior. Its alignment dynamic program permits **dropping frames** that do not match any expected node and **dropping graph nodes** that should not be forcibly assigned to footage. This allows the algorithm to localize normal steps while leaving unmatched frames as **error candidates**. An **Error Recognition Module (ERM)** uses error descriptions generated by an LLM and visual-text features from a VLM to classify types of candidate mistakes. The error-language features supply hypothetical error concepts without training on videos of each specific error.

**Evaluation.** The ICCV 2025 paper benchmarks **step segmentation**, **error detection** and **error-type recognition** on EgoPER and CaptainCook4D, training its visual structures primarily using normal videos. Its task-dependent weighted segment F1 and error-type accuracy should not be conflated with ordinary action-label F1 or a VLM's natural-language explanation quality. The paper provides per-task F1 values and shows improvements over tested normal-only methods but retains dataset-specific graph/label constraints.

**SteMy assessment.** A particularly direct methodological precedent for our concern: **a protocol prior must be allowed to reject or leave unmatched visual evidence**. This idea can be implemented as a transparent output rule before any graph training: an observed operation without a protocol match remains in the observation ledger; an expected step with no observed evidence stays `unverified`. GTG2Vid demonstrates how a more formal graph alignment can later incorporate such options. [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Error_Recognition_in_Procedural_Videos_using_Generalized_Task_Graph_ICCV_2025_paper.html).

### MistSense (2025): Combining order and physical execution errors

**Question.** A system that detects only unexpected step labels may miss an incorrect **technique** within an otherwise appropriately ordered action. Can online error detection jointly use temporal procedure history and physical hand-motion evidence?

**Architecture.** MistSense integrates **RGB video features** with **hand pose** representations, learning temporal/spatial patterns that differ between normal and erroneous executions. The detected mismatch can reflect **procedural ordering** or **execution quality**, and a language model generates an explanation after the vision system flags a mistake. The separation matters: the LLM's verbal explanation is downstream of the detector, so plausible language does not independently validate the physical alarm.

**Evidence.** ICCV 2025 evaluates the online mistake detection framework on established procedural-error benchmarks and compares error detection performance with prior online methods. The exact type and severity of a failure must match the available dataset annotations; a missed subtle error can be caused by hand-pose failure, occlusion, or inability to observe the relevant object. The paper does not establish that all mistakes are recognizable from an RGB headset camera in real time.

**SteMy assessment.** A plausible *future* specialist if subtle manual technique is our dominant unmet need. For offline logging now, a frame/time-grounded VLM should first learn what the operator **did**, not whether every hand movement met a skill standard. If later testing an execution classifier, compare RGB-only against RGB+hand pose on the *same* clips and report whether pose adds value after controlling for the vision backbone. [ICCV paper](https://openaccess.thecvf.com/content/ICCV2025/html/Patsch_MistSense_Versatile_Online_Detection_of_Procedural_and_Execution_Mistakes_ICCV_2025_paper.html).


### TI-PREGO (2026): Anticipation prompts and evaluation imbalance

**Relationship to PREGO.** TI-PREGO extends the CVPR 2024 **dual-branch** approach rather than proposing an unrelated perception model. The recognition branch estimates executed action tokens from a **causal video prefix**, while an LLM anticipation branch predicts likely upcoming actions from previous recognized tokens. A mismatch between the observed and predicted tokens becomes an error signal.

**Changes studied.** The CVIU journal version evaluates **different language models** as anticipators and tests few-shot prompting, automatically generated **chain-of-thought (Auto-CoT)** instructions, LoRA adaptation and temporal aggregation of action predictions. Its emphasis is on how the LLM models sequences and how the signal is smoothed, rather than solving object-level correctness inside a correctly named step.

**Evaluation.** The paper appears in **Computer Vision and Image Understanding, volume 264, February 2026** (DOI **10.1016/j.cviu.2025.104613**). It evaluates **Assembly101-O and EPIC-Tent-O** and discusses *balanced precision* to address the extreme normal/error class imbalance. Balanced precision is a specially reweighted operating-point measure and should **not** be substituted for ordinary error-alert precision when describing what a user experiences. Performance at one error prevalence may change when deployed in mostly correct laboratories.

**SteMy assessment.** A useful later test of LLM-based next-step anticipation, but its dependency on **recognized action tokens** means early visual errors can corrupt the remaining sequence model. Also, a chain-of-thought prediction of a typical next step is not an observation. Future live alerts need permissible-alternative handling, transparent thresholds and measured false alerts/hour on naturally executed correct tasks. [Journal article](https://doi.org/10.1016/j.cviu.2025.104613); [official PREGO/TI-PREGO implementation](https://github.com/aleflabo/PREGO).

### AXG-Reasoner (2026): Fine subactions and evidence-focused VLM reasoning

**Problem.** A video may contain a long, mostly correct step with one **brief anomalous action**: a person uses a knife instead of a spoon or drops a teabag mid-transfer. A video VLM prompted with the whole step may answer based on the general intention and miss the decisive few frames.

**Architecture.** AXG-Reasoner uses a conventional **temporal action segmentation (TAS) model** to identify coarse steps, then constructs an **Action eXecution Graph (AXG)** describing alternative orders of **subactions within each step**. It generates candidate subaction descriptions from normal training videos using a VLM, clusters their text/temporal embeddings and forms a graph of frequently supported subaction sequences. At inference, **graph-to-video alignment** partitions a test step into fine subaction segments; a small number of representative frames is selected per subaction. A **frozen VLM** receives these frames plus a precise subaction name, and reports an error score and verbal explanation. The graph is generated without manual subaction labeling, but the overall pipeline still needs a trained or provided TAS backbone and normal training videos. It is **not a single VLM prompting trick** and its automatically generated subactions may be noisy.

**Evaluation and interpretation.** CVPR 2026 reports evaluations on **EgoPER and CaptainCook4D**, including both error detection (segmental F1 with temporal overlap) and **error explanation** (LLM-assessed semantic alignment to annotated descriptions). The paper demonstrates large improvement in its explanation metric on some Qwen2.5-VL-32B comparisons, while performance depends on backbone, dataset and error type. An explanation-similarity score is **not** a calibrated probability that the physical mistake was correctly diagnosed; its use of a language-model evaluator and prompt templates can affect rankings. The method may also make false-positive alerts because requiring all constituent subactions to be correct is a stringent aggregation rule.

**SteMy assessment.** One of the strongest *future* justifications for targeted high-resolution reinspection: **attend to the short subaction whose evidence matters**, not the entire video uniformly. Importantly, the approach has already explored graph-based decomposition and VLM error explanation, so simply copying it would not be novel. We should first determine whether our offline VLM fails to recognize **ordinary short atomic operations**. If so, extra sampling/crops and event-focused prompts can be tested without constructing AXGs; the graph should enter only when its incremental value is shown. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lee_AXG-Reasoner_Error_Detection_and_Explanation_in_Long_Task_Videos_with_CVPR_2026_paper.html); [official code](https://github.com/robert80203/AXG-Reasoner).

### MD-VQA (2026): Video mistake post-training for unseen procedures

**Question.** Do models learn a **general concept of a discrepancy between an instruction and a video**, or merely memorize the names and normal sequences of their training procedures?

**Benchmark.** Spurio et al. introduce **Mistake Detection Video Question Answering (MD-VQA)**: given a **video clip and a description of the step that should have been executed**, the model judges whether the clip matches the instruction. Evaluation distinguishes **seen versus unseen action/procedure categories**, addressing a weakness of models trained only on a closed set of normal steps.

**Method.** The authors propose a VLM **post-training algorithm** with a task-specific reward that favors correctly recognizing contradictions between the provided instruction and visual content. The training objective targets **comparative factual discrimination**, rather than only predicting the next canonical step from past labels. It uses an explicit clip-and-instruction question, not end-to-end reconstruction of every step in a long video.

**Evidence and status.** The paper is an **August 28, 2026 arXiv preprint**, not a verified peer-reviewed conference publication in this review. On **EP-VQA**, its best reported unseen-procedure improvement is **up to 11.6% over the strongest compared baseline** in the authors' specified evaluation. Whether this is an absolute or relative margin should be checked from the exact results table before quoting it as percentage points. Results are task-specific and do not establish how often a model would produce false alerts during hours of normal work or whether it can find *all* errors without being told which step to inspect.

**SteMy assessment.** This is relevant when we later add **unseen-protocol mistake checks**; its step-level paired input is easier to train and evaluate than whole-video free-form compliance. The first SteMy research target remains recovering **observed actions**. An error classifier trained on the output of an inaccurate observer can become confident about false deviations. [Preprint](https://arxiv.org/abs/2608.28406); [code/benchmark](https://github.com/FedeSpu/mstk).

### EgoIntent (2026): What, why, and next before the outcome

**Research question.** Can a video model infer the operator's **current intention**, broader purpose and likely next action **before the action's outcome becomes visible**? This explicitly distinguishes anticipation from hindsight.

**Benchmark construction.** EgoIntent is a **March 2026 preprint** built around **3,014 annotated steps from 15 scenarios**, with three questions for each step: **What** is being done, **Why** (purpose in the task), and **Next** (anticipated continuation). To avoid leakage, each queried clip is **truncated immediately before the decisive outcome** and contains no future steps. The labels are step-level intentions, not exhaustive atomic hand-event intervals.

**Evidence.** The authors evaluate **15 multimodal models** and report **33.31 average** across the dimensions for the top model in their task-specific scoring. This is not a universal model accuracy for all procedural activities; the metric combines the benchmark's defined question types, and the preprint's domain is everyday egocentric activity rather than a laboratory procedure.

**SteMy assessment.** Useful as a **later causal evaluation control**. An offline system may identify an action retrospectively from a later visible result. A live assistant should be scored only on frames available before intervention. Keeping both offline and prefix-only evaluations will clarify the information gap without constraining today's research. [Preprint](https://arxiv.org/abs/2603.12147).

### EgoProceVQA (2026): Key-step-centric procedural questions

**Problem.** A model might recognize a clip's general activity but still fail to identify **which prerequisite steps occurred**, which steps are optional, whether a task is complete, or what could logically occur next.

**Data and method.** The **July 2026 preprint** introduces **3,600 procedural questions** across **31 everyday tasks and four scenarios**, organized into **six step-centric question types**. An automatic data generation system, **EgoProceGen**, creates test questions from procedure annotations and processing rules. The authors also develop **EgoProceAgent**, which uses a library of external subskills/tools and explores combinations of those skills for different question types, rather than relying only on one-shot video prompting.

**Evidence and caveats.** The authors compare multiple video-language models and agent configurations, reporting that common VLMs struggle on several kinds of step-level procedural understanding and that tool orchestration can improve the tested QA scores. Its test questions are not the same as a **verified full action history**: the question prompt may already name the procedure or constrain possible steps, and automatically generated/LLM-judged questions may carry biases. The preprint references an ACM Multimedia 2026 venue, but this review treats its accessible arXiv version as the evidence source unless a final proceedings link is verified.

**SteMy assessment.** A useful future **reasoning diagnostic** after a model produces step/action events. Test previous/missing/optional/future-step questions against a manually confirmed execution history, and separately against an **oracle history** derived from ground-truth events. If the model succeeds on oracle events but fails on its own predictions, the bottleneck is video recognition rather than procedural reasoning. [Preprint](https://arxiv.org/abs/2607.13792); [project](https://z1oong.github.io/EgoProceVQA/).

### PIE-V (2026): Mistake and recovery data construction

**Problem.** Naturally occurring procedural errors are relatively uncommon and inconsistently annotated, particularly **corrections following an error**. Researchers sometimes create synthetic mistakes, but a generated video may inadvertently introduce artificial or physically inconsistent cues.

**Method.** PIE-V (*Psychologically Inspired Error injection for Videos*) proposes a structured pipeline: an **error planner** chooses plausible mistakes conditional on task phase and cognitive-load assumptions; a **correction planner** models possible recovery; an **LLM rewrite stage** adjusts the procedural description consistently; and generated video clips are spliced into the original episode. An LLM-based judge checks some temporal/procedural consistency. This is a **data generation/evaluation proposal**, not evidence that an error detector can automatically recognize newly induced mistakes.

**Evidence.** Published at a **CVPR 2026 Workshop**, PIE-V reports experiments across **17 tasks and 50 Ego-Exo4D scenarios**, generating **102 synthetic errors** and **27 corrections**. A human rubric covers nine quality criteria, including visual grounding and state-transition coherence. Even when judged plausible, generated clips can contain camera transitions, texture artifacts or inconsistent object identity that a classifier might exploit instead of learning actual mistakes.

**SteMy assessment.** A **future** controlled-data option with strict artifact auditing. For current FineBio step/action recognition, do not create synthetic "omissions" merely by deleting footage: that produces **missing evidence**, not necessarily a physically skipped step. Real error evaluation should annotate whether the action truly did not happen, whether it happened off-camera, and whether the operator corrected it later. [CVPR Workshop paper](https://openaccess.thecvf.com/content/CVPR2026W/EgoVis/html/Loginova_How_to_Correctly_Make_Mistakes_A_Framework_for_Constructing_and_CVPRW_2026_paper.html).

### Execution-Centric Survey (2026): Task taxonomy and evidence limits

**Role and status.** Ding et al.'s **2026 preprint survey**, *Procedural Activity Understanding in Videos: An Execution-Centric View*, organizes the large field around the distinction **procedure specification versus actual execution**. It is a **secondary synthesis** and does not supply a new model comparison under one controlled benchmark.

**Conceptual taxonomy.** The survey groups video procedural questions around: (i) **what is happening?** (recognition, segmentation and localization), (ii) **what comes next?** (anticipation and planning), (iii) **how is it going?** (progress, error and quality assessment), and (iv) **what should be conveyed?** (summaries, assistance and explanations). Its discussion highlights that foundation-model progress on knowledge-centric tasks often exceeds reliable fine-grained perception of executed events.

**SteMy assessment.** Provides a useful independent check that our scope is **not unusual**: faithful execution reconstruction is a distinct research problem from normative planning. The survey should guide literature coverage, not serve as a substitute for reading the primary methods above. Its own preprint status and the fact that it cites much of the same literature must be clear when using it to support claims. [Survey and curated resources](https://www.comp.nus.edu.sg/~dinggd/projects/pau/pau.html).


## 3. Overall comparison and evaluation

### 3.1 What the methods establish, and when their assumptions matter

**The literature separates into four technically different tasks.**

| Task | Observations supplied | Model output | Representative research | What results can establish | What they cannot establish |
| --- | --- | --- | --- | --- | --- |
| **Procedure discovery / alignment** | Demonstrations, weak step labels or a protocol flow | Step order/interval assignments, transition graph | CrossTask, EgoProceL, Graph2Vid, Video-Mined Task Graphs, OPEL | How well video features and a graph align to common steps | That skipped or unexpected steps were correctly detected if matching was forced |
| **Planning / anticipation** | Start/goal states or previously executed labels | One or several plausible **future** sequences | DDN, P3IV, KEPP, Task Graph MLE | Feasible or probable continuation on a tested task | Which steps were actually done or which future choice will happen |
| **Progress / execution-state estimation** | Time-indexed observation/past context | Current step, progress, completion, optional/repeated status | ProTAS, graph-enhanced recognition, EgoProceVQA | Step identity and estimated progress under the defined reference | Real chemical completion when visual evidence or instruments are absent |
| **Mistake detection / recognition / explanation** | Execution observations and expected sequence/step | Binary error, location, type or explanation | EgoPED, PREGO, CaptainCook4D, AMNAR, GTG2Vid, MistSense, AXG-Reasoner, MD-VQA | Identification of annotated deviations under a specified error distribution | Arbitrary unseen errors, causal diagnosis, or acceptable false-alert rate in a new laboratory |

**A. Task graphs represent *permitted or likely order*, not necessarily physical causation.** Graph2Vid encodes **paths allowed by the graph**, Video-Mined Task Graphs estimates transitions from demonstrated procedures, and Task Graph MLE estimates weighted edges statistically. In a strict procedural sense, an edge `A→B` might mean `B` requires `A`, or merely that `A` was observed before `B` often. **Observational order does not prove a physical prerequisite**. For example, a technician may often clean the workbench before labeling tubes; this habit does not necessarily mean tube labeling *requires* cleaning. Expert protocol semantics and empirical frequency must be stored separately if correctness judgments depend on the distinction.

**B. A common *path* need not be the actual *execution*.** A graph alignment might maximize

`score(H) = sum over matched observed events of visual_match(event, step) + λ × log P_graph(H)`.

This is an **illustrative objective**, not an exact equation asserted to be shared by the reviewed methods. With a large graph prior weight `λ`, a model may prefer the common sequence even when a brief action was skipped. Conversely, if observed video has an unexpected legitimate correction or repeated pipetting, a rigid graph may treat it as an error. The graph is useful as a hypothesis regularizer, **not an observation oracle**. GTG2Vid's frame/node dropping is a direct precedent for allowing unmatched visual evidence; AMNAR and probabilistic task graphs address multiple valid next actions.

**C. Observation, state, completion and outcome are different levels.** Consider an expected step "transfer 20 µL reagent A into tube B." A camera can provide evidence of a *pipette approaching tube B*, a *plunger press*, perhaps a *visible liquid meniscus change*. It may not establish the **setting was 20 µL**, that the liquid truly was **reagent A**, or that transfer succeeded. A useful execution ledger records:

```json
{
  "protocol_step": "transfer 20 uL reagent A into tube B",
  "observed_actions": [
    {"verb": "insert", "time_s": [12.1, 12.7], "evidence": "video"},
    {"verb": "press", "time_s": [12.9, 13.3], "evidence": "video"}
  ],
  "step_status": "partially_observed",
  "reagent_identity": "unverified",
  "delivered_volume_uL": null,
  "claim_of_completed_transfer": "not_verified"
}
```

This is **illustrative**, not an annotation extracted from FineBio. Recording a movement is not equivalent to verifying a chemical state transition. A system may later incorporate validated instrument readings, user input or barcode histories, but must identify their provenance.

**D. Mistakes fall into genuinely different classes.**

| Error category | Example | Evidence required | Most relevant methods | Why one signal is insufficient |
| --- | --- | --- | --- | --- |
| **Order violation** | Dispense before attaching a tip | Reliable action order and protocol dependencies | PREGO, Graph2Vid/Task Graph MLE, GTG2Vid | Unusual order may be optional/allowed |
| **Omission** | No tip ejection before next operation | Full enough recording and explicit visibility/completion rule | PREGO, GTG2Vid, CaptainCook4D | `not observed` may mean off-camera, not skipped |
| **Unwanted addition/repetition** | Extra unplanned pipetting | Event timeline + allowed repeat conditions | GTG2Vid, learned task graphs | An extra operation can be a legitimate correction |
| **Wrong object/material** | Transfer to a different microtube | Hand/object instance and identity evidence | EgoPED, MistSense, AXG-Reasoner | Identical tubes may be visually indistinguishable |
| **Execution/technique defect** | Spill liquid during mixing | Fine spatial motion, contact/visible state transition | EgoPED, AMNAR, AXG, MistSense | Correct **step label** can coexist with incorrect execution |
| **Quantity/state/outcome failure** | Wrong volume or unsuccessful reaction | Calibrated visual measurement or external evidence | CaptainCook4D controlled labels; future sensor data | The physical state may be invisible to RGB |

The models differ in the *object of prediction* and what supervision they possess. PREGO's mismatch criterion primarily targets **sequence-level unexpected steps**, whereas EgoPED's normal prototypes target **abnormal execution features**. GTG2Vid explicitly combines alignment, unmatched-frame detection and error type recognition. AXG-Reasoner adds explanation and short-interval evidence review. Reporting all of them as "mistake accuracy" would obscure these fundamental differences.

**E. Normal-only versus mistake-labeled versus instruction-conditioned learning.** These three paradigms answer different research questions.

- **Normal-only (one-class)**: Learn step sequences or feature prototypes from correct demonstrations and flag deviations. PREGO/EgoPED/AMNAR/GTG2Vid use variants of this principle. It avoids enumerating all possible mistakes, but assumes adequate coverage of valid alternatives and may penalize unseen *correct* behavior.
- **Supervised errors**: Train on recorded incorrect executions with error labels (CaptainCook4D supports this). It can learn specific error appearances but risks overfitting to injected errors, camera setups or recipe labels.
- **Text/video discrepancy generalization**: Given a step description and a clip, judge whether observation contradicts text (MD-VQA). This supports unfamiliar actions in principle, but is an **individual described-step task**, not an end-to-end long-video error monitor or comprehensive detector of every anomaly.

**F. Error explanation is not proof of error causality.** MistSense or AXG-Reasoner can produce a verbal explanation about a flagged discrepancy. The model may correctly name a visually unusual tool yet still misunderstand the protocol's allowed exceptions. AXG-Reasoner's explanation evaluator can reward similarity to reference words without establishing calibrated correctness of the *underlying error*. An explanation should cite source seconds and visible facts. When certainty is limited, `possible mismatch` is preferable to inventing a mechanism.

**G. The same method can be valuable offline while not directly usable online.** ProTAS and PREGO require causal prefixes, while graph alignment often exploits a full future video. An offline retrospective correction can use frames recorded after an ambiguous action, but live feedback cannot. EgoIntent specifically constructs question clips without the outcome, highlighting the information asymmetry. For SteMy, strong offline experimental logging is a **first-class product outcome** even if online accuracy later declines.

### 3.2 Evidence quality, appropriate comparisons and implications for SteMy

**Do not form a leaderboard from incompatible published numbers.**

| Source/result | Underlying evaluation | Narrow supported interpretation |
| --- | --- | --- |
| EgoProceL/CnC **+5.2% / +6.3%** | Procedure-learning F1 improvements on ProCeL/CrossTask | Better cross-video step discovery under specified supervision |
| Task Graph MLE **+14.5 / +10.2 / +13.6%** | Graph edge F1 against added graph annotations | Better learned partial-order graphs, not validated lab outcomes |
| PREGO **41.8% F1**, **27.8% precision**, **84.1% recall** | One Assembly101-O prompt ablation | High error recall with many alarms that are not true errors |
| AMNAR **64.4 EDA / 68.5 AUC** | Hybrid training condition in its controlled ablation | Different operating-point and ranking measures respond differently to training |
| CaptainCook4D **384 recordings / 94.5 h** | Dataset size with normal and intentional errors | Data availability; no claim that every error is visibly recoverable |
| AXG-Reasoner VLM explanation improvements | LLM-judged explanation similarity and segment F1 | Better task-specific error reasoning in experiments, not guaranteed causal explanations |
| MD-VQA reported **up to 11.6%** unseen-procedure gain | Video + **given step description** classification, preprint | Better transfer on its specific benchmark than tested baselines |
| EgoIntent top model **33.31** | Composite what/why/next prefix QA, preprint | Anticipatory reasoning remains challenging in its evaluated conditions |

**To measure procedure state rather than model fluency, use an evidence-aware evaluation hierarchy.**

1. **Observed-action recognition (present phase).** Ground truth: FineBio's actual step and atomic-operation intervals. Evaluate step segment F1/edit/accuracy, atomic temporal mAP, verb, hand, manipulated/affected roles, and missing/extra events. This is the foundation; a graph cannot repair an action that the video model never saw without relying on a prior.
2. **Execution-history reconstruction (present phase).** Combine model-observed events into a timestamped hierarchy; score whether the reported execution order and membership match annotated events. Separate `observed` from `inferred` and `unknown`. **Never define the target by simply copying the protocol text.**
3. **Protocol alignment (present phase, simple first).** Provide manually validated protocol step definitions and compare model-observed events to their requirements, without forcing a one-to-one step sequence. Report *matched observed steps*, *unmatched observed events*, *protocol steps not observed*, and *ambiguous matches*. These do not require a learned graph to exist.
4. **State/progress (after observations are reliable).** Track `not_started`, `in_progress`, `observed_complete`, `uncertain` and, where warranted, `repeated`. A prediction that a step should have finished at a time is not the same as evidence that it did.
5. **Mistake identification (later).** Only with actual **correctness annotations**, use explicit error type, occurrence time and counterfactual correct requirement. Report per-type precision/recall, PR-AUC or AP under realistic class prevalence, and **false alerts per normal video-hour**; use causal-prefix detection delay only when evaluating live assistance.

**Why split the evaluation into visual versus reasoning stages?** We can create two controlled conditions for step-state reconstruction:

- **Oracle observed events:** feed an alignment/state method the actual annotated step/action intervals. This tests whether its *procedural reasoning* can produce the correct timeline/status when visual recognition is not the bottleneck.
- **Predicted observed events:** feed it the VLM's output on the same recordings. The drop relative to oracle estimates how recognition errors propagate into state and documentation.
- A **protocol-only** diagnostic supplies expectations but no video observations. If it produces a convincing "complete execution", it reveals how prior-driven reconstruction can appear accurate despite absent evidence. Any comparison must report whether this diagnostic is allowed to know the task/step labels from the benchmark itself.

These are **research proposals**, not experiments already run. They follow from the tension between sequence priors (Graph2Vid/Task Graph MLE) and evidence-sensitive error models (GTG2Vid/AXG-Reasoner).

**The most important data limitation for SteMy:** FineBio's released protocol trials are predominantly **correct mock executions** under standardized settings. Its step/operation labels are appropriate for learning observed temporal behavior but **do not supply a comprehensive independent truth set for omissions, wrong materials, technique errors or physically verified reagent transfer**. A model with high FineBio segmentation scores may simply know that a typical step follows another. Later use LSV's step monitoring and pipette-error items, CaptainCook4D/EgoPER for different deviation labels, and independently recorded laboratory trials for genuine domain transfer, with split and annotation audits. Do not treat cooking error rates as expected wet-lab error rates.

**Several legitimate execution ambiguities should be reflected explicitly in protocol state:**

| Footage / context | Defensible record | Incorrect overinterpretation |
| --- | --- | --- |
| Pipette briefly leaves camera view before next step | `tip_ejection: not_observed` | `tip_ejection: omitted` |
| Operator redoes a transfer after hesitation | Two observed transfer attempts, correction status uncertain | "repeated transfer is an error" |
| Protocol permits either order for tube labeling and rack preparation | Both observed with recorded order | "wrong order" based on a single canonical sequence |
| Same blue tube disappears under hand, another appears later | Tube identity unresolved after occlusion | "same physical sample moved" |
| Model anticipates next action based on common procedure | `expected_next: X` as a prediction | `completed: X` in scientific log |
| Video shows pump actuation but not a liquid meniscus | Observed pump movement, delivered quantity unknown | "the correct 20 µL was transferred" |

**Should SteMy implement a procedural task graph now?** The literature makes **task graphs a plausible tool**, but not the present critical path:

- **When a simple representation is enough:** fine-grained step descriptions, allowed ordering constraints, optional steps and an observation ledger can be stored as plain structured metadata. The first meaningful result is **video recognition accuracy and faithful logging**, not the complexity of the graph inference algorithm.
- **When a graph could help:** actual execution data show repeated/optional/branching steps that the VLM confuses; a step-sequence model hallucinates expected transitions; or clinical/lab protocols require explicit dependency checks.
- **What must be compared first:** VLM-only video event timeline versus VLM + protocol text versus VLM + a simple deterministic alignment. Only if errors remain should we compare learned graph-prior alignment, frame/node dropping or more advanced dynamic programming **on the same annotated videos**.
- **What an improved graph score alone cannot prove:** that a reagent was physically present, that a specific tool was used, or that a particular experiment step truly occurred. The graph controls *admissibility and likelihood*, not the visual truth.

**Future mistake-specific research opportunities (hypotheses, not established novelty):**

- Does a **video-first evidence ledger** reduce the number of hallucinated omissions compared with a protocol-first error checker, without missing genuine errors? GTG2Vid and AXG-Reasoner are relevant competing precedents.
- Can the system separate **valid alternative procedures** from real violations using an explicit graph learned from multiple laboratory runs? Task Graph MLE and AMNAR demonstrate related methods; a contribution requires new evidence or a technically different approach.
- Are short **execution errors** primarily missed because of low frame sampling/poor object localization rather than inadequate procedural rules? Compare higher-resolution action inspection, temporal grounding and conditional subaction review on actual erroneous lab video.
- Can a post-trained VLM judge a **previously unseen laboratory step** correctly from a reference description without assuming all unseen equipment behaviors are failures? MD-VQA is a contemporary baseline, not an unstudied idea.
- How do operators' **self-corrections** affect the final execution record and the decision to alert? PIE-V and the literature on error recovery show the need for specific annotation; do not label all corrections as irrecoverable failures.

**Overall research conclusion.** The strongest evidence supports **first learning what actually occurred from video, then reconstructing a time-aligned procedure history**. Graph priors, progress estimation and discrepancy detectors become more useful once observed actions are reliable and the protocol permits multiple legitimate paths. A separate error detector is **not a prerequisite** for SteMy to deliver valuable offline step tracking and experiment notes. Online warnings and high-precision mistake diagnosis must be evaluated independently when those capabilities become development priorities.

**Source provenance.** This review uses primary CVPR/ECCV/ICCV/NeurIPS publications, the 2026 TPAMI journal article, official data releases, clearly marked 2026 preprints, and a 2026 secondary survey. It **does not claim to reproduce** reported model runs. Task definitions, dataset releases, exact evaluation denominators, license restrictions and preprint status may change; confirm these before training, reporting results or integrating a system into real-world laboratories.
