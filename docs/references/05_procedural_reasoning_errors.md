# 05. Protocol Reasoning, State Tracking & Mistake Detection

**Literature review | November 15, 2026**  
**Purpose:** Critically examine methods that transform recognized video events into a *procedural execution history*: how steps relate to one another, which actions are prerequisites versus optional, what has been completed, how unexpected behavior is handled, and when evidence supports a mistake or an explanation. Evaluate these methods against SteMy's **primary offline use case, accurate step/action reconstruction and experiment documentation**, with mistake identification and live intervention as later extensions.

**Scope:** Video-to-procedure alignment, task/flow graphs, progress/state tracking, planning versus observation, normal-only anomaly modeling, video mistake detection/recognition/explanation, and transfer to unseen procedures. FineBio temporal segmentation and video VLM architectures are detailed in [Topics 02](./02_video_action_temporal_models.md) and [03](./03_video_language_models_grounding.md); laboratory systems in [Topic 01](./01_laboratory_procedure_understanding.md). Implementation remains governed by the [active SteMy roadmap](../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md); **this review does not authorize a premature task-graph or mistake-detection architecture**.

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
| [EgoPER / EgoPED](#egoper-egoped-2024-normal-only-error-detection) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html)) | 2024, CVPR | Detect execution errors after learning normal examples | Step prototypes + hand–object relations | Distinguishes action recognition from execution quality |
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

