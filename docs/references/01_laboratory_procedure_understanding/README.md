# 01. Laboratory Procedure Understanding & Assistance: A Critical Literature Review

**Status:** Topic review, version 1.0  
**Research cutoff:** 2026-11-15  
**Scope:** Computer vision, video-language and multimodal AI for recognizing *executed* laboratory procedures, aligning footage with protocols, generating faithful experimental records, and eventually detecting mistakes or providing guidance. This is **not** a general survey of autonomous robotic laboratories, scientific language modeling, electronic lab notebook software, or temporal action modeling outside procedural science. Cross-cutting techniques receive separate reviews in Topics 02–14.  
**Decision relationship:** Evidence documented here informs but does not replace the [active SteMy roadmap](../../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md).  
**Paper details:** [Comparative matrix](./comparison.md) and [individual primary-study notes](./papers/).

## Executive synthesis

The strongest conclusion is **not** that VLMs already solve laboratory procedure understanding. It is that (i) accurately classifying a short laboratory clip, (ii) placing the action at the right time in an untrimmed recording, (iii) determining which procedural step was *actually performed*, and (iv) producing a faithful record of experimental execution are **distinct measured problems**. Published work makes progress on different subsets. High results on one do not transfer automatically to the others.

- **BioVL (2021)** first formalized egocentric biochemical video/protocol alignment on 16 videos and illustrated the importance of connecting text instructions to observation [P1].
- **ProBio (NeurIPS 2023)** explicitly studied protocol guidance: the same visual manipulation may be semantically ambiguous without experimental context; human and video/text model results support that claim for its **classification benchmark**, not unrestricted video reconstruction [P2].
- **FineBio (IJCV 2025)** supplies the most directly usable **dense, hierarchical interval supervision** for SteMy: protocol -> ordered steps -> concurrent hand-specific atomic operations -> sparse object state/locations. FineBio's strong coarse step segmentation and weaker fine atomic/boundary results demonstrate a concrete resolution gap [P3].
- **LabOS (2025 preprint)** demonstrates a VLM-centered physical lab assistant: short video chunks, protocol context, structured output, specialist adaptation and XR feedback. A released 7B LoRA adapter provides a practical reference. The large model's headline accuracy and small adapter's evaluation **must not be conflated** [P4].
- **The proteomics laboratory agents study (2025)** shows useful video-to-protocol generation and retrospective notes with Gemini-based agents; its detailed results reveal substantial false alerts and missed fine execution errors. Its strongest direct precedent for SteMy is video-grounded **documentation**, not proof of comprehensive automatic compliance [P5].
- **ExpVid (ICLR 2026)** tests scientific-video understanding across fine perception, procedure and scientific reasoning, finding that coarse recognition is easier than state changes and higher-order reasoning. Its QA-style evaluation is complementary, not a dense interval-localization benchmark [P6].
- **CREOLab (2026)** uses controlled distractor objects to show that VLMs can produce **fabricated or missing procedural steps** when they infer typical tool use instead of actual motion. This directly motivates event-level factual auditing [P7].
- **Xu & Hu (Discover Computing 2026)** show frequent-operation recognition can look excellent while broader class coverage and issue-risk measurement remain weak and confounded by recording source and operation type. Their metadata-only baseline is a valuable negative control [P8].

**SteMy implication (recommendation, not a published result):** Keep the current **offline, raw-video, VLM-first** approach. Start with step and atomic-operation recognition, compare video-only and protocol-conditioned inference, then fine-tune one feasible model using the complete FineBio training split. Reconstruct the execution timeline and evidence-linked log. Do **not** begin with a new detection-tracking stack, a protocol-error model, or a streaming latency target. Introduce them only for measured weaknesses.

## 1. Task taxonomy: what does “understanding a laboratory procedure” mean?

The task must specify *what is inferred, from what observations, at what time resolution, and with what ground truth*. Otherwise model comparisons are misleading.

| Task | Input | Output | Appropriate supervision/evaluation | Typical failure |
| --- | --- | --- | --- | --- |
| **Activity / clip recognition** | Short trimmed video or selected frames | One action or procedure category | Top-1/top-5 accuracy, macro-F1 | Picks protocol from bench appearance or objects, not execution |
| **Step segmentation** | Untrimmed video | Label per time point / step intervals | Frame accuracy, edit, segment F1@tIoU | Correct step sequence but incorrect boundaries |
| **Atomic-operation localization** | Video | Intervals plus verb, acting hand and object roles | Temporal mAP, role classification, overlap-aware recall | Misses fast concurrent operations or confuses affected object |
| **Instruction-to-event alignment** | Video + written instructions | Correspondence between instructions and observed intervals | Retrieval/alignment precision, timestamp error, unmatched steps | Forces alignment of an instruction that never occurred |
| **Protocol-state estimation** | Video events + optional protocol | Current/completed step state, confidence and dependencies | State accuracy, sequence consistency and long-horizon error | Treats planned action as completed action |
| **Procedure captioning / documentation** | Video, optional narration | Observed procedure, event log or readable notes | Fact-level precision/recall, time/evidence consistency, expert audit | Fluent but fabricated steps, unsupported volumes |
| **Error / compliance detection** | Actual observations + normative protocol | Time, type, evidence of deviation | Error precision/recall, AP, false alerts, delay | Context/source shortcut predicts risk without seeing error |
| **Interactive assistance** | Live stream, protocol, dialogue | Timely guidance or intervention | Human outcomes, event delay, false alerts, task success | Accurate hindsight but too late to prevent error |

A **protocol** defines *expected* operations and dependencies; an **execution** is the observed history. They are different latent objects.

For SteMy define:
- `P`: normative protocol text/ordered requirements.
- `V`: recorded RGB video and capture metadata.
- `E`: actual executed events, partly visible in `V`.
- `Ē`: model's hypotheses about events, with timestamps/evidence.
- `L`: generated lab record, conditioned on `Ē` and independently verified metadata.

A model should aim to infer `Ē = f(V, P?)` and then document it; it must **not** simply copy `P` into `L`. When visibility is insufficient, `unverified` is a valid answer. This distinction is particularly important for transparent solutions, liquid volume and reaction success [P2,P3].

### Practical comparison example

A protocol expects *attach tip -> aspirate -> dispense -> eject*. The camera shows tip attachment and a plunger press but the tip's content is occluded. A sequence-prior model may output all four steps as completed. An evidence-grounded observer can report the attachment and press while leaving aspiration, material identity, volume and ejection unresolved. Accurate **protocol text recovery** and accurate **execution logging** are not equivalent.

## 2. Historical and methodological evolution

### 2.1 Alignment before large VLMs: BioVL (2021)

Nishimura et al. [P1] collected 16 unedited egocentric biochemical videos (1.6 h, four protocols) and annotated where protocol instructions correspond to recorded events. They evaluated zero-shot instruction-to-event retrieval and temporal alignment. The conceptual advance is to place *observations* and *written laboratory instructions* in the same task.

**Limitation:** very small scale, limited model-era transfer, and no comprehensive dense hand-level event supervision. Its result is neither an end-to-end lab-note assistant nor a modern VLM performance ceiling.

### 2.2 Modeling protocol context: ProBio (NeurIPS 2023)

Cui et al. [P2] collect protocol-guided biological recordings with a hierarchy of experiment -> practical instructions -> human-object interactions (HOIs). They distinguish **180.6 h of collected video** from **9.64 h top-down MultiAR** and **1.05 h nearby-view TransST** evaluation subsets.

Two tasks reveal related but different sources of ambiguity:

**MultiAR:** Classify procedure-level action/activity from video, with various forms of protocol guidance. The same visible gesture can correspond to different named subprocedures. Human top-1 performance with vs. without protocol on the **hard split** was **93.94% vs. 51.51%** in the authors' task (Table 4). This supports the value of knowing the protocol *for that recognition benchmark*, not an inference that an expected step occurred.

**TransST:** Track transparent laboratory containers and classify liquid contents. The paper provides an initialized object target and tests visual tracking models, with protocol information as a candidate filter for solution labels. It highlights that physically looking at a transparent tube may not reveal which reagent is inside. Adding procedural context improves inference but cannot turn a nonvisible chemical identity into direct visual confirmation.

**SteMy insight:** evaluate protocol-conditioned recognition, but save inference provenance and independently mark visually unobservable facts. ProBio's classification labels cannot be naïvely used as FineBio timestamped step/operation targets without constructing or verifying interval annotations.

### 2.3 Untrimmed hierarchical ground truth: FineBio (IJCV 2025)

Yagi et al. [P3] describe **226 trials**, **32 participants**, **14.5 h**, **3,541 steps** and approximately **50K atomic operations** in mock molecular biology procedures. There are **seven protocols** drawn from four broader experiment types. Steps average **14.3 s**; atomic operations average **0.9 s**. Labels include distinct manipulated and affected objects and acting hand. Atomic operations can overlap across hands. Object boxes (~71.5K) were annotated on ~1.9K selected frames, *not all video frames*.

Its hierarchy provides the most valuable supervision for SteMy's immediate vision task. The published baselines use pretrained optical flow/I3D encoders followed by temporal classifiers, such as MS-TCN++/ASFormer for steps and multi-head ActionFormer for atomic operations. The model is trained to predict temporal class intervals; it does not automatically write protocol-grounded notebooks.

**Interpretation of results:** Step edit/F1@10/25 can be high because trials follow constrained step order, yet F1@75 drops when boundaries must be accurate. Atomic-operation mAP is lower because operations occur in more variable order and visually similar object roles are hard to distinguish. Published full-operation ActionFormer test average temporal mAP (tIoU .3–.7) is ~**34.1%**; this is not an accuracy percentage or comparable to step segmentation F1. See [the detailed FineBio note](./papers/finebio_2025.md).

**Major constraint:** mock experiments simplify waiting times and do not prove real transfer quantities, reagent composition or reaction outcomes. The paper explicitly notes that the benchmark is a testbed rather than a directly deployable real-lab verifier.

### 2.4 VLM-centric laboratory systems: LabOS (preprint 2025) and proteomics agents (2025)

**LabOS [P4]** uses a laboratory-adapted Qwen-VL family, reference protocols, a smart-glasses stream, **5–10 s chunks sampled ~4 fps**, JSON responses and an XR guidance interface. The authors report SFT with LoRA followed by GRPO at several scales. Their **235B** family member reportedly exceeded **90% accuracy** on a held-out error-detection evaluation; this does **not** establish performance of the publicly released **7B LoRA** or generalized live-operation detection. The public 7B card documents its actual SFT configuration and training on FineBio/JoVE. The preprint compares general VLMs using **0–5 human-rated protocol/issue rubrics**, not FineBio event-mAP. Data overlap and release lineage remain critical to replication.

**The proteomics agent [P5]** uses Gemini 2.5 with a dispatching agent and specialized protocol, note, knowledge, instrument and QC modules. It produces human-readable protocols from recorded demonstrations and checks recorded executions against references. An average **4.1/5** human-rated quality score across **ten protocol outputs** describes document quality, not time-aligned action correctness. In intentionally erroneous videos (70 mistakes, 28 experiments, 421 steps), detection recall was **0.74**, precision **0.41**. Omitted coarse steps were more detectable than subtle execution or ordering mistakes. The authors report **>2 minutes** for a lab note and identify missed fast actions at **1-Hz** sampling, specialized small-object confusion and hallucination.

**Comparison:** LabOS is a lab-specialized VLM plus XR guidance; the proteomics study is a **general VLM + tool/agent orchestration**. Neither provides a FineBio-style, head-to-head measured benchmark of full step+hand-level atomic-operation reconstruction from untrimmed source videos. Both already establish that a bare "VLM laboratory assistant" is not novel by itself.

### 2.5 New 2026 challenges: scientific reasoning, caption hallucination and benchmark confounding

**ExpVid (ICLR 2026) [P6]** assembles peer-reviewed scientific experiment videos with expert-validated questions spanning (1) tools/actions, (2) procedural order/completeness and (3) scientific interpretation. Its evaluation of 20 MLLMs (published conference version) reports that coarse recognition is easier than fine manipulation, state tracking and experiment-to-conclusion reasoning. Important caveat: this is **question-answering performance**, not dense event temporal mAP, and published scientific videos differ from unedited camera captures.

**CREOLab (Digital Discovery 2026) [P7]** uses **65 short videos** from 13 creative tool-use scenarios, with matched variants containing **0–4 irrelevant objects**. The operations remain the same while distractor density changes. A system segments clips into six-second pieces, captions them, integrates a procedural list and scores it with a checklist evaluator. For GPT-5 under manual object identification, checklist score declines **81.8 -> 67.4** between zero and four decoys. The authors observe fabricated/redundant steps and missed real operations, demonstrating an *object-knowledge prior* failure. The score is not percent fully correct records and the dataset is not a multi-hour wet-lab protocol benchmark.

**Xu & Hu (Discover Computing 2026) [P8]** audit LSV with **361** usable videos, frozen ResNet/R3D/VideoMAE/TimeSformer encoders, grouped splits and context-only controls. Six frequent operation classes yield **0.9730 ± 0.0167** accuracy under one grouped protocol, but a separate controlled shared protocol yields lower accuracy (~0.87–0.89 across encoders), while rare-label and binary issue-risk tasks are harder. Grouped issue AP **~0.244 ± 0.153** for an R3D visual model and **~0.258 ± 0.113** for metadata alone is a warning that source/operation context may predict issue labels without evidence of the physical mistake. The paper does *not* conclude that operation recognition at full FineBio granularity is solved.

**LabProc/Tacit (NeurIPS 2026 submission)** [P9] publicly describes **1,037 laboratory videos / 159.8 h** and a six-task ladder from static recognition toward motion-intensive reasoning, plus a domain-adapted V-JEPA-2.1 model. As of this review it is an anonymized **submission**, not a verified accepted paper; audit video availability, definitions, overlaps and rights before using the numbers for comparative claims.

## 3. Architecture taxonomy: what works and what it actually predicts

| Family | Example work | Features / supervision | Output type | Evidence of strength | What it does not establish |
| --- | --- | --- | --- | --- | --- |
| Video-text retrieval/alignment | BioVL | Fixed pretrained video-text embeddings; instructions and aligned events | Matching instruction/video intervals | Proof of concept with real unedited footage | Generating all actions or logs |
| Protocol-conditioned multimodal classification | ProBio MultiAR | Video clips + optional brief/detailed protocol representation | Class label | Protocol information can disambiguate identical-appearing actions | Dense untrimmed interval detection |
| Specialized hierarchical temporal detectors | FineBio baselines | Fixed I3D, temporal step or action labels | Per-frame steps; intervals + entity classes | Quantified step/operation localization benchmark | Open vocabulary or faithful lab notes |
| Laboratory VLM adaptation | LabOS | Qwen-VL + multimodal SFT LoRA; reported RL at family scale | JSON step/issue/protocol output | Domain adaptation and physical-system demonstration | Comparable 7B vs 235B evaluation, controlled generalization |
| General-purpose VLM + tool agents | Proteomics agent | Gemini video/audio, protocols, tool/knowledge context | Protocol text, lab notes, flagged discrepancies | Actual document generation in lab workflow | Accurate subtle action/event intervals |
| Segmented captioning + controlled audit | CREOLab | Short video segments, object lists, VLM integration/checklists | Procedure captions | Identifies object-prior hallucination under controlled distractors | Long, authentic biology protocol performance |
| Frozen features + classical heads | Xu & Hu LSV | ResNet/R3D/VideoMAE/TimeSformer + metadata controls | Clip operation class, binary issue risk | Quantifies easy frequent classes and dataset confounding | Fine-grained mistake localization or VLM protocol reasoning |

**Architecture interpretation:** A VLM can already ingest RGB video and produce step/action descriptions without passing through FineBio's I3D pipeline. But an **output request** to include timestamps is not proof that timestamps are correct. The model must be evaluated with interval supervision. Conversely, a temporal detector can localize classes without understanding protocol language or recording scientific facts.

## 4. Evaluation lessons: stop comparing incompatible headline numbers

### 4.1 What each headline number means

| Reported number | Population/task | Metric | Narrow supported claim |
| --- | --- | --- | --- |
| FineBio ~34.1 | Official test, complete atomic combinations | Temporal mAP averaged tIoU .3–.7 | This detector's interval+class ranking quality on that benchmark |
| Our ActionFormer **36.30** | **Our** FineBio validation, 85th checkpoint | Same nominal temporal mAP | Local baseline result on our val data, **not** a 2.2-point win over FineBio's test |
| ProBio 93.94 vs 51.51 | Humans, **hard** MultiAR split with/without protocol | Top-1 classification | Protocol context helps human label recognition in that task |
| LabOS >90% | Author's held-out error detection, **235B** model | Accuracy | A large specialized model performs well under authors' selected evaluation |
| Proteomics 4.1/5 | 10 protocol documents | Human quality rubric | On these documents raters found formatting/content useful |
| Proteomics 0.74 / 0.41 | 70 intentional mistakes | Recall / precision | Many omissions detected, but many raised alerts are false |
| CREOLab 81.8 -> 67.4 | GPT-5, matched decoy videos, manual object mode | Checklist score | Procedural caption quality deteriorated under distractors |
| LSV 0.973 | 183 frequent-class videos (six classes), grouped CV | Clip classification accuracy | Those **frequent classes** can be separated in the specified folds |
| LSV 0.244 vs 0.258 | Sparse issue labels, grouped CV | Binary issue AP, visual vs metadata-only | Issue labels are partly predictable from context |

**Metric mechanism:** Temporal mAP ranks event detections by confidence and checks whether each event has the correct label **and** sufficient overlap with a ground-truth interval. A step F1 uses matched *segments*. An ordinary clip accuracy counts whether one category was correct. A document quality rubric blends correctness with style or completeness. A 0–5 rubric cannot be converted to action accuracy.

### 4.2 Evidence, visibility and error types

Use mutually interpretable statuses:
- **Directly observed:** visually supported event with verifiable interval (still subject to model error).
- **Contextually inferred:** plausible from previous events/protocol but not directly visible.
- **Not observed:** no evidence identified in inspected footage; **does not mean it never occurred**.
- **Unknown / unresolvable:** insufficient information.
- **Confirmed deviation:** requires *independent* evidence that actual execution contradicts a specific requirement, and is **out of current scope**.

For a video-derived laboratory note, measure **event-level precision**, **event recall**, timing accuracy and **unsupported-claim rate**, and preserve a navigable source interval per claim. Treat quantities, reagent identity and instrument outcome as externally verified unless video actually contains adequate readable or measurable evidence.

### 4.3 The protocol prior can help and harm

**Help:** ProBio's results demonstrate that context can disambiguate visually similar gestures.  
**Harm:** FineBio's ordered trials, the proteomics hallucinations and CREOLab distractors show that learning expected patterns can produce plausible but false assertions.  
**Required SteMy ablation:** same video, **video-only**, **correct protocol**, and **changed/irrelevant protocol**; test whether *claimed observed events* shift toward the text. Confirm that prompts do not accidentally contain ground-truth labels or future observations. Measure both improved true-event recall and additional fabricated events.

### 4.4 Dataset contamination and confounding

- FineBio has **participant-disjoint** splits. Keep the official 161/30/35 video allocation and any synchronized views together by trial.
- LabOS's public 7B adapter was trained on FineBio and JoVE, so its overlap with our official FineBio validation/test IDs is **unverified**. Do not assume an independent held-out comparison.
- Multi-view duplicates, source platforms, and protocol labels can leak contextual shortcuts. Group by trial/participant/protocol where the intended claim requires it.
- Error labels are not interchangeable with abnormal action labels. FineBio largely lacks naturally executed errors; LSV issue labels and the proteomics synthetic-error benchmark address different questions.

## 5. What is established, uncertain, and worth testing

### Established by the reviewed evidence

1. **Structured laboratory tasks are feasible to annotate and model** at multiple temporal levels (FineBio, ProBio).
2. **Protocol information carries useful semantics** for otherwise ambiguous laboratory actions (ProBio).
3. **VLM systems can provide laboratory procedure descriptions, monitoring outputs and notes** in assessed settings (LabOS, proteomics).
4. **Current approaches have identifiable failure modes**: exact temporal boundaries, subtle hand interactions, confounded error labels, protocol/object priors, missed short events and unsupported completion assertions (FineBio, CREOLab, proteomics, LSV audit).
5. **Unedited science videos require more than object naming** for fine-grained sequence and state reasoning (ExpVid, LabProc preprint, FineBio).

### Not established

- That a current public **7B** VLM matches the largest LabOS model's error-detection accuracy.
- That protocol-conditioned generation is always better for **factual execution** rather than correct-protocol reconstruction.
- That FineBio SFT on raw RGB will improve temporal mAP relative to the user's trained ActionFormer without matched evaluations.
- That closed-set FineBio recognition generalizes to new equipment or protocols.
- That any vision-only model can verify chemical identity, exact volume or reaction success from unobservable data.
- That a model which works on completed clips will provide equally accurate streaming decisions without future context.
- That integrating YOLO, tracking or a protocol graph is necessary before a strong VLM baseline is measured.

### Candidate research contributions (hypotheses requiring controlled experiments)

**H1. Fine-grained video-to-event supervision:** Does LoRA on full FineBio **observed temporal intervals** improve step/atomic operation recognition and boundary quality compared with the base VLM under matched prompts?

**H2. Hierarchical consistency:** Does reconstructing step/action hierarchies reduce invented or contradictory events compared with a one-pass step-only report?

**H3. Protocol conditioning versus factuality:** Does supplying the expected protocol improve true-action recall while raising hallucinated-action rate, and can an evidence requirement improve that tradeoff?

**H4. Domain transfer:** Can learned laboratory semantics generalize across FineBio, ProBio, LSV and independent equipment when annotation definitions and dataset overlaps are controlled?

Avoid announcing novelty based on these questions alone. Methodologically similar protocol alignment, hierarchical reasoning, and self-verification already appear in earlier research. Evidence of a gap and a genuinely different intervention are both necessary.

## 6. Recommended execution from this literature

**Priority remains the [active decision roadmap](../../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md); this is the literature-grounded rationale, not a new roadmap.**

1. **Audit FineBio RGB and ontology.** Verify exact frame times, step intervals, operation/hand overlaps, participant split, background and missing roles. Export immutable source-linked structured targets.
2. **Fixed pretrained diagnostic benchmark:** Qwen2.5-VL-7B base vs LabOS-VLM-7B adapter, optionally Qwen3-VL-8B, same video windows and decoding. Report label/interval quality and errors, not only example captions.
3. **Protocol-context ablation:** video-only versus video+protocol. Introduce negative-control protocol changes while keeping visual input fixed.
4. **Supervised FineBio fine-tuning:** train one feasible VLM via LoRA on **all 161 training recordings**, preserving video/operation time and hand labels. Select on **30 validation recordings** only; 35 test recordings remain for final frozen assessment.
5. **Hierarchical log generation:** merge step and overlapping atomic events to reconstruct what was seen. Attach source timestamps and unknown statuses. Measure fact-level precision/recall and human-audited note quality.
6. **External data only when ready:** LSV step/delta tasks (not yet as dense action labels); ProBio for protocol text and domain variance after format audit; ExpVid or CREOLab for focused reasoning/factuality diagnostics. Mistake detection and online deployment follow later.

**Stop conditions:** If a pretrained model fails elementary structured output parsing, fix prompts and data contract before training. If FineBio SFT improves only protocol resemblance but not observed-event accuracy, reject that result as an inadequate SteMy improvement. If a specialist detector is proposed, demonstrate the VLM's specific missed equipment interaction first.

## 7. Source catalog and reading order

### Major primary works analyzed in this topic

| ID | Work | Status | Detailed note | Priority |
| --- | --- | --- | --- | --- |
| P1 | [BioVL: Egocentric Biochemical Video-and-Language Dataset](https://openaccess.thecvf.com/content/ICCV2021W/CLVL/html/Nishimura_Egocentric_Biochemical_Video-and-Language_Dataset_ICCVW_2021_paper.html) (2021) | ICCV Workshop | [Analysis](./papers/biovl_2021.md) | Foundation |
| P2 | [ProBio](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81c7202dbd3cd3006b35a58a076195c0-Abstract-Datasets_and_Benchmarks.html) (2023) | NeurIPS D&B | [Analysis](./papers/probio_2023.md) | **Core** |
| P3 | [FineBio](https://doi.org/10.1007/s11263-025-02523-2) (2025) | IJCV | [Analysis](./papers/finebio_2025.md) | **Core** |
| P4 | [LabOS](https://www.biorxiv.org/content/10.1101/2025.10.16.679418v2.full) (2025) | bioRxiv **preprint** | [Analysis](./papers/labos_2025.md) | **Core** |
| P5 | [Proteomics laboratory agents](https://doi.org/10.1038/s44320-025-00179-1) (2025) | Molecular Systems Biology | [Analysis](./papers/proteomics_agents_2025.md) | **Core** |
| P6 | [ExpVid](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html) (2026) | ICLR | Summary above; expanded dataset note in Topic 05 | **Core diagnostic** |
| P7 | [CREOLab](https://doi.org/10.1039/D5DD00542F) (2026) | Digital Discovery | [Analysis](./papers/creolab_2026.md) | **Core diagnostic** |
| P8 | [LSV confounding audit](https://doi.org/10.1007/s10791-026-10512-3) (2026) | Discover Computing | [Analysis](./papers/lsv_context_audit_2026.md) | **Core diagnostic** |
| P9 | [LabProc / Tacit](https://huggingface.co/datasets/LabProc/labproc) (2026) | **Submission**, not verified acceptance | Summary above; expand once paper/status verifiable | Conditional |
| P10 | [HoloAssist](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html) (2023) | ICCV | Context below; Topic 14 for full note | Future interface |

### Additional contextual resources

- **[HoloAssist](https://holoassist.github.io/):** 166 h of paired instructor-performer assistance with synchronized sensors, hand/action and conversational annotations. Relevant to **timing and explanation of guidance**, but mainly tasks outside wet-lab protocol execution; not a FineBio drop-in training corpus.
- **[LSV official evaluation card](https://huggingface.co/datasets/cong-lab/lsv):** includes 255 step-identification, 512 next-step/advancement and 246 pipette-error **benchmark items**. Separate these evaluation subsets and record media overlap with LabOS training.
- **[LabOS-VLM-7B official card](https://huggingface.co/cong-lab/labos-vlm-7b):** concrete training and licensing reference; do not infer 235B model outcomes.
- **[CREOLab source repository](https://github.com/ToyotaCRDL/CREOLab):** matched decoy experiment designs and procedural captions, not a replacement for FineBio.
- **[ProBio official project](https://probio-dataset.github.io/):** protocol/video alignment and liquid tracking labels; access and ontology audit required.

### Reading sequence for implementation decisions

**Read first:** P3 FineBio (hierarchy, labels, exact metrics), P4 LabOS (adaptation and actual artifact), P2 ProBio (why protocol helps), P5 proteomics (direct logging system).  
**Then read:** P7 CREOLab (fabrication controls), P8 LSV audit (context leakage), P6 ExpVid (longer-horizon scientific reasoning), P1 BioVL (historical video-text alignment).  
**Save for later:** P10 HoloAssist and dedicated error/streaming works.

## 8. Source reliability and audit notes

- **LabOS is a preprint**; its SFT+GRPO family descriptions and large-model claims are author-reported. The released 7B adapter's model card is a distinct, narrower implementation record.
- **ProBio is 2023**, even if a web mirror surfaced a later crawl/publication date. Distinguish total hours from annotated benchmark hours.
- **LSV study's 97.3% frequent-class score is conditional on a restricted class subset and particular folds**; its own standardized cross-encoder experiment gives a different, lower estimate. They should not be combined.
- **LabProc is a 2026 submission as of this review**. We have not treated claims in its unreviewed submission as externally validated results.
- **ExpVid's published conference abstract describes 20 evaluated models**, whereas some earlier preprint versions describe 19. Use the conference version for the accepted study and document version-specific differences.
- A benchmark title or author-asserted “first” is not itself proof of novelty. Any new SteMy manuscript must repeat a focused prior-art search and reproduce matched baselines.
- All URLs were checked against primary publication pages or official released model/dataset cards as of the review date; repository licenses should be re-verified before downloading, training, redistributing or shipping models.

---

**Maintainer note:** Add new technical paper notes under `papers/`; update the evidence comparison in [comparison.md](./comparison.md), source status and SteMy implications here. Keep architectural decisions in `docs/decisions/`. Do not duplicate full notes in later topics; cross-link them.
