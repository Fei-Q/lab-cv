# Topic 01: Cross-Paper Evidence and Method Comparison

**Date:** 2026-11-15. Companion to the [thematic review](./README.md). This file is a **comparability audit**, not a global leaderboard. Native outputs, population, supervision and metric must match before interpreting a model as better.

## A. What task was actually evaluated?

| Study | Primary task | Unit of prediction / supplied context | Ground truth and metric | Key empirical result | What cannot be inferred |
| --- | --- | --- | --- | --- | --- |
| [BioVL 2021](./papers/biovl_2021.md) | Instruction-to-event retrieval / temporal alignment | Unedited FPV video + protocol instructions | Alignment labels, zero-shot retrieval/alignment | Small 16-video proof of concept | Dense atomic operation or general VLM performance |
| [ProBio 2023](./papers/probio_2023.md) | MultiAR activity classification; TransST liquid tracking | Mostly cropped activities + optional protocol; initialized object/solution for TransST | Top-1/top-5; tracking precision and solution-class accuracy | Hard-split humans: **93.94% with protocol, 51.51% without** | Whether all real actions occurred, untrimmed event boundaries |
| [FineBio 2025](./papers/finebio_2025.md) | Step segmentation and atomic detection | I3D features from untrimmed video | Frame accuracy/edit/F1; tIoU-mAP on interval+label | Atomic multi-head average test mAP **~34.1%** | Complete experiment notes, open-vocab recognition, causal streaming |
| [LabOS 2025 preprint](./papers/labos_2025.md) | Lab protocol reconstruction / issue identification / XR assistance | Video chunks + protocol; domain-adapted VLM | Human 0–5 rubric and author's task-specific error accuracy | **235B**, >90% reported error accuracy on held-out subset; general model protocol scores around **2–3/5** | Public **7B** adapter achieves same; subsecond real-time event recall |
| [Proteomics agents 2025](./papers/proteomics_agents_2025.md) | Video-to-protocol and deviations in retrospective lab notes | Video/audio, Gemini and reference protocol/knowledge tools | Human protocol-quality rubric; 70 intentional-error labels | Protocol **4.1/5** on ten outputs; mistake **recall .74**, **precision .41** | Dense step/action temporal accuracy, low false-alert rate |
| [ExpVid 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html) | Scientific video question answering at 3 reasoning levels | Publication experiment videos + questions | Expert-validated question answers | Coarse recognition better than fine state/procedural reasoning | Framewise temporal localization or spontaneous notes |
| [CREOLab 2026](./papers/creolab_2026.md) | Procedure captioning under unrelated-object interventions | 65 matched short videos, different distractors | Human step captions; checklist VLM judge | GPT-5 manual-object checklist **81.8 -> 67.4** for 0->4 decoys | Factual-event accuracy as an ordinary percentage; long real protocol behavior |
| [LSV confounding audit 2026](./papers/lsv_context_audit_2026.md) | Frequent operation class and clip issue risk | Frozen encoders/metadata + grouped video splits | Clip accuracy/macro F1; binary issue AP | Top-six **.973 ± .017** in one grouped CV; issue AP **.244** visual vs **.258** metadata | Recognition across all rare classes or error localization |
| [LabProc / Tacit 2026 submission](https://huggingface.co/datasets/LabProc/labproc) | Six video/protocol tasks | Scientific lab procedure video, some language tasks | Task-specific, consult released evaluation protocol | **1,037 videos/159.8h** reported, not independently audited here | Peer-reviewed performance or direct FineBio comparability |
| [HoloAssist 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_HoloAssist_an_Egocentric_Human_Interaction_Dataset_for_Interactive_AI_Assistants_ICCV_2023_paper.html) | Human guidance and mistakes in object manipulation | FPV headset + real human instructor | Actions/conversation/intervention labels | **166 h/350 pairs** dataset | Biomedical protocol skill or lab record fidelity |

## B. Architectural mechanisms and where their output can enter SteMy

| Technique | Mechanism | Inputs -> outputs | Compute/training implications | Evidence for SteMy task |
| --- | --- | --- | --- | --- |
| Fixed video embeddings + temporal classifier | Pretrained I3D compresses moving images; ASFormer/MS-TCN++/ActionFormer learn labels/intervals | Clip features -> classes/temporal boundaries | Precomputation needed on new videos; smaller task heads | **Measured** on FineBio, but no native video-to-note output |
| Video/text representation alignment | Aligns visual and instruction embeddings by similarity or conditional classifier | Trimmed video + instruction -> match/label | Can use pretrained encoders; depends on adequate negative examples | **Measured** on BioVL and ProBio, not dense FineBio equivalent |
| VLM SFT / LoRA | Video frame tokens + instruction prompt; adapter updates limited transformer layers for domain-specific outputs | RGB chunks + text -> natural language/JSON | Model inference costly but existing adapter reusable; training less than full from scratch | **Measured** LabOS task-specific output; untested SteMy event interval reliability |
| General VLM + retrieval/tools | Main model interprets video; specialists fetch protocols, QC, instrument status | Video/audio + external context -> note or guidance | Multi-call orchestration overhead; no requirement to retrain video model | **Measured** document-quality and error evaluations in proteomics |
| Segment captioning + integrating | Caption short clips then synthesize a procedure narrative | Clips -> captions -> full list | Multiple calls; errors propagate from segments to full narrative | **Measured** on CREOLab under distractors; full labs not established |
| Context-only negative control | Ignore visual content, infer label from metadata/context | Source/protocol/operation ID -> predicted issue | Very inexpensive, must be treated as audit not assistant | **Measured** LSV confounding, important for falsifying shortcut claims |
| Evidence-linked event reconciliation | Each predicted operation stores source time and uncertainty; consistency checks | VLM event candidates -> logged observed history | Initially can be deterministic/ordinary code | **Proposed SteMy method**, **not yet empirically shown superior** |
| High-resolution reinspection | Reprocess suspicious clips at higher temporal/spatial resolution | Selected windows -> revised observations | More inference work, but offline mode permits it | **Hypothesis**, motivated by missed fast actions, not established on FineBio |

## C. Selection of next experiments (evidence -> question -> proposed falsification)

| Source-observed difficulty | SteMy hypothesis | Measurement / negative control | What would falsify it |
| --- | --- | --- | --- |
| FineBio step edit high, strict boundaries poor | Rich VLM video representations improve boundaries | Temporal segment F1@75 and atomic tIoU-mAP with same split | Comparable or worse exact intervals despite more compute |
| ProBio contextual ambiguity | Written protocol helps recognize visually similar operations | Video-only vs protocol-conditioned event precision/recall | No improvement, or net decrease in factual precision |
| CREOLab decoy hallucinations | Explicit evidence/time requirements reduce fabricated actions | Paired decoy videos, human verified claims | No reduction in unsupported events at fixed recall |
| Proteomics misses fast actions | Short-clip high-FPS inspection improves recall | Recall stratified by duration, fixed compute sampling comparisons | Still misses short events / prohibitive cost |
| LabOS 7B FineBio training | Lab-specific adapter improves matching 7B base | Same model/prompt/window, isolate adapter | Adapter no better or merely more protocol-like |
| LSV context-confounded issues | Pure visual models learn source/operation shortcuts | Metadata-only and group/participant split controls | Visual performance does not exceed context-only controls |
| Long-horizon state omissions | Hierarchical reconciliation improves factual history | Full-video event consistency, unsupported claims | Added processing increases hallucinations or loses real actions |

## D. Reproduction status and caution ledger

- **Read primary articles and released cards:** FineBio, ProBio, LabOS preprint, proteomics system, CREOLab, LSV confounding benchmark, BioVL; additionally ExpVid and available LabProc/LSV/HoloAssist pages. This review **did not execute their models**.
- **Own project results:** FACT and multi-head ActionFormer are separately trained and evaluated. The latter's **36.30% on the project's validation set** must not be called a win over the published **34.1% test** without matched evaluation; both use I3D features and differ in experiment setting.
- **External transfer:** Any claim that LabOS 7B generalizes to independent FineBio recordings depends on checking training-ID overlap; its model card says the adapter trained on FineBio and JoVE.
- **Human judgment versus factual evidence:** A 4.1/5 document rating can reward readability. It is not a fraction of action claims proven true.
- **Potential data confounding:** same-recording multiple views, same subject, same procedure and document/video duplicates can violate iid assumptions. Explicitly document grouping level.
- **Error annotations:** sparse LSV binary labels cannot establish mistake time or type without further labels. FineBio's correct mock trials cannot establish real error detection.
- **Science content:** volume, sample identity, success of a reaction and instrument metrics are not known merely because the protocol says them.
- **Licensing:** consult FineBio terms, LSV CC BY-NC, LabOS LoRA CC BY-NC and any JoVE/media rights before redistribution or commercial integration.

## E. Source links

[FineBio IJCV](https://doi.org/10.1007/s11263-025-02523-2) · [ProBio NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81c7202dbd3cd3006b35a58a076195c0-Abstract-Datasets_and_Benchmarks.html) · [LabOS preprint](https://www.biorxiv.org/content/10.1101/2025.10.16.679418v2.full) · [LabOS 7B adapter](https://huggingface.co/cong-lab/labos-vlm-7b) · [LSV benchmark](https://huggingface.co/datasets/cong-lab/lsv) · [Proteomics agent](https://doi.org/10.1038/s44320-025-00179-1) · [CREOLab](https://doi.org/10.1039/D5DD00542F) · [LSV audit](https://doi.org/10.1007/s10791-026-10512-3) · [ExpVid ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86833e97827ff52d297a9fbde5842a81-Abstract-Conference.html) · [BioVL ICCV](https://openaccess.thecvf.com/content/ICCV2021W/CLVL/html/Nishimura_Egocentric_Biochemical_Video-and-Language_Dataset_ICCVW_2021_paper.html).
