# SteMy Literature Reviews

**Organization:** One self-contained Markdown document **per research topic**. Each document has a navigable paper table, individual paper summaries with methods/results/critical assessment, and a concise comparison and synthesis. No nested `papers/` directories and no separate comparison files.

**Research cutoff for completed reviews:** 2026-11-15. Source status, dataset licenses, and reported benchmarks should be rechecked before publication or deployment.

## Topic index

| Topic | File | Scope | Status |
| --- | --- | --- | --- |
| **01. Laboratory Procedure Understanding & Assistance** | [Read review](./01_laboratory_procedure_understanding.md) | Laboratory video-to-step/action recognition, lab VLM and agent systems, protocol video understanding, evidence-grounded experiment records and scientific assistant applications | **Completed** |
| **02. Video Action Recognition & Temporal Modeling** | `02_video_action_temporal_models.md` | Action classification, temporal localization, step segmentation, hierarchical and overlapping actions, offline vs causal/online processing, temporal memory/efficiency | Planned |
| **03. Video-Language Models & Grounded Reasoning** | `03_video_language_models_grounding.md` | Video encoders within VLMs, long-video reasoning, evidence grounding, hallucinations, prompting, instruction tuning, LoRA/SFT, representation adaptation | Planned |
| **04. Hand–Object Perception & Interaction** | `04_hand_object_perception.md` | Hand and object detection, spatial grounding, segmentation, open-vocabulary categories, tracking, contact, manipulation, object states | Planned |
| **05. Protocol Reasoning, State Tracking & Mistake Detection** | `05_procedural_reasoning_errors.md` | Protocol structure, progress/step alignment, execution-state memory, deviations, anomaly/mistake detection, explanation and later interventions | Planned |
| **06. Datasets, Evaluation & Generalization** | `06_datasets_evaluation_generalization.md` | FineBio/LSV/ProBio and other benchmarks, annotation ontologies, metrics, experimental splits, cross-domain transfer, confounding and reproducibility | Planned |

**Status:** Topics 02–06 are proposed titles, **not files that already exist**. Create or revise them one topic at a time; give each paper one main analytical home and cross-reference it in other topics without duplicating entire summaries.

## Standard layout of each topic document

```markdown
# NN. Topic Name
[One-paragraph scope, relevance and central distinction]

## 1. Papers at a glance
[Table of contents: linked paper, year/status, task, approach, SteMy relevance]

## 2. Individual paper summaries and evaluation
### Paper A (year): title
[Problem + inputs/outputs; model/data/training; results and precise metric interpretation;
limitations; implications for SteMy, with paper/implementation links]

### Paper B (year): title
[...]

## 3. Overall comparison and evaluation
### 3.1 What the methods establish and their tradeoffs
[Comparative synthesis]
### 3.2 Evidence limitations, unresolved questions and SteMy implications
[Carefully scoped recommendations, not a separate sprawling roadmap]
```

**Writing standards:** Define technical terms at first use. Describe the actual mechanism, not vague model-family labels. Attribute each reported result to its task, dataset, model scale, split and metric. Distinguish verified results from author interpretation and SteMy hypotheses. Avoid conflating protocol expectations with events actually observed in footage; `not observed` is not proof an action did not occur. Use primary links, separate peer-reviewed studies from preprints, and avoid unnecessary repeated tables.

**Research versus decisions:** Literature notes describe and evaluate what has been published. Implementation priorities remain in [`docs/decisions/`](../decisions/README.md) and its [active roadmap](../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md).

**History:** The original multi-file Topic 01 review, its nested `papers/` notes and separate comparison matrix remain recoverable through Git history. The single-file review is the authoritative current version.
