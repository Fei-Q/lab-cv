> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28) as an implementation-planning authority.** This literature review remains a usable historical research reference, **not an obsolete factual source**. Current approved architecture: **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](../archive/historical_decisions/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Paper findings and source citations below are preserved.

---

# [SUPERSEDED] SteMy Literature Reviews

**Organization:** One self-contained Markdown document **per research topic**. Each document has a navigable paper table, individual paper summaries with methods/results/critical assessment, and a concise comparison and synthesis. No nested `papers/` directories and no separate comparison files.

**Research cutoff for completed reviews:** 2026-11-15. Source status, dataset licenses, and reported benchmarks should be rechecked before publication or deployment.

## Topic index

| Topic | File | Scope | Status |
| --- | --- | --- | --- |
| **01. Laboratory AI Systems, Protocol Understanding & Researcher Collaboration** | [Read review](./01_laboratory_procedure_understanding.md) | Vision-based protocol tracking and experiment logs; LabOS, IRIS and related physical lab agents; researcher-facing assistance, instrument tools and autonomous/co-scientist systems | **Completed, expanded** |
| **02. Video Action Recognition & Temporal Modeling** | [Read review](./02_video_action_temporal_models.md) | Video feature encoders; step segmentation; overlapping temporal event detection; language grounding; later causal/efficient models | **Completed** |
| **03. Video-Language Models & Grounded Reasoning** | [Read review](./03_video_language_models_grounding.md) | Vision-language architecture, long-video memory, temporal grounding, adaptation (LoRA/QLoRA/RL), hallucinations and evaluation | **Completed** |
| **04. Hand–Object Perception & Interaction** | [Read review](./04_hand_object_perception.md) | Detection and grounding; hand contact and active objects; object state and identity; 3D hand/object studies; video masks and tracking | **Completed** |
| **05. Protocol Reasoning, State Tracking & Mistake Detection** | [Read review](./05_procedural_reasoning_errors.md) | Procedure alignment, task graphs, step progress, execution-state tracking, normal-only and supervised mistakes, VLM explanations and recovery | **Completed** |
| **06. Datasets, Evaluation & Generalization** | [Read review](./06_datasets_evaluation_generalization.md) | FineBio and external data sources; annotation validity; temporal, event and logging metrics; grouping/leakage, domain transfer and reproducibility | **Completed** |

**Status:** All six consolidated topic reviews are now complete. Future updates should expand the relevant existing topic unless a genuinely distinct new research problem warrants another review; give each work one principal analytical home and cross-reference rather than duplicate summaries.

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

**Research versus decisions:** Literature notes describe and evaluate what has been published. Implementation priorities remain in [`docs/decisions/`](../decisions/README.md) and its [active roadmap](../archive/historical_decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md).

**History:** The original multi-file Topic 01 review, its nested `papers/` notes and separate comparison matrix remain recoverable through Git history. The single-file review is the authoritative current version.
