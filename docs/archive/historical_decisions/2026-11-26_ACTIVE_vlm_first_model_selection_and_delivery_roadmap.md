> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This historical decision is no longer an active implementation authority; its research analysis and past experiments remain preserved. The governing near-term implementation plan is **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Prior statements of ACTIVE/CURRENT status below are historical.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md). Original status labels below are retained as historical context.

---

# [SUPERSEDED] SteMy Lab-CV: VLM-First Model Selection, Training, and Offline Video-to-Log Delivery

**Decision date:** 2026-11-26  
**Updated:** 2026-11-26, five-recording validation design and FineBio-not-exclusive scope  
**Status:** **SUPERSEDED for immediate pilot design; retained as the historical five-recording roadmap and broader VLM-first reference**  
**Scope:** COMS 4991-10 course deliverable and reusable SteMy research implementation  
**Supersedes:** [2026-11-15 offline VLM roadmap](2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md), which is preserved as a historical record despite its old path name.  
**Previous historical architecture:** [2026-11-13 modular temporal roadmap](2026-11-13_SUPERSEDED_modular_temporal_roadmap.md).  
**Current source of truth:** This document for priorities and decisions; versioned data, runnable code, checkpoints, manifests, and evaluation results for empirical claims.  
**Revision policy:** New substantive decisions require a dated superseding document and updates to [the decision index](../../decisions/README.md) and [top-level pointer](../../PROJECT_SCOPE_AND_ROADMAP.md).

> **Historical notice (2026-11-26):** The original five-recording, 25-case screen has been completed and evaluated. Its immediate model-selection directions are superseded by the [expanded pilot](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md), which adds reviewed 40-50-case sampling, zero-shot/one-shot and intermediate-representation comparisons, broader evaluation and explicit authorization gates. The goals and historical assumptions below are retained for provenance, not as current instructions.

> **North star:** Given recorded footage of a laboratory experiment, identify *observed* atomic operations and procedural steps, localize them in time, reconstruct what occurred, and produce an evidence-linked execution log. Never substitute expected protocol behavior for observations. Prefer the simplest working **VLM-first** implementation; add specialist models only after measured failure.

## 0. Executive decisions and non-goals

1. **VLM-first pivot is firm.** The current critical path is fine-tuning video-language models for SteMy. Prior YOLO26s, FACT, ActionFormer, I3D, temporal CNN, and other conventional CV work was **exploratory**. These models are **not required components**, nonnegotiable benchmarks, architecture constraints, or prerequisites. Preserve their results for historical context; do not spend time integrating them merely because they exist.
2. **Shared-backbone specialist roles are the target, not an up-front dependency.** Inspired by VideoMind's Chain-of-LoRA, the eventual system may use independently trained LoRA adapters for atomic recognition, temporal grounding, and evidence verification, with a procedural-understanding role if warranted. **Start with one pretrained VLM and one action-recognition adapter.** Each adapter can be trained from the same chosen base checkpoint; do not assume sequentially training on top of the prior adapter is preferable.
3. **First decision: Qwen3-VL-8B-Instruct versus Qwen3-VL-8B-Thinking.** Use the existing single-L4 (24-GB VRAM) GCP machine for a **frozen-model** study before paying for training or larger GPUs. Do not add 4B or older Qwen models to the primary selection grid unless 8B cannot run under a common input contract.
4. **Condition A is the default and primary decision experiment.** Select **five official FineBio validation videos from five distinct participants**, preferably across different protocols. Use task-specific clips from these same recordings. Current configurable pilot defaults are **3 atomic + 1 grounding + 1 procedural excerpt per recording = 25 clips, 50 scored calls** across two 8B models, with matched inputs, quality, generated-token counts, GPU seconds, and memory. This clip budget is a practical default, **not an immutable scientific sample size**.
5. **Condition B is conditional, not automatic.** **If Instruct performs better or similarly to Thinking for the primary atomic task and is no more expensive, skip B.** Also skip B if Condition A establishes a clear acceptable winner. Run B only when Thinking has a material task-quality advantage **but** its larger inference cost creates a real deployment/backbone-choice ambiguity; B tests budget-constrained operation on eight preselected cases.
6. **Metrics are inexpensive to compute after inference.** Record raw model outputs and rich per-case structured results once on GCP, transfer compact predictions and manifests to local/CPU-only analysis, and compute all feasible metrics, diagnostic views, and confidence intervals without repeating GPU inference.
7. **Stop model shopping.** Once Condition A (and B only if triggered) is scored and audited, choose one 8B backbone for an action-specific LoRA pilot. A small zero-shot benchmark is a **selection screen**, not a definitive architecture comparison or a guarantee of fine-tuning outcomes.
8. **Working deliverable precedes architecture expansion.** Deliver recorded FineBio video -> windowed action predictions -> reconciled timeline -> structured, reviewable, source-linked experiment log. Coarse intervals and uncertainty are acceptable in v1 if clearly disclosed. Improve temporal grounding next.
9. **Larger GPU funding and teacher-to-student distillation are conditional.** First profile a real training step and obtain a small, validated improvement. Prefer GCP L4 for setup/evaluation and a higher-memory GPU only when demonstrated memory/throughput requirements justify it. Distill from a validated larger teacher later, not from unchecked hallucinated outputs.
10. **Preserve FineBio splits and licensing.** Official dataset: 161 training, 30 validation, 35 held-out test recordings (confirmed in the Columbia Drive inventory). Validation is for model/prompt selection, training uses train, and the test split remains untouched until final evaluation. Do not commit restricted media to Git.
11. **FineBio is a primary data and annotation source, not the target specification.** SteMy's desired output includes video-grounded events, temporal evidence, step order, object roles, uncertainty, procedure reconstruction and potentially verified deviations. FineBio measures some of these, not all. Add separately adjudicated labels or suitable independent datasets/benchmarks to evaluate gaps, with explicit evidence provenance and split discipline; never treat unannotated activity automatically as nonexistent.

**Out of initial scope:** mandatory CV detection/tracking/flow/segmentation modules, full multitask end-to-end training, multiple independent 7B/8B VLMs, commercial deployment claims, automatic error attribution, on-device/online processing, comprehensive cross-dataset transfer, guaranteed physical assay outcomes. **Out of scope does not mean irrelevant long-term**: the roadmap explicitly allows additional evidence sources when the needed behavior is not measurable with FineBio.

## 1. Product objectives and model hierarchy

| Level | Function | Target output | Initial implementation | Later research upgrade |
| --- | --- | --- | --- | --- |
| L1 | Atomic observation | One or more verbs, acting hands, manipulated/affected object categories, negative/uncertain status | FineBio-adapted action LoRA on short RGB windows | Better visual/motion grounding as indicated by errors |
| L2 | Temporal localization | Approximate then improved onset/offset intervals; allow simultaneous operations | Window offsets and conservative reconciliation | Grounding LoRA, learned timestamp head, and/or finer video sampling |
| L3 | Procedural understanding | Steps, order, action-to-step relations, expected-vs-observed discrepancies | Same backbone with structured prompts and contextual inputs | Dedicated procedural LoRA if its performance warrants one |
| L4 | Evidence verification | Supported / contradicted / unobservable claims, with source intervals | Conditional source-video reinspection, optional in v1 | Independently supervised verifier LoRA |
| L5 | Experiment reconstruction/logging | Time-ordered, evidence-linked JSON timeline and readable summary | Deterministic validation/reconciliation plus VLM prose | Protocol-aware adaptation, correction interface |
| L6, later | Errors, generalization, streaming | Error claims, unseen labs, real-time provisional states | Deferred | Specialized datasets, faster student, optional CV |

**A VLM-first pipeline does not forbid deterministic software.** Parsing, timestamp arithmetic, deduplication, schema validation, and logging can be conventional Python. What is deferred is **additional separately trained CV perception/detection architecture** unless justified.

### Core research questions

- **RQ1 (immediate):** Which pretrained Qwen3-VL-8B variant is a better starting point for FineBio atomic recognition, temporal grounding, and step understanding, considering GPU-time cost?
- **RQ2 (next):** Does FineBio-specific action LoRA improve held-out hand/verb/object recognition and reduce unsupported action predictions relative to its frozen backbone?
- **RQ3:** Can a VLM-centered system yield usable video-grounded operation intervals and a complete reviewable procedure log without claiming unsupported events?
- **RQ4 (later):** Do specialized grounding/verification adapters, richer visual inputs, or optional CV tools provide measurable accuracy/latency improvements?

## 2. Evidence motivating this plan (do not overclaim)

- **FineBio** supplies hierarchical procedure steps and dense hand-specific atomic operations; operations can overlap. Object and manipulation annotations are not uniformly available for every frame. This makes it a strong source of targeted supervision but does not establish real-world mistake detection [R1, R2].
- **Our recent matched Qwen2.5-VL-7B and LabOS-VLM-7B diagnostics:** Five selected 2-s windows from one FineBio recording, ten hand-specific press/release decisions. Under corrected strict parsing, Qwen had TP=1, FP=0, TN=6, FN=3; LabOS had TP=4, FP=4, TN=0, FN=0, and two **ambiguous** responses ('no/uncertain'), not true negatives. These small, selected diagnostics do **not** establish a general model ranking; they motivate explicit false-positive and motion-grounding controls. Preserved original and corrected output files are the evidence, not aggregate values without run metadata.
- **LabOS** adapts Qwen2.5-VL-7B to laboratory tasks, including FineBio-related training [R3]. FineBio validation on this released adapter is not necessarily independent of its training data.
- **Qwen3-VL** offers modern video/timestamp handling and separate Instruct and Thinking checkpoints. The official report shows a mixed task-dependent pattern: Thinking improves some video reasoning and temporal grounding evaluations, while other video tasks are near ties or favor Instruct [R4]. No FineBio-specific superiority has been established.
- **VideoMind** motivates independent role-specific LoRAs using one shared backbone, but its task interfaces and grounding decoder must be adapted for exhaustive, overlapping FineBio actions [R5].
- **LLaVAction and Grounded-VideoLLM** motivate action-specific supervision and progressive temporal grounding rather than assuming one generic free-form JSON response solves every subtask [R6, R7].

**Hypothesis, not fact:** FineBio-specific supervised adaptation plus later temporal/evidence specialization may improve reliable atomic recognition and procedural reconstruction beyond untuned generic VLMs.

## 2.1 Evidence scope and supplementation policy

**SteMy's target is the observed laboratory execution, not fidelity to FineBio's taxonomy.** The model should produce semantically correct operations and step relationships grounded in visible evidence, even where FineBio's dataset ontology omits a useful concept.

| Capability | FineBio's initial contribution | Additional evidence when needed |
| --- | --- | --- |
| Atomic verbs, hands and object categories | Annotated atomic operation intervals and object-role labels | Human adjudication of visually supported actions, taxonomy aliases and uncertain/invisible movements |
| Temporal grounding | Start/end times for annotated actions | Reviewed boundary labels and ambiguous-event intervals; dense detection beyond query-conditioned grounding |
| Procedural steps and sequence | Hierarchical step labels and intervals | Event-to-step relations, protocol context, document-aligned descriptions and explanations verified against footage |
| Evidence verification and deviations | Source video for manual visual inspection | Human-supported/unsupported claims, known protocol deviations, deliberate hard negatives and evidence citations |
| Cross-lab generalization | FineBio's collection of protocols and participants | Additional independently sourced laboratory datasets or recordings with their own licensing, annotation and split policies |

**No implicit equivalence:** an action that FineBio did not annotate is not necessarily false; conversely, a dataset label is not proof that the discriminative movement is visible in the supplied sampled frames. Use FineBio labels for scalable initial scoring, flag ambiguous or missing evidence, retain originals and make separately versioned, human-reviewed corrections rather than silently relabeling cases. Avoid using edited validation clips to train adapters. External datasets require their own dataset adapters and documented task/ontology mapping; do not pretend all labels are interchangeable.

**Experiment priority:** do *not* block the initial two-model screen on a comprehensive new annotation project. Review the selected clips, score against official references as a first diagnostic and supplement only where justified. Create a separate benchmark for genuinely missing capabilities at a later stage.

## 3. GCP and experiment contract

### 3.1 Execution environment

- Existing GCP machine: **g2-standard-4** with one NVIDIA **L4 24 GB**, 4 vCPUs, 16 GiB RAM, persistent disk. Verify current project/zone, actual installed CUDA, disk and billing details at runtime; do not assume the VM is running.
- One model in GPU memory at a time. Start with supported Qwen3-VL Transformers/processor versions pinned to an environment lock and exact Hugging Face model revisions.
- Default to locally hosted open-weight inference; no hosted API token charges. GPU VM time, storage and transfers are the principal costs. Stop the instance outside compute sessions.
- Start both models in a matched **4-bit inference** configuration if necessary. Record quantization, compute dtype, memory settings and inference backend. Quantized results are a practical L4 baseline, not automatically comparable with official full-precision benchmark scores.
- Preflight only: test one short atomic window and one long/procedural window for **each** model. Record peak allocated/reserved VRAM and total wall time. If a configuration fails, lower resolution/frame count **identically for both** and document the revised input contract **before** starting the scored run.
- **Budget guardrail:** target up to **1 GPU-hour for preflight** and **4 GPU-hours for Condition A** (provisional operational caps, not workload-time estimates). Stop and export partial results if the cap is reached; do not silently drop difficult cases or give a model lower-quality inputs. Reassess feasibility or use the matching 4B Instruct/Thinking pair if 8B cannot run comparably.
- Use resumable, idempotent inference with per-case status and output checksums. No Colab GPU dependency; Colab CPU/local machine is acceptable for analysis of exported results.

### 3.2 Canonical source data and split policy

- Use original FineBio first-person RGB video plus verified annotation files. Retain original FPS, event timestamps in seconds, step label mapping, object roles, and hand-specific overlaps.
- Select **five recordings, one per researcher/participant**, from the existing **30-video FineBio validation split**. In the currently audited release there are exactly five validation participant IDs (P05, P09, P15, P24, P32); confirm the distinct IDs and protocol coverage in the frozen selection report. Prefer different procedures and exclude repeatedly diagnosed `P05_01_01` by default (configurable). Within these videos, generate task-specific windows using seeded, annotation-guided sampling with a small explicit per-video budget. Inspect the clips **before** seeing either model's predictions.
- Keep the source video, crop/window timestamps, annotation offsets, selected frames, and video/decoded-frame hashes in a versioned manifest. Distinguish partial events at clip boundaries from complete events.
- Record exactly which annotations exist. Absence of a label is not automatically proof that a visually ambiguous or unannotated physical event did not occur. Exclude annotation gaps from negative scoring.
- The **35-video test split remains untouched** until model design, training procedures, and thresholds are frozen. The selected **five validation videos and their clips** are development evidence, **not** a newly defined independent test set. They remain excluded from training and should not become an endlessly optimized benchmark.
- Avoid leakage from synchronized views, participant ID, filenames, or procedural answer keys. The model receives no annotation labels or correct action descriptions except for a localization query where the task explicitly requires the target action.

### 3.3 Input and output reproducibility

Create one JSONL manifest with at least:

~~~json
{
  "example_id": "A_001",
  "task": "atomic",
  "video_id": "REPLACE_WITH_REAL_ID",
  "split": "validation",
  "participant_id": "FROM_MANIFEST",
  "protocol_id": "FROM_MANIFEST",
  "start_s": 0.0,
  "end_s": 2.0,
  "frame_timestamps_s": [],
  "frame_sha256": [],
  "annotation_version": "PINNED_RELEASE",
  "reference_source": "FineBio validation (video provenance only)",
  "scorable": true
}
~~~

These are **schema examples**, not real observations. Store oracle labels in a separate evaluation-side file, never in model prompts.

Every prediction row must include: example ID, model name/revision, prompt hash, generation config and random seed, input frame hashes/timestamps, complete raw response, final-answer extraction and schema-validation status, parsed structured response if possible, generated token count, reasoning tokens when separable, latency, inference GPU memory, warning/error/truncation status, and code/environment version.

Keep raw output separate from parser interpretations. **Never turn 'no/uncertain' into 'no'**. Preserve explicit uncertain, invalid, unavailable, unobservable, and missing fields distinctly.

## 4. Condition A: primary frozen-model comparison

**Question:** Which checkpoint is the stronger and more cost-effective *untuned* SteMy foundation?

**Candidates (only two):**

- **Qwen/Qwen3-VL-8B-Instruct** [R8].
- **Qwen/Qwen3-VL-8B-Thinking** [R9].

Same source clips, frame images and their ordering, timestamp metadata, visual-token/resolution caps, ontology, task text, answer schema, and evaluator. Use each checkpoint's documented generation configuration, pin seed(s), and report settings: do not force an unnaturally tiny Thinking budget in A.

### 4.1 Study sources and default task budget

**Choose five original FineBio validation videos from five different participants**, preferring different experimental protocols. Do not re-split the official dataset or choose examples by observed model performance. The seed and each chosen recording are recorded before inference.

**Current small-screen default, configurable before freezing:** sample **three atomic windows, one query-conditioned grounding window and one multi-step procedural excerpt from each recording**. This yields 25 total clips across five source videos, or **50 Condition-A requests** for two models. The counts are operational choices, not fixed positive/negative quotas. For every selected recording, attempt different atomic difficulties (clear, fast/overlapping, and a verified no-operation window); where a category is unavailable, the selector can substitute another eligible category and reports the actual composition. Grounding includes both target-present and target-absent queries where available.

| Task | Default N | Video/input format | Question and primary outcome |
| --- | ---: | --- | --- |
| **A1 Atomic recognition** | **15** | Three approximately 3-s clips per recording, initially 8 FPS | Enumerate observable hand/verb/object events without GT intervals; one-to-one hand+verb event F1, plus false-positive burden |
| **A2 Query-guided temporal grounding** | **5** | One approximately 8-s clip per recording, initially 4 FPS, plus an action query | Locate query target or mark absent/uncertain; positive tIoU and absent-target false positives |
| **A3 Procedural-step understanding** | **5** | One approximately 24-s multi-step excerpt per recording, initially 2 FPS | Predict observed ordered step labels; step F1/edit/unsupported claims |

**The current selector is implemented in** [standalone experiment scripts](../../../experiments/qwen3vl_comparisons/qwen3vl_selection_20261126/README.md), separate from old code. Inspect selected video segments to verify reference labels and visible evidence. Five videos are a controlled initial *model-selection sample*, not a generalization or full-recording performance claim.

**Atomic clips:** approximately 2–4 s; use frame density adequate for fast manipulations, initially target **8 FPS** if common L4 memory limits permit. Each clip may contain more than one labeled operation. Include left/right interactions and varied objects. Negative clips must have complete label coverage under the chosen target ontology; report other visible activity as context, not assumed false ground truth.

**Grounding clips:** approximately 6–10 s, initially sample with a shared lower FPS if required for L4 memory. For each positive query, choose a unique, fully represented target occurrence or explicitly permit and score multiple occurrences. For negative queries, absence must be well-supported by annotations. The model is given a **target description**, so this is *query-conditioned localization*, not dense, unknown-event detection.

**Procedure sequences:** choose short annotated multi-step excerpts that fit both models' shared input budget, initially with sparse but timestamped sampling. FineBio step annotations are the label source. Do not claim omission/error recognition from expected-protocol comparison unless the video and labels support it. These five short excerpts are directional probes, not a statistically reliable full-procedure benchmark.

**Sampling:** Predeclare exact frame timestamps or a deterministic schedule for each task; use identical decoded images across models. The quoted FPS are starting configurations, **not proven optimal**. If the L4 cannot handle them, revise once in preflight and freeze the reduced settings. Preserve temporal coverage and source timestamps.

### 4.2 Prompts and outputs

- **Atomic:** fixed closed FineBio vocabulary; return an array of visible operations with hand, verb, manipulated category, affected category (nullable), and explicit unknown/uncertain options. Never force one mutually exclusive action per video. Do not provide source annotations, expected protocol step lists, or GT operation intervals.
- **Grounding:** fixed action query, one or more relative-to-clip intervals as supported by the example, or explicit 'absent'/'uncertain'. Convert to absolute timestamps **after** inference.
- **Procedure:** return observed step labels in order plus evidence interval(s); avoid assigning physical outcome, reagent identity or protocol-completion status from priors alone.
- **Thinking:** parse and score the **final answer**, retain reasoning output only for auditing when accessible. Reasoning tokens remain counted in compute. No training or required reproduction of chain-of-thought traces.
- Use **one inference per case per model** for the fixed screen. If a response is truncated, allow **one** documented continuation/retry with a higher output cap for that same model/case; report original and retry counts. No repeated prompt searches.

### 4.3 Inference accounting

For each model/task report: total GPU wall-seconds, per-case median and p90 end-to-end latency, generated-token counts, final-answer-token counts where separable, reasoning tokens where separable, token/s where measurable, input video frames and total video tokens if reported, peak allocated/reserved VRAM, parsing success rate, truncation/retry rate, and GPU seconds per correct matched atomic event.

Use actual GPU-time measurements as the primary self-hosted cost proxy; multiplying by the *verified* VM hourly rate is a separate post-hoc estimate. **Do not infer that extra VRAM alone implies faster training.** Generation length may dominate the Thinking variant's latency.

### 4.4 Condition A total work

**Five source videos × (3 atomic + 1 grounding + 1 procedure) × 2 checkpoints = 50 scored Condition-A inference requests by default**, plus small unscored preflight and documented truncation retries. Counts are derived from the frozen manifest, not hard-coded into the GPU runner.

Scoring/plots/bootstrap analyses occur **after export**, preferably on a local CPU or CPU-only Colab session.

## 5. Comprehensive CPU-side evaluation and analysis contract

Compute all metrics from saved raw predictions; doing so does not add inference cost. Separate **primary model selection** from **secondary diagnostics** to avoid choosing winners opportunistically from dozens of metrics.

### 5.1 Atomic operations: primary and secondary

- **Primary:** one-to-one matched **hand+verb micro precision, recall, F1** at clip/event-presence level. Use exact hand and verb, count duplicates as extra predictions, allow simultaneous operations; use a deterministic max-cardinality matching rule across multiple GT and predicted events. Because Task A1 does not request precise boundaries, do not require tIoU matching here.
- **Additional:** verb-only micro/macro F1, per-verb counts and confusion (on matched events), per-hand breakdown, manipulated and affected object accuracy **conditional on correct hand+verb match**, joint hand+verb+object correctness, unmatched predictions per clip, true positives/FP/FN, false-positive **negative-window rate**, false events per clip and per video minute, abstentions/uncertain/invalid output rate, confidence if meaningfully exposed, and per-participant/protocol/action-duration summaries.
- **Caution:** Do not use generic 'accuracy' dominated by absent classes. Avoid assigning a nonexistent class to unparseable answers. Report two rates where relevant: correct/all eligible decisions and correct/decided decisions.
- When object roles are only partially observable or annotation coverage is incomplete, evaluate against the appropriate labeled subset and report coverage rather than inventing negatives.

### 5.2 Temporal grounding

- Positive-query **tIoU** per interval; mean/median and fraction at tIoU 0.3, 0.5, 0.7.
- Absolute start error, end error, duration error (seconds), misses, extra intervals, out-of-range and malformed timestamps.
- Negative-query target false-positive rate (2 examples; descriptive only), explicit absent/uncertain outcomes.
- Do not conflate conditional query localization with dense detection or use a temporal mAP claim from just six query examples.

### 5.3 Procedure interpretation

- Step-label set precision/recall/F1, ordered-sequence exact match, normalized edit distance, supported step count, extra/missed steps, evidence-interval validity, order inversions.
- Record cases where a step is inferred only from expected protocol text; base Condition A is *video-observation first*, so protocol-expectation bias is a later, separate paired diagnostic.
- Four sequences cannot support reliable generalization estimates. Include manual adjudication examples and clearly report n.

### 5.4 Cross-task quality, efficiency, and visuals

- JSON parse/ontology validity, response completion, unknown/ambiguous/unobservable status, unsupported action claims after visual audit, repeated-frame reasoning on **existing** saved diagnostics where available (no additional GPU baseline required), and visible evidence linking.
- Paired case-by-case agreement and error overlap between models; difference in primary F1 and per-case latency; per-model runtime distribution and quality-cost Pareto scatterplots.
- Bootstrap over **recordings/participants** where sufficiently represented, with descriptive uncertainty and small-n caveats. Do not make formal significance claims from 18 highly correlated windows or treat clips as independent subjects when they come from the same recording.
- Preserve raw CSV/JSONL exports and analysis scripts so new metrics can be computed locally without replaying inference.

**Scoring QA gate:** Unit-test the parser on clean, malformed, missing, duplicate, ambiguous and Thinking-style outputs; unit-test multi-event matching, timestamp offsets, zero/partial overlaps and duplicate handling. Manually inspect a few cases from each error type before declaring a model winner.

## 6. Condition A decision gate and optional Condition B

**Operational thresholds are predeclared heuristics, not statistical significance criteria.** This five-recording, approximately 25-clip screen informs a training decision; it cannot prove one model's general superiority or establish accuracy on capabilities FineBio does not annotate.

### 6.1 Selection logic

1. **First verify evaluability.** Both models processed the same inputs; at least 90% of scored responses are complete and scoreable, or failures and truncations are explicitly included as failures. Correct infrastructure/parser defects first without using outcomes to adjust prompts.
2. **Assess atomic action recognition as the primary criterion.** A **10 percentage-point absolute advantage in hand+verb F1** is the initial *material benefit* threshold; inspect individual cases rather than infer precise significance from approximately 15 atomic examples.
3. **Track false positives:** Thinking should not add more than **one additional *reviewed* negative window** containing unsupported hand+verb predictions as a provisional selection heuristic. The number of available genuinely negative clips is not fixed; report the denominator and annotator certainty.
4. **Cost guardrail:** **2× total GPU-seconds** is the provisional acceptable-cost threshold for a materially more accurate Thinking action specialist. This is a decision preference, not an established efficiency law.
5. **If Instruct beats Thinking, or is within 10 pp on atomic F1 with comparable negative errors and lower/equal GPU time, select Instruct for the first action-LoRA pilot and SKIP B.** Note any stronger Thinking procedural/grounding results as candidates for *later* specialization, not reasons to expand initial model shopping.
6. **If Thinking materially wins atomic F1 (>=10 pp), preserves hard-negative behavior, and costs <=2×, select Thinking and SKIP B.**
7. **If Thinking materially wins but costs >2×, or otherwise has a clearly useful quality advantage and uncertain viability under limited generation, Condition B is optional and justified.** Run only if it could change which checkpoint we fine-tune or deploy. A model with frequent invalid/incomplete outputs is not considered a clean winner.
8. **If neither is satisfactory**, choose the better-cost feasible base as a supervised-training starting point and stop zero-shot model shopping. Poor untuned FineBio performance can motivate task-specific SFT; it does not justify testing every available VLM.

Do not obscure tradeoffs with an arbitrary all-task weighted score. Publish atomic primary metric first, then grounding/procedural secondary results, total GPU-seconds, and the selection rationale. If model ranking is ambiguous, manually review the few discordant examples before running additional GPU work.

### 6.2 Conditional Condition B specification (ONLY if gate 7 triggers)

- **Exactly 8 examples** preselected from the *frozen* model-selection manifest where available: 4 atomic, 2 temporal, 2 procedural; 2 models = **16 additional requests**. This is optional and never required if Condition A resolves the backbone choice.
- Constrain each response to **512 generated tokens** using the same task prompts and model-recommended decoding. This is a **token-limited approximation** to constrained inference, not strictly equal wall-clock time or equal effective reasoning budget.
- Measure completion, F1/grounding/procedure quality retained, wall time, reasoning/answer token counts, and truncations relative to those exact Condition A examples.
- If Thinking's final answer is often truncated, report that budget failure instead of reinterpreting missing outputs as incorrect visual classification.
- **Hard stop:** no further model variants or iterative budget tuning as part of this screen. If B does not resolve the decision, pick the more feasible backbone and proceed to supervised training.

**Default planned scored calls:** 50 for Condition A; 66 only if B is triggered. If the explicitly configured per-video clip budget changes before freezing, derive the totals from the actual manifest. Stop after backbone selection.

## 7. Model-selection deliverables and acceptance tests

Output under a run ID such as **qwen3vl_8b_finebio_selection_20261126_v1** (illustrative; choose actual execution date and revision):

~~~text
runs/<run_id>/
  config.json
  environment.json
  manifest.jsonl
  labels_eval_only.jsonl
  predictions_raw.jsonl
  predictions_parsed.jsonl
  inference_metrics.jsonl
  aggregate_metrics.json
  scorecard.csv
  per_case_errors.csv
  plots/
  model_decision.md
  checksums.sha256
~~~

**On GCP:** Execute GPU inference and write resumable raw predictions.  
**Export:** Copy compact manifests, raw text/JSON, logs and metric data to local disk/Drive or CPU-only Colab. Keep original restricted video out of public Git and unauthorized locations.  
**On CPU:** Parse, validate, calculate all metrics and plots, and draft model decision with exemplar error cases. Retain original FineBio reference labels and, if review establishes a mismatch, create a **separate versioned adjudicated-reference scorecard**; do not silently change labels or pick corrections based on which model wins.  
**In Git:** Commit evaluation code, configuration templates, schema, *nonrestricted* aggregated results, and decision notes. Do not commit source FineBio frames/videos or unreviewed model checkpoints.

**Gate completion:** (i) matched, valid data+frame hashes; (ii) default 50 scored A calls (or manifest-derived count) or documented capacity/compute stop; (iii) correct scorecard and raw outputs preserved; (iv) predeclared select/skip-B decision recorded; (v) one backbone chosen for SFT or a concrete technical blocker documented.

## 8. Broader VLM-first training and delivery roadmap

### P0. Infrastructure, ground-truth audit and evaluator (immediate)

- Verify accessible L4 CUDA/driver, persistent volumes, FineBio permissions and manifest, official splits, fps and annotation synchronization.
- Build versioned source->window preprocessing; preserve simultaneous actions and background; labels are evaluation-only at inference.
- Create prompts/parsers/metrics and a tiny CPU test suite before spending GPU cycles.
- **Exit:** One atomic, temporal and procedural sample pass input/output/schema and timestamp tests.

### P1. Qwen3-VL backbone selection (immediate, capped)

- Run Condition A exactly as Section 4, score offline per Section 5, apply decision gate Section 6.
- Run B **only** if the cost-quality ambiguity requires it.
- **Exit:** Selected Qwen3-VL-8B Instruct or Thinking checkpoint, reported FineBio task metrics, cost/latency profile, and raw outputs.

### P2. Single action-specialist FineBio LoRA/SFT (first training milestone)

- Build training examples from **all 161 train videos** once the converter is verified; a small training subset is allowed only for smoke tests and an early learning pilot, not the final model evaluation.
- Inputs: short RGB video windows with clear action/negative contexts; structured targets: **all** visible/scorable atomic verbs, hand and manipulated/affected object categories, unknown/partially observable options. Preserve overlapping/duplicate events and clip boundary metadata.
- Start with QLoRA and a frozen/partially frozen visual backbone if needed, gradient checkpointing, small trainable adapter, resumable checkpoints and seed+config tracking. Verify one forward/backward step and checkpoint restore **before** a long run.
- Do **not** train free-form reasoning traces that imply invisible movements merely because the GT label is positive. Thinking may reason at inference while final supervised targets remain strict labels.
- Held-out eval: same fixed selected diagnostic clips **plus broader official validation**, once the pipeline works. Treat small-subset changes as exploratory and avoid tuning against the same clips indefinitely.
- **First pilot exit:** stable train/resume; measurable held-out change in hand+verb F1 with negative-window error monitored; no parser/label leakage. A **+10 pp F1** improvement with no material false-positive regression is a useful target, **not a mandatory condition** for investigating scientifically meaningful smaller gains.
- **Scope cap:** if SFT fails, diagnose whether the problem is dataset construction, ontology mismatch, tiny/occluded motion, temporal context, or overprediction before swapping foundation models.

### P3. First offline SteMy deliverable (do not defer)

- Ingest one complete FineBio recording; sample overlapping windows at known times; run fine-tuned VLM; parse candidates.
- Deterministically reconcile duplicate cross-window events **without collapsing simultaneous left/right operations**. Preserve source window, original timestamps, raw predictions and disagreements.
- Produce: machine-readable operation timeline, approximate event intervals, optional observed step descriptions using current VLM with prompting, evidence links/time navigation, human-editable uncertainties and concise laboratory notes.
- Display provenance states like **model-predicted**, **uncertain**, **unobservable**, **protocol-expected-only**, and **human-confirmed**. Never call an unverified inferred liquid volume/assay success 'observed'.
- **Acceptance:** A selected complete recording can be processed video -> structured reviewable log with source-video citations and no manual pasting of model outputs. Include at least a small blinded human audit of factual actions.

### P4. Fine temporal grounding (next research improvement)

- **Option A, VLM-only initially:** train an independent **grounding LoRA** from the same chosen backbone using FineBio time annotations. Evaluate query-conditioned grounding and then **dense discovery** of multiple unknown, simultaneous operations as separate tasks.
- Use time-bin generation first for simple implementation; if boundaries remain weak, test a small **learned temporal head** on the VLM's own video features. A temporal head is a module of the VLM-centered architecture, not a compulsory separately trained conventional detector.
- Keep oracle-interval recognition distinct from discovery+localization; measure temporal mAP at tIoU 0.3-0.7 across full validation only once interfaces stabilize.
- **Exit:** End-to-end timestamp quality improves measurably beyond coarse window starts/ends, with FP/FN and overlapping-event behavior reported.

### P5. Procedural interpretation, additional evidence benchmarks, conditional verifier, and multi-role LoRA

- Build a procedure/step interpretation prompt using validated event history plus longer video context. Distinguish observed sequence from protocol template.
- **Expand evaluation beyond FineBio where the desired output is not annotated.** Add modest reviewer-adjudicated evidence/visibility labels; create a small protocol-deviation and supported/unsupported-claim benchmark only where ground truth is established; then consider independently sourced laboratory video datasets with explicit licenses, annotations and participant/procedure-separated partitions. Keep source-specific ontologies and dataset mappings explicit.
- If weak, train a dedicated **procedure LoRA** from the same base on step-labeled footage; report procedural order/edit and unsupported expected-step claims.
- Add **verification LoRA** only if candidate overprediction is a measured bottleneck and verifiable supervision exists. A verifier should reexamine evidence or stricter contrastive examples, not simply repeat the first answer.
- Use **VideoMind-inspired role switching**: independently trained adapters on one **identical base checkpoint**. Do not assume adapters from separate Instruct vs Thinking checkpoints are interchangeable.
- **Exit:** Consistent event timeline and procedure log with measured support/precision, not just fluent prose.

### P6. Conditional bigger GPU and distillation

- **GPU upgrade trigger:** (i) 8B selected and demonstrably better, (ii) actual training OOM at the intended shared video resolution/frame budget, (iii) unacceptable checkpointing/throughput overhead, or (iv) experimentally justified larger effective temporal context. Profile batch size, peak VRAM and step time first. More VRAM enables configurations; it does not by itself prove faster compute.
- Use an A100-class 40/80 GB or other suitable available instance **for bounded training runs**, after checking regional availability and VM-hours. Keep L4 for lightweight diagnostics; do not keep both running unnecessarily.
- **Later student distillation:** once a superior 8B teacher is validated, train a 4B student using FineBio **training-side** labels and carefully filtered teacher predictions. Evaluate student/teacher accuracy, false positives, and GPU-seconds per video. Do not distill unverified reasoning or use held-out test annotations in distillation.
- **Exit:** A measured accuracy/latency/storage gain warrants the extra student or GPU spend.

### P7. Optional traditional-CV modules (explicitly deferred, nonbinding)

These are **not** on the initial critical path; prior CV checkpoints are not required interfaces or mandatory architectural anchors.

| Observed bottleneck | Optional intervention | Controlled test before adoption |
| --- | --- | --- |
| VLM misses tiny or occluded equipment detail | High-res focused video crops; optionally YOLO/HOI-DETR object cues | Identical VLM/task data with vs without extra visual evidence |
| Wrong hand-to-object association | Hand-object detector, tracking or relation tokens | Correct association and action F1, including detector-error sensitivity |
| Missed subsecond movement | Higher temporal sampling, motion adapter, optical-flow features | Matched event recall and cost; avoid interpreting protocol priors as motion |
| Inaccurate event boundaries | Task-specific temporal CV head/ActionFormer/TriDet | Temporal mAP, event proposal recall, short-action and overlap behavior |
| Weak coarse step recognition | FACT/MS-TCN or simple learned step head | Comparable step F1/edit and total runtime |
| Later online/low-cost inference | Causal temporal model or distilled streaming student | Accuracy-delay-latency tradeoff on prefix-only inputs |

Any adoption requires a dated decision explaining the error, measured benefit, added model weight/storage/latency, and maintenance cost. It is valid for the final system to remain all-VLM.

## 9. Immediate sequence, budget priorities and scope locks

| Order | Near-term work | Stop/advance criterion |
| --- | --- | --- |
| **1** | Verify L4 and run frozen-model preflight for both 8B checkpoints | Same video policy runs without OOM or the same fallback is applied |
| **2** | Select five researcher-distinct validation videos, freeze task clips, prompts, labels/provenance and parser tests | No label leakage, documented selection policy and visual review |
| **3** | Run **Condition A**, export JSONL | Default 50 scored requests, or recorded compute cap |
| **4** | Analyze on CPU; compare quality and measured cost | Select a base and **skip B** unless meaningful Thinking benefit creates an unresolved cost tradeoff |
| **5, conditional** | 8-case, 512-token **Condition B** | Exactly 16 more calls, then stop |
| **6** | Train one action LoRA with one short pilot before scale-up | Held-out action metrics and real training memory/time |
| **7** | Build full video -> reviewable JSON timeline/log | End-to-end automated pipeline works, even with coarse timing |
| **8+** | Add temporal specialization, procedural LoRA, verification, or optional CV only in response to failures | Each added component earns its cost |

**Scheduling constraint:** With the course deliverable approaching, prioritize P0–P3 and an auditable comparison over building every optional stage. The actual training/presentation deadline should be checked against the current syllabus; do not infer a precise deadline from this document alone.

**Stop rule for the initial experiment:** Do **not** add new checkpoints, prompts, sample counts or budget variants after the frozen comparison unless correcting a documented infrastructure/evaluator defect. Select one trainable backbone and move to supervised learning.

## 10. Implementation organization (proposed, not a claim of existing files)

~~~text
docs/
  PROJECT_SCOPE_AND_ROADMAP.md                 # current-plan pointer
  decisions/
    README.md                                  # current and historical index
    2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md
experiments/
  qwen3vl_selection_20261126/        # implemented, standalone and CPU-tested, GPU preflight pending
configs/
  selection_qwen3vl_8b.yaml
  finebio_sft_atomic.yaml
src/labcv/
  datasets/finebio_manifest.py
  datasets/video_windows.py
  vlm/qwen_runner.py
  vlm/train_lora.py
  formats/observations.py
  evaluation/score_atomic.py
  evaluation/score_temporal.py
  evaluation/score_procedure.py
  evaluation/score_runtime.py
  protocol/reconstruct_log.py
scripts/
  freeze_selection_manifest.py
  run_model_selection.py
  export_selection_artifacts.py
  score_selection_cpu.py
  train_action_lora.py
  reconstruct_video_log.py
tests/
  test_split_leakage.py
  test_temporal_alignment.py
  test_prediction_parser.py
  test_multievent_matching.py
~~~

**Recommended machine artifacts:** GPU VM writes resumable prediction JSONL/checkpoints to persistent storage; exports compact prediction data to local/Drive for CPU analysis; Git contains only code, docs, configs and license-safe summaries.

## 11. Failure criteria and safeguards

| Risk | Safeguard |
| --- | --- |
| One model sees better frames or more relevant context | Hash identical decoded inputs, timestamp schedules, prompts and visual budgets |
| Thinking response truncated by short output limit | Condition A permits sufficient completion; record and handle truncation separately |
| Overcounted positives / ignored ambiguity | Strict parser, multi-event matching; never classify 'no/uncertain' as no |
| Data/model selection leakage | Official participant-disjoint splits; one validation video per researcher; frozen input manifest; reference labels in separate file; held-out test never used for selection |
| Inflated significance from tiny selection sample | Descriptive paired analysis and qualitative error audit; no definitive broad statistical claims |
| Missing/overlapping operations | Multi-event, hand-specific output; no one-class-per-frame enforcement |
| Protocol expectations masquerade as observations | Keep observed, inferred, unobservable and expected-only distinct |
| Benchmark improvements are formatting-only | Compare F1/FPs, temporal evidence and visual counterfactuals, not JSON validity alone |
| OOM or changing frame policy | Uniform preflight adjustment and budget cap; no asymmetric model advantages |
| Excessive GPU usage | One loaded checkpoint, resumable records, explicit VM stopping and CPU scoring |
| Old CV results become de facto architecture constraints | Treat as historical references, not compulsory modules |
| Teacher hallucinations contaminate student | Distill only after teacher validation, with GT and confidence/evidence filtering |
| License/privacy breach | Don't publish or redistribute restricted FineBio media or unreviewed checkpoints |

## 12. Sources and rationale (primary research, official releases)

- **[R1]** Yagi et al., *FineBio: A Fine-Grained Video Dataset of Biological Experiments with Hierarchical Annotation*, IJCV 2025. https://doi.org/10.1007/s11263-025-02523-2
- **[R2]** AIST, FineBio official repository, release, annotation taxonomy and evaluation code. https://github.com/aistairc/FineBio
- **[R3]** LabOS-VLM-7B official adapter/model card. https://huggingface.co/cong-lab/labos-vlm-7b
- **[R4]** *Qwen3-VL Technical Report* (2025, arXiv:2511.21631). https://arxiv.org/abs/2511.21631
- **[R5]** *VideoMind: A Chain-of-LoRA Agent for Temporal-Grounded Video Reasoning* (ICLR 2026). https://arxiv.org/abs/2503.13444 and https://github.com/yeliudev/VideoMind
- **[R6]** *LLaVAction* fine-grained action-understanding research and code (ICLR 2026). https://github.com/AdaptiveMotorControlLab/LLaVAction
- **[R7]** *Grounded-VideoLLM* temporal grounding and progressive training (EMNLP 2025). https://aclanthology.org/2025.findings-emnlp.50/
- **[R8]** Qwen3-VL-8B-Instruct official model and usage settings. https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- **[R9]** Qwen3-VL-8B-Thinking official model and usage settings. https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking
- **[R10]** Qwen3-VL official implementation. https://github.com/QwenLM/Qwen3-VL

**Interpretation boundary:** Published benchmark improvements motivate architectures; they do not establish FineBio gains until our own controlled validation and eventual test experiments. **FineBio scores are proxy evidence for selected annotated tasks, not the objective function for all of SteMy.** All selection thresholds and clip budgets in this document are operational choices, not externally validated scientific cutoffs.
