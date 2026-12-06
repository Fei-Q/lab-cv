> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This historical decision is no longer an active implementation authority; its research analysis and past experiments remain preserved. The governing near-term implementation plan is **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Prior statements of ACTIVE/CURRENT status below are historical.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md). Original status labels below are retained as historical context.

---

# [SUPERSEDED] Lab-CV: Expanded Qwen3-VL pilot evaluation and evidence audit

**Decision date:** 2026-11-26  
**Status:** SUPERSEDED FOR CURRENT EXECUTION ON 2026-11-27. The original contemporaneous plan/status is preserved below for historical reproducibility.  
**Owner:** COMS 4991-10 Lab-CV / SteMy project  
> **2026-11-27 supersession notice:** This document governed the earlier expanded Qwen prompt/evaluation pilot, which was subsequently run/partially run and documented in the [November 27 pilot findings](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md). The [new active streaming-compatible offline video-to-log decision](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md) governs current development priorities. The evidence rules, annotation cautions, and broader scientific scope in this historical document remain valid. Statements below saying GPU inference had not occurred describe the original **pre-run** state and should not be read as current run status.

**Supersedes for immediate pilot decisions:** [Earlier 2026-11-26 five-recording VLM selection roadmap](2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md). The earlier roadmap and completed run are historical evidence, not directions to repeat the 25-case screen. Broader VLM-first research goals below remain intact.  
**Scope of this record:** Authoritative *next pilot* design and decision ledger. Implementation-specific parameters still marked pending require sign-off before scored inference.

> **Implementation status update (2026-11-26, after approved sample selection):** The user has approved the provisional 45-case sample. The new [Qwen3-VL pilot v2 scripts, prompts, label-free manifest, and evaluation contract](../../../experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/README.md) are committed and pass 12 CPU unit tests and a real-video 24-frame staging smoke test. Reference answers are stored privately, not in GitHub. The previous 45-clip review ZIP was not available in this session; the 45 IDs/timestamps and original reference counts were independently reconstructed from source annotations, but the original ZIP is still required to confirm exact staged bytes. GPU preflight and scored inference have **not** been run or authorized. This note records operational progress, not a change to the broader research scope.

## 1. Scientific objective and boundaries

SteMy aims to reconstruct **what actually happened** in laboratory video: scene and object comprehension, fine-grained hand/object operations, relations and state changes, temporal ordering/localization, procedural-step understanding, uncertainty, evidence verification, and an execution log linked to source video. Long-term extensions include protocol-deviation detection and cross-laboratory generalization. The near-term deliverable is an offline, evidence-grounded video-to-execution-log system evaluated defensibly.

**FineBio is an initial dataset, not the task specification or the complete ground truth of visually observable activity.** Evaluate real understanding, not merely exact taxonomy labels or JSON compliance. A VLM-first approach is the current preference; a shared Qwen backbone with task-specific LoRAs is possible later, not an up-front architectural dependency. Conventional detection, tracking, flow, specialist temporal models and other CV methods remain optional.

**Pilot research question:** Holding the input video fixed, do explicit natural-language observations or timestamped entity-relation graphs improve frozen Qwen3-VL atomic-action extraction over direct prediction, and does a genuine supervised video demonstration further improve each representation? Diagnose which failures arise from visual perception, event granularity, label mapping, unsupported claims, representation, schema compliance or generation.

This pilot is **not** a comprehensive evaluation of scene comprehension, temporal grounding, procedural reasoning or full-video execution logs. Those remain required evaluation components of the broader research program, with distinct test designs and task-specific demonstrations.

## 2. What the completed November 26 screen established, and did not

Historical run: 25 FineBio validation cases per model from five recordings, comprising 15 atomic (3 s, 8 FPS), five grounding (8 s, 4 FPS), and five procedural (24 s, 2 FPS) cases. Inputs were closed-vocabulary, schema-guided zero-shot (a text JSON example, **not** a paired video-and-answer demonstration). Both 8B checkpoints used four-bit GPU inference. Atomic hand+verb micro-F1: Instruct approximately **0.261**, Thinking approximately **0.273**; Thinking was approximately **6x slower**. Instruct had 21/25 valid outputs, Thinking 24/25. Original maximum generation ceilings differed (768 and 4096). Grounding and procedural exact metrics were poor.

**Interpretation:** A small, label-specific structured extraction screen, not proof of deficient general scene understanding or Thinking's superiority. The screening cannot isolate recognition from prompt ambiguity, format compliance, reference incompleteness, visual recoverability, input sampling, or decoding configuration. The original five annotation-negative atomic windows were not confirmed visually action-free; some procedures overlapped clip boundaries with only small event fractions visible. Retain raw predictions, manifests, hashes, prompts and original scores. Do not relabel this run as the new pilot or automatically carry forward its restrictive task contract.

Previous artifacts: [Qwen selection scripts](../../../experiments/qwen3vl_comparisons/qwen3vl_selection_20261126/README.md), original Columbia Drive FineBio_VLM_Benchmarks/qwen3vl_selection/ archive and CPU evaluation reports.

## 3. Approved pilot phases, and what is authorized now

**Approved now:** annotation inventory; candidate selection; CPU-level source video/frame inspection; evidence auditing; selection report; identification and human-review preparation of demonstration candidates from the training split; documentation of unresolved cases. The assistant/agent should do most screening; user audits the narrowed shortlist and evidence report.

**Not yet authorized:** scored GPU model inference, new LoRA training, full graph-pipeline implementation, changing the broader architecture, or expanding to other datasets. The user specifically approved *Instruct-first schema-guided zero-shot* as the first inference stage once the case set, graph contract, prompts, scoring and generation parameters are reviewed/frozen. It is a planned gate, not permission to launch before preparation/sign-off.

Operational sequence:
1. Inventory all available **30 FineBio validation MP4s and corresponding annotations**; record participant, protocol, event counts/durations, overlap, object roles and annotation provenance.
2. Mine an approximate **100-150 candidate atomic clips** using annotation guidance and deterministic sampling/selection rules, balancing representativeness and informative challenges. This number is a flexible candidate-pool target, not an established optimal size.
3. Examine candidate source-video motion and temporal context, not only static contact sheets; compare also the **exact preprocessed frames** that Qwen would receive. Review observable action evidence, boundaries, annotation completeness, and negatives.
4. Shortlist approximately **40-50 atomic evaluation clips**, with case IDs, strata, inclusion/exclusion/uncertainty rationale and visual evidence previews. User audits shortlist and questionable cases before final freezing.
5. In parallel, search **FineBio training recordings** for correctly labeled, clearly visible demonstrations. Training examples and validation evaluation cases must never cross splits.
6. After user acceptance, freeze versioned selection, evidence rubric, prompts and run settings. Conduct a small technical preflight on predetermined cases, inspect output completeness and cost, then seek authorization for the first **three Instruct zero-shot conditions** on the frozen sample.
7. Prepare one-shot demonstrations during/around zero-shot inference as approved, but do not mix their prompts or outputs into zero-shot conditions. One-shot and Thinking stages remain separate decisions after reviewing results.

### Verified dataset constraint

The accessible validation folder contains **30 MP4s from five participant IDs** (P05, P09, P15, P24, P32), spanning seven protocol IDs. **Five validation participants are acceptable for this pilot**, as explicitly agreed. Seek diversity across more *recordings and protocols*, not a fictitious 10-15 participants. Repeated clips within a recording or participant are dependent; report per-recording/per-participant variation and cluster-aware uncertainty where feasible. Small sample confidence intervals remain broad.

## 4. Case selection and human-evidence adjudication

Do **not** merely reuse all original 15 examples or the former fixed five-video selection, and do not manually watch every minute of all 30 recordings as the only selection method. Use a hybrid automated **annotation mining -> proposed windows -> video/frames audit -> reviewed sample** workflow.

**Coverage attributes** (record each rather than hard-code arbitrary quotas):
- All ten FineBio atomic verbs when sufficiently observable; common versus rare classes; plausible near-confusions such as press/release, put/take, insert/detach.
- Object/tool/container classes and manipulated/affected roles; left/right hand visibility, object identity and subtype distinguishability.
- Isolated actions, repeated actions, overlapping hand actions, concurrent hand-object interactions and multi-action sequences.
- Short (<0.3 s) events, longer events, boundary-crossing events, occlusion/blur, different visual conditions and protocols.
- Clearly observed positives, genuine **visually verified negatives**, and separately tracked ambiguous/annotation-incomplete cases.

**Two analysis strata:** (a) broad-coverage sample intended to reflect varied real activity and (b) targeted challenge subset enriched for rare/difficult cases. Record stratum membership and selection probabilities if a distribution-level estimate is attempted. Do not treat an intentionally balanced/challenge-enriched overall score as a natural-frequency estimate. Initial 30-35 positives / 10-15 negatives was *illustrative*, not a mandated quota. Approximately 40-50 accepted clips is a development pilot target, not a statistical power guarantee.

**Evidence eligibility rules:** Verify actual video content and the input frames. A FineBio event label is not sufficient evidence that a discriminative motion is visible in the sampled clip; absence of annotation is not proof of inaction. Record: observed/clear, observable but ambiguous label, partly visible, occluded/unrecoverable, annotation gap or contradiction, verified target absent. Preserve boundary-crossing and partially visible events as separate diagnoses. Exclude unscoreable cases from strict primary scores or explicitly mark uncertain, **without hiding their frequency**; keep an ambiguity/challenge report for uncertainty behavior. Do not equate vague motion with proof of a specific action.

**Bias safeguards:** select on source annotation properties and human/agent evidence review, *not* prior model success; no cherry-picking or revising references to favor a checkpoint. The original 15 cases have already been inspected and thus cannot be regarded as independently selected blind cases; log any reuse and reason. Preserve original FineBio labels and create separately versioned reviewed annotations, including reviewer notes and image/video evidence; keep both official and reviewed scores. Record who/what screened each example, decisions and unresolved cases. User need only audit the shortlist and important ambiguous examples.

**Artifact contract:** candidate-pool inventory, selected manifest, rejected/ambiguous inventory and reasons, source recording/participant/protocol/clip offsets, original event timestamps (and partial flags), input frame list/FPS/resolution, hashes, annotation version, visual contact sheets/playable private previews, selection policy and seed, per-case evidence decisions and a summary of coverage. Store restricted media privately in Drive, **not in Git**. Freeze manifests before scored inference and never overwrite original data or earlier run artifacts.

## 5. Approved prompting and representation conditions

A = **Direct extraction:** video -> final atomic-event structured output.  
B = **Description-first:** video -> explicit chronological *observable* natural-language observations -> final atomic-event structured output, in **one model call**.  
C = **Graph-first:** video -> timestamped observable entity-relation edges / state changes -> final atomic-event structured output, in **one model call**. No mandatory prose-then-graph extra stage in the first comparison; this isolates graph-first against B more clearly.

For each approach:
- **0 = schema-guided zero-shot:** clear task semantics, event granularity, output fields, allowed values or openness where specified, empty/uncertain behavior, **format illustration but no paired labeled video**.
- **1 = genuine one-shot:** the same contract plus one independently reviewed **training-split video and a correct worked response** in the same output format. The atomic demonstration video and reference final events should be identical across A1, B1, C1; B1 additionally shows reviewed visual observations, C1 reviewed timestamped relational representation.
- Thus approved six planned conditions: **A0, B0, C0, A1, B1, C1**. Initially run **A0/B0/C0 on Instruct only** after preflight. Develop demos in parallel. Review zero-shot findings before authorizing one-shot/Thinking stages. Do not mistake a syntax-only example for genuine one-shot.

All variants use the **same final structured atomic-action output contract**, so final predictions can be compared. The existing JSON schema is the historical direct baseline, **not automatically the best final ontology or scoring system**. The finalized schema must be reviewed before execution and should not make unsupported specificity compulsory. Evaluate semantic correctness independently of format validity; save raw text even when the structured parser fails.

**Single-call intermediate visibility:** require OBSERVATIONS or RELATIONS **before** FINAL EVENTS in the generated response. Preserve full raw generated text, original order, parsed intermediate and final outputs, and optional streamed prefixes. Earlier generated tokens cannot be rewritten by later tokens, but their order **does not prove the intermediate is a faithful causal reasoning trace**. Preserve available native Qwen Thinking traces separately when a Thinking run is later authorized; Instruct need not expose such a trace. Do not score the model's private/free-form reasoning as ground truth for visual observations.

### Graph principles approved, exact schema deferred until selected example clips

A sparse temporal hand/object/target relation graph is preferred over a huge generic scene graph. Each edge should carry a source entity, relation, target entity (or measurable attribute/state), approximate timestamp or interval/frame index, stable entity IDs where observable, and uncertainty/evidence if appropriate. Multiple edges may overlap; preserve persistence and transitions. Allow physical states such as hand **holds** pipette and pipette tip **inside** tube, plus observable motions such as plunger **moves down/up**. Interpret these as evidence supporting later verb/actor/manipulated/affected action tuples; do not merely pre-encode the final answer as graph labels.

**Critique of possible predicates:** hand **release** is ambiguous between releasing the pipette versus releasing its plunger; disambiguate affected part. A graph edge claiming a pipette **dispenses solution** may be unsupported when only plunger motion is visible; distinguish visible motion from inferred liquid transfer. Open/semi-open relational predicates may be appropriate; avoid forcing all graph edges into FineBio's ten verbs. The initial ontology is provisional and may evolve for real deployment. Define conventions and an exemplar **after reviewing actual clips**, then freeze *this pilot version* before inference.

## 6. Genuine demonstrations: separate training pool, task-specific scope

While reviewing validation candidates, simultaneously mine **training-split** demonstration candidates; never reuse validation/test as demonstrations. A good atomic exemplar is a short clearly visible clip (nominally 3 s, same preprocessing as evaluation) with 2-3 distinct operations or transitions, meaningful manipulated/affected roles, consistent labels and an example of appropriate uncertainty/abstention where feasible. Do not overstuff the demonstration with every verb. Human-review source video and exact input frames, correct timestamp alignment and output specificity.

A1: demonstration video + correct final action JSON.  
B1: same video + independently reviewed chronological description + identical final JSON.  
C1: same video + independently reviewed timestamped graph with stable IDs and relations + identical final JSON.

Select **different task-specific demonstration clips** for atomic recognition, temporal grounding, procedural understanding, and general scene comprehension when those tasks are evaluated. Their durations/FPS and worked-response scope may differ: shorter atomic segments, queried grounding, longer step-transition excerpts, context-rich scene descriptions. One demonstration clip does **not** have to teach every task; a shared source recording is permissible only if split and evidence constraints hold.

A **second complementary training demonstration** (two-shot) is optional **after one-shot gives evidence of benefit or example sensitivity**, not automatically part of the first scored grid. More video demonstrations add many visual tokens; verify actual token/VRAM cost. Retain zero-shot and one-shot conditions to isolate the effect of demonstrations. Potential demonstration-selection bias can be studied later with multiple candidate exemplars and sensitivity analysis.

Event granularity must be defined before inference: what constitutes one operation; splitting repeated press/release cycles; one-to-one event matching; overlapping actions; what to do when verb, hand or object is unidentifiable; whether a partial event can be predicted; acceptable exact and hierarchical labels. Use consistent rules across reference, demo and evaluation. Do not silently infer a procedure from the likely laboratory workflow.

## 7. Pilot evaluation requirements: beyond single F1

Evaluate at least:
1. **General scene comprehension** in a separate open-ended assessment: factual objects, activities, relations, ordering, omissions, unsupported claims and uncertainty. Include this in the broader evaluation program; it is **not** reducible to the atomic six-condition F1.
2. **Atomic exact labels:** one-to-one matching, precision/recall/F1 on complete outputs, hand, verb, manipulated and affected roles, with per-verb/recording breakdowns. Preserve original official FineBio score separately.
3. **Partial/hierarchical correctness:** generic hand vs identified side, pipette vs colored/specific subtype, coarse manipulation vs specific action; explicitly define partial-credit rules before observing comparative scores. Do not give full credit for vaguely plausible but unsupported claims.
4. **Intermediate evidence correctness:** separate human/agent evidence review of descriptions and graph edges versus sampled/video source; identify perception errors vs category mapping errors; score entity identities, relations, state changes, approximate temporal order and confidence.
5. **Unsupported events and omissions:** review apparently negative windows, repetition, unannotated true actions, annotation gaps, missing events, contradiction and uncertainty; distinguish *unknown/unobservable* from *absent*.
6. **Temporal consistency and procedures:** initial graph pilot examines relative order and overlap, but full temporal grounding and procedural interpretation require **separate dedicated studies**. Preserve possible future event-to-step and evidence-link analyses.
7. **Schema reliability and resource use:** parser validity separate from semantic accuracy; incomplete/truncated output, generated/input tokens, elapsed time, peak GPU memory, checkpoint/config/prompt hashes and costs.

For a ~40-50 development sample, emphasize paired *case-level* differences, uncertainty from repeated recordings/participants and qualitative error taxonomy; no confident generalization, backbone ranking or statistically powered claims from this pilot alone. Maintain training/validation/test separation and unmodified held-out test set.

## 8. Frozen video and generation contracts: approved defaults vs still pending

**Provisional initial atomic visual input:** same 3-second, 8-FPS, 448-pixel-high frame extraction across A/B/C and demonstration examples. This is a controlled exploratory baseline, **not evidence of sufficient temporal resolution** for 0.13-0.23 s operations. Existing grounding 8 s/4 FPS and procedure 24 s/2 FPS are historical exploratory defaults; adapt separately in future task-specific protocols when justified. Consider higher FPS, zoom/crop, adaptive/keyframe resampling and specialist motion methods later based on observed failures, not silently in the first representation study.

**Pending pre-inference specification:** exact model checkpoint/revision and 4-bit runtime; processor/video timestamps and spatial pixel budget; same sampling/decoding parameters/seed across A/B/C within a model; prompt texts; demonstration examples; output schema and graph predicate semantics; max_new_tokens sized for intermediates; stopping and truncation/error handling; GPU budget; report version and independent validation rules. The previous Instruct/Thinking unequal ceilings are confounded; do not repeat an uncontrolled comparison. Record all settings and measure actual input frames/tokens and latency. Keep preflight and scored outputs separate.

**Resource accounting:** at 45 clips, first Instruct zero-shot 3 approaches = **135** calls; Instruct zero+one-shot 6 conditions = **270**; full two-model six-condition grid = **540** (plus technical preflights, retries and separate scene tasks). These are call counts, **not** measured GPU-hours; intermediate responses may be longer. First use inexpensive deterministic technical preflight on fixed cases to inspect formatting, timing and cost. Instruct first because it was ~6x faster in the historical run. Review results before deciding whether Thinking is worthwhile; it is **not mandatory** to run both models through every experimental cell. Do not infer Thinking's potential performance from Instruct without testing it.

## 9. Decision ledger: accepted, rejected and deferred

### Accepted / current
- Broad understanding of scientific goal, with FineBio only an initial evidence source and exact labels only one metric.
- Expanded, independently visually screened **40-50 atomic** pilot clips, from **30 available validation recordings / five participants**; targeted candidate pool ~100-150; assistant/agent screens most candidates and user audits shortlist.
- Genuine training-only demonstrations; separate clips/lengths/outputs for different tasks; one atomic training exemplar shared across A1/B1/C1.
- Three output representations (A/B/C), two approved prompting levels (0/1), **single-call** explicit intermediate sections, preservation of raw outputs and available Thinking traces.
- **Instruct-first and zero-shot-first** staging, with demonstrations prepared in parallel.
- Sparse timestamped relation graph with precise parts/relations, overlapping state changes and uncertainty; specific pilot ontology to be fixed **after** observing suitable candidate clips.
- Hierarchical semantic + evidence review in addition to exact F1, schema validity and resource measurements.
- Research scope and implementation choices require prior transparent discussion; no automatic experiments.

### Rejected for this pilot, with rationale
- Treating 12 or the original 15 atomic clips as sufficient for comparative accuracy or a backbone decision: too few positives/recordings and unstable category rates.
- Treating annotation-negative windows as guaranteed visually action-free, or every annotation as recoverable.
- Choosing evaluation examples based on Qwen's prior wins/losses, silently changing references, or treating five validation participants as 10-15 independent participants.
- Relying on exact closed-vocabulary FineBio JSON matching as the sole measure of comprehension.
- Assuming graph notation must replace JSON serialization: graph is a semantic representation and can itself be encoded as JSON.
- Assuming a timestamped graph automatically improves extraction, or an intermediate explanation necessarily reflects the model's internal causal reasoning.
- Automatically running the full **540-call** dual-model grid, rerunning old Condition B, or initiating fine-tuning before reviewing diagnostic evidence.

### Deferred / tabled, not rejected
- Two-shot or more demonstrations; demonstration selection and robustness sensitivity tests.
- Multi-call locked observation -> graph -> classification pipeline (e.g., the full TAG design), graph-only vs narrative-only or token-matched ablations; a single-call first pass is cheaper but less causal.
- Broad open-ended scene evaluation at more contextual lengths; dedicated grounding and procedure evaluations with their own references and demonstrations.
- Higher/variable FPS, additional resolution, crop/zoom, adaptive frame/keyframe selection, source frame reinspection, optical flow, tracking and other optional CV tools.
- Open-world / semi-open graph ontology evolution, graph-based execution logs and long-range temporal action/state graphs.
- Task-specific LoRA fine-tuning, multi-adapter shared backbone, protocol verification/deviation detection, cross-lab datasets and final held-out tests.
- Full Thinking evaluation; run selectively if Instruct's quality/cost tradeoff or task-specific gaps warrant it.

## 10. Reporting and authorization checkpoints

**Gate S (now):** complete independent candidate screening and training-demonstration search, deliver a reviewable audit: source IDs/intervals, visual previews, label visibility, coverage matrix, inclusion/rejection reasons, uncertainty, original versus reviewed reference versions and reproducibility metadata.

**Gate D:** user audits shortlisted validation cases, independently checks demonstration candidates and agrees on event granularity, graph schema, exact output/prompt contracts and evaluation rubric. Freeze hashes and manifests.

**Gate Z:** agree on Instruct zero-shot preflight and GPU budget; inspect failures; authorize **A0/B0/C0** scored run only after successful technical preflight.

**Gate O:** review zero-shot results; authorize genuine one-shot A1/B1/C1 if appropriate, with demonstrations already prepared. Decide whether to add a second shot.

**Gate M:** review evidence, cost and broader task needs before considering Thinking, fine-tuning or architectural modifications.

All new output versions preserve previous artifacts. Do not imply planned selection, examples, model runs or new scores are already completed. Keep raw data and labeled evidence private, machine-readable metadata/versioned decisions reproducible, and the user informed before consequential action.
