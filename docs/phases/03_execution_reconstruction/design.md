# LabCV / SteMy: Phase III training and execution plan

> **Navigation note (2026-12-06):** Historical design or setup record; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-05_LabCV_Phase_III_Training_and_Execution_Plan.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-05_LabCV_Phase_III_Training_and_Execution_Plan.md). Original status labels below are retained as historical context.

**Date:** December 5, 2026 (America/New_York)  
**Project:** COMS 4991-10, Deep Learning for Computer Vision  
**Status:** Agreed research direction; proposed implementation specification. Training, dataset generation, infrastructure changes and GPU expenditure have not been initiated or authorized by this document.  
**Deadline:** Complete the minimal working system and report within one week, approximately December 12, 2026.  
**Working name:** Phase III, protocol-conditioned execution reconstruction and documentation (P3). A new versioned run, not a continuation of M1 or any Phase II adapter.

## 0. Executive decision

The central task is to track and document the actual execution of a known laboratory protocol from video, imperfect computer vision predictions and the expected SOP. The system should identify which procedural steps occurred, their approximate start and end times, their order and multiplicity, the objects involved, what was done, and any observable results. It should optionally flag unresolved or suspicious observations.

Use the existing domain-specific specialists as sources of evidence. Use Qwen3-VL-4B-Instruct for procedural interpretation, evidence reconciliation and execution documentation, rather than training it to replace the specialists. Use **one unified training task and at most one newly trained LoRA**. First establish a frozen-model baseline, then fine-tune only if it is necessary and the supervision is ready.

The agreed inference strategy is:

1. Organize recording-wide specialist predictions by timestamp and temporal overlap, without deciding the actual procedural sequence.
2. Let frozen Qwen reason over the compact evidence timeline and expected SOP in text, propose a provisional sequence, and flag regions requiring inspection.
3. Prioritize local visual inspection of uncertain or conflicting regions. Revise the provisional sequence where evidence warrants it.
4. Document remaining step groups using sparse, relevant visual evidence. Reuse records and footage already inspected when sufficient.
5. Assemble a chronological, source-linked execution log. Compare it with the expected procedure separately; retain uncertainties and unexplained gaps.

No mandatory full-recording VLM visual pass, independent perception fine-tuning, additional task-specific adapters, synthetic-error curriculum, or learned retrieval policy. The goal is a functional offline system, not exhaustive investigation of every unresolved Phase II failure.

### 0.1 Decisions and boundaries

| Decision | Status |
|---|---|
| Single protocol-conditioned execution documentation task; retire A–F as Phase III training targets | Agreed |
| Existing DETR, ActionFormer and MS-TCN++ + SOP + selectively sampled video | Agreed |
| Timestamp sorting and overlap grouping in software; semantic sequence inference in Qwen | Agreed |
| Text-only provisional planning; suspicious regions first; routine step-group documentation afterward | Agreed direction |
| One shared visual interpretation adapter, if fine-tuning is needed | Agreed direction |
| Normal execution first, naturally imperfect specialist evidence, no required synthetic corruption | Agreed |
| Involved objects rather than separate manipulated/affected roles in final log | Agreed |
| Step identity, timing, execution description, involved objects, observable result, optional flags | Agreed |
| Approximately 150 training examples, one initial epoch and optional second | Proposed; subject to feasibility and budget confirmation |
| Exact sample IDs, thresholds, prompt/schema version, sampling/processing settings, success gates and GPU budget | Proposed below; confirm before launch |
| Edited-video deviations and broader scientific validation | Later extension; not a prerequisite for initial training |

This document supersedes the implementation direction of the post-M1 handoff and earlier Phase II-B proposals. It does not invalidate historical results or remove the longer-term research objective of fine-grained video understanding, uncertainty-aware procedural verification and generalization to new laboratories.

## 1. Scientific question and scope

**Primary question:** Can a protocol-aware VLM integrate imperfect specialist predictions with selectively retrieved visual evidence to produce an accurate, interpretable and traceable record of a laboratory experiment, beyond what the specialist predictions alone provide?

The expected SOP defines the intended procedure. The execution log represents what the evidence supports as having occurred. Their agreement is an empirical result, not a requirement imposed on the model.

The minimal deliverable is an offline pipeline that consumes a complete recording, its expected protocol and model-generated specialist evidence, and produces an execution log with recording-relative timestamps. It should work on normally executed experiments without access to ground-truth execution annotations at inference. Cached specialist predictions are acceptable for the initial demonstration, provided their provenance is documented and the system accepts freshly generated predictions of the same contract. If only cached data are exercised, call it a cache-backed video-to-log demonstration, not a fully validated fresh-video pipeline.

The system is not intended to establish independently learned object detection, atomic action detection, exact frame-level boundaries, chemical success, reagent identity, transferred volume, correct incubation parameters or safety compliance. It does not need to outperform MS-TCN++ on ordinary step segmentation. A useful system may retain specialist boundaries while adding accurate contextual descriptions, involved objects and uncertainty information, or correct a subset of specialist errors without introducing new ones.

### 1.1 What success does and does not imply

- Normal-execution reconstruction is necessary for usefulness, but it cannot establish reliable deviation detection or independent visual grounding by itself.
- Evidence-grounded descriptions are useful even when the timing originates from a specialist; provenance should distinguish inherited timing from revised timing.
- Agreement with annotations measures reference agreement, not universal visual truth. An unannotated operation may still have occurred; an annotated operation may be occluded or absent from sampled frames.
- Model agreement is not independent verification. Qwen receives the specialist outputs and may reproduce them. The final report must describe this dependence.
- FineBio contains mock biological experiments [R1]. Successful reconstruction does not establish correct biochemical execution or generalization to a real laboratory.

## 2. Evidence from completed experiments

### 2.1 Historical context

The November frozen 8B Instruct/Thinking study was exploratory (25 cases per model from five recordings). Hand-plus-verb F1 was approximately 26.1% versus 27.3%, with Thinking approximately six times slower. It did not constitute a controlled comparison with the later 4B system.

The v2.10 M1 experiment used Qwen3-VL-4B-Instruct with a single shared adapter, video, specialist predictions and SOP. Training used 425 annotation-grounded examples from an initial pool of 500. Candidate verification examples were excluded from supervised training because their assessment labels had not been adequately validated. M1 completed three epochs and 162 updates. The historical composite was 0.6193, 0.6185 and 0.5675 at epochs 1–3. The decline reflected dense generation degeneration rather than increasing training loss [P1, P2].

| Historical validation metric | B0 specialists | B2 frozen Qwen + evidence | M1 epoch 1 |
|---|---:|---:|---:|
| Object box F1@0.5 | 61.7% | 48.0% | 9.3% |
| Dense timed verb F1@0.5 | 41.0% | 2.9% | 56.3% |
| Dense timed verb + both object roles F1@0.5 | 38.0% | 1.8% | 48.6% |
| Dense timed complete action F1@0.5, including hand | N/A | 0.8% | 43.0% |
| Local procedural F1@0.5 | 91.1% | 0.9% | 88.9% |
| F procedural F1@0.5 | 92.4% | 31.7% | 92.8% |

These are the original task-specific metrics, not results on the new Phase III task. Unsupported fields are N/A. Poor generation validity confounds the frozen-model scores. M1's F predictions aligned with 97/97 supplied specialist steps at epoch 1; high F scores therefore do not isolate additional procedural understanding. In particular, the old F target was primarily step segmentation, not execution documentation [P1].

Phase I examined frozen checkpoints, evidence removal, descriptions and compact output. Its small matched panels showed that direct transfer of an existing evidence-trained adapter to visual-only or compact-output prompts could substantially degrade structured reconstruction. For example, on the eight-case visual-condition panel (three dense-action cases), M1-E1's historical full-evidence dense timed complete-action F1 was 33.3%, versus 1.1% for the new visual-only condition. The four dense cases used for compact-format testing likewise showed little recovered timed accuracy with the new format. These comparisons include prompt/format distribution shift and were not independent tests of visual ability. The description-review material was not a visually adjudicated benchmark [P3].

### 2.2 Phase II visual-only pilots

| Pilot | Training examples / epochs | Selected epoch | Selected results versus matched M0 |
|---|---|---:|---|
| Action | 105 / 3 | 3 | Dense verb F1 23.9% → 54.0%; untimed complete action 4.4% → 21.7%; timed complete action@0.5 0% → 3.5%. Focused complete action 5.0% → 12.9%. |
| Object | 50 / 3 | 1 | Class presence 54.1% → 12.1%; class-instance 27.7% → 2.1%; class+box@0.5 7.5% → 1.3%. Every trained response reached the generation cap. |
| Temporal | 75 / 3 | 2 | Interval F1@0.5 1.9% → 26.1%; normal termination 6/10 → 10/10. Nine of ten selected predictions share exactly the same interval. |

All three runs are complete and their selected checkpoints and reports preserved [P4–P6]. Key diagnostics from raw responses:

- Action: 445/451 successive predicted pairs had exactly adjoining intervals; cross-hand overlaps appeared in only 1/24 predictions versus 22/24 reference windows. Focused recognition consistently emitted one action despite multiple annotated actions in nine of ten validation windows. Higher untimed F1 alone does not demonstrate grounded execution tracking.
- Object: the selected adapter repeatedly generated a few classes and coordinates. Some first-record boxes were accurate despite incorrect class labels, indicating partial localization information. This does not justify deploying the dense object adapter.
- Temporal: the selected adapter predicted [2.55, 3.55] seconds for nine of ten cases. A constant interval derived solely from training medians achieved F1@0.3 of 43.5% versus 26.1% for the adapter, and miss-inclusive mean tIoU of 24.8% versus 20.8%. The adapter had one additional match at tIoU ≥ 0.5. Annotation-centered windows and single-occurrence prevalence created a plausible shortcut.
- Compact named JSON reduced target token counts by 32.1% for action, 39.8% for object and 32.3% for temporal relative to the corresponding original target projections. This is a measured serialization saving, not a controlled causal performance improvement.

These small development-set results do not establish the limits of VLMs generally. The experiments do establish that our current independent perception adapters are not sufficiently reliable for the final system, and that continuing unchanged training is a poor allocation of the remaining compute. The decision to complete all three pilots consumed time that could have been devoted to integration; Phase III therefore uses explicit stop gates rather than a fixed multi-epoch commitment.

### 2.3 Consequence for architecture

The earlier emphasis on independent visual understanding was a research hypothesis, not the final product requirement. The user has now narrowed the immediate deliverable to protocol-level execution tracking and documentation. The system should reuse specialist competence while applying Qwen to the harder cross-evidence interpretation problem. The previous multi-task and visual-only results remain historical evidence; do not reuse their incompatible task scores as a matched baseline for Phase III.

## 3. Model and system architecture

```mermaid
flowchart TD
    V[Laboratory video] --> D[DETR object observations]
    V --> A[ActionFormer atomic candidates]
    V --> M[MS-TCN++ step candidates]
    D --> T[Timestamped evidence timeline]
    A --> T
    M --> T
    P[Expected protocol / SOP] --> Q0[Frozen Qwen text-only planning]
    T --> Q0
    Q0 --> I[Provisional sequence and inspection requests]
    I --> Q1[Prioritized local visual interpretation]
    V --> Q1
    T --> Q1
    P --> Q1
    Q1 --> S[Updated provisional sequence]
    S --> Q2[Routine step-group documentation]
    V --> Q2
    T --> Q2
    P --> Q2
    Q2 --> L[Chronological execution log]
    Q1 --> L
    P --> C[Separate protocol comparison]
    L --> C
```

Q1 and Q2 use the same Qwen model and, if trained, the same Phase III adapter. They differ in scheduling and evidence density, not in learned task or target semantics. Q0 uses the frozen backbone with no visual pixels. Keep a single loaded base model and toggle the adapter where supported; no need to load multiple VLM copies or maintain separate agents. All specialist models remain frozen; no end-to-end gradient propagation across modules.

| Component | Responsibility | New training? |
|---|---|---|
| Existing Deformable DETR | Timestamped object observations, categories and available localization | No |
| Existing ActionFormer | Candidate atomic operations, object roles and intervals | No |
| Existing MS-TCN++ | Candidate procedural steps and intervals | No |
| Evidence organization | Time alignment, indexing, overlap associations and bounded serialization | No |
| Qwen text-only planning | Semantic provisional sequence, possible conflicts and inspection requests | No initially |
| Qwen local interpretation | Revise or retain step proposals and document execution using supplied evidence | At most one fresh adapter |
| Log assembly and protocol comparison | Stable occurrence IDs, ordering, coverage, version history and deviations suggested by the reconstructed sequence | No |

The literature supports modular perception and reasoning, temporal proposals followed by descriptions, and selective video retrieval [R1–R8]. It does not validate the exact architecture or sampling budgets proposed here. This is a pragmatic domain-specific combination of existing methods.

## 4. Evidence organization and provisional sequence construction

### 4.1 Separate indexing from inference

Do not build a rule-based procedural recognizer or force MS-TCN++ outputs to conform to the SOP. The CPU stage constructs an evidence index. Qwen is responsible for inferring and revising a procedural sequence.

Canonical evidence types:

| Type | Required contents | Optional contents |
|---|---|---|
| Procedure candidate | Source ID, step label, start/end seconds | Confidence, alternative label distribution if actually available |
| Atomic candidate | Source ID, verb, manipulated/affected classes, start/end seconds | Confidence, hand if supplied by a real source |
| Object observation | Source ID, timestamp, category | Box, detector confidence, image/frame ID |
| SOP step | Stable protocol step ID, expected description, canonical label mapping | Expected materials, explicit optional/repeated steps, expected outcome if documented |
| Visual observation | Frame or clip ID, exact timestamp(s), media identity | Dimensions, sampling provenance |

Use recording-relative seconds, preserve native timestamps, and normalize all sources to the same video time origin. Treat intervals as half-open `[start,end)` for association. Preserve original raw times and frame indices as well as any normalized values. A missing confidence score is null, not 1.0. Scores from different models are not calibrated or directly comparable.

### 4.2 Temporal grouping algorithm

1. Load the immutable specialist prediction records for a recording. Verify media identity, time units, FPS/PTS conversion and valid temporal bounds.
2. Sort the predicted step intervals by start time, then end time and stable source ID. Keep genuine disjoint occurrences of the same class. Retain overlaps if present; never impose a mutually exclusive step sequence merely for serialization. Preserve background and uncovered regions separately.
3. For an atomic candidate A and step candidate S, compute overlap `max(0, min(A.end,S.end) - max(A.start,S.start))`. Associate A with every S having positive overlap. Retain the overlap duration and, where useful, the fraction of A covered. Keep each action's original ID, interval and roles; do not duplicate its identity or clip the underlying evidence when it crosses a boundary.
4. Associate DETR observations with intervals containing their actual observation timestamps. Summarize repeated categories by observation count/time range and selected representative source IDs. This is category evidence, not persistent object tracking or instance count. An object visible in the scene is not automatically involved in the step.
5. Identify uncovered temporal regions, including leading/trailing gaps and background. Preserve atomic candidates in those regions as unassigned evidence. A candidate straddling a gap and a step should remain accessible to both. Do not infer that gaps are idle or that absent predictions establish absence.
6. Produce compact global step/region summaries and indexed detailed local records. Bound prompt length with deterministic summarization and subdivision; preserve all raw records separately. If a source or region is missing, explicitly record unavailable coverage rather than fabricate empty evidence.

A sweep-line/interval index is sufficient. There is no need for HMM/Viterbi, learned graph alignment or an additional temporal network.

Illustrative evidence timeline (not an actual FineBio recording):

| Region | MS-TCN++ | ActionFormer | DETR |
|---|---|---|---|
| 0–12 s | Prepare sample | Pick up, open | Microtube, rack |
| 12–28 s | Pipette | Insert, press, release | Pipette, microtube |
| 28–34 s | Background | Pick up, shake | Microtube, mixer |
| 34–46 s | Centrifuge | Open, insert, close | Centrifuge, tube |

The 28–34 s evidence should be preserved and prioritized for inspection. Software must not silently relabel it as vortexing simply because vortexing is the next SOP step. Shaking is not sufficient by itself to establish vortexing.

### 4.3 Frozen text-only planning

Qwen receives the full SOP, compact global step timeline, unassigned actions, region-level action/object summaries and available confidence/coverage information. It proposes a sequence with provisional step occurrences and an inspection list. It may retain, add, revise or mark proposed steps unresolved, but it must not claim visual confirmation. Its timing estimates must refer to available source intervals or clearly marked approximate regions. The planner must never receive ground-truth annotations or the true number of executed steps.

Illustrative output:

```json
{
  "proposed": [
    {"s":"S01","t":[0,12],"src":["P01"]},
    {"s":"S02","t":[12,28],"src":["P02"]},
    {"s":"S03","t":[28,34],"src":["A07","A08"]},
    {"s":"S04","t":[34,46],"src":["P04"]}
  ],
  "inspect": [
    {"t":[28,34],"why":"Possible unrecognized step in a background region.","src":["A07","A08"]}
  ]
}
```

Treat output as a planning hypothesis, not a final execution log. Retain the raw specialist timeline even when the planner disagrees. Validate referenced source IDs, times, and bounded number of requests. Planner failure fallback: use the original candidate regions and simple suspicion rules, retaining every uncovered region in the coverage ledger. This allows system completion without another planning model or training run.

### 4.4 Inspection priorities

Use Qwen's inspection requests plus inexpensive checks for unexplained activity in gaps, possible missing/repeated/out-of-order steps, conflicting labels or objects, low confidence where available, and missing visual coverage. Do not assume repeated steps are errors; some protocols permit repetition. Avoid fixed cross-model confidence thresholds unless calibrated on development data.

Prioritize substantial contradictions and candidate omissions over minor boundary discrepancies. Merge overlapping inspection requests for efficiency without merging distinct step occurrences. The default proposal is at most one focused visual pass per flagged region, with a total budget (initially up to three priority regions per recording, subject to measured cost). Record unresolved requests that exceed the budget. The user has not approved a final numeric priority cap; do not silently impose it.

## 5. Selective visual evidence and inference scheduling

### 5.1 No recording-wide visual overview

The specialists already provide recording-wide temporal coverage. A global Qwen video pass would duplicate expensive visual processing. Global context can be communicated as a text timeline and SOP. Selective retrieval is therefore based on the specialist evidence and planner requests rather than another learned frame-search stage.

### 5.2 Two visual schedules, one task

**Priority inspection:** Select the suspect region, neighboring step transitions and relevant atomic candidates. Use a short denser clip if motion matters; include context before/after when it helps distinguish competing interpretations. The same local interpretation model proposes the actual step record(s), supported revisions and any remaining uncertainty.

**Routine documentation:** After priority inspection, process the remaining candidate regions in chronological order, grouping approximately 1–4 consecutive steps per request. Include the updated compact global sequence and relevant local predictions. Use sparse representative footage for all routine groups, not exclusively suspicious regions. Reuse already inspected records when their scope covers the needed documentation. No mandatory third pass; discrepancies discovered during routine documentation can be retained as unresolved unless one bounded follow-up is explicitly budgeted.

### 5.3 Proposed frame-selection policy

| Parameter | Initial proposal, to be finalized during preflight |
|---|---|
| Routine group size | 1–4 steps; split if duration/evidence exceeds context budget |
| Routine visual budget | 8–32 actual frames per request, allocated by step count and relevant activity |
| Sampling locations | Step interior, near start/end, informative atomic-operation candidates, sparse coverage of gaps |
| Priority clips | Approximately 2–4 s at 4–8 FPS when needed, within the same 32-frame request budget; extend/subdivide only if justified |
| Resolution | Preserve aspect ratio, ceiling 768×576; use verified processor-aligned resize |
| Context padding | Approximately 0.5–1 s before/after selected local regions where available; context is not the output ownership interval |
| Extra retrieval | No iterative search by default; one additional inspection at most if explicitly budgeted |

A simple deterministic allocation: reserve at least two distinct interior frames per candidate step when possible, include boundary-near frames, then allocate remaining frames around the most informative atomic candidates (start/mid/end of selected operations), and spread unused budget across the interval. Deduplicate native frame indices and use an appropriate fallback for very short intervals. Long steps must not receive only a start and end image if their documentation requires evidence of intermediate activity. If a group cannot fit meaningful coverage, split it rather than silently lower image quality or drop an entire step. Sample some uncovered activity/background regions in the routine schedule, even if the planner misses them; all other gaps remain explicitly uninspected.

The specific frame counts and FPS are engineering defaults, not demonstrated minima. A brief action could occur between selected frames. Do not claim that sampled images establish every intervening operation.

### 5.4 Timestamp fidelity and caching

Qwen3-VL uses explicit textual timestamps for video [R9]. The existing runner was designed around known frame indices and temporal padding. Nonuniformly selected frames cannot be fed as a uniformly sampled video at a fictitious FPS: this would misrepresent event timing. Use ordered timestamped images or short contiguous video clips with valid native frame metadata; choose one representation in the pilot and use it consistently during training and inference. For the simplest version, timestamped images are acceptable, with contiguous short clips reserved for motion-sensitive inspection only after the processor path is verified. Validate any multimodal interleaving, token alignment, and odd-frame behavior before training.

Cache decoded selected media and deterministic processor inputs where compatible with the frozen vision/processor and the existing collator. Cache keys include media hash, frame indices, resolution, processor/model revision and relevant prompt/representation configuration. Do not cache trainable features or assume processor outputs are independent of the surrounding prompt. Measure actual cache hit rates and time savings. Avoid additional dense DETR runs simply to fill absent snapshots; record available coverage and use the selected visual input.

## 6. Unified task and output representation

### 6.1 Task definition

Given the expected SOP, recording-wide candidate context, local specialist evidence and timestamped images or clips, reconstruct the actual procedure executed within the requested interval. Preserve accurate proposals, revise unsupported interpretations when evidence permits, include supported previously missing steps, and express unresolved uncertainty rather than forcing SOP compliance. Describe what was done, the objects involved and observable outcomes without reproducing exhaustive atomic actions or bounding boxes.

The same local task applies to priority and routine requests. The frozen planner is an inference aid, not a second supervised task. It must not be assumed to generalize from local SFT if it is later replaced by the adapter.

### 6.2 Compact named JSON contract (proposal)

```json
{
  "steps": [
    {
      "s": "S04",
      "t": [24.2, 38.5],
      "objects": ["yellow_pipette", "micro_tube"],
      "execution": "Inserted the pipette into the microtube, operated the plunger, and withdrew the pipette.",
      "result": null,
      "flags": [],
      "src": ["P04", "A21", "A22", "A23"]
    }
  ],
  "unresolved": []
}
```

Illustrative example, not a verified record. Descriptions should be short, concrete and faithful; the above does not imply successful transfer or correct liquid volume.

| Field | Meaning and constraints |
|---|---|
| `s` | Expected protocol step ID if correspondence is supported; null for a possible out-of-protocol or unresolved step. Do not use background as an executed SOP step. |
| `t` | Two recording-relative seconds, with start < end and bounds within the owned output interval; use null only if timing cannot be estimated and retain as unresolved rather than invent boundaries. |
| `objects` | Unique categories involved in this occurrence, not all detected scene objects, no instance identity or role split required. Null denotes unknown; empty list denotes no supported involved objects in the available evidence, not proof of absence. |
| `execution` | One or two concise factual sentences describing the supported operation; null when unavailable. |
| `result` | Observable state change or outcome when supported; otherwise null. Never fill in an expected outcome from the SOP. |
| `flags` | Optional evidence conflict, uncertainty, possible missing/repeated/out-of-order occurrence, or insufficient visual coverage. Use factual descriptions, not unverified error accusations. |
| `src` | Existing evidence IDs supporting the interpretation, when defensibly attributable. References are not proof of truth. Empty list / unknown link retained without inventing IDs. |
| `unresolved` | Regions/candidates that cannot be confidently interpreted or for which there is insufficient evidence. Include timestamps and concise reason. |

Stable final occurrence IDs, time formatting, step names and source metadata should be attached programmatically. Each distinct occurrence receives a separate ID, even if it has the same step label. Null, unknown, background, and negative observations must remain distinct. No generated numerical confidence is necessary. Use separate machine provenance fields for inherited specialist timing, model-revised timing, visual material supplied and the prompt/checkpoint that produced the record. A supplied frame is not automatically evidence that Qwen used it.

The schema should support deviations from the start, but deviation-specific labels are not required in the initial training data. Optional result, flag and evidence-reference fields require supervision where available; missing truth must not become a forced negative. If field-level masking is not practical in the existing runner, omit unsupervised optional fields from the training contract consistently and add null/default metadata deterministically at assembly, or explicitly use a supervised null meaning 'not established by the available reference'. Do not claim the model learned outcome detection or calibrated flags from such defaults. Finalize one schema and the missing-field policy before the frozen benchmark and SFT.

### 6.3 Evidence and factuality

Use specialist predictions as fallible observations. Keep expected instructions separate from execution facts. An object observation alone does not establish that the object was used. Temporal overlap of an atomic action and step suggests involvement but is not proof of a functional relationship. An observed closed lid is not proof of successful centrifugation. No claims about invisible liquid volumes, reagent composition, instrument settings, incubation completeness or experimental success without supporting evidence. The minimum useful output may contain many null results.

## 7. Training-data construction

### 7.1 Sources and feasibility

Use existing FineBio annotations, protocol descriptions, specialist caches and original video. The official project split contains 161 training, 30 validation and 35 test recordings [P1]. Retain recording/participant separation as defined by the dataset; do not repartition individual frames or clips across official splits. All held-out test data remain untouched until configuration is frozen.

The existing project has annotation-grounded clips and cached specialist evidence from v2.10. Reuse source annotations and model caches, not old A–F targets. The handoff reports completed dense candidate processing on train/validation recordings, but the exact recording-wide coverage, media, protocol mapping and available DETR snapshots must be verified on the VM. Do not assume the old clipped input bundles alone provide complete recording-wide evidence. No new specialist training, large downloads, or full-dataset inference should be necessary if caches are usable.

### 7.2 Proposed selection and scale

Prepare approximately 150 unique local regions, roughly 100 routine and 50 naturally conflicting/low-agreement cases if genuinely available. These are targets, not mandatory quotas. Balance coverage across the seven protocols, multiple recordings/participants, step durations and numbers of occurrences. Prefer distinct recordings over many overlapping windows from one recording. Include both single-step and multi-step groups; most should document short groups, not full recordings.

Windows must be proposed from specialist intervals, gaps, or a deterministic candidate-based tiling, not centered on ground-truth events. Annotation-based stratification is allowed to choose training cases with natural specialist errors, but reference information may not set input boundaries, reveal the error location to the model, determine frame indices, provide the true step count, or appear in prompts. Document resulting selection enrichment and class/step distribution. The deployed inference policy uses only inputs available without labels. If natural disagreement is rare, do not manufacture 50 conflicts to satisfy a quota; reduce the quota and explicitly report the available correction supervision.

Proposed efficient selection:

1. Build the same evidence index used at inference, using training recordings only.
2. Enumerate candidate groups and unassigned-activity regions, applying deterministic time/step grouping and sampling rules. Include a small number of gaps so additions can be supervised.
3. Match reference steps to these regions offline, identify candidate/reference disagreements, and select diverse groups. A disagreement is annotation-relative, not a verified error.
4. Derive targets from references; do not pass them into selection logic used at inference or into the evidence serializer. Keep all source refs and selection reasons in a separate training metadata manifest.
5. Prepare ten representative examples first and inspect the actual text, temporal boundaries, media identity, output targets and target-token distributions. Only scale up if these examples are meaningful.

No synthetic corruption or video editing is required for this initial stage. Normally executed recordings can still contain naturally imperfect specialist predictions, but specialist errors may be rarer on training data if specialist models were trained on those recordings. Audit the frequency of genuine candidate/reference disagreements; do not assume sufficient correction examples exist. If nearly all examples are pure copying, do not expend GPU time on a nominal verification objective.

### 7.3 Reference target construction

| Field | Supervision source | Limitations |
|---|---|---|
| Step ID and interval | Original step annotations + verified SOP mapping | Annotation granularity, censoring at local-window boundaries, mapping ambiguity |
| Involved objects | Union of annotated manipulated and affected object categories associated with the step | Approximation to step-level involvement; excludes hand/none/background as appropriate; incomplete annotation coverage |
| Execution description | Deterministic rendering of annotation-supported atomic actions, retaining meaningful operation order/relations | Text is derived weak supervision, not a human-written visual caption; no unsupported intentions or outcomes |
| Observable result | Explicit state labels or limited visual review only where supported | No reliable general result supervision expected; use null/omit according to fixed contract |
| Flags/unresolved | Mechanically established annotation disagreement or verified ambiguity, where applicable | Disagreement is not a confirmed execution error; genuine deviations not supervised in v1 |
| Source links | Original input candidate IDs when matched by defensible criteria; sampled media IDs as coverage metadata | Reference matching establishes agreement, not independent visual verification; mask/omit unsupported targets |

For object association, use a fixed reference policy: include atomic operations whose midpoint is in the reference step's interval or whose maximum temporal overlap is with that step; ties/boundary ambiguities remain explicitly noted. Choose one policy (maximum overlap preferred) before dataset generation and use it identically in evaluation. Do not assign every object observed by DETR to the involved-object reference. Preserve original atomic labels, roles and intervals in target lineage even though the log only includes involved classes. Exclude `none` and hand classes from the equipment/material set, not from source evidence. Use annotation vocabulary aliases consistently; retain unknown categories rather than invent aliases.

Descriptions should be short and preserve concrete evidence, e.g., summarize contiguous related atomic annotations rather than render dozens of near-identical microtube operations. No fabricated liquid transfer volume, successful result, procedural intent, or SOP-derived claims. Omit or mask descriptive supervision when reference actions are too sparse or ambiguous. For normal steps lacking independently known outcomes, `result: null` is acceptable. Limited visual review of the initial examples is an inexpensive quality control, not a requirement to hand-caption the entire dataset.

### 7.4 Window ownership and train/inference match

Each request has an owned interval and an optional context interval. Context frames/evidence aid reasoning but must not create duplicate log entries. Clip reference intervals for local targets only when crossing the owned boundary and retain censoring metadata. Use the same timestamp convention, grouping, sampling algorithm, evidence limits, prompt and schema at training and inference. Prefer a single recording-relative timeline so no learned offset conversion is needed.

The local SFT input should include the raw candidate timeline, not a ground-truth corrected sequence. An optional planner proposal can be included only if produced by the actual frozen planner or clearly represented as optional unavailable context. To avoid extra GPU training-data generation, the default is train on raw candidate summaries; at inference retain that same raw context and label planner suggestions as unverified additional context. This is a modest train/inference mismatch. If the frozen baseline shows sensitivity to this extra context, omit planner suggestions from local prompts and use the planner only for scheduling; do not generate oracle planner targets. No training of the text-only planner is required.

## 8. Minimal training experiment

### 8.1 Configuration

| Parameter | Proposed setting |
|---|---|
| Backbone | Qwen/Qwen3-VL-4B-Instruct |
| Pinned revision | `b5de4d4fe33c25175f7c795d8926a4915d264377` |
| Initialization | Frozen M0 baseline, then fresh LoRA if justified; preserve M1 and Phase II adapters |
| Quantization | Existing NF4 double quantization, BF16 computation, FP32 adapter parameters as in verified runner |
| Trainable parameters | Same verified decoder LoRA target modules; frozen vision tower and base weights |
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Optimizer | Existing nonpaged AdamW8bit, LR 1e-4, weight decay .01, betas (.9,.999) |
| Physical batch / accumulation | 1 / 8; retain final partial accumulation |
| Epochs | One initially, second conditional; no more than two for this deadline without new agreement |
| Updates | 19 for 150 examples per epoch; 38 maximum for two epochs |
| Loss | Assistant-only cross-entropy, including EOS; normalize by supervised tokens within each accumulated update |
| Schedule | Proposed cosine with 5% warmup over a planned two-epoch horizon, allowing early stop after epoch one; record exact scheduler and warmup steps before launch |
| Gradient clipping | Norm 1.0 |
| Seed / attention | 42 / existing SDPA |
| Input cap | Proposed 16,384 total sequence tokens (including target or generation allowance); validate measured lengths; split oversized requests rather than truncate supervised records |
| Generation ceiling | Proposed 768 new tokens for 1–4 short step records, increase only prospectively if real target lengths require it; planner may use a separate bounded ceiling (proposed 1,024) or subdivide text timeline |
| Decoding | Greedy; no repetition penalty or grammar constraints initially; reference-independent cap |
| Validation | Fixed 10 local development cases, including 3-case early screen; reuse results rather than regenerate |

QLoRA is a proven memory-efficient fine-tuning method [R10]. These specific settings are selected for reuse of our verified infrastructure and minimal experiment complexity, not because a hyperparameter search established optimality. A fresh adapter avoids inheriting M1's long-output contract and generation pathology, but forfeits any useful domain adaptation in M1. Do not spend budget comparing fresh and continued initialization; M1-E1 remains an archival comparator, not a required deployment fallback under the new schema.

For one task, the original multi-family token-balancing issue is reduced but not eliminated: longer descriptions and multi-step groups still contribute more supervised tokens. Inspect target length distributions and keep descriptions concise. Do not add a new loss function unless the pilot reveals an actual imbalance that prevents useful training.

### 8.2 Go/no-go sequence

1. **CPU preflight.** Verify original labels, caches, time bases, protocol mapping, task manifests, source IDs, no target leakage, valid/invalid/null semantics and deterministic scoring. Inspect ten training examples, including natural disagreements, plus a separate validation panel. Verify that the final targets contain more useful information than raw step labels. If references cannot support descriptions, narrow to annotation-supported descriptions and objects; do not invent rich results.
2. **Frozen baseline.** Run frozen Qwen with the actual Phase III planner and local prompt on the fixed ten validation cases, using the same selected media and generation settings intended for the trained adapter. Compute specialist-only reference metrics on the same cases. This establishes the minimum useful system immediately. No adapter is needed if frozen Qwen already satisfies the practical quality gates below.
3. **Smoke test only if training is needed.** Reuse pinned environment and model cache; test processor inputs, assistant boundary masking, EOS, forward/backward finite loss and gradients, memory, and a representative generation. Verify checkpoint write/restore compatibility. Measure wall time for short and long examples. Do not reinstall or change package versions unless necessary. Separate smoke artifacts from real training.
4. **One epoch.** Train only after budget and exact data/configuration approval. Run a fixed three-case generation screen (routine, disagreement and multi-step) before the remaining seven cases. If all three responses fail or show clear runaway generation, stop and preserve outputs. Do not automatically run the rest or another epoch to see whether it recovers.
5. **Select frozen or epoch one.** Evaluate ten cases with strict and recovered records, factuality/coverage and candidate retention. A lower training loss alone does not justify continuation. If epoch one offers credible added value and fits remaining budget, optionally complete epoch two with the originally planned schedule. Otherwise stop and integrate the best usable system, which may be the frozen model.

The three-case stop screen is a proposed engineering gate, not a statistical test. Record incomplete evaluation coverage, and do not compare a failed partial screen to a full evaluation as though they were identical. Do not tune settings repeatedly against the same ten examples.

### 8.3 Compute and time budget

No final compute allocation has been approved. I propose a maximum **five additional GPU-hours**, with approximately two hours reserved for final recording-level inference and contingency; limit preparation and training/frozen validation to the remaining three hours. CPU preprocessing should occur before starting the GPU VM. This is a proposed budget, not a guarantee that 150 examples will fit.

| Work | Resource / initial planning allowance |
|---|---|
| Index construction, target generation, split checks, evidence review | CPU; before GPU restart |
| Model loading, frozen baseline and smoke | GPU VM; up to 30–45 min |
| First epoch, checkpoints, fixed screen and remaining validation | GPU VM; budget remaining within initial 3 h tranche |
| Optional epoch two | Only from unused initial tranche; do not consume final-demo reserve |
| Final system inference | GPU VM; approximately 2 h reserved |
| Log assembly, metrics, visual review, report | CPU |

Estimate measured wall time, not only GPU kernel time:

`T_epoch = sum(preparation + forward/backward over N examples) + optimizer/update overhead + checkpoint/backup overhead + validation preparation and generation`.

For example, 150 examples at 10, 30 or 60 seconds of preparation plus forward/backward per exposure would require 25, 75 or 150 minutes per epoch before validation and backups. These are arithmetic scenarios, not measured Phase III throughput. Historical Phase II object validation consumed about 92.5 minutes of generation for 40 calls because of caps/repetition; the action run spent about 82 minutes in input preparation across three epochs. A smaller number of useful frames, cached preprocessing and compact outputs can reduce these costs, but must be measured. Do not launch two epochs blindly. If the smoke estimate exceeds the cap, use fewer diverse examples or skip training, rather than reduce visual coverage until the task becomes uninformative. Do not run concurrent training jobs on the existing single MIG GPU. Stop VM when computation and verified backup are complete; never delete persistent storage.

### 8.4 Monitoring and preservation

Reuse the existing progress-aware runner and checkpoint/backup conventions where compatible with the new task. Report live worker state, PID, last update time, epoch, example/update counts, CE, gradient norm, LR, actual token counts, VRAM, generation progress, cap hits, strict validity, semantic screen scores, runtime and measured ETA (exclude unknown overhead explicitly). Record stale/dead worker and backup failures. Nonfinite gradients, invalid media/labels, checkpoint corruption and failed parameter updates should stop training.

Save atomically hashed local checkpoints every five committed updates, at epoch boundaries and graceful pause, including adapter, processor configuration, optimizer, scheduler and RNG state. Back up epoch checkpoints and completed reports to the existing verified Drive remote, retain local checkpoints, and inspect actual backup status before stopping. Store raw predictions including malformed responses and cap hits. Preserve all earlier artifacts. Use a new run namespace and immutable configuration manifest. No overwrite or accidental resume of M1/Phase II.

## 9. Recording-level integration and failure handling

Process the evidence index and planner, then priority groups, then routine groups. Maintain a versioned map of proposed occurrence IDs. Apply revisions only to the relevant inspected interval; keep original proposal and supporting/counterevidence in an audit trail. The latest accepted interpretation is distinct from the raw evidence and from unresolved alternatives. Do not use SOP consistency alone as grounds for accepting a revision.

For boundary-crossing occurrences, assign ownership by a predefined rule (e.g. occurrence start in owned interval; continuation at the next group represented separately in metadata). Adjacent group outputs may refer to the same occurrence; merge only when consistent source IDs and temporal evidence justify it. If identity is uncertain, preserve alternatives instead of arbitrarily deduplicating. Identical step labels at disjoint times are legitimate repeats. A step interval covering a gap must not be created merely to obtain continuous coverage.

Generate a machine-readable JSON log plus a human-readable chronological table with times, step identity, short description, objects, result, flags and evidence references. Include coverage metadata: specialist evidence available/missing, frames inspected, unresolved regions, source of timestamps and status of each visual call. When generation fails, retain raw output and mark the region unresolved or fall back to its specialist proposal explicitly; do not fabricate descriptions or silently drop the region.

Compare the final sequence with the expected SOP in software. Use occurrence-based sequence alignment as a **post hoc comparison**, not a constraint on reconstruction. Report possible omission, extra occurrence, order difference or unknown correspondence. Respect SOP-defined optional steps and permitted repeats when specified; if absent, label deviations as provisional. No declaration of erroneous biochemical execution based on a sequence difference alone.

## 10. Evaluation methodology and success criteria

### 10.1 Matched configurations

| ID | Configuration | Purpose |
|---|---|---|
| S0 | Specialists + deterministic overlap grouping; step records and involved-object proxy from atomic predictions; simple templated execution descriptions where supported | Strong baseline for added value, not a deliberately weak comparator |
| S1 | S0 evidence + SOP + frozen text planner + frozen Qwen local visual interpretation | Working system baseline and possible final model |
| S2 | Same planner, evidence, local requests and media, replacing only local interpreter with Phase III LoRA | Isolate effect of local fine-tuning |
| Optional S-prior | SOP alone, no visual or specialist data | Sequence-prior diagnostic; timing/objects unsupported unless separately defined from training priors |

Do not require M1 to generate the new schema as a mandatory comparison; old model/format results are historical. If compute permits, compare M1 using its original supported contract projected to common fields, with unmatched fields marked N/A and distribution shift disclosed. This is secondary, not a reason to delay the deliverable.

For frozen versus LoRA evaluation, reuse the same initial planner output, inspection groups, candidate context and selected frames for the fixed local panel. This isolates local model differences. End-to-end recording evaluation permits the natural downstream effects of revised sequences on routine scheduling, so log actual visual budgets/calls for each system and disclose that this is a system-level rather than matched local comparison. Do not give only the trained model better video sampling or corrected context.

### 10.2 Evaluation data

Use ten fixed local development cases drawn from official validation recordings, with diverse protocols and at least some natural candidate disagreements, not selected by model performance. The initial three-case screen is included in these ten. Use annotation-derived reference agreement for all cases and limited direct visual review to assess factual claims, particularly outcomes and conflicts. Training demonstrations are from training recordings only.

After fixing the model and pipeline, evaluate at least two complete recordings (target 3–5 if cache/compute permits), spanning more than one protocol. Prefer untouched official test recordings if their media and independently generated specialist evidence are ready. Never use test labels for prompt, sampling, thresholds, checkpoint selection, or candidate generation. If only validation caches are feasible, explicitly report a recording-level development demonstration, not held-out generalization. Report exact IDs, protocols, participant/recording counts and exclusions. Full recordings may be long; estimate calls from actual grouped step counts before committing. A smaller complete evaluation is preferable to an unfinished broad benchmark.

### 10.3 Metrics

| Dimension | Measurement |
|---|---|
| Step identity and localization | One-to-one same-label interval matching, segment F1 at tIoU ≥ 0.5, supplementary ≥ 0.3/0.7; precision, recall and counts |
| Sequence | Normalized edit score over ordered step occurrences, preserving legitimate repeats; exact sequence agreement per recording; do not collapse same-label disjoint occurrences |
| Timing | Start/end MAE for matched uncensored boundaries; report match coverage so errors on misses are not hidden |
| Involved objects | Set precision/recall/F1 on matched step occurrences, plus end-to-end joint coverage penalizing missed steps; report null separately |
| Execution descriptions | Small reference/visual review: factual supported claims, unsupported claims, contradictions and omissions; evaluate execution facts, not text similarity alone |
| Observable results | Review claims against available observations; count supported, unsupported and unknown outcomes, not automatic correctness of null values |
| Evidence reconciliation | Retention of previously correct specialist candidates; recovered missed steps; corrected labels/intervals; new wrong proposals; unresolved count, all annotation-relative unless reviewed |
| Evidence integrity | Valid source references, matching times/regions, distinction between supplied and cited evidence; inspected/uninspected coverage |
| Reliability | Strict JSON validity, EOS, caps, recoverable records, failed regions, duplicate records and explicit uncertainty |
| Cost | Wall time, GPU VM time, peak memory, frame/visual-token counts, generated tokens, number of calls and backup overhead |

For candidate corrections, match before and after predictions independently against references under the same rule, and use candidate lineage to identify retained/corrected/removed records. Report changes in false-positive and false-negative counts. Never infer correctness of rejection from annotation absence alone. Visual review of a small subset distinguishes annotation disagreement from factual error. On unsupported metrics, report N/A rather than assign artificial zero scores.

Strict-format metrics and recovered semantic metrics are separate. A failed response cannot improve precision merely by being discarded: retain recoverable explicit records, count malformed/failed slots where defensible, report coverage, and penalize missing references. A parser may normalize aliases and units, but must not guess missing semantic content. Fix normalization and matching before evaluation. No old weighted A–F composite is used for model selection.

### 10.4 Practical decision gates (proposed)

These thresholds are proposed for engineering selection, not claims of statistically reliable superiority. Confirm them before launch.

| Gate | Proposed criterion |
|---|---|
| Minimum usable output | Complete logs for at least two whole recordings; all regions accounted for as documented, specialist-only or unresolved; no silent loss of source evidence |
| Format reliability | At least 9/10 local cases normally terminate and produce valid records; no systemic runaway repetition |
| Temporal/sequence retention | Step F1@0.5 no more than 5 percentage points below S0 on the matched panel; inspect per-case changes rather than rely solely on aggregate threshold |
| Added value | Demonstrate at least a few concrete useful improvements beyond S0 (correct involvement, factual execution detail, corrected or recovered steps) on distinct cases, without a pattern of unsupported additions |
| Factuality | No invented experimental success, measurements or invisible outcomes in reviewed cases; report all unsupported claims and unresolved results |
| SFT selection | Use S2 only if it improves the useful documentation/reconciliation metrics over S1 without material loss in sequence retention, factuality or reliability; otherwise use S1 |
| Second epoch | Only if epoch one is reliable, shows meaningful semantic improvement, and leaves the final-demo compute reserve intact |

Frozen Qwen may be sufficient. Conversely, if both frozen and trained local models fail the reliability/factuality gates, deliver a specialist-derived execution log with explicit limitations and present the VLM as an exploratory enrichment attempt. Do not claim that this fallback establishes successful VLM reasoning. No new model, training sweep or task redesign is required to obtain the minimum deliverable.

### 10.5 Deviation experiments, only after normal tracking works

A later small test can use paired original and edited videos (remove, repeat, swap or truncate steps). Keep the original SOP unchanged; update reference timestamps, preserve an edit manifest and rerun the specialist pipeline on edited footage when feasible. If specialist evidence is transformed from original predictions instead of rerun, document that this is a controlled evidence-transformation experiment rather than a fully end-to-end test. Never leave specialist evidence pointing to absent original footage. Freeze the system before this test. Artificial discontinuities can reveal editing artifacts and cannot establish real-world mistake detection. CaptainCook4D provides precedent for evaluating procedural errors with explicit error annotations [R11]; our initial correct-execution experiment does not supply that supervision.

## 11. Literature and design rationale

The supporting literature motivates individual components and the research question. It does not supply an empirical guarantee for this system, its sampling budget or its proposed training size.

| Work | Relevant result or approach | Application and limitation |
|---|---|---|
| FineBio [R1] | Hierarchical annotations and benchmark tasks for laboratory objects, operations and procedural steps | Existing data and domain specialist evidence support step documentation. Does not provide comprehensive free-text outcomes or verified protocol deviations. |
| Deformable DETR, ActionFormer, MS-TCN++ [R2–R4] | Object detection, temporal action localization and temporal segmentation architectures | Reuse the models for their specific roles; predictions remain fallible and need source-aware interpretation. |
| Dense-Captioning Events in Videos [R5] | Detect temporally localized events and describe them using language | Closest conceptual analogue to proposal-guided execution documentation; our SOP and cross-model evidence add domain-specific interpretation. |
| Socratic Models [R6] | Composition of pretrained models through language interfaces without joint retraining | Supports testing frozen integration before SFT and avoiding redundant specialist training. |
| VideoAgent [R7] | Iterative retrieval of relevant visual information for long-video QA | Motivates targeted inspection; QA frame budgets cannot be directly transferred to comprehensive execution logs. |
| VideoTree [R8] | Query-adaptive hierarchical selection of visual content for long-video reasoning | Motivates selective sampling; no need to implement its full hierarchy because we have recording-wide temporal candidates. |
| Qwen3-VL [R9], QLoRA [R10] | Explicit video timestamp representation and parameter-efficient adaptation | Reuse pinned backbone and training stack; actual processor semantics and resource requirements must be checked. |
| CaptainCook4D [R11] | Explicit procedural-error annotations and benchmarks | Motivates later omitted/repeated/reordered step tests; does not justify training unverified error labels on FineBio. |
| Temporal grounding bias [R12] | Dataset distributions and evaluation design can exaggerate temporal grounding ability | Supports separating actual evidence from expected sequence priors, and avoiding reference-centered input windows. |

## 12. Rejected and deferred alternatives

| Alternative | Decision and reason |
|---|---|
| Resume original M1 unchanged | Reject for deadline. Declining semantic reconstruction and dense-generation reliability; the original target does not directly supervise execution documentation. |
| Continue Phase II visual-only LoRAs | Reject for deployment. Low or degenerate results and weak evidence of independent grounding; the task is no longer to replace the specialists. |
| Five independent LoRAs or old A–F multitask mix | Reject for Phase III. Additional supervision, interference, inference passes and evaluation costs without a direct need for standalone perception outputs. |
| F-only old step segmentation LoRA | Reject unchanged. MS-TCN++ already performs well; reproducing labels/times is insufficient for our actual objective. |
| New D-style verified candidate dataset | Defer exhaustive annotation. Natural prediction discrepancies can provide limited correction supervision in the unified task, but are not verified error labels. |
| Synthetic corruption, evidence dropout, edited-video training | Defer. Initial normal-execution system should be established first; these require extra target/provenance preparation and change the research question. |
| Separate planner/grounder/verifier/answerer models | Defer. One frozen text planning stage and one shared local interpretation model are sufficient for a first system. |
| Full-recording Qwen visual pass or fixed high FPS everywhere | Reject for deadline. Duplicates specialist temporal coverage and increases visual preparation/inference cost. |
| Inspect only flagged regions, no routine visual evidence | Reject as default. Specialists can agree and still be wrong; routine documentation needs some independent visual context. |
| Uniform sparse frames as sole policy | Defer comparison. Simpler but may miss brief relevant operations; use specialist-guided sampling and minimal gap coverage instead. |
| Learned adaptive retrieval or visual feature tree | Defer. More infrastructure and testing; use deterministic sampling and bounded text-planner requests. |
| Rule-based SOP alignment / HMM as actual sequence constructor | Reject as default. Risks forcing execution to match expected order and suppressing deviations. Post hoc alignment is appropriate for comparison. |
| Positional JSON, grammar/repetition controls | Defer. Compact named fields preserve interpretability and prevent positional ambiguity. Syntax controls cannot guarantee grounded content. |
| Larger VLM, unfreeze vision tower, new specialist training, hyperparameter sweeps | Defer. Additional compute and engineering risk; no evidence that these are required for the scoped task. |
| Full TAG implementation or graph learning | Defer. Typed time-indexed records and source relationships suffice for the deliverable; can export graph structure later. |
| Specialist-only production system | Retain as baseline/fallback, not the primary research goal. It lacks protocol-aware synthesis and uncertainty interpretation. |
| Extensive independent perception benchmarking | Defer. Historical results suffice for the current decision; prioritize final system behavior. |

The prior experiments do not scientifically refute these approaches in general. The above decisions concern feasibility, evidence available and relevance to the current deadline.

## 13. Implementation schedule and deliverables

| Day | Required milestone |
|---|---|
| 1 | Verify specialist caches/media/SOP/annotations; create evidence index and ten representative training examples; agree schema, settings and budget. Build CPU-only specialist baseline and log contract. |
| 2 | Implement frozen text planner, local evidence retrieval and visual documentation; run the fixed frozen validation panel. Produce the first integrated log before committing to training. |
| 3 | Conditional fresh LoRA training (one epoch; second only if justified). Export checkpoints, logs and selected result. If SFT is not warranted, proceed with frozen model. |
| 4 | Finish integration, priority/routine scheduling, merge logic and provenance; verify on complete recordings. |
| 5 | Execute matched S0/S1 and conditional S2 evaluation, with targeted visual review. Stop GPU after verified reports/checkpoints. |
| 6–7 | Final report, qualitative examples, presentation, reproducibility package and contingency. Edited-video extension only if the minimal system is complete and resources remain. |

Deliverables:

- Versioned evidence index and input schema, SOP mapping, sampling plans and target lineage; frozen dataset manifests and selected IDs.
- Reproducible offline pipeline accepting recording identity, expected protocol, specialist predictions and original video. Cache-backed mode explicitly labeled where relevant.
- Frozen-model and conditional LoRA configurations, prompts, checkpoint registry and raw predictions.
- At least two complete chronological execution logs (JSON + readable table), with evidence traceability and coverage gaps.
- Comparative metric tables, cost measurements, representative success/failure cases and explicit limitations.
- Final report/presentation documenting the pivot from standalone perception to protocol-aware integration, not concealing negative Phase II outcomes.

## 14. Open implementation decisions and pre-launch checklist

The user agreed to the architecture and asked for this document. The following details are proposals, not completed engineering work. Resolve them before implementing or running new training.

- Confirm recording-wide cache locations, source schemas, actual confidence availability, media identity, SOP source/step mapping and the availability of official test predictions.
- Review ten real examples with source evidence and derived reference descriptions; decide whether involved-object and execution-description targets are sufficiently meaningful. Do not fabricate results or verified error labels.
- Freeze the exact named JSON schema, optional-field/null policy, candidate ownership and cross-window merge policy, evidence reference semantics and prompt version.
- Freeze the proposed 150-example maximum, actual routine/conflict mix, training/validation IDs, frame representation, sampling budget, token ceilings and early stop criteria.
- Confirm the five-hour proposed total GPU cap (or a user-approved alternative), with reserved recording-level inference time. Measure actual throughput and reduce scope if needed.
- Decide whether the frozen baseline already satisfies the practical requirements. SFT is conditional, not an obligation.
- Reuse verified runner, environment and backup policy. Any code, dataset or configuration changes must receive separate versioned names and preserve existing artifacts.
- If a dependency cannot be resolved within one day, prefer a transparent reduced demonstration on available normal recordings to restarting the broader research program.

**Current status:** No Phase III data generated, code edited, GPU jobs started, or new evaluation executed in preparing this plan. The VM filesystem, media bytes, current repository checkout and cache completeness have not been live verified. The source archives contain historical annotations/predictions and reports, not direct visual adjudication. Literature supports the design principles; the proposed Phase III architecture remains untested.

## 15. References

### Internal project records

- **[P1]** `2026-12-03_ACTIVE_LabCV_Post_M1_Handoff(1).md`, particularly §§3, 5, 7–10. Original v2.10 implementation, split, conditions, M1 audit, and superseded proposals.
- **[P2]** `LabCV_epochs1-3_CPU_audit (1).zip`. Original M1/B0/B1/B2 predictions, reports, scripts and derived diagnostics. See the archive README and derived metrics.
- **[P3]** `phaseI-minimal-v1-results.tar.gz`. Frozen diagnostic results; see `phaseI-minimal-v1-evaluation/metrics.csv`, `coverage.json`, `evaluation_notes.json` and case outputs.
- **[P4]** `PhaseII_action_results.tar.gz`. Action adapter, completed step 42, selected epoch 3. See `report/summary.json`, `selection_result.json`, `token_comparison.json` and validation cases.
- **[P5]** `PhaseII_object_results.tar.gz`. Object adapter, completed step 21, selected epoch 1 (step 7). Same report/case structure.
- **[P6]** `PhaseII_temporal_results.tar.gz`. Temporal adapter, completed step 30, selected epoch 2 (step 20). Same report/case structure.
- **[P7]** Phase II post-run analyses and Phase III design discussion, December 4–5, 2026. Source of the post hoc repetition, temporal-prior and convergence diagnostics, and the agreed shift to protocol-conditioned execution documentation. These are discussion records, not new experiments.

### External research

- **[R1]** *FineBio: A Fine-Grained Video Dataset of Biological Experiments with Hierarchical Annotation.* International Journal of Computer Vision, 2025. https://doi.org/10.1007/s11263-025-02523-2
- **[R2]** Zhu et al. *Deformable DETR: Deformable Transformers for End-to-End Object Detection.* ICLR, 2021. https://arxiv.org/abs/2010.04159
- **[R3]** Zhang, Wu and Li. *ActionFormer: Localizing Moments of Actions with Transformers.* ECCV, 2022. https://arxiv.org/abs/2202.07925
- **[R4]** Li et al. *MS-TCN++: Multi-Stage Temporal Convolutional Network for Action Segmentation.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 2023 (online publication 2020). https://doi.org/10.1109/TPAMI.2020.3021756
- **[R5]** Krishna, Hata, Ren, Fei-Fei and Niebles. *Dense-Captioning Events in Videos.* ICCV, 2017. https://doi.org/10.1109/ICCV.2017.83 ; project: https://cs.stanford.edu/people/ranjaykrishna/densevid/
- **[R6]** Zeng et al. *Socratic Models: Composing Zero-Shot Multimodal Reasoning with Language.* ICLR, 2023. https://socraticmodels.github.io/
- **[R7]** Wang et al. *VideoAgent: Long-form Video Understanding with Large Language Model as Agent.* ECCV, 2024. https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/10325_ECCV_2024_paper.php (distinct from the similarly named memory-augmented VideoAgent paper).
- **[R8]** Wang et al. *VideoTree: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos.* CVPR, 2025. https://arxiv.org/abs/2405.19209
- **[R9]** Bai et al. *Qwen3-VL Technical Report.* 2025, arXiv:2511.21631. https://arxiv.org/abs/2511.21631
- **[R10]** Dettmers, Pagnoni, Holtzman and Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS, 2023. https://arxiv.org/abs/2305.14314
- **[R11]** Peddi et al. *CaptainCook4D: A Dataset for Understanding Errors in Procedural Activities.* NeurIPS Datasets and Benchmarks, 2024. https://captaincook4d.github.io/captain-cook/
- **[R12]** *A Closer Look at Debiased Temporal Sentence Grounding in Videos: Dataset, Metric, and Approach.* arXiv:2203.05243, 2022. https://arxiv.org/abs/2203.05243

External references were checked against publication/project metadata for this document. They are used for design rationale, not as numerical evidence for our own system. Internal historical metrics come from the available handoff and archived reports, with exploratory analyses identified separately.
