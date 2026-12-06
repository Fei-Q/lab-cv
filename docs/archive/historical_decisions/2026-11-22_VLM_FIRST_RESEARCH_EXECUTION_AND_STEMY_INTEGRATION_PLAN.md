> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28).** This file is preserved as historical documentation/index material. Any earlier claims that it is the current or authoritative implementation plan are superseded. See **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Existing historical content below remains unmodified for provenance.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md). Original status labels below are retained as historical context.

---

# [SUPERSEDED] SteMy Lab-CV: VLM-First Research Execution and SteMy Integration Plan

**Document type:** Research execution plan and methodological decision addendum  
**Date:** 2026-11-22  
**Status:** **Agreed working plan; methodological hypotheses and implementation choices remain subject to experiments**  
**Project:** COMS 4991-10 Computer Vision / SteMy laboratory-video understanding  
**Purpose:** Specify what to build and train next, why each experiment is necessary, how to compare it fairly with existing work, what could constitute a defensible research contribution, and how the resulting evidence feeds into SteMy. This is both a technical handoff and an explanation of the scientific rationale.  
**Parent decision:** [2026-11-15 ACTIVE offline VLM protocol roadmap](2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md). This document *refines its research methodology and priority*, especially the interpretation of LoRA fine-tuning, without overriding its offline-first product goals, split restrictions, or evidence-provenance requirements. If future changes create contradictions, record an explicit new architecture decision rather than silently treating both as current.  
**Related evidence:** [Topic 01: laboratory AI systems](../../references/01_laboratory_procedure_understanding.md), [02: temporal action methods](../../references/02_video_action_temporal_models.md), [03: video-language models](../../references/03_video_language_models_grounding.md), [04: hand/object perception](../../references/04_hand_object_perception.md), [05: procedure/error reasoning](../../references/05_procedural_reasoning_errors.md), [06: datasets and evaluation](../../references/06_datasets_evaluation_generalization.md).

---

## 0. Executive decision

**Continue VLM-first.** The initial system uses a raw-RGB/video-language model (VLM) as the primary perceptual and semantic engine. **Do not introduce a separate traditional temporal action detector, YOLO pipeline, hand tracker, or multi-agent ensemble at the outset.** Previously trained specialist models are not the next workstream. This is a scope choice, *not* a claim that specialist CV is inferior. Reconsider it only after a documented VLM failure makes a specialist justified.

**The immediate objective is to reconstruct observed laboratory execution**, from uploaded video to:
1. **Procedural steps:** what broad laboratory step was performed, with start/end times.
2. **Atomic operations:** potentially concurrent, hand-specific verbs, manipulated and affected object categories, and temporal intervals.
3. **Execution history:** a reconciled timeline that distinguishes visible action from intended protocol and unresolved evidence.
4. **Experiment documentation:** scientist-reviewable notes whose factual assertions link to video times and, later, separately sourced instrument or user confirmations.

**The methodological objective is not “fine-tune Qwen on FineBio.”** LabOS and IRIS have already adapted Qwen VLMs using FineBio-related supervision. A new ordinary LoRA run is **our controlled task-adapted baseline and prerequisite engineering**, not a novelty claim. Our prospective research question is whether a **coverage-aware, evidence-grounded VLM procedure** can improve exhaustive atomic-event recall and unsupported-claim precision by requesting and verifying relevant visual evidence, relative to single-pass and simple coarse-to-fine VLMs **at matched input/compute budgets**. The exact method remains to be designed following error analysis; novelty/performance must be demonstrated, not asserted.

### What we are *not* doing yet

- Training a new temporal action detection backbone or building a traditional detector → VLM cascade.
- Training multiple agents merely to divide one recognition prompt.
- Claiming laboratory error detection from mostly correct FineBio demonstrations; a missing visible action is not necessarily a proven protocol omission.
- Building a real-time assistant, robot controller, full protocol graph parser, or autonomous scientist before the offline observation layer works.
- Assuming FineBio results alone demonstrate transfer to new protocols, equipment, laboratories, or physical outcome verification.

### Vocabulary to prevent category confusion

| Term | Meaning in this plan | Requires training now? |
| --- | --- | --- |
| **Foundation/general VLM** | Existing visual-language checkpoint, e.g. Qwen2.5-VL-7B or Qwen3-VL-8B | No, for baseline inference |
| **Laboratory-adapted VLM** | Existing FineBio/JoVE-adapted model such as LabOS; IRIS is another FineBio-adapted example | No, if evaluating released weights |
| **Our task-adapted VLM** | A chosen open foundation VLM trained by us to emit *all events in an untrimmed video window* | Yes, LoRA supervised fine-tuning (SFT) |
| **Single-pass VLM** | Fixed frames/window → one model generation of steps and operations | No additional model necessarily |
| **Hierarchical or multi-pass VLM** | Broad video inspection followed by detailed reinspection using the same or another VLM | Can be inference-only |
| **Adaptive visual inspection** | Choosing *which* original-video intervals/resolutions to re-examine based on evidence/coverage needs | Initially rule-based or prompted; learnable later |
| **Evidence verifier** | Checks whether a proposed event/role/time is actually supported by original footage and can abstain | Initially frozen VLM; optional trained component |
| **Temporal action detector** | Typically a distinct specialist CV model predicting scored `[start,end,class]` intervals from features | **Not included in the initial research architecture** |

## 1. Literature-based positioning and novelty boundary

**LabOS** releases a Qwen2.5-VL-7B LoRA adapter trained on FineBio and JoVE for laboratory-oriented tasks, including monitoring and step identification. Its FineBio exposure makes evaluation on the project's official FineBio validation/test recordings **potentially contaminated for that checkpoint** unless identical trial exclusion can be verified. The published LabOS evaluation tasks are not identical to exhaustive FineBio atomic-event detection. [Model card](https://huggingface.co/cong-lab/labos-vlm-7b).

**IRIS** already implements FineBio-derived Qwen2.5-VL-3B LoRA SFT for structured laboratory action descriptions, and demonstrates batch/live logs and report output. Its documented SFT preparation filters action segments to **0.5–3.0 seconds**, samples **four frames per segment**, and predicts fields such as verb/tool/target/context for selected segments; this does **not** evaluate exhaustive discovery of every event from arbitrary untrimmed windows. Its second branch also combines VideoMAE-v2 and Qwen through prompt injection or learned visual feature fusion. Do not claim novel **FineBio → Qwen LoRA → action JSON** or generic “specialist encoder + VLM.” [IRIS project](https://github.com/EPFL-AI-Team/IRIS); [IRIS dataset instructions](https://github.com/EPFL-AI-Team/IRIS/tree/main/sft-vlm-finetune/dataset).

**FineBio** provides a uniquely relevant laboratory hierarchy and human-labeled hand/verb/manipulated/affected intervals. Its purpose and closed-set ontology enable controlled measurements; it is not a complete real-world error or chemistry-outcome dataset. The existing data audit counted **226 recordings, 3,541 step intervals, 50,659 atomic intervals**, including **3,715 atomic events under 0.25 s**. Those brief intervals make video sampling a concrete testable bottleneck. Figures are from the project's existing audit and should be linked to its exact version when publishing. [Official dataset](https://github.com/aistairc/FineBio).

**Newly relevant competing research** further narrows novelty:
- [EgoActionBench](https://arxiv.org/abs/2611.03646) (2026 preprint) already studies temporally localized atomic actions by left/right/both hands in continuous egocentric video, with dense action-captioning models. **Per-hand dense event lists alone are not novel.**
- [VideoZoomer](https://proceedings.iclr.cc/paper_files/paper/2026/hash/221b2665260a582f7eb821b9871e8001-Abstract-Conference.html) (ICLR 2026) learns to seek temporally zoomed evidence during video understanding. [SlowFocus](https://arxiv.org/abs/2602.03589) studies dense sampling around query-related video intervals. **Coarse-to-fine resampling by itself is not novel.**
- [TimeLens](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_TimeLens_Rethinking_Video_Temporal_Grounding_with_Multimodal_LLMs_CVPR_2026_paper.html) studies VLM temporal grounding and training. [CounterVid](https://aclanthology.org/2026.emnlp-main.1389/) studies counterfactual video/action-temporal hallucination training. **Timestamp SFT and negative/counterfactual evidence training by themselves are not novel.**
- [Proteomics laboratory agents](https://doi.org/10.1038/s44320-025-00179-1) and [Agentic Lab](https://doi.org/10.1101/2025.11.11.686354) show human-facing protocol tracking, laboratory notes, tool access and contextual guidance. **A visual notebook or agent interface alone is not a unique research contribution.**

**Gap worth measuring, not yet a proven unclaimed novelty:** simultaneous improvement in (i) exhaustive fine/short operation coverage, (ii) temporal and role accuracy, (iii) explicit evidence support/appropriate abstention, and (iv) usable full-session records, under a controlled frame/token budget and on unseen videos. Before claiming a new method, compare our design with these closest papers at the *method level*, not just by model scores.

## 2. Target task and example

**Input:** Original first-person RGB laboratory video, frame timestamps, optional readable reference protocol. Initially use FineBio's first-person (FPV) videos; other views are optional later.  
**Primary output:** Two lists of timestamped *observed* video events, then a reconciled event ledger.  
**Secondary output:** Experiment note supported by those events; annotations may carry separate user/instrument provenance.

Illustrative event, **not a real annotation**:

```json
{
  "video_id": "example_video",
  "event_type": "atomic_operation",
  "start_s": 12.40,
  "end_s": 12.85,
  "verb": "press",
  "hand": "right",
  "manipulated_object": "pipette",
  "affected_object": null,
  "evidence": {"modality": "video", "start_s": 12.2, "end_s": 13.0},
  "observation_status": "predicted",
  "raw_prediction_id": "example_only"
}
```

A `null` role means not resolved by the evidence, **not** that no object exists. The event's `predicted` status is not proof of correct execution. Model-generated numerical confidence, if present, is *not* automatically a calibrated probability. Multiple operations may overlap, including between hands. The protocol may say the operator should dispense 20 µL of reagent A; the video alone may justify only *a pipette movement*, not that quantity, chemical identity or a successful transfer.

**Core research distinction:** a clip deliberately centered on a ground-truth action tests **classification of a known event**; an arbitrary untrimmed window tests **event discovery, count, labels and temporal localization**. Our training/evaluation must emphasize the latter. Avoid leaking ground-truth action centers or next-step labels into inference inputs.

## 3. End-to-end experimental architecture

```text
Original MP4 + verified timestamps              Optional protocol text
              |                                        |
          Video loader                             (separate prior)
              |
      Sliding time windows, sampled RGB frames
              |
              v
        [PRIMARY VIDEO-LANGUAGE MODEL]
          |    predicts all visible events in window
          v
   Step list + atomic event list + evidence claims
          |
          |         [POTENTIAL METHOD, AFTER BASELINES]
          +--------> find uncertain/undercovered intervals
                        | read more ORIGINAL frames
                        v
                    [VLM reinspection]
                        |   verify / amend / abstain
          <-------------+
          |
    Validate schema, map clip→source seconds,
    reconcile duplicates, preserve overlaps/conflicts
          |
       Observed execution ledger
          |               Optional protocol  Optional user/instrument facts
       expectation          (separately attributed)
          |                  /
          v                 v
       Reconciled procedure history
          |
       SteMy reviewable timeline + evidence-linked lab note
```

The diagram describes **logical operations, not mandatory separate neural networks**. The reinspection and verification calls can initially use the **same VLM checkpoint**. Data conversion, schema checks, interval merging and user amendments should be deterministic code first. Later agentic features consume the ledger; they should not silently rewrite underlying observed events.

## 4. Stage 0: Reuse and validate the existing input/evaluation pipeline

**What:** Use the existing `scripts/finebio_vlm_data_eval.py` and Drive-hosted FineBio videos; do **not** recreate all video preprocessing. The existing utility implements dataset auditing, annotation parsing, sliding-window preparation, clip-relative targets, optional ffmpeg clip materialization, clip-level scoring and diagnostic recording-level evaluation. **The evaluator's saved oracle scores verify plumbing, not real model performance.**

**Why:** Model comparisons are uninterpretable if different models receive different frames, if clips are shifted relative to labels, or if event matching drops left/right concurrency.

**Actions:**
1. Confirm the Drive/Colab mount path and the 161/30/35 FPV video inventory, participant IDs, protocol IDs, timestamp conventions, frame rate/duration, and 226 annotation matches. Record manifest hashes and paths, not sensitive video copies in Git.
2. Verify a few representative clips *visually*: frame timestamps versus step boundaries; short presses/releases; simultaneous hand labels; clips crossing annotation boundaries. Keep a compact human-readable evidence sheet.
3. Use a **single reusable clip manifest** for all models. Every sample stores `video_id`, source start/end, extracted-frame PTS/timestamps, actual resolution, task, source path, and clip-relative reference labels. Keep original global event times for later merging.
4. Create a neutral event output schema and strict parser. Separate malformed JSON, unrecognized ontology terms and valid unknown fields. Do not silently map vague text to a correct FineBio class.
5. Make the evaluator enforce missing-window counts and the final split lock, and test that time shifts, wrong hand and swapped verbs produce the expected score degradation.

**Deliverable:** Versioned dataset manifest, fixed validation subset IDs, working synchronized frame/annotation visualization, evaluation smoke tests. **Gate:** no unverified time offsets, participant leakage or target labels in model input.

## 5. Stage 1: Run existing VLMs, **without training**

**What:** Measure existing capabilities with video-only prompts and the same frame/window policy.

| Candidate | Meaning / purpose | Interpretation |
| --- | --- | --- |
| **Qwen2.5-VL-7B-Instruct** | Unadapted general VLM; matched backbone for LabOS | Main comparable foundation-model baseline |
| **LabOS-VLM-7B adapter** | Already laboratory-LoRA-trained on FineBio + JoVE; we do **not** update it | Laboratory adaptation reference; FineBio overlap must be flagged |
| **Qwen3-VL-8B-Instruct** | Newer general-purpose video model | Stronger/different foundation-model candidate if compute permits |
| **IRIS released FineBio Qwen model** | Existing video-to-structured-action comparator; optional after pipeline works | Direct prior-art comparator, not independent if its training includes eval footage |

**How:**
1. **Smoke:** load Qwen2.5-VL in Colab, run the **six prepared diagnostic clips**, inspect *raw output* and JSON parse behavior. Use real model predictions, not the saved GT oracle fixture.
2. **Matched diagnostic subset:** predeclare the same seven validation recordings (one from each protocol) and sample fixed windows. Start with **step windows ~16 s, stride ~8 s, ~2 sampled FPS** and **atomic windows ~6 s, stride ~3 s, ~2 FPS**. These are *starting policies*, not empirical optima or requirements; fit the actual visual-token/GPU budget. Record the exact input frames passed by each model-specific processor.
3. Prompt for all visible step/operation events, their relative times, hand and roles. Record *raw text*, parsed JSON, inference latency, GPU-memory use, all frames and prompts, checkpoint/revision and software environment.
4. Compare **video-only** first, then video + correct protocol. On a fixed small diagnostic set, compare an incorrect plausible protocol to measure whether text changes purported visual observations.
5. Convert clip-relative predictions to recording seconds, merge duplicate window predictions while preserving competing hypotheses, and evaluate against human annotations.
6. Expand the practical candidate(s) to **all 30 validation videos** after the small run passes. Do not inspect or tune on the 35 final test videos.

**Why these particular tests:** Qwen versus LabOS reveals the behavior of an existing lab adapter, but *not* clean out-of-sample transfer for LabOS if recordings overlap. Qwen3 tests whether general model advances are preferable to this existing specialization. Matched inputs prevent a higher frame budget from masquerading as superior model quality.

**Deliverable:** Reproducible raw predictions, canonical event files, metric table, sample overlays and manual error taxonomy. **Gate:** valid real outputs and a defensible primary failure mode, not necessarily a high benchmark score.

## 6. Stage 2: Train **our task-specific VLM**, not just another LabOS copy

**Why train at all?** Existing LabOS monitoring and IRIS's event-centered SFT do not automatically solve exhaustive action *discovery* in arbitrary continuous windows. We need a supervised reference for *our task*, and an experimentally matched checkpoint to test any later method. **This SFT is infrastructure/baseline work, not the proposed novelty.**

**Starting model:** Choose the most practical open model from Stage 1, preferably a clean general checkpoint with verified video support and usable training tools. Qwen2.5-VL-3B is a lower-cost **pipeline smoke-test**, 7B a possible main model, and Qwen3-VL another candidate if its training recipe/resources permit. Do **not** start from LabOS if the aim is to attribute improvements to our defined training and preserve a clean split.

**Construct training windows from the official 161 FineBio training videos:**

| Window type | Example initial setting | Target and rationale |
| --- | --- | --- |
| Step-level | 16 s, stride 8 s, 1–2 FPS | All visible coarse steps including partial/boundary instances |
| Atomic-level | 6 s, stride 3 s, initially 2–4 FPS | **All** overlapping hand-specific actions, their verb/object roles and intervals |
| Fine-motion diagnostic | 1–2 s, 8–16 FPS on selected *training* windows | Test visibility of subsecond motions, **not** the sole inference/training distribution |
| Joint step + atomic | 8–16 s as budget permits | Learn consistent hierarchical output once separate tasks are stable |
| Background/transition | Sample from natural windows, including none/uncertain outcomes | Avoid the shortcut that every clip contains a centered known action |

The converter crops overlapping reference intervals *to the visible window* but preserves original event coordinates and truncation flags. Do not omit sub-0.5-s actions by copying IRIS's filter. Do not treat every overlapping window as an independent experimental subject. Balance rare classes/short durations in **training only**, without biased evaluation sampling.

**Training procedure:**
1. Start with a few hundred training windows to validate batching, backpropagation, checkpoint/resume and JSON format; this is a **technical smoke test**, not a reported result.
2. Run a modest pilot using **training recordings only** across protocols, evaluating on a **fixed validation subset**. Compare against the **same unmodified foundation VLM**, with identical evaluation inputs.
3. Train from the **complete 161-recording training partition** using LoRA SFT. First try a frozen visual tower and modest video token/frame budgets, and optionally quantization/gradient accumulation. Tune actual settings to available VRAM and validated software support. Do not assert that a 7B video run fits a single Colab L4 without checking.
4. Use short step and atomic targets first; add joint event-list targets if model quality and memory permit. Track per-epoch validation action recall/localization, not only token loss or JSON well-formedness. Begin with ~1–2 epochs and extend based on observed trends.
5. Save the base checkpoint identity, adapter weights, best/last/resumable training states, seed, manifest/version, data-sampling policy and complete evaluation traces.

**Gate:** A working trained VLM and a *measured* baseline improvement or informative negative result on task-relevant validation metrics. An ordinary LoRA score alone is **not** the publication claim.

## 7. Stage 3: Select and develop **one** VLM-centered research method

**Do not choose the solution before diagnosing errors.** Candidate methods below are conditional. The leading hypothesis combines **coverage-aware reinspection** and **evidence-supported event checking**, but first isolate each and compare with simpler alternatives.

### 3A. Adaptive temporal reinspection (if short-event recall or timing fails)

**Question:** When the initial VLM scans a window at low/medium FPS, *where is additional original-video evidence actually needed*, and can we allocate that evidence more effectively than uniformly increasing FPS?

**Simplest implementation (no new network):**
1. Run a broad, timestamped pass; retain events, candidate intervals, gaps, unstable boundaries and unknown/uncertain regions. **Treat generated “confidence” with skepticism** unless calibrated.
2. Define an inspection budget (e.g., total decoded frames or visual tokens per recording).
3. Select short intervals for more original frames, according to an explicit **coverage policy**. Candidates can include potential events, transitions and time spans with **no claimed event**, not only high-confidence predictions. This reduces the risk that the system never revisits missed actions.
4. Re-run the same VLM on the detailed frames and request only evidence-relevant corrections, with both old and new observations kept in the raw audit trail.
5. Evaluate whether gain comes from *selection* rather than simply spending more inference compute.

**Potential learned extension:** Train a small VLM-attached policy or use verifiable reward/feedback to choose which intervals to revisit. It must compete against uniform extra sampling, random interval selection, and a fixed two-pass “zoom in on predicted events” strategy. **VideoZoomer and SlowFocus already study temporal focusing**; “we inspect some frames again” is not novel.

**Risk:** Event count/gap/entropy heuristics can reflect language priors rather than missed visual evidence. Detailed reinspection can also increase hallucination or duplicate events. Report both recall and false-positive rates at fixed cost.

### 3B. Event-evidence verification (if claims are fabricated or roles unsupported)

**Question:** Does each candidate `[verb, hand, object roles, time interval]` actually follow from the video, or is it a plausible description induced by protocol context?

**Simplest implementation (same VLM, no new weights):**
1. Receive a candidate event and the original local footage, but ask a **neutral** visual question; avoid simply requesting “confirm that the model was right.”
2. Return one of **supported**, **contradicted**, **insufficient evidence**, with a source time range and possibly revised role/time fields.
3. Retain both the original and revised claim. Do not silently convert “uncertain” into “absent” or promote a protocol-suggested event into “observed.”
4. Audit whether this decreases unsupported events **at a fixed recall**; check that accurate rare actions are not over-rejected.

**Potential trained extension:** Create controlled claim/video pairs from training annotations: correct event descriptions, shifted intervals, swapped hands, plausible wrong verbs and role substitutions. **Verify** that negative claims actually contradict visible evidence. Training can be contrastive, preference-based or supervised; pick the least complex warranted form. **CounterVid already uses counterfactual action/video training**, so this is not novel by itself.

**Key limitation:** Verification only of previously proposed claims cannot recover *missing* events. Couple it with separate **temporal coverage checks** if omission recall is the problem.

### Method selection gates

| Error found after Stages 1–2 | Preferred next test | Control needed to make a research claim |
| --- | --- | --- |
| Many short true operations unreported | 3A, denser local inspection | Equal-frame/token uniform FPS and random reinspection |
| Correct verb but wrong boundaries | Temporal grounding/timestamp supervision (e.g., TimeLens-inspired) | Same video frames and output length, alternate timestamp loss |
| Wrong hands or manipulated/affected object categories | Targeted visual crops/role supervision within VLM | Same backbone and pixel budget, ungrounded prompt baseline |
| Unsupported events or protocol-prior completion | 3B, neutral evidence verification | Simple prompt-only verifier and correct/incorrect protocol swap |
| Both missed and fabricated events | Coverage-aware reinspection + verifier **after separately testing each** | Cost-matched simple two-pass baseline and isolated ablations |

**Stage 3 deliverable:** A precisely specified intervention and implementation; ablations showing whether it improves **held-out full-recording atomic-event recall/precision, strict hand/role agreement and temporal accuracy**, with cost and negative controls. If no variant improves beyond a basic VLM, report that result and avoid inventing architectural complexity.

## 8. Evaluation contract: claims we can and cannot make

**Splits and grouping:** Use all **161 FineBio training videos** for main SFT, **30 validation videos** for hyperparameter/model and method selection, and **35 untouched test videos** once the method/metrics are frozen. Keep participants and synchronized views grouped. For quick debugging, a fixed seven-protocol validation subset is acceptable **only as diagnostic**, not a replacement for full evaluation.

**Primary FineBio-oriented metrics:**
- **Step localization:** segmental F1 at tIoU 0.10/0.25/0.50/0.75, frame accuracy and edit score, with declared background rules.
- **Atomic operations:** event-level precision/recall/F1 at multiple tIoU thresholds; verb, hand, manipulated/affected roles both separately and as **complete joint matches**; ability to retain overlapping left/right actions.
- **Temporal detection mAP:** only if the model supplies a **valid ranking/confidence score** and our evaluator has been reconciled with official FineBio 101-point AP, grouping and label policies. Otherwise report event P/R/F1 and explicitly avoid mAP equivalence claims.
- **Short-event slices:** group by `<0.25s`, `0.25–0.5s`, `0.5–1s`, and `≥1s` where counts permit; evaluate omissions, time error and role accuracy.
- **Hallucination/coverage:** unsupported events per minute, event recall, windows with no predicted events, step claims with no visual evidence, correct abstention where adjudicated.
- **System costs:** actual frames, pixel/token budget, GPU-memory peak, compute time, total inference calls; report accuracy versus budget rather than only peak accuracy.

**Manual review:** Predeclare examples of true/false positives, missed short actions, ambiguous role assignments, occluded motions and swapped-protocol failures. Annotators should distinguish *unobservable* from *proven absent* and, where feasible, review without seeing model labels first. Report adjudication limitations.

**Controlled comparison matrix:**

| ID | Condition | Purpose |
| --- | --- | --- |
| **V0** | General VLM, one pass, fixed RGB windows | Pretrained capability |
| **V1** | Existing LabOS or IRIS adaptation, identical inputs | Prior-art diagnostic (note FineBio exposure) |
| **S0** | Our task-specific dense-event SFT, same fixed windows | Benefit of *our supervision/target*, not novelty |
| **C0** | S0 + uniformly more frames under budget | Does simple extra visual evidence suffice? |
| **C1** | S0 + conventional two-pass targeted temporal zoom | Does naive hierarchy suffice? |
| **M1** | S0 + proposed coverage-aware inspection | Effect of new selection/coverage mechanism |
| **M2** | S0 + neutral verifier | Effect of checking claims |
| **M3, conditional** | S0 + combined M1 and M2 | Are gains complementary, with measured cost? |
| **P0/P1** | Video-only vs video+correct protocol; small swapped-protocol control | Detect expected-action hallucinations |

Do **not** assume these runs all need to happen: prioritize a small number that isolate the chosen mechanism. For fair comparison, hold source video/ontology, evaluation split, prompts where possible, and decoding fixed; log exceptions where processor differences prevent exact equality.

**External validation:** FineBio's participant-disjoint split tests new performers in a familiar environment, **not** new labs. Later use [LSV](https://huggingface.co/datasets/cong-lab/lsv) for its **native step/monitoring questions**, [ProBio](https://probio-dataset.github.io/) for its distinct protocol-context task, and [EgoActionBench](https://arxiv.org/abs/2611.03646) for general per-hand dense captions *if license and mapping allow*. Do not compute FineBio atomic mAP on datasets without equivalent labels. The strongest SteMy-specific external test is **new authorized laboratory footage with independent human event annotations**, grouped by participant/session/site. Check contamination, permissions and rights before redistribution or cloud upload.

## 9. Stage 4: Offline executed-procedure reconstruction

**What:** Turn independent window predictions into one source-aware experimental history. At first, **ordinary deterministic Python**, not another neural network.

**Required behavior:**
1. Map clip-relative times into source recording time using stored offsets and decoded timestamps.
2. Merge duplicate predictions from overlapping windows; preserve overlaps of genuinely simultaneous left/right events. Preserve disagreements and competing event hypotheses rather than forcing a single confident action.
3. Associate atomic operations with plausible procedural steps by temporal overlap and optional protocol definitions. If ambiguous, mark the association unresolved.
4. Maintain **two separate ledgers**: **observed execution** (video predictions + evidence) and **protocol expectation** (what instructions say should occur). `not_observed` is not automatically `omitted`.
5. Attach source video IDs/time spans, original response IDs, model versions, uncertainty, and review/edit history to each claim.
6. Generate readable notes only from the reconciled event ledger, with citations to footage and clearly separated externally confirmed facts. Do not invent volume, sample identity, instrument outcome or assay success based on typical protocol steps.

**Deliverable:** `video → canonical events JSON → reviewable timeline → evidence-linked draft lab notes`, with representative human-audited recordings. **Gate:** a user can inspect and correct an assertion and navigate back to relevant frames.

## 10. Stage 5: SteMy integration and later capabilities

| Time horizon | SteMy-facing functionality | Dependency and evidence requirement |
| --- | --- | --- |
| **First integration** | Upload recording; view annotated steps/atomic events; edit evidence-linked note | Reliable offline observed-event extraction, timing, source citations |
| **Protocol tracking** | Show observed versus prescribed steps, progress, unresolved states | Observation/expectation split; no automatic omission claims on occluded footage |
| **Researcher collaboration** | Ask questions about past experiments; approve/revise logs | Stable evidence ledger, edits with provenance, retrieval grounded in actual source |
| **Instrument + ELN evidence** | Associate actual device readings, sample IDs and metadata with visual events | Typed external-tool results; distinguish instrument-verified from inferred |
| **Mistake identification** | Detect defined wrong/missing/order actions with calibrated warnings | Separate error-annotated benchmark and realistic false-alert prevalence |
| **Live guidance** | Causal streaming interpretation, timely advice/alerts | New latency/prefix benchmark, explicit evaluation for lack of future frames |
| **Broader scientific agents** | Hypothesis queries, follow-up experiment planning, automated workflows | Consume audited experimental facts; do not treat generated plans as evidence of completed action |

Agentic systems such as LabOS, Agentic Lab and the proteomics assistant already demonstrate portions of these features. SteMy's distinct contribution must be established through *measured accuracy, provenance, usability, transfer or method*, not the presence of an agent wrapper.

## 11. Concrete next implementation order and deliverables

### Immediate work (next Colab/repository task)

- [ ] **Read existing preparation artifacts first:** audit JSON, prepared validation samples, stratified manifest and six diagnostic examples. Reuse `scripts/finebio_vlm_data_eval.py`; do not rerun bulk extraction just to begin inference.
- [ ] **Add/run a model-inference notebook:** load Qwen2.5-VL-7B (or practical smaller Qwen for pipeline debugging), ingest an actual prepared clip, sample frames with exact timestamps, prompt, generate raw response, parse into JSON, save run metadata.
- [ ] **Score six real model responses** with the current diagnostic evaluator; review the actual frames and prediction errors. The existing 100% oracle tests were **not** model predictions.
- [ ] **Run a matched Qwen2.5-VL vs LabOS comparison** on a fixed subset; add Qwen3-VL when feasible, retain overlap caveats and identical evaluation windows.
- [ ] **Write a baseline error memo:** dominant failures by step/verb/hand/objects/timing; review subsecond events and prompt-prior effects.

### Next, after baseline inference functions

- [ ] Evaluate the strongest practical base model(s) across **all 30 validation videos**, after stable clip merging and metric checks.
- [ ] Construct **all-training-recording natural-window SFT examples**; conduct a small Colab smoke test, then complete an initial 161-video task-adapted LoRA run.
- [ ] Compare pretrained versus our SFT on identical validation inputs. Record whether improvements reflect action coverage, semantic roles, temporal matching or merely JSON format.
- [ ] Choose **one** hypothesis from Section 7; implement its simplest non-learned control first, then a learned policy/verifier only if warranted.
- [ ] Evaluate full-video execution history and produce the first SteMy-facing timeline/note demo.

### Suggested repository layout (proposals, not claims that paths already exist)

```text
docs/
  2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md
  decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md
  references/01_...06_...
scripts/
  finebio_vlm_data_eval.py             # already exists
  run_vlm_inference.py                 # proposed
  merge_window_predictions.py         # proposed
src/labcv/
  vlm/                                # model-specific adapters, inference/SFT
  data/                               # shared sampler and timestamp mapping
  formats/                            # event JSON parser/validator
  evaluation/                         # official-parity checks and slices
  evidence/                           # reinspection/verification experiments
  protocol/                           # observed-vs-expected execution ledger
experiments/
  configs/                            # fixed run specs, budgets, ablations
  reports/                            # summary metrics and human audits
```

**All experiments must record:** source dataset hashes/split, video and frame sample IDs/timestamps, model base+adapter revisions, prompt, code commit, seed, decoding and frame policy, GPU/device, outputs (raw and parsed), evaluation script revision, resource costs and any manual corrections. Keep copyrighted media and heavy checkpoints out of public Git.

## 12. Decision gates, success and failure criteria

| Gate | Advance when | Do *not* conclude |
| --- | --- | --- |
| **G0: Baseline plumbing** | Real model runs on correctly aligned video; parser/evaluation tests pass | Oracle 100% means model works |
| **G1: Diagnostic comparison** | Fixed model comparisons reveal interpretable failure patterns | LabOS FineBio scores prove unseen-recording transfer |
| **G2: Task SFT** | Dense-event SFT runs and is evaluated against same-base, same-input model | Ordinary FineBio LoRA itself is a unique contribution |
| **G3: Method research** | A specific new mechanism beats straightforward budget-matched alternatives on predeclared metric slices, or a rigorously characterized null result is obtained | More inference calls alone justify novelty |
| **G4: SteMy record** | Scientists can review timestamps, sources, unknowns and corrections in a coherent log | Observing tool motion proves chemical quantity or outcome |
| **G5: Transfer** | Independent annotation/benchmark tests and contamination audit support stated domain claims | FineBio participant split proves performance at new sites |

**Research hypothesis, not a promise:** coverage-aware, evidence-supported reinspection may improve short-event recall and event factuality at a fixed compute budget. **Null outcomes are acceptable evidence** and can redirect us to stronger base VLMs, altered training targets, or, only if demonstrated necessary, spatial/motion specialists. Revisit the architecture explicitly when such evidence arrives.

## 13. Source links and review checkpoints

**Project source of truth**
- [Active November 15, 2026 roadmap](2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md); [source preprocessing/evaluator](../../../scripts/finebio_vlm_data_eval.py).
- [Full literature library index](../../references/README.md), especially Topics [01](../../references/01_laboratory_procedure_understanding.md), [03](../../references/03_video_language_models_grounding.md), [05](../../references/05_procedural_reasoning_errors.md), [06](../../references/06_datasets_evaluation_generalization.md).

**Primary external work to compare before claiming novelty**
1. [FineBio dataset and official implementation](https://github.com/aistairc/FineBio), IJCV 2025.
2. [LabOS-VLM-7B released model card](https://huggingface.co/cong-lab/labos-vlm-7b) and [LSV](https://huggingface.co/datasets/cong-lab/lsv), 2025.
3. [IRIS code and dual FineBio-VLM training/fusion approaches](https://github.com/EPFL-AI-Team/IRIS), 2025 project/2026 demo.
4. [EgoActionBench](https://arxiv.org/abs/2611.03646), Nov 2026 *preprint*. Dense egocentric per-hand actions.
5. [VideoZoomer](https://proceedings.iclr.cc/paper_files/paper/2026/hash/221b2665260a582f7eb821b9871e8001-Abstract-Conference.html), ICLR 2026. Learned temporal zooming.
6. [SlowFocus](https://arxiv.org/abs/2602.03589), Feb 2026 *preprint*. Query-directed local dense visual sampling.
7. [TimeLens](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_TimeLens_Rethinking_Video_Temporal_Grounding_with_Multimodal_LLMs_CVPR_2026_paper.html), CVPR 2026. Video temporal grounding.
8. [CounterVid](https://aclanthology.org/2026.emnlp-main.1389/), EMNLP 2026. Action/temporal hallucination reduction.
9. [Multimodal proteomics lab agents](https://doi.org/10.1038/s44320-025-00179-1), 2025. Scientific notebook/tool integration and error-evaluation limitations.
10. [Agentic Lab](https://doi.org/10.1101/2025.11.11.686354), Nov 2025 *preprint*. Visual protocol context and researcher interaction.

**Reassessment trigger:** Update this document after first genuine Qwen/LabOS validation predictions and a written error analysis. Select the Stage 3 method based on those results, not on a predetermined desire for architectural novelty. Before submitting a publication or course report, independently verify current peer-review status, reproducibility of external results, model/data license conditions, and whether the proposed technical mechanism is distinguishable from newly released work.
