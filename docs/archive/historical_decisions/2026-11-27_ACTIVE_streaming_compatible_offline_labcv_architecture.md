> **DOCUMENT STATUS: [DEFERRED v1] (2026-11-28).** The full streaming-compatible SteMy v1 direction is preserved for later research, but implementation is deferred while the course project builds the CV-guided offline pipeline. The governing near-term implementation plan is **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Prior statements of ACTIVE/CURRENT status below are historical.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md). Original status labels below are retained as historical context.

---

# [DEFERRED v1] SteMy Lab-CV: Streaming-Compatible, Evidence-Grounded Video Understanding and Offline Execution Logs

**Decision date:** 2026-11-27  
**Latest consensus update:** 2026-11-27, Sections 17-25. These update the near-term offline model/evaluation/vocabulary priorities while retaining the longer-term two-speed streaming direction.  
**Status:** APPROVED RESEARCH DIRECTION AND DESIGN PRINCIPLES. IMPLEMENTATION CONFIGURATIONS, NEW GPU RUNS, TRAINING, MODEL DEPLOYMENT, AND COSTS REQUIRE EXPLICIT TASK-SPECIFIC AUTHORIZATION.  
**Owner:** COMS 4991-10 Computer Vision / SteMy laboratory video understanding  
**Supersedes for immediate execution planning:** [2026-11-26 expanded Qwen3-VL pilot evaluation decision](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md). This does **not** invalidate its research/evidence principles or erase its completed pilot; it changes the next practical workstream from frozen-model prompt comparisons to a streaming-compatible system.  
**Build orientation:** Offline-first deliverable, streaming-compatible data and interfaces, eventual selective real-time benchside guidance and AR-glasses integration.  
**Primary background:** [November 22 VLM-first research execution plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [current Qwen pilot findings](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md), [Lab-CV research literature matrix](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0), and verified external primary sources in Section 15.

> **Read this first, including by future AI agents:** The user approved the offline-first, modular research direction; the three complementary evaluation tracks; the hierarchical hybrid vocabulary **direction**; keeping FineBio native annotations intact; incremental independent visual review; and a J0/H0 frozen-8B comparison as a **planned** next research milestone. The user expressly authorized **this documentation update**, not pipeline implementation, code changes, dataset annotation, GPU jobs, training, rentals, model downloads or expenditure. Exact J0/H0 sampling, model settings, budget, evaluation matching rules and review sample remain to be fixed before execution. Sections 17-25 supersede inconsistent earlier near-term implementation priorities, while preserving the overall two-speed streaming research scope. Do not optimize only FineBio F1 or treat unreviewed labels as complete video truth.

---

## 0. Executive decision

The project will pursue a **two-speed, modular, video-first architecture**. It decouples continuously operating, lower-cost perception and procedure-state estimation from slower, selectively invoked, more detailed vision-language interpretation and evidence verification. Both pathways write to a shared, versioned, source-grounded execution ledger.

- **Fast path:** Maintain a causal video buffer, compact visual/motion/event features, provisional current-step state and candidate activity/transition alerts. Use a lightweight VLM or a specialist temporal/visual component when justified. It must keep consuming incoming frames without waiting for a full 8B VLM answer.
- **Detailed path:** Use more expensive video interpretation, potentially Qwen3-VL-8B-Instruct and independently trained task-specific LoRA adapters, for ambiguous intervals, dense action extraction, verification, procedure reconstruction and retrospective/full-recording analysis. Work may run asynchronously, producing delayed revisions with immutable evidence lineage.
- **Common evidence interface:** Timestamped observations, operations, steps, objects/roles, event hypotheses, uncertainty/evidence statuses, sources and revisions. Separate observed execution from protocol expectation and guidance.
- **Initial deliverable:** A working **offline video -> source-linked timeline -> inspectable execution log** that can be evaluated and corrected. Streaming-compatible interfaces are an architectural constraint; an independently validated real-time safety system is **not** an initial acceptance criterion.
- **Future deployment:** Event-triggered and/or periodic responsive procedure alignment and guidance from camera/AR glasses, with local/edge or remote GPU processing and a documented end-to-end latency and false-alert profile.
- **Model strategy:** Use frozen Qwen3-VL-8B-Instruct **provisionally** for the planned offline J0/H0 full-video baselines; stop further narrow Instruct/Thinking and 4B A0/B0 screening. The 4B-Instruct NF4 A0 ten-case run returned no atomic events (nine wholly empty cases), and its B0 VC_003 smoke was also empty; these do not exclude different 4B prompting, quantization or fine-tuning, but no new 4B run is planned. A compact model remains a *conditional* future streaming-fast-path option. Select training backbone/adapters only after failure and resource diagnosis.
- **LoRA strategy:** VideoMind's shared-backbone, independently trained role adapters remain a promising research direction, especially for deep retrospective analysis. **Multiple serial 8B calls on every window are not the proposed streaming critical path**. Initial task-specific training, if authorized, should start with **one** well-motivated adapter; a second adapter is conditional. No requirement to train Planner/Grounder/Verifier/Answerer copies immediately.
- **Optional hybrid CV:** Learned boundary/actionness models, object tracking/contact cues, dual-rate motion features or neural temporal segmentation may replace or augment fast perception after targeted evaluation. No YOLO/optical-flow/temporal-detector cascade is mandatory at inception.
- **Evaluation:** Measure offline reconstruction and time-causal online performance separately; evaluate factual scene understanding, hierarchical operations, evidence fidelity, temporal/procedural accuracy, partial/unobservable events, latency, throughput, stale responses, alert precision, and cost. FineBio is a **starting annotation resource**, not a complete truth or optimization objective.
- **Immediate decision checkpoint:** Define a minimal source-grounded event contract and a fixed J0/H0 *offline* evaluation protocol, then, after separate approval, build a continuous-video frozen-8B baseline and inspect its errors. Streaming skeleton, fast-path feasibility and latency service targets remain later conditional work, not prerequisites to obtaining an offline execution log. No GPU jobs or model training are authorized by this planning decision.

## 1. Project goal, hierarchy of capabilities, and delivery constraints

### 1.1 Research north star

From video of actual laboratory work, reconstruct **what happened, when, by whom/which hand, to which objects, and with what evidential support**. Understand object identities and their relations, overlapping atomic operations, event boundaries and ordering, procedural steps and state changes. Generate a reviewable timeline and laboratory record distinguishing direct visual observation, uncertain inference, protocol expectation and externally confirmed facts. Later applications include source-linked reproducibility auditing, task progression, possible deviations, cross-lab transfer, and context-aware benchside assistance.

The project is **not** defined by a single constrained extraction vocabulary, a single FineBio metric, JSON validity, or perfect classification of known trimmed examples. A plausible procedure is not evidence that a step occurred; a plunger moving is not proof of the chemical identity, measured volume or success of a transfer; absence from annotations is not proof of absence in video.

### 1.2 Near-term vs later outcomes

| Horizon | User-facing capability | Required observations | Major limitation to acknowledge |
|---|---|---|---|
| Immediate engineering baseline | Upload a recording; obtain a time-ordered, evidence-linked log that a researcher can inspect and correct | Coarse and fine events, source times, uncertainty, overlaps | Inference may be offline and delayed; quality is not yet proven |
| Research baseline | Compare frozen, specialized and hybrid models for complete procedure reconstruction | Independent reference review, quantitative performance and provenance | Development results do not prove cross-lab generalization |
| Streaming prototype | Causally update current step and guidance during replay/live capture | Current observations only, bounded delay and state transitions | Delayed/incorrect alerts can undermine usability |
| Benchside/AR pilot | Camera capture + situated step feedback, optional speech and visual overlay | Reliable capture/transport, suitable UX, appropriate low-latency interpretation | Wearable power/network, false positives and privacy constrain deployment |
| Later advanced research | Verified deviation detection, retrospective reproducibility analysis and cross-lab adaptation | Independently validated expected-vs-observed comparisons, relevant error data | Standard correct-execution FineBio annotations do not establish error-detection accuracy |

The offline baseline is not a retreat from the project objective. It supplies a testable evidence ledger and a possible teacher for later efficient streaming models. Conversely, it must not encode privileged future information as an invisible upstream prerequisite of an eventual causal system.

### 1.3 Resources and deployment realities

Limited calendar time and rented GPU compute are first-class design constraints. Training and inference should reuse staged data and published raw predictions wherever possible, maintain pinned code/model configurations, and avoid exploratory full-grid runs without specific value. Initial deployment may assume cloud/local GPU inference. Smart glasses serve primarily as sensing/display clients; onboard large-model inference is **not** a requirement. For an eventual robust benchside assistant, network conditions, battery, power, local privacy, field of view, occlusion and operator feedback matter as much as isolated clip accuracy.

## 2. Historical context and research decisions

### 2.1 Earlier broad roadmap

The November 22 plan identified a VLM-first offline video-to-event-log approach, initially evaluating existing models and eventually training a task-specialized video model. It also proposed adaptive temporal reinspection and evidence verification *conditionally*, rather than a compulsory architecture. Existing conventional-CV experiments and models were to be preserved as historical baselines, not reintroduced as mandatory components. FineBio should retain original **161 training / 30 validation / 35 test recordings** and splits; the untouched test partition remains reserved for final evaluation.

### 2.2 Expanded November 26 zero-shot pilot, now completed in part

The expanded study froze **45 FineBio validation clips** from **23 recordings and five participant IDs**. Each clip is three seconds, with 24 frames sampled at 8 FPS and 448-pixel-high staged imagery. The original annotations include **41 annotation-positive cases and four annotation-empty diagnostics**, 130 fully contained action mentions, and 21 boundary-partial mentions. This is a selected/challenge-enriched **development** set, not random natural prevalence.

- **A0:** Direct action extraction, no paired demonstration.
- **B0:** Chronological observed-description/hand-state followed by final operations, in one generation.
- **C0 (historical):** Single-call graph-first structured representation then operations, discontinued for this pilot because of unreliable nonempty graph/task execution; graph ideas remain in scope.
- **A1/B1:** Genuine training-video one-shot variants prepared but not run. The demonstration answer, particularly tip insertion, was still awaiting visual review. These are **not automatic next experiments** under this decision.
- **Thinking:** Partial 22-case A0 run, with five truncations; user decided not to complete the remaining 23 cases or start B0.

All selected conditions used strict FineBio ten-verb final operations and targeted annotation agreement. This is narrower than the actual project goal.

### 2.3 Results that motivate the pivot

Refer to the [full November 27 pilot report](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) for denominators, raw artifacts, visual-review qualifications and scores. Selected measurements:

| Measurement | A0 Instruct | B0 Instruct | Interpretation |
|---|---:|---:|---|
| Saved cases | 45 | 45 | Identical case IDs and source manifest |
| Schema-valid | 44 | 41 | Format is a separate outcome |
| Operations in valid rows | 244 | 78 | Different event coverage; not automatically different true-event counts |
| Exact duplicated operation records in valid rows | 98 | 1 | A0 runaway repetition is concentrated in five cases |
| Hand+verb micro-F1, 23 strict positive clips | 25.88% | 28.17% | Annotation agreement, not complete scene understanding |
| Mean inference time per 3-second clip | Approximately 21 s | Approximately 21 s | RTX 4090 pilot runtime, implementation-specific |

On the same first **22** cases, Thinking A0 produced **17 schema-valid** records, **five truncations at 4,096 tokens**, **4,940.79 s** total measured inference versus **506.41 s** for paired Instruct A0 (approximately 9.76x), and did not establish superior semantic accuracy.

**System consequence:** At the measured 21 s/clip for a three-second input, a serial call-every-three-seconds 8B pipeline requires roughly seven seconds of measured GPU inference per one second of recorded video, before networking and secondary stages. This implementation **cannot sustain that calling cadence on one equivalent worker**. The calculation does not prove that optimized model serving, shorter outputs, smaller models, caching or batching cannot reduce latency. They must be measured on the actual workload.

**Scientific consequence:** The pilot exposes output repetition, omissions, object-role confusions, incomplete ontology and annotation-visibility limitations. It does **not** isolate whether visual sampling, model perception, representation, language decoding or references dominate. Further prompt A/B tuning is no longer the main development path.

**Subsequent 4B diagnostic (November 27):** A separate frozen Qwen3-VL-4B-Instruct NF4 screen produced 10/10 schema-valid A0 outputs but zero atomic operations, nine entirely empty; a single B0 smoke on VC_003 also returned no observations/actions. One A0 example described visible writing. The matched archived 8B predictions had nonempty content but also schema/repetition problems. Preserve the exact [cross-run synthesis](../../../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md) and [4B findings report](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md). This is an exploratory test of one configuration, not a blanket model-size ranking.

### 2.4 Superseded immediate experimental plan, retained research principles

The November 26 active pilot decision required richer evaluation beyond label F1 and independent, evidence-aware review. Those requirements **remain binding scientific principles**, but the prior sequence of completing further A0/B0/C0/A1/B1 prompt tests before system building is **not** the current execution priority. Preserve exact old scripts, prompt hashes, raw predictions and old documentation. Do not reinterpret them as results of the newly proposed architecture.

## 3. Architecture alternatives, evaluated before choosing

| Architecture | Benefits | Weaknesses relative to SteMy | Current status |
|---|---|---|---|
| One large VLM, full recording at once | Few conceptual components; long-range context | Visual token pressure, fine-motion loss, long generation, poor causal replay, no event-boundary guarantee | Not selected as the only pipeline |
| Uniform overlapping windows, one VLM | No oracle segmentation; easy offline baseline; naturally causal when trailing windows used | Redundant encoding, many calls, duplicates, backlog at current 8B latency | Baseline for offline; unsustainable as high-frequency sole streaming path |
| Serial multi-role/Chain-of-LoRA per window | Role specialization, reusable backbone, auditable interfaces | Multiple generations on the critical path; failure propagation; adapter changes may invalidate caches | Useful selective/offline route, **not** every-frame streaming pipeline |
| Continuous lightweight temporal perception plus triggered VLM | Keeps consuming video; bounds expensive invocation frequency; decouples event discovery from description | Trigger recall and calibration are bottlenecks; requires buffering, scheduler and fallback coverage | **Preferred architecture direction** |
| Small VLM every fixed interval | Simpler than a separate trigger model; potential end-to-end semantic ability | Still generates often; unknown sustainable throughput and visual quality | Candidate fast-path baseline |
| Specialist temporal/hand-object CV + VLM | Low-latency framewise cues; small-object localization; possible efficient event proposal | Training/domain cost, detector errors, semantic ambiguity, additional interfaces | Conditional alternative/extension |
| Offline large-model teacher -> small streaming student | Detailed supervision and low-cost deployed inference; supported by CoTT-like work | Teacher errors, noisy pseudo-labels, deployment mismatch, extra training | Later research option |
| Glasses capture + edge/cloud inference | Avoids running 8B on wearables; supports remote/offline variants | Network, privacy, queueing, UX and battery constraints | Preferred physical deployment separation |

Do **not** confuse a logical role graph with a requirement for independent neural networks or serial invocations. Decouple only where needed to obtain measurable benefit.

## 4. Video input: fixed windows, event triggers, training labels and streaming causality

### 4.1 A window sampler does not require an upstream event detector

Two legitimate mechanisms:

**Fixed/trailing windows:** Select video frames by clock time, not by knowledge of actions. For example, a training window could span four to six seconds with overlapping strides; these durations are **unapproved candidate settings**, not fixed facts. In streaming, at current time t, the model receives only frames in a causal interval ending at or before t. A circular buffer maintains recent input, and the scheduler decides when to run inference. Window *length* and inference *cadence* are distinct.

**Candidate-triggered windows:** A fast monitor flags motion, state transitions, possible action boundaries, uncertainty, step changes or operator requests. It requests extra analysis of a buffered interval, possibly at higher FPS or crop resolution. This reduces expensive calls but carries a **missed-trigger risk**. Add periodic coverage/background checks and retrospective auditing; absence of a trigger must never mean an event did not occur.

**No inference-oracle segmentation:** Training may use annotated action/step boundaries to construct supervised targets, but at inference we must not assume those boundaries are available. Testing only clips centered on a reference event measures recognition conditioned on a known event, not exhaustive natural-window event discovery.

### 4.2 Proposed stages of data preparation

1. Decode original MP4 or consume captured frames with actual source capture timestamps; do not rely on inferred wall time where frame PTS are available.
2. Maintain source video/session IDs, camera metadata, frame IDs, original timestamps and a continuous buffer index.
3. Select sample windows based on declared policy and record **exact frame indices/times**, FPS, spatial size, crop ROI and whether the policy used a model-generated or source annotation event boundary.
4. For **training only**, convert all source annotation intervals that intersect a window into clip-relative targets, retaining source-relative intervals, boundary-partial flags, left/right overlap and uncertainty/eligibility where possible. Do not use a convenient single centered GT event when the target is exhaustive discovery.
5. Include randomly shifted natural windows, concurrent actions, transitions, repeated operations, low-activity windows and challenging short events; keep source recording grouping intact across train/validation/test.
6. For streaming validation, sample causal trailing windows only; delayed retrospective passes may use future frames, but those outputs must be marked as retrospective revisions, not timely first responses.
7. Cache decoded frames or feature representations and preserve hashes/manifests for reproducibility; do not require expensive full-video learned parsing before the first pass.

### 4.3 Window policy is a hypothesis

The prior 3-second 8-FPS/448px input is an **exploratory reference**, not a validated optimum. FineBio includes operations shorter than 0.25 s; uniform 8 FPS has approximately 125 ms frame spacing and can miss critical transitions. Candidate alternatives include multi-rate sampling, local higher-FPS segments, temporal feature models, object crops, and different context horizons for atomic versus procedure tasks. Do not optimize FPS in isolation from actual visual tokens, pixel resolution, model processor settings and total processing delay.

Potential initial policies, **to be approved and measured**:
- Atomic contextual window: roughly 4–6 s, 2–3 s stride for training/offline baseline, with temporal jitter and all overlapping labels.
- Procedure window: longer context, e.g., 8–24 s depending on step duration, cost and camera behavior.
- Online state buffer: short high-detail recent window plus a compressed, explicitly revisable history of prior events and steps.
- Higher-rate local inspection: triggered only when candidate evidence warrants it, with background coverage checks.

These are starting *design alternatives*, not instructions to implement or assume their feasibility.

### 4.4 Online vs offline predictions

Maintain separate fields for **event time** (when footage suggests something happened), **availability time** (when the system could first know it), and **emission time** (when a prediction/alert was issued). An offline revision may correct an earlier mistake while preserving the original causal prediction. Offline access to the future is useful for accuracy but invalid as evidence of early guidance capability.

## 5. Two-speed inference and schedule/queue control

### 5.1 Proposed logical path

~~~text
Camera/AR glasses / recorded MP4
       |  timestamped frames
       v
Source capture, network transport, rolling frame buffer, event store
       |
       +--> CONTINUOUS PERCEPTION / MONITOR
       |      low-cost features, motion/hand-object changes, candidate events
       |      current coarse state, change flags, uncertainty
       |             |
       |             +--> FAST INFERENCE, ON-DEMAND OR PERIODIC
       |             |      small VLM OR specialist temporal model
       |             |      provisional step, brief grounded guidance
       |             |
       |             +--> DEEP ANALYSIS QUEUE
       |                    8B or alternative detailed VLM/LoRA roles
       |                    dense actions, role verification, source-based reconstruction
       |
       v
APPEND-ONLY EVIDENCE / EVENT LEDGER
    observations, active objects, candidate events, step state, hypotheses,
    source frame/time pointers, availability/emission times, revisions
       |
       +--> timely benchside guidance / AR overlay / speech
       +--> offline reviewed timeline / laboratory log / reproducibility audit
~~~

Parallel branches are **logical** and may share hardware only if throughput remains adequate. A two-speed design alone does not remove GPU contention. Prioritize the fast queue, preempt/bound slow work where technically possible, and measure queuing delay.

### 5.2 Scheduler behavior

A minimal scheduler has explicit job classes: (a) acquisition and feature updates; (b) fast step-state or interaction updates; (c) detailed local reinspection; (d) whole-recording retrospective processing. Each request records its trigger, input span, model/adapters, deadlines, cancellation/coalescing policies and result lineage.

Under overload, prioritize the **latest relevant state** and bounded latency for guidance rather than accumulating arbitrarily old repeated fast requests. However, dropping a request must **not discard recorded evidence**. Retain the raw buffer/video for recovery and emit a coverage-gap record.

A purely trigger-gated path is insufficient: compare periodic fixed sampling and explicit coverage checks. A trigger trained on standard procedural steps could suppress unusual or rare deviations; do not hard-code an SOP to censor contradicting observations.

### 5.3 Throughput and latency mathematics

For one inference worker, if calls arrive at rate lambda (calls/s) and mean service time is S seconds/call, utilization rho = lambda * S must remain below 1 for a stable idealized queue; burstiness, variance and competing jobs require more headroom. A call every 3 s with S=21 s gives rho approximately 7. **It will accumulate backlog** on a single equivalently performing worker. Two serial 8B generations generally increase end-to-end service delay; adapter sharing mainly saves model storage, not autoregressive computation.

Report time decomposition:
- sensor exposure/capture timestamp;
- transmission, decode and preprocessing;
- waiting in scheduler/GPU queue;
- image/video encoding and language prefill;
- decode/generation;
- postprocessing and state reconciliation;
- display/audio delivery.

Measure sustained real-time replay over long recordings, not just mean per-call speed after warm-up. Include p50/p95/p99 latency, stale replies, missed event alerts and dropped input frames. Fast-path response goals below are **design targets**, not measured or guaranteed achievements.

### 5.4 Provisional service targets

| Function | Proposed starting target or evaluation rule | Status |
|---|---|---|
| Continuous acquisition | No silent frame loss; any loss logged with time interval | Engineering requirement; exact FPS TBD |
| Coarse step update | Candidate target: 2–5 s after observable change, subject to feasibility | Proposal, not demonstrated |
| Fast salient event response | Candidate target: p95 2–3 s **end-to-end**, not just model decode | Proposal; feasibility to be tested |
| Very brief action detection | Appropriate framewise sampling and measured event delay, possibly subsecond sensing | No promise of subsecond semantic inference |
| Detailed execution record | Accuracy/evidence priority, can be delayed and revise provisional output | Offline acceptance path |
| Alerts | High precision, explicit unknown status; false alerts per hour and missed/deadline violations measured | No clinically/safety-certified claims |

Guidance that arrives after an irreversible action may still be useful for documentation but cannot count as a timely preventive intervention.

## 6. Model-size choice and hardware deployment

### 6.1 Three roles, not one universally best parameter count

- **Qwen3-VL-8B-Instruct:** pinned frozen baseline; candidate offline/detail model, teacher and eventual verification role. Its 4090 pilot runtime is known, but optimized serving and other prompt lengths are not characterized.
- **Qwen3-VL-4B-Instruct:** **tested but not suitable as the current frozen structured zero-shot atomic baseline under the pinned NF4 A0/B0 conditions**: ten A0 cases generated zero atomic operations and nine empty responses; one B0 smoke was also empty. Its short response latency is not a matched-quality throughput comparison. Smaller trained or differently prompted models remain a conditional *later* fast-path study, not a queued experiment.
- **Qwen3-VL-2B:** lower-compute alternative for terse, narrowly defined monitoring; risk of losing fine object and action semantics.
- **32B or external larger models:** optional detail/teacher or rare escalation only with explicit cost and benefit; not a default.

The CVPR 2026 [VSAS-Bench](https://openaccess.thecvf.com/content/CVPR2026F/html/Vasu_VSAS-Bench_Real-Time_Evaluation_of_Visual_Streaming_Assistant_Models_CVPRF_2026_paper.html) demonstrates that asynchronous streaming accuracy need not increase monotonically with model size. Its tasks and hardware do **not** establish a 4B superiority for Lab-CV. The right near-term test is a **bounded serving feasibility check**, not another scientific 45-case checkpoint leaderboard.

**Compatibility:** LoRA adapters trained for 8B do not simply run on 4B. Shared-backbone Chain-of-LoRA can operate *within* each chosen architecture; a 4B fast path and 8B detail path comprise a heterogeneous system. Avoid investing in multiple costly 8B adapters until their intended serving path and utility are justified.

### 6.2 What the bounded feasibility test must actually measure

Before renting an instance, agree on **candidate models**, pinned revisions, quantization, input spans, actual frames/resolution, brief output contract, serving implementation, batching policy, warm vs cold latency, peak memory and maximum spend. Include one steady replay workload and representative visual tasks (e.g., pipette/container, simultaneous hands, current step), not only text throughput. Record prefill/generation separately. A slow implementation can make a reasonable model appear inherently unfit.

This is a **deployment-engineering screen**, not re-opening the resolved Instruct-versus-Thinking benchmark. Result: choose a feasible fast backend and retain 8B for detailed work if appropriate.

### 6.3 Training and GPU limitations

Four-bit 8B inference fitting an RTX 4090 does **not** imply that multimodal LoRA/QLoRA training with video backpropagation fits 24 GB. Frozen versus trainable visual towers, activation checkpoints, frame count, gradient accumulation, optimizer/adapter selection, and processor precision determine real memory use. Before full training, a **minimal technical training smoke** must demonstrate forward/backward, checkpoint save/resume and correct visual input with a declared resource ceiling. This is not another comparative pilot.

### 6.4 AR glasses and split computing

Preferred physical topology: **glasses capture/overlay/audio -> phone or nearby edge host for buffer/transport and possibly fast processing -> local/network/cloud GPU for VLM inference and retrospective analysis**. A single-hop server topology is also allowed for prototype convenience. Do not require the glasses to hold 4B/8B weights.

Evaluate sensor field of view, capture rate, compression, clock synchronization, transport jitter, power/thermal limitations, privacy/consent, offline fallback, and overlay fatigue. Test on prerecorded causal replay or conventional camera before committing to a headset purchase.

Relevant demonstrations:
- [Agentic Lab](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642585/) uses XREAL ONE PRO glasses, a WebSocket ObserverVision process, protocol-aware fast-model guidance and event-triggered five-second full-resolution recordings escalated to a larger reasoning workflow. It reports **2.08 +/- 0.02 s per 1080p frame** for its fast model and **72.3% full + 9.2% partial expert agreement** for evaluated keyframe guidance. This is **not** evidence of exhaustive high-rate action recognition or prevention of every brief error.
- [LabOS](https://arxiv.org/abs/2510.14861) demonstrates laboratory-adapted VLM/XR monitoring and a laboratory benchmark, with dataset/contamination and real-time generalization caveats.
- [OpenGlass](https://aclanthology.org/2026.acl-demo.82/) separates wearable sensing from local device inference and reports user-triggered query-to-audio latency, not continuous dense-event performance. Its 993-ms median with resized inputs cannot be transferred as a guarantee for SteMy.

## 7. Chain-of-LoRA: retain it, but assign appropriate roles

### 7.1 Why the idea remains valuable

[VideoMind](https://videomind.github.io/) (ICLR 2026) uses Planner, Grounder, Verifier and Answerer capabilities with a shared base checkpoint and independently trained task-specific LoRA adapters. Role switching can avoid resident copies of entire large models. Its grounder additionally uses dedicated temporal prediction components. The published benchmark settings mainly address **question-conditioned** grounding/QA, not exhaustive discovery of all brief actions.

Our project can adopt **independent specialization and interoperable interfaces** without copying four agent roles or requiring each inference to invoke them serially.

### 7.2 Proposed capabilities and conditional training order

| Capability | Possible implementation | Available supervision | Priority / caveat |
|---|---|---|---|
| Atomic event extraction | VLM LoRA predicting dense, concurrent hand/object/verb events and approximate intervals from natural windows | FineBio atomic annotations; separately reviewed semantic examples | Candidate first LoRA **after** choosing intended backbone/service constraints |
| Procedural step understanding | Independent VLM LoRA or smaller model producing current/coarse step hypotheses and intervals | FineBio step intervals and reviewed protocols | Candidate second, if step baseline inadequate |
| Temporal event discovery | Lightweight actionness/progression model or specialized boundary head; VLM can be used for hard examples | FineBio intervals, or reviewed/pseudo transitions | May be essential for streaming, but no mandatory fixed architecture |
| Detailed evidence verification | Frozen detail VLM with neutral support/contradiction/insufficient questions; optionally later verifier LoRA | Human-reviewed claim/video pairs needed for reliable negative supervision | Conditional; verification cannot recover never-proposed events |
| Cross-step/protocol reasoning | Deterministic state/graph constraints + optional VLM for ambiguous sequence interpretation | Step labels, SOPs and reviewed execution examples | First version need not train an additional LoRA |
| Planner/orchestration | Deterministic scheduler/rules and task priorities | System behavior and latency objectives | **No learned Planner by default** |

**Independently trained adapters**: train each from the same pinned base with task-specific supervision, not automatically on the previous task adapter's adapted checkpoint. At inference, select an appropriate adapter and retain explicit model/adapter IDs in each output. Serial inference is a separate choice from sequential training. Switching adapter can invalidate or complicate KV-cache reuse; do not promise zero-cost role transitions.

### 7.3 Why not train all roles at once?

Data availability differs: FineBio provides atomic and step intervals but not an exhaustive adjudicated ground truth for verified/contradicted causal claims. A model trained on automatically fabricated "negative" events can learn annotation omissions as false claims. Training all four roles also consumes resources before the system has a measured failure taxonomy and scheduler.

One properly motivated LoRA plus a deterministic event ledger is a useful engineering milestone. A second is conditional. An eventual multi-adapter system may be especially valuable for retrospective reproducibility checks, where extra seconds per call are acceptable.

## 8. Candidate hybrid CV and streaming alternatives

The architecture must permit a replacement fast perception backend. Possible approaches:

1. **Pretrained feature encoder and change detection:** Cheap periodic embeddings, optical flow or simple motion measures. Cheap but cannot reliably identify lab semantics; camera motion and illumination are confounders.
2. **Hand/object detection and tracking:** Identify hands/tools/containers and preserve stable instances. Relevant to simultaneous manipulation; dependent on detector domain transfer and occlusion.
3. **Contact and object-part cues:** Hand-to-pipette, pipette-to-tip/tube, plunger movement, lid separation. Contact inferred from image proximity is not physical proof, and tiny parts may be visually unrecoverable.
4. **Temporal actionness/progression head:** Predict candidate transition/boundary spans continuously, inspired by [OpenHOUSE](https://openaccess.thecvf.com/content/ICCV2025/html/Kang_Open-ended_Hierarchical_Streaming_Video_Understanding_with_Vision_Language_Models_ICCV_2025_paper.html), [ProTAS](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html), and [CoTT](https://aclanthology.org/2026.emnlp-main.1163/).
5. **Object tokens or spatially grounded VLM:** Inspired by VideoOrion and object-grounding studies in the matrix. Extra preprocessing and tracking errors can offset gains.
6. **Offline teacher/student distillation:** Detailed VLM produces *audited* temporal pseudo-labels, then causal lightweight model learns to track events. Compare true labels, pseudolabels and mixed supervision, and preserve errors across distillation.
7. **Memory and event-triggered language:** [StreamMind](https://openaccess.thecvf.com/content/ICCV2025/html/Ding_StreamMind_Unlocking_Full_Frame_Rate_Streaming_Video_Dialogue_through_Event-Gated_ICCV_2025_paper.html) gates LLM invocation; [ProVideLLM](https://openaccess.thecvf.com/content/ICCV2025/html/Chatterjee_Streaming_VideoLLMs_for_Real-Time_Procedural_Video_Understanding_ICCV_2025_paper.html) uses compressed hand/object queries and interleaved history. Neither supplies directly validated laboratory semantics.

**Selection rule:** Add a specialist only if it improves a user-relevant performance/latency bottleneck over a simpler baseline, including predicted detector failures and total compute. No blanket claim that traditional CV is necessarily more accurate or lower latency *end-to-end*; its advantage is most plausible in repeated local feature updates or temporal proposals.

## 9. Shared event/evidence ledger and interface design

### 9.1 Data model principles

This is an **interface sketch to refine before code**, not an approved final JSON schema. Track distinct entities and assertions:
- Frames: capture/source timestamps, original asset, synchronization confidence, sampling and transform provenance.
- Observations: visible object, contact/motion/state assertions, supporting frames, uncertainty and model origin.
- Atomic events: verb and hierarchical aliases, hand, manipulated/affected object IDs or categories, local and absolute interval, temporal support, overlap/partial status.
- Procedure steps: candidate label, interval, inferred-from-video evidence, previous/next state and competing alternatives.
- Guidance: recommended/expected action and its provenance, clearly separated from **observed execution**.
- Revision: immutable prediction ID, model/adapter version, parent/edited/retracted IDs, emitted time and reviewer correction.

### 9.2 Example record, illustrative only

~~~json
{
  "event_id": "session1_evt42",
  "event_type": "atomic_operation",
  "source_video_id": "session1_cameraA",
  "source_interval_s": [18.4, 19.1],
  "first_available_at_s": 19.4,
  "emitted_at_s": 20.1,
  "hand": "right",
  "verb": "insert",
  "manipulated_object": {"label": "pipette", "instance_id": null},
  "affected_object": {"label": "pipette_tip", "instance_id": null},
  "step_id": "step03",
  "evidence": [
    {"source": "video", "start_s": 18.2, "end_s": 19.4, "frame_ids": []}
  ],
  "claim_status": "model_predicted",
  "evidence_status": "unreviewed",
  "is_partial_at_window_boundary": false,
  "producer": {"model_id": "example_only", "adapter_id": null},
  "revision_of": null
}
~~~

Do not treat these illustrative labels, timestamps or fields as real annotations. In particular, null objects can mean unresolved identity, **not physical nonexistence**. Model-reported certainty is not a calibrated probability.

### 9.3 Deterministic reconciliation before additional learned systems

A first implementation should:
- map all intervals to source time using capture timestamps and offsets;
- reconcile duplicate detections across overlapping windows **without erasing legitimate repeated presses**;
- preserve concurrent independent hands, overlapping objects, partial events and disagreements;
- associate events with candidate steps but allow unresolved mappings;
- retain provisional state, later confirmations and explicit retractions;
- maintain separate **observed-execution ledger** and **protocol-expectation ledger**;
- generate explanations/notes only from attributable event history, not directly from a free-form hallucinated procedure;
- expose source-video review links and correction history.

A temporal action graph is a plausible internal representation of hand/object/step relations, but **not a required separate learned graph generator in the initial system**. The old C0 failure concerned one prompt and should not be generalized to all graph methods.

## 10. Evaluation: complementary standards for offline and streaming

### 10.1 Principle: task validity before benchmark convenience

FineBio is the initial supervised resource and preserves official annotation agreement, but no single label layer supplies exhaustive visually observed activity, protocol deviation truth, tool identity, liquid content, or timely guidance quality. A hierarchical, evidence-aware reference must supplement it over time.

At minimum, report separately:
1. **Scene comprehension:** relevant objects, hand-object interaction, motion/state, co-occurrence/order, omissions, unsupported specificity and uncertain observations.
2. **Atomic extraction:** complete-event recall, one-to-one precision/F1, exact and hierarchical verb/hand/manipulated/affected roles, concurrent/repeated actions, rare and brief operations.
3. **Temporal/step accuracy:** source-relative intervals, boundary error, event IoU F1, step segmentation, hierarchical event-to-step alignment, transitions and background.
4. **Evidence correctness:** observed vs inferred vs unsupported, source frames, unrecoverable annotations, unannotated true visible actions, correct abstention and reviewer-revised errors.
5. **Streaming timeliness:** detect-to-available and detect-to-emitted delay, deadline violations, step transition delay, pre-versus-post-action guidance, stale outputs and dropped coverage.
6. **System tradeoffs:** sustained processing FPS, GPU/service utilization, average and tail latency, queue depth, VRAM, memory/adapter costs, dollar cost where instance prices are known, device/network power when applicable.

### 10.2 Separate two evaluation regimes

**Offline reconstruction:** Complete source recording may be used retrospectively. Evaluate final event/step/log completeness and fidelity, including revisions and human correction. The baseline may be slower than real time.

**Causal streaming replay/live:** Feed frames according to original capture clock; no future frames before their arrival; timestamps log when each observation was first available and each output emitted. Evaluate early actionable usefulness and cumulative coverage. An accurate answer delivered after the action is not equivalent to timely prevention.

Use [VSAS-Bench](https://machinelearning.apple.com/research/vsas-bench-streaming-assistant) for asynchronous/synchronous evaluation design and [SPOT-Bench](https://research.google/pubs/dont-pause-every-predictions-matter-in-a-streaming-video/) for proactive timing/false-alert measures. These benchmarks are general-purpose and do not substitute for lab-specific evidence.

### 10.3 Ground truth layers and adjudication

| Reference layer | Source | Purpose | Key caveat |
|---|---|---|---|
| Original FineBio | Immutable official train/validation/test labels | Event and step temporal agreement, recognizable taxonomy | Missing annotations != absent action; some labels not visually recoverable |
| Independently reviewed visual events | Source videos and exact sampled frames, reviewer notes | Factual actions, hand/object interactions, recoverability, ambiguity | Needs versioned protocol and blinded review where feasible |
| Video/scene description reference | Human-reviewed scene narratives or event facts | Open-ended semantics independent from JSON grammar | Avoid generic prose scores conflating precision with verbosity |
| Protocol/SOP expectation | Separately versioned procedure text | What *should* happen, allowed ordering and variants | Must not be used to manufacture observed events |
| Confirmed errors and guidance opportunities | Independently assessed executions, earliest observable cue | Timely warning utility and false alerts | FineBio normal-action labels are not verified deviations |
| System measurements | Capture/processing logs | Latency, backlog, coverage and memory | Hardware, input and model-serving configurations must be pinned |

New reference corrections are versioned separately from original labels. Never silently substitute annotation edits based on a model's output.

### 10.4 Hierarchical metric requirements

Report exact label matching **and** semantic levels, with event/role matching policies declared before model comparison. Example: "yellow pipette" versus "pipette" can be parent-correct without subtype specificity; "blue pipette" can have correct parent and wrong subtype; "bottle" is incorrect object identity. Granularity is meaningful only if discriminative features are observable. "rotate" and "shake" are not automatically equivalent, and "hold" may describe a state rather than a completed FineBio transition.

Do not invent a flat 0.5-credit mapping or apply a single string heuristic as objective truth. Preserve partial-credit rule versions, reviewability and uncertainty handling. Separate schema-invalid-but-semantically-correct claims (e.g., visible writing) from visually wrong claims.

### 10.5 Downstream evaluation and staged/oracle ablations

Following [Beneath the Scores](https://arxiv.org/abs/2609.28991), compare downstream performance with **predicted** vs independently reviewed/oracle intervals and objects on carefully predeclared diagnostics, alongside same-budget random/off-target controls where meaningful. This distinguishes boundary/coverage failures from recognition failures, but oracle interventions are **diagnostics, not deployable performance**. Avoid attributing all error to a component based on a single aggregate score.

Specifically report stage-recall ceilings: a verifier cannot recover events not proposed, and a step-constrained trigger can suppress anomalous true events. Observe whether coarse procedural context improves identification or instead induces protocol-prior hallucinations.

### 10.6 Dataset and split hygiene

Preserve FineBio 161 train / 30 validation / 35 untouched test, grouping by participant/recording and respecting synchronized views. Use training recordings for SFT and demonstrations; validation for development and prompt/model decisions; test only once the pipeline and scoring policy are frozen. The prior 45-case validation shortlist is now repeatedly inspected and **not blind**. Future external datasets should be evaluated according to their native tasks, not forced into FineBio atomic metrics. Candidate resources include LSV for monitoring/step questions, ProBio for protocol-context behavior, EgoPER/CaptainCook4D for error labels, Ego4D/EgoExo4D for general temporal structure, and approved real laboratory videos for cross-site relevance. Check licenses, contamination and operator/session independence.

## 11. Staged roadmap with concrete stop/go gates

This is an ordered **proposal for subsequent authorized implementation**. Stages are not pre-approved expenditures and may overlap conceptually without committing all modules.

### Stage S0: freeze background and define service contracts (CPU/design)

Deliver:
- an explicit fast-path vs detailed-path interface and event ledger schema;
- a streaming/replay clock and event availability/emission-time convention;
- capture/latency targets and acceptance criteria, device/network/GPU budget;
- an inventory of prior preprocessing, pilots, archived data and actual implementation (avoid duplicating existing code);
- selected representative recording excerpts and review policy, without touching final test.

**Gate:** Can a predicted event be tied unambiguously to a source interval and availability time? Can a prospective streaming worker avoid depending on future frames? Are model-size and budget assumptions explicit?

### Stage S1: minimum streaming-compatible skeleton (engineering)

Conceptual components: source decoder or frame receiver, causal rolling buffer, timestamped window sampler, low-cost feature monitor or periodic trigger, scheduler/queue, replaceable model API, event/state ledger, simple replay/monitor. Initially allow a frozen or even dummy predictor for plumbing, but never report its oracle or dummy labels as model performance. Run a recording through the whole interface without preknowing event boundaries.

**Gate:** Full video can flow to a versioned event store; captured evidence is not lost when inference is delayed; no silent frame leaks or clock shifts; replay and offline modes are separately recorded.

### Stage S2: short deployment feasibility screen (small, predeclared GPU budget)

Compare a limited **candidate fast-backend set** (potentially 2B, an explicitly reconsidered 4B configuration, 8B or a specialist temporal model) **only when a future streaming service requirement warrants it**, with one representative causal replay plus challenging laboratory objects/step contexts, concise output limits and measured service times. Compare batching/caching and frame budgets only as controlled configurations. Do not re-open the broad Thinking vs Instruct model-ranking experiment.

**Gate:** A fast backend can keep up at its proposed call cadence with tolerable p95 latency and acceptable scene/step accuracy, or the proposal documents why a CV/actionness model is required.

### Stage S3: first supervised specialization (conditionally, after backbone decision)

Train **one** selected task-specific LoRA on **training-only** natural video windows: initial candidate atomic events or coarse steps depending on measured need. Construct targets that enumerate **all** intersecting actions/steps and include windows without target annotations and boundary partiality. Start with a small technical gradient/checkpoint smoke; then run an approved training schedule with explicit costs. Compare with the identical unmodified backbone and inputs, and include semantic/evidence evaluation.

**Gate:** End-to-end quality improves measurably on the intended task or gives a clearly characterized null result. Plain FineBio -> LoRA -> action JSON is **not** a novel contribution.

### Stage S4: working offline multi-level execution log

Integrate current best atomic + step recognition (whether zero-shot, one adapted model, separate adapters, or hybrid), reconcile temporally, preserve evidence and render editable notes. Use representative continuous recordings, not only three-second label cases.

**Gate:** Researcher can inspect event/step sequence, uncertain claims, original video and corrections. Evaluate completeness, factuality, temporal accuracy and correction burden.

### Stage S5: conditional specialist/second adapter

From observed bottlenecks, choose **one**: another task adapter, boundary/actionness model, track-aware perception, targeted high-FPS reinspection, neutral verifier, adaptive scheduler, or teacher/student distillation. Compare to a simpler matched input/compute baseline; retain prediction histories.

**Gate:** Improvement in the targeted failure mode without an unacceptable latency/false-alert penalty. Do not attach components solely to resemble VideoMind/CoTT/OpenHOUSE.

### Stage S6: causal replay and benchside/AR demonstration

Demonstrate online procedure-state alignment, appropriate prospective step hints, explicit abstention and response-time measures. Glasses can be a capture/display frontend while inference remains remote. Before real user-facing claims, measure false guidance/false alerts, dropped critical events, operator distraction and privacy requirements. No safety certification is implied.

### Stage S7: stronger research contribution and external testing

Conditional methods: coverage-aware reinspection, evidence-verifier training, long-range graph/state modeling, cross-session memory, object-grounded video tokens, incremental adaptation, or hybrid specialist distillation. Evaluate novelty against closest prior work with controlled ablations and independent test data.

### Scope management rule

An incomplete full semantic benchmark should **not indefinitely block building a working system**, but minimal reference checks and accurate labels are mandatory when making research claims. Train and evaluate with a small, defensible fixed development set; expand references and tests as the system progresses.

## 12. Latency-aware evaluation and design alternatives: practical tradeoffs

### 12.1 Why two-speed alone is not enough

An event trigger may miss relevant actions, especially brief and rare operations. Periodic background windows and retrospective reinspection must cover gaps. A fast state tracker may emit inaccurate steps; it cannot silently turn a protocol prior into a visual observation. A detailed VLM may return too late for guidance; late revisions remain useful but must be distinguishable from timely alerts. Separate physical resource capacity or prioritization is needed to avoid slow jobs blocking fast ones.

### 12.2 Scheduling policy alternatives to compare

- Fixed interval only: simple, predictable calls, predictable cost; no selectivity.
- Motion-only trigger: cheap; high camera-motion false alarms, misses small static changes.
- Feature-change/actionness trigger: can detect transitions but needs calibration/training.
- Step-state trigger: efficient for known procedures; risks ignoring out-of-protocol events.
- Hybrid periodic + event-triggered + user request: preferred candidate for coverage and responsiveness; higher complexity.
- Oracle reference boundaries: **diagnostic only**, not a deployable scheduling strategy.

### 12.3 Local versus hosted inference

Benchmark separately: model on GPU server, local workstation, edge device, and wearable capture. Network transmission should use explicit timestamp synchronization and secure data handling. Local capture is appropriate even if deep analysis is remote. No external provider integration or service is presumed available.

### 12.4 Cost accounting

Record GPU architecture, rental rate, startup/loading, total elapsed wall time, queued jobs, inference calls, peak VRAM, processed video seconds, visual tokens, textual tokens and model revisions. Dollar cost requires actual instance price and lifecycle duration; inference_seconds alone is insufficient. Avoid treating a reduced count of VLM calls as a cost reduction if upstream feature extraction/tracking or server contention dominates.

## 13. Explicit assumptions, open questions, and decision ledger

### 13.1 Agreed directional principles

1. Offline-first usable system with streaming-capable data interfaces; eventual rapid benchside monitoring remains a research/deployment goal, not abandoned.
2. Modular, asynchronous fast and detail paths with source-linked shared state.
3. Qwen3-VL-8B-Instruct is the current **frozen reference**, not a mandatory fast-path model.
4. Prioritize frozen 8B J0/H0 offline feasibility/evaluation; reserve a bounded fast-backend 2B/4B/specialist feasibility screen for a later *explicitly justified* streaming checkpoint. Model choice is conditional.
5. Keep Chain-of-LoRA **available for selected detailed tasks**, not a mandated per-frame serial chain.
6. Optional conventional CV and temporal specialists when failures justify them; no up-front fixed cascade.
7. Fixed natural windows require **no upstream event parsing**; event triggers are optional, fallible scheduling aids.
8. Preserve FineBio, original results and strict metrics; develop hierarchical/evidence references and streaming-specific evaluation.
9. No new GPU, training, model download, infrastructure provisioning, repository code changes, dataset revisions or external costs without explicit authorization.

### 13.2 Still unresolved; do not silently assume values

| Choice | Candidate options | Why consequential |
|---|---|---|
| First runtime mode | Offline recording replay, single live camera, simulated causal streaming | Determines timing/throughput evaluation and necessary ingestion |
| Required camera FPS/resolution | Capture full, analyze subsets; frame policy and scale TBD | Short-event observability, bandwidth and input tokens |
| Fast backend | 2B/4B compact VLM, pretrained temporal/actionness model, motion/track features, hybrid | Latency, recall, annotation needs, GPU |
| Detailed backend | 8B reference, larger VLM, independent LoRAs | Cost, quality, prompt/adapter compatibility |
| Initial LoRA objective | Dense atomic, procedural steps, or another verified target | Training-label availability and ultimate pipeline bottleneck |
| Event timestamp semantics | Start/end source time, estimate and tolerance, availability time | Temporal scoring and causal guidance |
| Step ontology | FineBio names, open text, hierarchical mapped categories | Transfer and evaluation comparability |
| Handling annotation gaps | Reviewed negative/uncertain policy | Prevents training on false negatives |
| Trigger policy | Periodic, change-based, state-based, hybrid | Missed events vs compute and alerts |
| Serving SLA | Desired p95, sustained load, dropped-frame tolerances, cloud budget | Feasibility and candidate model choice |
| Evaluation reference budget | Minimal reviewed clips/recordings, source-rate inspection, independent review | Quality of scientific claims |
| Hardware topology | 4090/L4/A100/H100, local vs cloud, network and glasses | Training/inference feasibility and externalities |
| Dataset supplements | Lab-specific authorized video, LSV, ProBio, error/streaming datasets | Task validity, rights and generalization |

No architecture claim in this table constitutes a finalized implementation specification.

### 13.3 Strongest hypotheses (not established results)

- A lightweight continuous perceptual/temporal signal plus targeted VLM calls may maintain step-state awareness with lower latency and similar or improved grounded coverage compared with serial per-window 8B inference.
- Independent LoRAs may improve atomic/step specialization on the same frozen backbone, particularly for offline reconstruction, but could also overfit FineBio labels or weaken general video comprehension.
- An offline detailed VLM may serve as a teacher for a smaller student, but pseudo-label quality and domain shift could limit benefits.
- Object-part/contact evidence and higher-rate local frames may improve fine-grained lab actions when visibility, rather than semantics, is limiting.
- The eventual research contribution may involve **coverage under latency/compute constraints and evidence correctness**, but ordinary scheduler+VLM, LoRA or graph serialization is not itself a demonstrated novel method.

## 14. Reproducibility, risk register, and implementation governance

### 14.1 Required records

Every approved experiment or training run must preserve: question/hypothesis; dataset/split/recording IDs and source checksums; train/validation/test leakage safeguards; input frame indices and PTS; sampling/crop/resolution/processor budgets; prompt/answer snapshots; base model SHA and adapter hash; software commit and dependency versions; seed/decoding/training hyperparameters; GPU type and rental costs; *raw, parsed, invalid and truncated* outputs; evaluation code/rubric version; reviewer corrections; timeline and queue traces.

No private source/reference video or labels to public Git unless expressly cleared. The previous pilot intentionally used label-free GPU manifests. Keep original labels immutable and any corrected human evidence reference separately versioned.

### 14.2 Risks and mitigations

| Risk | Concrete impact | Minimum safeguard |
|---|---|---|
| Fast VLM cannot keep up | Stale guidance, growing queue | Measure load, control cadence, prioritize newest relevant state, keep raw evidence |
| Trigger misses actions | False absence, incomplete log | Periodic coverage and retrospective full-source review |
| FineBio annotation gaps | Penalizes true actions or teaches false negatives | Reviewed eligibility and separate unknown/absence statuses |
| Source-frame sampling misses brief motion | Unrecoverable press/release evidence | Source-rate review and selectively denser/cropped input |
| Protocol-driven hallucination | Expected step mistaken for observed action | Separate observation from SOP and track evidence |
| Identity drift | Sample/tool transfer reconstructed incorrectly | Stable IDs when supported; otherwise unknown or conflicting hypotheses |
| LoRA weakens general semantics | Domain-label memorization | Same-base controls, open-scene evaluation and generalization checks |
| Multiple adapters add latency | Real-time bottleneck persists | Critical-path profiling, async calls, role-specific cadence |
| Incorrect pseudo-labels for distillation | Small model inherits errors | Audit/oracle comparisons and independently verified subsets |
| Small pilot overinterpreted | Wrong backbone/architecture decisions | Report denominators, clustering, observational limitations |
| Rented GPU spending without gate | Financial cost without deliverable | Explicit authorization and capped stop conditions |
| Wearable network/privacy failure | Missing or exposed video, unreliable guidance | Local buffering, consent/data handling, degradation state |
| Over-prompting or false alerts | Human distraction, unsafe reliance | Timeliness, precision, reviewer confidence and user-control evaluation |

### 14.3 Instructions for future research assistants and contributors

1. Read this active decision, the November 22 broader plan, the November 27 pilot report, and the live literature matrix before proposing consequential new architecture, training, or evaluation.
2. Always state the **scientific question, intended capability, and what a proposed test can/cannot establish** before implementation.
3. Make **all consequential assumptions** visible: model/backbone/revision, window length/stride, FPS/resolution, task labels/ontology, teacher/ground truth, prompts, token limits, decoding, compute/VRAM, costs, data selection, scorer and splits.
4. Do not conflate **observed**, **inferred**, **uncertain**, **unsupported**, **expected protocol behavior**, and **externally verified**.
5. Do not treat low FineBio exact F1, JSON failures, or annotation empty cases as complete evidence of model failure.
6. Do not treat output metadata, rationales, intermediate descriptions or graph edges as verified causal explanations.
7. Do not recommend additional A0/B0 prompt screens as a reflex when the user asks to move forward with deliverables.
8. Preserve independent alternatives: smaller VLM, streaming temporal specialist, object-grounded hybrid, asynchronous depth, offline teacher/student.
9. Evaluate latency in a **causal replay** if claiming real-time suitability; never substitute offline final-answer accuracy.
10. Do not edit code, files or repos, initiate experiments, provision resources or incur costs until explicitly authorized. This research-direction approval authorizes documentation, **not** executable steps.
11. Preserve historical plans and outputs; new decisions should have a dated record and updated source-of-truth pointers.
12. Prefer a working evidence-linked offline system as a near-term milestone without silently discarding the long-range project goals.

## 15. Research references and interpretation, as of November 27, 2026

**Internal project sources**

- [Current literature matrix, 33 indexed primary studies](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0): paper-specific research areas, implementations, reported outcomes, limitations and project follow-ups. The relevant entries include VideoMind, LabOS, TAG, fine-grained hand/object studies, CoTT, OpenHOUSE, ProVideLLM, EgoPER, ProTAS and task-graph/error models. This decision synthesizes, rather than duplicates, every row.
- [November 22 research execution / SteMy plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md) and [prior November 26 expanded pilot](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md).
- [Frozen Qwen3-VL pilot findings](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md).
- [One-shot preparation status](../../../experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/prompt_versions/one_shot_v1/README.md).

**Most directly relevant primary external sources**

1. [VideoMind: A Chain-of-LoRA Agent for Temporal-Grounded Video Reasoning](https://videomind.github.io/) ([code](https://github.com/yeliudev/VideoMind), ICLR 2026). **What transfers:** multiple role-specific adapters on one checkpoint, explicit grounding and verification. **Limit:** query-relevant temporal moments and QA are not exhaustive dense action discovery; published 2B memory savings do not guarantee 8B runtime savings.
2. [Open-ended Hierarchical Streaming Video Understanding with Vision Language Models / OpenHOUSE](https://openaccess.thecvf.com/content/ICCV2025/html/Kang_Open-ended_Hierarchical_Streaming_Video_Understanding_with_Vision_Language_Models_ICCV_2025_paper.html) (ICCV 2025). **What transfers:** continuous low-cost temporal monitoring, selective VLM description, hierarchical step/substep events. **Limit:** non-overlapping hierarchy and language-event accuracy challenges in bimanual lab operations.
3. [StreamMind: Unlocking Full Frame Rate Streaming Video Dialogue through Event-Gated Cognition](https://openaccess.thecvf.com/content/ICCV2025/html/Ding_StreamMind_Unlocking_Full_Frame_Rate_Streaming_Video_Dialogue_through_Event-Gated_ICCV_2025_paper.html) (ICCV 2025). **What transfers:** event-gated invocation rather than full language generation at every frame. **Limit:** stated perception throughput is not full high-quality language-answer rate.
4. [Streaming Atomic Action Segmentation in Egocentric Videos via Iterative LVLM-to-Streaming Distillation / CoTT](https://aclanthology.org/2026.emnlp-main.1163/) (EMNLP 2026). **What transfers:** continuous atomic-boundary proposal and offline-teacher-to-causal-student route. **Limit:** pseudolabels, missed fine actions and teacher costs; not evaluated on FineBio in this decision.
5. [Streaming VideoLLMs for Real-Time Procedural Video Understanding / ProVideLLM](https://openaccess.thecvf.com/content/ICCV2025/html/Chatterjee_Streaming_VideoLLMs_for_Real-Time_Procedural_Video_Understanding_ICCV_2025_paper.html) (ICCV 2025). **What transfers:** spatial hand/object queries and compact streaming semantic memory. **Limit:** history-caption errors and non-lab evaluations.
6. [Agentic Lab: An Agentic-physical AI system for cell and organoid experimentation and manufacturing](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642585/) (2025). **What transfers:** AR glasses + WebSocket capture, fast low-cost monitoring and escalation to deeper reasoning, protocol-aware guidance. **Limit:** 2.08 s/frame fast-model estimate is not dense action responsiveness; guidance agreement does not certify safety.
7. [LabOS: The AI-XR Co-Scientist That Sees and Works With Humans](https://arxiv.org/abs/2510.14861) (2025 research). **What transfers:** laboratory-specific adaptation/monitoring and LSV evaluations. **Limit:** FineBio exposure, modality and task differences; cross-lab conclusions require audits.
8. [OpenGlass: A Sensing-Computing Split Architecture for Local MLLM-Driven Real-Time Visual Assistance](https://aclanthology.org/2026.acl-demo.82/) (ACL 2026). **What transfers:** wearable capture, near-device compute, reproducible latency accounting. **Limit:** user-triggered accessibility aid is not continuous high-frequency lab guidance.
9. [VSAS-Bench: Real-Time Evaluation of Visual Streaming Assistant Models](https://openaccess.thecvf.com/content/CVPR2026F/html/Vasu_VSAS-Bench_Real-Time_Evaluation_of_Visual_Streaming_Assistant_Models_CVPRF_2026_paper.html) (CVPR 2026 Findings). **What transfers:** asynchronous/synchronous evaluation, size/latency-memory tradeoffs. **Limit:** a 4B general benchmark advantage does not imply lab superiority.
10. [Don't Pause! Every Prediction Matters in a Streaming Video / SPOT-Bench](https://research.google/pubs/dont-pause-every-predictions-matter-in-a-streaming-video/) (2026). **What transfers:** timeliness-aware event and guidance evaluation, false-alert coverage tradeoff. **Limit:** benchmark not lab-specific.
11. [From Frames to Temporal Graphs: In-Context Egocentric Action Recognition with Vision-Language Models](https://arxiv.org/abs/2606.15417) (2026 preprint). **What transfers:** chronological hand/object relation representation, graph ICL and interpretable event transitions. **Limit:** graph alone not consistently better; trimmed known-action evaluation and many calls/clip do not solve streaming.
12. [Beneath the Scores: Rethinking Hallucination Evaluation for Video Understanding Models](https://arxiv.org/abs/2609.28991) (2026 preprint). **What transfers:** oracle-vs-predicted stage interventions and independent evidence checks. **Limit:** QA and evaluator heuristics do not directly establish laboratory event fidelity.
13. [Progress-Aware Online Action Segmentation for Egocentric Procedural Task Videos / ProTAS](https://openaccess.thecvf.com/content/CVPR2024/html/Shen_Progress-Aware_Online_Action_Segmentation_for_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html) (CVPR 2024). **What transfers:** temporal progression and task-graph priors. **Limit:** learned schedule/priors can suppress legitimate deviations, and progress fraction does not verify physical completion.
14. [VideoOrion: Tokenizing Object Dynamics in Videos](https://openaccess.thecvf.com/content/ICCV2025/html/Feng_VideoOrion_Tokenizing_Object_Dynamics_in_Videos_ICCV_2025_paper.html) and fine-grained hand-object studies in the research matrix. **What transfers:** localized object dynamics tokens and role supervision; **limit:** detector/tracker errors and token cost.

**Literature status:** Entries have distinct benchmark tasks and hardware conditions; do **not** transfer absolute latency, memory, recognition F1, guidance agreement or safety claims across studies without controlling inputs. The matrix includes author-reported numbers and independent criticisms; corroborate primary paper tables and code before using any particular metric for a paper or quantitative system forecast. This architecture decision is a synthesis and a proposed research plan, not an experimental validation of the new design.

---

## 16. Bottom line and next action boundary

**Architecture selected at the conceptual level:** an offline-first, modular, source-grounded execution-log system with streaming-compatible interfaces and a later two-speed fast/detail design. Frozen 8B-Instruct is the provisional detailed backbone; task-specific LoRA adapters, specialist CV and small models remain conditional. Approved evaluation tracks are task-level understanding, complete-recording reconstruction and output/computational quality.

**Immediate planning deliverable, updated after later November 27 consensus:** resolve the minimum typed event/claim schema and native FineBio mapping, then freeze the J0 (joint one-call) versus H0 (independent multiscale atomic/step) evaluation design on naturally sampled continuous validation recordings. Do not require a complete wet-lab ontology, 161 manually relabeled training recordings, trained heads, multiple LoRAs or a deployed streaming scheduler before this baseline. The original S0-S7 streaming roadmap remains a longer-term conditional path, **not a requirement to run S2 serving tests before the first offline J0/H0 comparison**. Exact sampling, matching tolerances, human-review scope, prompts, compute budget and implementation still require separate task-level agreement and authorization.

**Do not re-enter a prolonged A0/B0/Thinking prompt-selection loop.** Do not declare 8B, 4B, event-triggering, temporal specialists or Chain-of-LoRA intrinsically superior before the corresponding task-relevant evidence. Do not confuse progress toward a working offline system with an established real-time benchside assistant.


---

## 17. [LATEST CONSENSUS, 2026-11-27] Interpretation and precedence

This addendum records the subsequent user discussion and **approved conceptual plan** for the first meaningful offline continuous-recording research milestone. It refines, rather than replaces, Sections 0-16. Where the earlier roadmap implies that a streaming scheduler or small-model serving comparison must be built *before* the offline semantic baseline, the present sections take precedence. The eventual two-speed, event-gated or periodic streaming system is still in scope.

### 17.1 Decision status, with precise authorization boundaries

| Question | Status as of this addendum | Implication |
| --- | --- | --- |
| Main system objective | **Approved**: observable laboratory-video execution, from scene to atomic events to steps and evidence-linked history | Do not narrow correctness to FineBio exact JSON labels |
| First delivery mode | **Approved**: offline continuous recording, streaming-compatible timestamps/records | No live guidance, AR headset, or real-time SLA required now |
| First backbone | **Provisional decision**: frozen Qwen3-VL-8B-Instruct | Not a permanent architecture or final model-selection result |
| More 8B Thinking/4B A0/B0 screens | **Stopped** under tested configuration | Preserve negative/partial results; do not infer universal model incapacity |
| Architecture | **Approved direction**: modular interfaces; independently measurable tasks; compare frozen joint J0 and multiscale independent H0 | No mandatory new neural heads, specialized CV, adapter chain, or multi-model deployment |
| Window strategy | **Approved direction**: natural, uniformly overlapping, no oracle event boundaries initially; potentially different temporal scales by task | Exact window duration, stride, FPS, pixel/visual-token budget **not approved** |
| Representation | **Approved direction**: hierarchical hybrid; observations, states, actions, activities, steps, evidence distinct | Concrete field schema and mappings still need specification |
| Source labels | **Approved**: reuse original FineBio train/val/test and annotations; no wholesale manual relabeling | Preserve original labels, build minimal versioned canonical mapping |
| Evaluation | **Approved**: three tracks, detailed in Section 22 | Metric thresholds, reference sample and adjudication guide not yet frozen |
| New visual reference | **Approved direction**: targeted, incremental annotation and review, separate from official labels | Numbers of recordings/interactions below are candidates, not an approved workload |
| Initial training | **Conditional**: use FineBio native supervision after frozen baseline diagnoses needs; T1/T2/T3/T4 undecided | Approval of planning is not approval of GPU training |
| Wider vocabulary | **Deferred**: action-family candidates and user-registered equipment | Do not declare any speculative expanded class list final |
| Deployment personalization/continual learning | **Future research option**: registry and exemplars before new weight updates | No deployment, user-data collection or online training authorized |
| Implementation/cost | **NOT authorized** by this document; only this documentation edit was requested | Separate explicit approval for code, annotation, downloads, inference, rental, training |

**Evaluation approval does not mean every metric parameter has already been agreed.** It approves the separation of semantic understanding, atomic and procedural correctness, source evidence, output validity, complete-recording reconstruction and resource cost. Scorer thresholds and sampling choices must be frozen before scored model comparison.

### 17.2 Model evidence from all selection rounds

The consolidated [cross-run comparison](../../../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md) is the authoritative compact experiment record. The original five-recording 8B Instruct/Thinking screen reported about 26.1% versus 27.3% hand+verb F1 on its atomic subset and about sixfold Thinking runtime. The separate 45-case 8B A0/B0 study reported about 25.88% versus 28.17% hand+verb F1 on 23 clean positive clips, while revealing A0 duplicate generations, omitted actions, invalid schema in some outputs, and Thinking truncation. The targeted ten-case 4B A0 screen produced zero atomic operations and nine totally empty responses; the one-case B0 smoke was empty. 4B did recognize writing in one out-of-ontology A0 example. **These are exploratory, selected, non-identically scored sets**, not a three-way general-understanding leaderboard.

The 4B experience illustrates why JSON-valid empty outputs, short latency, inferred model-size scaling, quantization and visual capability must be distinguished. No paired 4B-versus-8B fine-tuning throughput was measured; BF16 4B and genuinely unconstrained scene-caption prompting were not systematically evaluated. If later resources force a compact monitoring model, a bounded independent test could reconsider a small model under declared tasks; do not reflexively restart A0/B0 screening.

## 18. VLM architecture mechanics and meaningful combinations

### 18.1 Four independent design axes

A **task prediction head** is a learned output module that can map shared visual/video features to object classes, action labels, event boundaries or step scores. This is distinct from a transformer's **multi-head attention**, which is an internal attention operation. A generative Qwen3-VL ordinarily uses a vision encoder, multimodal merger/integration, language decoder and token-distribution output head. The language decoder can serialize multiple kinds of answers in one response; it does **not** require a separate trained action or step head just to produce those text fields.

A **model call** is an inference invocation. One call per short video window can generate observations, atomic events and tentative steps; a recording with N windows still requires roughly N such calls. A task-specific atomic prompt and an independent long-window step prompt using the same frozen checkpoint are **two calls with one backbone**, not a dual-head model.

A **LoRA adapter** is a learned low-rank weight update applied to selected existing layers, not itself a task prediction head. Atomic and step LoRAs can share a pinned base and be selected for different calls. That does not imply independent complete model copies or guarantee free adapter switching/cache reuse. Adapter combination/merging does not guarantee multitask preservation.

An **output representation** is a logical interface for observation, event, step and evidence records. It can be shared among joint-token generation, different LoRAs, dedicated CV heads, human annotations and deterministic reconciliation. A representation hierarchy is **not** a mandatory neural-call dependency chain.

### 18.2 Whole-system candidate architectures

| Design | Video input / model calls | Training needed to establish frozen baseline? | Advantage | Failure mode / why not mandatory |
| --- | --- | --- | --- | --- |
| A: joint single-pass generative VLM (J0) | Uniform short overlapping windows; **one** frozen 8B generation per window for multiple semantic levels | No | Minimal integration, context sharing, direct joint-output comparison | Joint prompt interference, premature step guesses, long repetitive outputs |
| B: independent multiscale VLM (H0) | Short windows for scenes/actions plus longer windows for steps; same frozen 8B in **separate calls** | No | Different context scales; independent attribution; explicit reconciliation | More calls and visual tokens; inconsistent predictions; no inherent compute efficiency |
| C: joint-output multitask LoRA (T3a) | Joint video/target representation and one adapted generation | Yes | One model optimized for combined output | Incomplete joint training labels, task interference, temporal-scale mismatch |
| D: separate role LoRAs (T4) | Shared base, atomic and step adapter calls using appropriate window policies | Yes | Task-specific supervision, modular replacement | Multiple generations and adapter management; serial chain not required |
| E: specialist temporal/hand-object CV plus VLM | Visual/motion head proposes boundaries or tracks; VLM interprets intervals/context | Often, unless using released specialist | High-rate localization and targeted expensive reasoning | Trigger recall, detector identity errors, model/data integration costs |
| F: long-context whole-video generator | One or few long video inputs | No initially | Long-range context directly available | Visual compression/token cost, poor brief-action observability, ungrounded time estimates |

**Preferred now:** B/H0 for interpretable multiscale evaluation, A/J0 as the simplest single-pass control. They use the **same frozen 8B base** initially. They must be compared on the same source recordings; attribution needs specific controls because B differs from A in both task decomposition and context length. A long-context model, specialized temporal head and multiple LoRAs are **not required** for the next milestone.

### 18.3 Independent, sequential and joint reasoning are different

1. **Joint one-call generation:** The VLM emits observation text, actions and local steps in one autoregressive sequence. Later tokens condition on previous tokens, but earlier text is not independently verified. A model can emit mutually consistent false claims. Order in a JSON response is not a guarantee of causal inference.
2. **Independent calls:** The action and step tasks see original video at different scales; neither needs the other's predictions. Their outputs are aligned afterward. This is the preferred H0 control for disentangling recognition from step-prior influence.
3. **Sequential conditional calls:** A later step model receives predicted actions or scene descriptions (and ideally original video) from an earlier call. This may improve context but can propagate earlier mistakes and induce protocol expectations. Test against independent inputs if adopted.
4. **Prediction heads:** Multiple learned heads may operate on shared encoded features in parallel or sequentially. Passing one head's prediction to another requires an explicit conditional architecture/training policy. Do not assume a sequence of head invocations automatically transfers information.
5. **Iterative verification:** A separate VLM reinspection can be invoked on flagged source intervals, possibly with denser frames or crops. This is additional inference and must be evaluated against independently reviewed evidence, not treated as an infallible judge.
6. **Deterministic code:** Parsing, timestamp conversion, source ID checks, field validation, candidate duplication rules and ledger provenance are not additional VLM calls. Code cannot prove that a plunger moved merely because a field says 'press'.

### 18.4 Why modularity does not commit us to multi-stage neural inference

The planned shared interfaces should accept observations/actions/steps from joint generated text, task-specific frozen prompts, independently adapted LoRAs, temporal specialists or reviewer correction. We can train T1 atomic first and add a step LoRA later, **or** develop T3a one-call joint training. Independent adapters do not automatically merge into a correct generalist, but their training references and canonical outputs can support later distillation or retraining.

The immediate software boundaries worth maintaining are: source decoder/timestamp manifest; window sampler; replaceable model task API; raw/parsed prediction archive; native-to-canonical mapping; deterministic source-time reconciler; and versioned evidence ledger/review interface. This is **interface planning**, not instruction to build every module or a streaming scheduler.

## 19. Temporal scales, sampling hypotheses and inference conditions

### 19.1 Different tasks need different spans

| Semantic target | Candidate input policy for discussion | Why | Principal risk |
| --- | --- | --- | --- |
| Object, hand and brief atomic motion | Natural overlapping short windows, illustratively **3-6 seconds**, relatively dense frames | Resolves presses, releases, contact, overlap and changes | FPS/resolution may still miss sub-0.25-s events; short context obscures purpose |
| Coarse step and transition | Longer overlapping windows, illustratively **12-30 seconds**, possibly lower FPS | Captures procedural context spanning several atomic actions | Sparse frames miss subtle motions; step may span multiple windows |
| Full recording / procedure | Chronological merged event/step history plus selected original clips, or bounded long-context video | Relationships, long-range order, consistency and final notes | Summaries can hide upstream omissions; single full-video encoding can compress small actions |
| Future streaming | Causal trailing windows with source availability/emission time; optional fast monitor and reinspection | Supports prospective step guidance without using future frames | Stale responses, missed triggers, queue growth and false alerts |

Durations above and prior 3-second/8-FPS/448-pixel configurations are **illustrative or historical**, not optimized or approved. Freeze actual stride, rate, source dimensions, processor resizing, visual tokens, full/partial-window handling, context limits, max generation tokens and hardware before GPU runs. FPS alone is not a measure of visual information: pixels, camera viewpoint, video preprocessing and task context matter.

For fixed-window coverage, windows are placed by time regardless of reference event boundaries; no FineBio labels, step intervals or oracle action proposals may determine primary inference windows. Preserve decoded source presentation timestamps and exact sampled frame IDs. Convert window-relative predictions to recording time before event matching, step alignment or deduplication. Retain overlapping concurrent hands and repeated legitimate operations rather than collapsing all equal action tuples.

### 19.2 J0/H0 comparison and confounding

**J0 (joint):** Frozen 8B-Instruct processes fixed short windows and generates scene observations, atomic events and **tentative** step hypotheses in a single response. Explicitly allow unknown/unresolved steps. This tests whether one generation can retain fine actions while producing broad contextual assertions.

**H0-A (atomic):** Same frozen 8B, short windows, primarily objects, contact/holding states, all candidate atomic operations and source-relative times. **H0-S (step):** Same frozen 8B, independently processes longer natural windows to identify coarse steps, transitions, time ranges and ambiguities. **H0-R:** Deterministic source-time reconciliation and optional separate recording-level interpretation; event and step outputs remain independently auditable.

The comparison **does not isolate one factor** because J0/H0 differ in prompt content, number of calls and potentially window duration/FPS/visual-token exposure. Report each task's semantics and end-to-end output at actual cost. If H0 improves, a **small bounded matched-input control** can compare joint versus task-specific prompts on exactly the same short windows. A separate matched-frame-budget context comparison can isolate longer-step-context effects. Do not expand into a broad automatic parameter grid.

**Primary video-only condition:** Do not give the model expected protocol text or reference step boundaries at first. Future video-only versus correct-protocol and plausibly wrong/swapped-protocol controls can measure whether prior expectations aid interpretation or induce hallucinated performed steps. Do not confuse protocol knowledge with confirmed video observation.

### 19.3 Later windowing alternatives and conditional evidence

- **Uniform denser sampling:** A necessary compute-matched control when high-FPS/brief motion may be the issue; greater FPS alone does not guarantee recognition.
- **Hierarchical coarse-to-fine inspection:** Longer context selects shorter detailed windows. Potentially efficient but a coarse miss creates a recall ceiling; maintain periodic/uniform fallback.
- **Adaptive event-triggered selection:** Use actionness, frame differences, contact changes, optical flow, temporal model or VLM uncertainty/coverage cues; test missed-event recall and false-trigger cost on natural footage.
- **Object crops and dual-rate inputs:** Useful if tiny tips/plungers are unresolved. Test crop selection, original context preservation and target visibility.
- **Whole-video query or hierarchical summaries:** Useful for global procedure coherence. Must allow original evidence retrieval and preserve the distinction between inferred and reviewed steps.
- **Causal streaming fast/detail paths:** Later system may continuously buffer and estimate coarse state while selectively invoking 8B/detail models, but neither a fast model nor real-time guarantee is required for the first offline baseline.

## 20. Event vocabulary: approved architecture, minimal contract and deferred taxonomy

### 20.1 A **hierarchy of semantics**, not a strict computational chain

| Level | Concept | Example | Recommended record kind |
| --- | --- | --- | --- |
| L0 | Objects, actors and visible scene properties | Pipette, tube, hand, color, relative position | Entity / scene fact |
| L1 | Continuous states and relations | Right hand holding pipette; cap open; tool inside tube | State interval / relation |
| L2 | Atomic physical action or state transition | Take, put, press control, release control, insert, open | Localized event |
| L3 | Functional laboratory activity | Pipetting, mixing, labeling, loading, moving between stations | Activity interval / candidate interpretation |
| L4 | Procedural step and experiment history | Sample-preparation step, step transitions, ordering and purpose | Step hypothesis / procedure relation |

No level is forced to be generated before another. Recognition of a step can depend on broader context; individual events can also inform step interpretation. A holding state does not equal the moment of taking an object. A pipetting activity is not reducible to one press label. A source-linked event ledger can express overlapping, concurrent and uncertain assertions at different levels.

Evidence and epistemic status are **orthogonal to L0-L4**: direct visual claim, visually inferred function, expected protocol behavior, human-confirmed observation and external instrument/ELN fact must have distinguishable provenance. A VLM-written observation is still an **unreviewed model claim**, not automatically certified evidence.

### 20.2 Three interacting vocabularies, not one flat class list

**Layer N, native supervised labels (frozen):** Preserve FineBio's exact verb names and definitions, original manipulated/affected roles, original equipment categories (including dataset-specific color-coded pipettes) and original 32 step classes. The ten atomic labels are **take, put, insert, detach, open, close, press, release, shake, eject**. Keep source annotation IDs, taxonomy release, interval coordinates and participant/recording split. Do not retroactively rename FineBio references or substitute a new ontology for native official scoring. Treat FineBio's released *train* labels as usable baseline supervision, not a claim of exhaustive visible activity.

**Layer C, canonical semantic representation:** Typed observations, states, physical transitions, functional activities and procedural steps; preserve free-text description and object relations. Map native labels to broader category/attributes when defensible. Missing correspondence is legal. Canonical categories are not yet a final hand-designed 40-verb wet-lab vocabulary.

**Layer M, versioned cross-dataset mapping:** Source-specific mappings to canonical parents and any safe child/attribute labels; map back to FineBio only when physically/semantically equivalent. Maintain ambiguous, broader-parent, conflicting and no-mapping cases. Avoid simplistic string matching, and store mapping rule version with evaluations and training exports.

For instance, a dataset label 'blue_pipette' can map to canonical 'pipette' with an observed/source-attributed color attribute, **not automatically a P200 capacity, specific instrument model, liquid identity or unique physical instance**. A color-coded category may convey useful distinctions within FineBio and should not be discarded from native scoring. Check the *actual released category table* and representative frames before freezing every mapping; the term 'micro_tube' must not be silently upgraded to a particular tube chemistry, model or size without evidence.

### 20.3 Broader wet-lab action families, **candidates only**

| Family | Potential expressions | Distinctions / annotation hazard |
| --- | --- | --- |
| Grasping and positioning | grasp, hold, stabilize, move, position, align, reposition | 'hold' is a state; 'take' is a transition; contact may precede grasp |
| Control actuation | press, release control, turn, twist, adjust, toggle, squeeze | Control movement may be tiny or occluded; releasing control differs from letting go of tool |
| Vessel manipulation | open, close, cap, uncap, insert, withdraw, remove, invert | Closed in appearance does not mean sealed; moving near opening does not prove insertion |
| Liquid handling | aspirate, dispense, pour, decant, transfer | Visible plunger actuation is not sufficient proof of liquid movement, volume, or target content |
| Mixing/agitation | shake, swirl, stir, invert, vortex, resuspend | Movement need not imply complete mixing or dissolution |
| Equipment operations | load, unload, start, stop, set, adjust | Pressing start does not confirm completed machine program |
| Sample preparation | add, combine, separate, collect, wash | May be L3/L4 procedure-level activities, not minimal atomic transitions |
| Inspection/documentation | look at, inspect, read, write, label, record | Looking does not establish actual reading/comprehension; writing can occur outside FineBio verbs |

This table is a **candidate descriptive family map**, not an instruction to expand the supervised vocabulary immediately. An event can have original free text, event kind, family, canonical action and **optional** native mapping. No arbitrary 'other' label should erase a correct visibly described out-of-vocabulary activity. New action families should be motivated by reviewed footage and other datasets, then versioned.

### 20.4 Canonical interface sketch and required distinctions

This is **a conceptual field contract**, not finalized machine-readable JSON and not guaranteed to be populated in every prediction. The minimal stable requirements are source IDs/time coordinates, claim/event kind, actor when applicable, semantic description, evidence pointer and producer/reference provenance. Candidate richer fields:

| Field group | Candidate contents | Key policy |
| --- | --- | --- |
| Identification | stable assertion/event ID, recording ID, camera/source ID, version | Never silently reuse a merged/retracted ID |
| Semantic claim | original text, event kind L0-L4, canonical verb/category, native label + mapping version | Retain both original and normalized meaning |
| Actors/roles | left, right, both, other, unknown; manipulated, affected, tool, source, destination, target | Roles should not be invented to fill schema; bimanual overlap retained |
| Objects | canonical category, native subtype, visible color/shape, optional tracked instance, possible parts | Category, subtype, state, part and unique instance are distinct |
| Time | source start/end, exact sampled frame references, window offset, partial-event flag, interval uncertainty | Separate source event time from availability/emission time for later streaming |
| Evidence | raw footage URI/ID, supporting interval/frame IDs, sampled input transform, source vs sampled observability | A timestamp citation is not proof that the interval actually supports the claim |
| Epistemic | visually supported vs inferred/expected/external, unreviewed/support/contradicted/insufficient/unknown | Do not treat model confidence as calibrated |
| Linking | candidate step IDs, preceding/following/overlap relations, alternative hypotheses | Unresolved associations are legal |
| Provenance | model revision, adapter, prompt, sampling, reviewer, correction/retraction lineage | Original and revised assertions both auditable |

Use explicitly different meanings for: **not applicable**, **identity unresolved**, **visually not observable**, **not annotated**, **review not completed**, **known absent in exhaustively reviewed interval**, and **model abstained**. One JSON null cannot express all of these without a separate reason/status. A model that reports an uncertain actor or object must not be forced to invent one.

The canonical system should model tool/hand/object relations, optional physical object-instance continuity, partial video windows and simultaneous events, but **full bounding-box/mask/3D-track inference is not a prerequisite**. Later spatial specialists can populate optional coordinates or tracks.

### 20.5 Avoid conflating motions, outcomes and protocol claims

Examples of progressively stronger assertions:

1. 'Right hand holds a pipette': a visible state if supported.
2. 'Pipette tip enters a tube': an observable transition if the geometry is visible.
3. 'Right hand presses pipette control': potentially visible if the part/motion is resolved.
4. 'Operator aspirates reagent': functional interpretation; might be suggested by sequence, but actual liquid transport may be unobservable.
5. 'Exactly 20 µL of sample A transferred into tube B': not established by plunger motion alone; requires readable settings, material IDs, device records or independent confirmation.
6. 'Sample successfully mixed / experiment completed': physical/process outcome requiring additional evidence, never inferred solely from a standard SOP.

Separately retain observed execution versus expected protocol. 'Not observed' does not imply 'did not occur' and does not imply a protocol deviation. Object labels from an uploaded equipment registry or an external record are user-supplied metadata, not automatically visual proof of the registered item being present.

### 20.6 Why comprehensive vocabulary consolidation is **not** a training prerequisite

The minimum stable **data types, mapping rules and evaluation scope** should be decided before a scored run. A complete exhaustive wet-lab verb and equipment taxonomy does **not** need to be decided before **native FineBio** SFT. Train on the released native labels for a declared closed task, preserve all source IDs, and do not claim that the resulting model has been trained to exhaustively narrate arbitrary lab activity.

For frozen J0/H0, zero-shot inference requires **no new training annotations**. A model may provide general scene and activity descriptions, but their correctness needs reviewed references. For initial FineBio-native LoRA, use existing train labels and test only that declared supervised task. A broad joint supervised scene-caption target **cannot** be fabricated as confirmed truth from atomic labels. The broadened semantic reference can be built incrementally alongside baseline work.

The next preimplementation decision is to freeze a *minimal* canonical mapping for the actual native FineBio equipment labels, without making global decisions about all scientific instruments. A parent category is useful for interpretation but is not an arbitrary substitute for the official evaluation label.


## 21. Training: supervision availability, LoRA strategies and resource decisions

### 21.1 Training is not necessary for J0/H0; training data can be prepared in parallel

**Frozen J0/H0 first:** Both use the existing pretrained 8B-Instruct weights, with no gradient updates. FineBio native validation labels permit immediate *native-label* scoring once windows and output mappings are fixed. Semantic scene/activity correctness and unannotated visible events require an independently reviewed reference; until that exists, report structured predictions as unverified and keep semantic claims qualitative or limited to audited cases.

**Initial native SFT afterward, if justified:** The released FineBio **161 training / 30 validation / 35 untouched test FPV trial** partition supplies step intervals and atomic hand/verb/object annotations, so no human relabeling of 161 training recordings is required to train a limited native-label LoRA. Prepare *natural windows*, not only hand-picked annotation-centered clips, and list all intersecting source annotations with boundary-partial flags. Preserve source-time intervals, hand identities, manipulated/affected object roles and labels. Target completeness is **completeness relative to the declared native annotation task**, not exhaustiveness of all visible wet-lab behavior.

**Broader supervision later:** Fully open scene narration, contact/state descriptions, physical outcomes, personalized equipment recognition and independent visual verification are *not* densely supervised by the released native atomic labels. Train those capabilities only from suitable reviewed references or an explicitly qualified weak/pseudo-supervision experiment. Never present auto-generated captions or omitted native annotations as complete visually verified ground truth. The reference-development and native SFT-data-preparation workflows may proceed separately after their own approvals.

### 21.2 Candidate training configurations and their inference consequences

| Code | Objective and target format | Natural inference architecture | Why consider | Main tradeoff |
| --- | --- | --- | --- | --- |
| T1 atomic LoRA | Short-window exhaustive *native-labeled* atomic tuples/intervals, including simultaneous hands | One atomic generative call; steps may use frozen 8B or a later adapter | Direct FineBio supervision and diagnosed atomic weakness | Does not train broad scene narration/step accuracy; can learn narrow ontology |
| T2 procedural-step LoRA | Longer-window coarse step/transition prediction | Step-specific calls; atomic interpretation remains independent | If H0-S step failures dominate | Dataset step names/protocol priors may be visually ambiguous |
| T3a joint-output LoRA | One sequence with scene/event/step fields for aligned input | **One adapted joint generation** | Natural trained counterpart to J0; shared joint semantics | Needs complete aligned targets, long outputs, cross-task interference |
| T3b task-conditioned multitask LoRA | Mixed examples with separate prompts for atomic, step, scene tasks | Same adapter can be invoked with separate prompts | Allows task-specific durations/labels and shared adaptation | Multiple calls may still be needed; one-call joint behavior not guaranteed |
| T4 independent LoRAs | One atomic and one step (later optional verifier) adapter, each trained against its own targets | Shared base, selected adapter per call, optionally parallel task branches | Specialization and clear task attribution | Adapter loading/switching, extra generations, potential cross-role disagreement |
| Specialist learned head | Fine-grained event/hand/time or object-state module over visual features | Direct predictions, VLM interprets or summarizes | If fine temporal localization is the bottleneck | Architecture/training engineering and semantic transfer costs |

**No T1/T2/T3/T4 selection is approved as an actual training job.** The earlier T1 recommendation is now conditional: it was motivated by native atomic labels and exploratory failures, *not* a proven superior downstream architecture. If frozen H0 indicates steps are the dominant error source, T2 might be more appropriate. If both tasks need adaptation and aligned supervision exists, compare a bounded joint versus independent configuration. If scene perception itself fails, investigate visual input/vision adaptation or a specialist before training a text-only action mapper.

**T3a versus T3b is consequential.** Joint-target SFT trains the decoder to generate all fields together; mixed task-conditioned SFT trains several tasks under different instructions, and may still use separate generations at inference. Neither requires a new neural task prediction head. T1 alone should not be misrepresented as a joint multitask fine-tune.

Separate independently trained adapters should ordinarily be initialized against the same pinned pretrained base, not silently fine-tuned on top of an earlier task adapter. Later adapter merging, routing, teacher/student distillation or joint retraining are possible, but merging parameters does not guarantee preserved capabilities.

### 21.3 Typical VLM components and trainable choices

A Qwen3-VL-style model contains a **vision transformer** that encodes frames, a vision-language merger/integration mechanism, and a **language model decoder** that attends to visual features and generates tokens. Temporal information enters through the video representation and model processing. In a frozen-vision configuration, the vision encoder still processes input video, but its weights are excluded from parameter updates.

**LoRA mechanics:** For a selected pretrained linear layer W, freeze W and learn a low-rank update proportional to B A, usually scaled by alpha/r. Adapters are inserted into chosen language-model and/or vision layers; LoRA does **not** create a new classification head by itself. Lower trainable parameter count reduces optimizer/adaptation cost, but does not remove the frozen backbone's forward compute or guarantee visual perception improvement.

**QLoRA:** Store the frozen backbone in low-bit quantized form (often NF4 4-bit) while training low-rank updates through a compatible quantized training path. The preceding NF4 4B/8B *inference* runs were **not** QLoRA training. That inference VRAM footprint is not a valid bound for multimodal backward activations, optimizer states or gradient-checkpointed video training.

| Tuning policy | Trainable parts | When useful | What it may fail to fix |
| --- | --- | --- | --- |
| LLM-side LoRA; frozen vision/merger | Selected text-decoder layer adapters | Visual features appear adequate but event semantics, labels or formatting are poor | Motion details not encoded or not sampled |
| LLM LoRA + merger adaptation | Language adapters and selected multimodal interface weights | Visual-to-text feature alignment appears deficient | Missing source frames, irreducible occlusion |
| Vision-side LoRA + LLM LoRA | Selected visual and text layers, possibly merger | Tool-part or fine-motion feature deficiencies with adequate examples | Input sampling misses and unobservable physical outcomes |
| Full multimodal fine-tuning | All selected base parameters | High-data/resource comparison only if smaller adaptations fail | High memory/forgetting risk, not justified now |
| Separate temporal head | Train event-localization component over visual/temporal features | Systematic boundary/actionness errors | Open-ended semantic/protocol interpretation still requires a reasoning component |

Any tuning proposal needs a pinned model/processor version, adapter target modules/rank/scaling/dropout, freeze policy, optimizer, data sampling and label construction, loss masking, resolution/FPS/context, generation ceiling, random seeds, gradient accumulation, checkpoint storage, hardware and **maximum rental cost**. Do not promise that video QLoRA fits a 24 GB 4090 merely because quantized inference did. A tiny technical forward/backward/save-resume test should precede a full approved run.

### 21.4 Training-target construction and bias controls

A natural training window may contain no **native-annotated** operation but visible holding, positioning, writing or other out-of-vocabulary activity. Do **not** label that clip as globally 'no activity'. The training instruction must state the scope, e.g., 'extract annotated native atomic transitions', not 'describe all activity' when targets only enumerate native labels.

For each train example, preserve all intersecting annotated actions; hand concurrency and repeated instances; partial spans at boundaries; uncertainty/ambiguous roles where provided; original native labels and canonical-mapping version. Support explicit empty-native-target windows but avoid unreviewed 'confirmed no visible action' claims. If native labels are incomplete, label scope cannot be silently broadened. Consider controlled background/transition sampling and rare-event oversampling **only in train**, never replicate those weights in evaluation.

An optional joint atomic+step training target is permissible when source step/atomic references align and sampling includes both scales. General scene descriptions cannot be fabricated as independent visual truth from those labels. Teacher-generated pseudo-descriptions, if ever used, require their own provenance, verified samples, held-out checks, and a distinction between teacher imitation and actual visual correctness.

Use validation to develop, then freeze data policy/metrics before the untouched final test. Preserve all source-recording and participant grouping, including synchronized camera views and training demonstration selection. Track train losses **alongside task-level event/step and evidence metrics**, not as a proxy for general understanding.

### 21.5 Why alternative training sequences are deferred

- **Train T1 immediately:** Fastest route to native action adaptation, but risks optimizing a narrow benchmark before determining continuous-video bottlenecks; deferred until initial J0/H0 error audit.
- **Train T2 immediately:** May improve coarse step labels, but without step-input observability and protocol-bias assessment risks conflating semantic reasoning with expected scripts; deferred.
- **Train one T3a joint LoRA immediately:** Fits a future single-call product, but we lack exhaustive aligned natural scene narratives and a validated joint loss/temporal-input policy; deferred.
- **Train several T4 adapters simultaneously:** Unnecessary compute and operational complexity before any task has demonstrated benefit. VideoMind is precedent for shared-base specialization, not proof that four roles improve this project.
- **Full visual fine-tuning or temporal specialist first:** Could target fine motion but should follow diagnosis of whether the issue is FPS/resolution/occlusion, visual features, action semantics or serialization.
- **Smaller model as first trained student:** Potentially attractive later for streaming, but the 4B NF4 structured pilot was nearly empty and does not support using it as our current zero-shot teacher or action baseline. Reopen compact-model analysis only for a specific validated service/transfer question.

## 22. [APPROVED] Three-track evaluation with explicit annotation/evidence standards

The user **approved the three evaluation tracks** from the discussion. The exact scorer, tolerances, review budget, output schema and validation samples remain **to be proposed and frozen** before scored J0/H0 runs; this section specifies the intended measures and validity constraints.

### 22.1 Track I: task-level video understanding

| Dimension | Reference | Separate measurements | Essential interpretation |
| --- | --- | --- | --- |
| Scene semantics | Reviewed source-video facts and sampled-input visibility | Object category/attribute; actor; location/contact/containment; visible state; supported fact precision and omissions | Distinguish general visual correctness from native equipment-label exactness |
| Atomic operations | Original FineBio + reviewed dense event subset | Verb; hand; manipulated/affected roles; complete joint tuple; repeated and simultaneous events; P/R/F1 | Reference coverage determines which FPs/FNs can be confidently scored |
| Temporal localization | Source-interval annotations and evidence intervals | Event tIoU, boundary errors in seconds, duration strata, boundary-partial handling | Short actions penalized strongly by small shifts; input FPS affects observability |
| Procedural steps | Native FineBio step intervals + reviewed interpretation | Step identity, frame accuracy, sequence edit, segment F1 at multiple IoUs, ordering and transition accuracy | Step names may encode protocol-specific context unavailable from short video |
| Open activities/states | Independent reviewed descriptions and state intervals | Main verb/motion, hand, objects, relations, specificity, coverage, supported/contradicted claims | Correct out-of-FineBio writing/holding should not become automatic hallucination |
| Evidence fidelity | Reviewer footage with known review completeness | Support, contradiction, insufficient evidence, unreviewed; evidence-span relevance; omission/unsupported density | A timestamp claimed by the model is not an automatically verified explanation |

For native comparability, preserve **the official FineBio release, label definitions, benchmark scripts and thresholds**; original step measures include frame accuracy, edit score and segmental F1 at 10/25/50/75. Published atomic detection uses temporal mAP under specific tIoU and label rules; **do not call a hand-aware textual F1 'official FineBio mAP'**. Only report AP/mAP when there is a valid ranked confidence interface and a scorer faithful to the native benchmark. Some official detection evaluation collapses left/right hand instances, whereas SteMy explicitly requires bimanual attribution; score the hand-aware task **separately**.

#### Event matching

For recording-level event P/R/F1, use **one-to-one matching** between predicted and reference event instances with predeclared semantic/actor/time eligibility. One reference press cannot match ten identical predictions; legitimate separate presses at nearby times must remain distinguishable. Define whether matches use exact native labels, hierarchical parents, joint roles, interval overlap, or separately reported correctness dimensions. Use a one-to-one maximum-cardinality or documented optimal-assignment policy; do not tune matching rules after seeing preferred results.

Illustrative temporal-overlap definition: tIoU = duration(prediction intersection reference) / duration(prediction union reference). Compare a predeclared series of tIoU thresholds and **absolute** start/end errors, including events under 0.25 seconds, 0.25-0.5, 0.5-1 and at least 1 second when counts permit. Boundary tolerances, zero-duration handling, partial interval representation and prediction-to-reference matching order are **unresolved**. Report source-recording-time performance after deduplication, not an artificially independent F1 for each overlapping window.

#### Semantic hierarchy

Provide **separate columns**, rather than one arbitrary 'half-credit' score, for exact native identity, correct general parent, correct parent with wrong asserted subtype, incorrect category, correct outside-native description and visually not adjudicable. A broad but correct 'pipette' should not be conflated with a wrong confident claim of 'blue pipette'; neither is equivalent to hallucinating a bottle. 'rotate' and 'shake' are not automatically equivalent; 'hold' is not a completed 'take'. Define aliases and parent mappings **from reviewed evidence and released taxonomy** before scoring.

Open prose should be converted to explicit atomic factual claims/roles with human-audited semantic scoring when needed. Pure caption similarity or an unvalidated LLM judge should **not** serve as sole objective truth. If LLM-assisted screening is used, log prompts, errors and blinded human agreement. Preserve original text and any recovered semantic claims even when syntax is invalid.

#### Disentangle error causes

Record separately: (i) source video correctly contains the event; (ii) model's sampled frames contained visible evidence; (iii) model described the entity/action correctly; (iv) model generated a usable formal record; (v) timing and reconciliation were correct. When diagnosing, compare source-rate and sampled-frame reviews. Optional oracle-vs-predicted events/objects or denser-frame reinspection may attribute pipeline errors, but oracle conditions are **diagnostic only**, not deployable quality. Never infer all failures are due to backbone perception.

### 22.2 Track II: full-recording execution reconstruction

The final timeline is a **different unit of evaluation** from short-clip action scoring. Use untrimmed validation recordings with no oracle cut points. The reference needs reviewed chronology and visibility/completeness where possible.

| Reconstruction property | Candidate metric or review | Failure it detects |
| --- | --- | --- |
| Event completeness | Matched reviewed events and omissions across entire recording, stratified by event duration/hand | A plausible but sparse event list |
| Unsupported assertions | Unsupported or contradicted claim density per adjudicated/reviewed video minute, by claim level | Protocol-prior hallucinations and overinterpretation |
| Event sequence and concurrency | Relative order, overlaps, repeated instances, duplicate rate | Deleting true repeated actions or inventing repeated ones |
| Steps | Segmentation, completeness, wrong/missing/extra step occurrences and sequence agreement | Coarse procedural failures |
| Cross-level alignment | Event-to-step assignment, source-time support, unknown/unresolved association rate | Correct events attached to incorrect steps |
| Object continuity | Persistent entity identity accuracy when evidence supports identity, split/merge confusion | Treating two tubes as one or one tool as several |
| Provenance | Fraction of reviewed claims with relevant source video references and revision history | Untraceable statements |
| Lab note factuality | Audit each generated claim against ledger and source; unsupported added claims | Fluent but invented experiment account |
| Human usability | Correction count, reviewer time, and error severity where measured | Log that is technically generated but expensive to repair |

Report coverage and hallucination jointly. A model that abstains on everything has few hallucinations but terrible recall. A model that confidently writes the expected protocol may have a detailed log yet poor video grounding. No single combined scalar should hide this tradeoff at the initial stage.

Step/procedure inference should preserve **observed execution** separately from **protocol expectation**, and **not observed** separately from **not performed**. FineBio normal trial labels do not establish protocol-deviation truth; later confirmed-error benchmarks are separate studies.

### 22.3 Track III: output compliance, processing and resource costs

| Subdimension | Measure | Why separate |
| --- | --- | --- |
| Syntax | Strict JSON parse success | Grammar failures need not imply incorrect scene perception |
| Schema | Required fields, types, allowed optional fields, length/interval validity | A semantically correct 'write' in a closed FineBio verb field is contract-invalid, not automatically visually false |
| Ontology mapping | Native label validity, open-activity handling, unknown values | Vocabulary limitations separate from model understanding |
| Recovery | Claims recoverable from schema-invalid text, scored with a versioned human-audited policy | Prevent useful content from silently disappearing, without pretending it was compliant |
| Generation pathology | Empty output, output truncation, repeated records, unbounded tokens | The 4B and 8B pilots showed these failure modes |
| Input cost | Frames read versus selected, source coverage, pixels/tokens, processor transforms | Different FPS/crops can confound architecture comparison |
| Inference cost | Per-call and per-recording time, VRAM peak, cold/warm costs, total token generation, compute rental and storage | More calls may improve quality without being efficient |
| Streaming-only | Causal source availability, emitted time, queue delay, p50/p95, dropped windows, false alerts | Not interchangeable with offline final-answer correctness |

Report **both** (a) strict output-contract usability and (b) semantic correctness on independently interpretable content. A valid empty JSON object can be incorrect by omission; a formatting-invalid response may still contain a correct visual fact. Preserve raw strings, parser diagnostics, recovered claims and adjudication status.

### 22.4 Reference layers and what 'ground truth' means

**R0: Immutable official FineBio** for native atomic and step evaluation. It is valuable but **not automatically exhaustive** for all visible states/activities and cannot verify reagent amounts/chemical outcomes.

**R1: Independently reviewed visual events/facts** in bounded segments. Review original source video first without model predictions when feasible. Annotate all relevant visible actions in explicitly *exhaustively reviewed* regions, including actions not in FineBio. Retain whether an event is fully visible, partially visible, occluded, visually ambiguous, or not discernible.

**R2: Reviewed continuous-recording execution reference** with steps, major activities, event chronology, step/event links, visible versus inferred claims, uncertainty, evidence anchors and omissions. This supports the actual output product, not just selected-clip classification.

**Negative-reference policy:** Unannotated is not absent. Mark a region as confirmed negative for an event type only if the video was sufficiently reviewed for that declared type and visibility condition. An 'annotation-empty' FineBio window cannot by itself prove no action occurred. Annotated does not imply visually recoverable after downsampling. Distinguish missing, unreviewed, not visually recoverable, and verified absent **in labels and scorers**.

### 22.5 Source versus sampled-input observability

Reviewers should annotate two conditions: (1) original video at source-available frame rate/resolution, and (2) **the exact sampled/resized frames delivered to the VLM**, including frame timestamps, crops and occlusions.

Candidate categories: clearly visible in both; visible in source but omitted/unresolvable in model input; partly visible/ambiguous; not source-recoverable; not yet reviewed. An event visible in the source but absent from sampled input counts against the **end-to-end pipeline coverage**, while failure attribution should flag sampling/observability rather than automatically concluding a model reasoning failure. Source-unrecoverable native labels should not be demanded as visually justified predictions.

This is especially consequential for pipette tips, plungers, bimanual occlusion and under-0.25-second operations. When ambiguity persists, preserve reviewer disagreement rather than inventing physical certainty.

### 22.6 J0/H0 validity controls and reporting denominators

**Primary dataset:** FineBio **validation**, with original split and grouped recording/participant identity. Start with a small fixed set of continuous recordings, preferably less repeatedly inspected than the earlier 45 clips; preserve the 45 as a regression/development diagnostic, not a fresh blinded set. Use **all naturally scheduled windows**, not only positives or manually centered actions, and report negative/background time.

**Main comparison:** J0 frozen short-window joint output versus H0-A short-window scene/atomic plus H0-S longer-window step outputs and H0-R deterministic reconciliation. Keep backbone, source recordings, references and native semantics fixed. State the cost difference and input-context confounds. Where necessary, an additional small matched-short-input atomic-only versus joint diagnostic isolates prompt interference; a separately controlled step input comparison isolates longer context. Do not run a large opportunistic grid.

For all metrics report denominators: recordings, participants, windows, source minutes, matched events, reference-positive and verified-negative intervals, reviewed/ambiguous claims, invalid generations and actual compute. Use recording/participant-level grouping and uncertainty summaries where data permits; do not present many overlapping windows as independent observations for significance or confidence intervals. An unreviewed prediction must not be silently coded as false or supported.

**Final test:** Keep official test untouched through development. Freeze category mapping, event matcher, review-rubric version, selected primary metrics and inference settings before accessing it. If an external dataset is later used, preserve its *native* task and split; ProBio protocol classification, LSV advancement and FineBio interval mAP are different measures. Audit licensing and any prior FineBio/JoVE exposure in released adapted checkpoints.

### 22.7 Annotation burden and pragmatic review plan

It is **not feasible or required** to manually reannotate all 161 FineBio training recordings for the first LoRA. Reuse source annotations for the declared native task, and annotate an incremental, independently reviewed **validation** sample for broader semantics/evidence. Preparing reviewed references and native-SFT data can occur in parallel after separate authorization, but do not make an unsupported broad-quality claim before the reference exists.

**Candidate pilot scopes to negotiate, not a preapproved workload:**

| Review tier | Illustrative scope | Annotation intensity | Purpose |
| --- | --- | --- | --- |
| Guidelines sanity check | Representative **training** examples and previously inspected development clips | FineBio definitions, object/hand ambiguity, source time alignment | Establish ontology, reviewer policy and annotation time per event |
| Continuous-video broad review | Roughly **3-5** fixed validation recordings | Scene objects, major activities, steps, claims/evidence and observability | Test coherent execution-history reconstruction |
| Dense event review | Roughly **8-12** intervals of **15-60 seconds** | All visible atomic actions, roles, times, states, out-of-ontology activity, verified-negative scope | Estimate event coverage/FPs on bounded regions |
| Full dense pilot | **1-2** complete recordings if practical | Audit native labels plus extra source-visible events throughout | Exhaustive example of actual end-to-end event completeness |
| Independent QA | Predeclared subset plus all substantive disagreements | Two independent reviewers then documented adjudication | Assess annotation ambiguity and guideline stability |

These are **candidate effort sizes**, not an assertion of statistical adequacy, random representativeness or commitment to annotate. Calibrate reviewer minutes/event and inter-rater disagreements on a small trial first. Use both naturally selected intervals and predeclared difficult cases, with separate reporting rather than pooling challenge-enriched and prevalence-oriented samples.

### 22.8 Human annotation procedure and schema governance

1. Assign immutable source recording IDs, original PTS/frame references, window source spans and release/split IDs. Avoid copying private source media into public Git or unauthorized cloud hosts.
2. Reviewer first inspects original video **without reading model output**, records scene facts and major procedural steps, and marks ambiguity.
3. For designated dense intervals, annotate all qualifying visible events and states including outside-native writing/holding, hand, object role, temporal boundaries, supporting frames and review completeness. The annotation handbook must specify definitions for grasp/take/hold, release control vs release object, insert vs position, shake vs rotate, and functional outcomes such as aspirate/dispense.
4. Review the exact VLM sampled input separately to mark source-vs-input observability. Record when short motions disappear under subsampling.
5. Compare against original immutable FineBio labels in a **second reconciliation pass**. Record new labels, possible native reference omissions, not-source-recoverable events and unresolved cases in a versioned overlay; never silently overwrite R0.
6. For a predeclared subset, obtain two reviewers, quantify event existence, class, hand, role and onset/offset disagreement, then adjudicate with preserved original decisions.
7. Version event-definition guide, object hierarchy, canonical mapping, negative-reference scopes, matching rubric and revisions. Recheck any old labels affected by a changed definition.
8. If VLM-generated candidate annotations are used to speed later review, retain source model and mark them **unverified until independently inspected**. Review both proposed positives and omissions; don't use a model's predictions as the only source of candidate events.

**Tooling alternatives:** A video-timeline tool such as Label Studio may fit event intervals, notes, attributes and reviewer tasks; CVAT is attractive if bounding boxes, masks, object-instance tracking and interpolation become central. Neither tool defines our taxonomy or is approved for deployment by this document. A small structured sheet/JSON overlay and existing FineBio viewer may be adequate initially if it preserves timestamps, provenance and versioning. Avoid building a custom labeling application before verifying actual reviewer workload.

### 22.9 Distinct later evaluation tasks

- **Protocol context effect:** Video-only vs correct written protocol vs mismatched/swapped protocol, with independently verified performed events. Measure improvement and hallucinated expected steps.
- **Mistakes and deviations:** Requires real or staged *verified* correct/error executions and timing of earliest observable cue. FineBio's normal mock demonstrations cannot prove safety-critical omission/error detection; LSV pipette-error items and EgoPER/CaptainCook4D can be used for their **native tasks**, subject to domain limitations.
- **External transfer:** ProBio for protocol-conditioned activity and transparent-solution problems; LSV for monitoring and step questions; general per-hand caption datasets for concurrency; real authorized wet-lab recordings for cross-site equipment/operator generalization. Do not force all sources into FineBio F1.
- **Causal streaming:** Evaluate only when there is a streaming implementation, using prefix information available at each time, emission/availability clocks, alert timing, dropped or stale events and sustained throughput. Do not infer live safety from offline reconstruction.

## 23. User-configurable semi-open equipment vocabulary and adaptation (future deployment research)

The user raised an optional lab-specific registry in which researchers upload **reference photos/videos** of equipment, assign custom names and metadata, and ask the system to identify the tools in subsequent recordings. This is technically plausible and valuable for portability beyond FineBio, but **not required before J0/H0 or initial native FineBio SFT**.

### 23.1 Keep three different identification targets separate

- **Category:** 'pipette', 'microcentrifuge tube', 'centrifuge'. A generic class recognizable across many labs.
- **Subtype / metadata:** 'P200 micropipette', manufacturer/model, claimed capacity, ownership, protocol role. Some attributes may be user-provided or externally verified, not visually recoverable.
- **Physical instance:** This exact pipette or specific tube, including when multiple visually identical objects are present. Requires reliable identification/tracking across occlusion, movement, disappearance and re-entry.

Do not train on a custom name as proof of visual appearance, assume all similar pipettes are the enrolled instrument, or infer hidden liquid/sample contents from a container's label unless that evidence is explicitly available.

### 23.2 Four technical implementation options

| Option | Mechanism | Advantages | Limitations | Trigger for trying |
| --- | --- | --- | --- | --- |
| E1 multimodal in-context exemplars | Supply labeled reference images/video and custom name along with queried video to frozen Qwen3-VL | No weight updates; easiest controlled prototype | Visual-token cost, reference matching/scale changes, potential wrong-identity bias; not guaranteed localization | After native offline baseline if unfamiliar equipment category is a recurring blocker |
| E2 image-/text-guided object detector | Open-vocabulary or exemplar-conditioned detector (e.g., OWL-ViT/OWLv2, YOLOE where legally suitable) detects candidate boxes; map outputs to registry IDs | Spatial grounding, can search many frames and provide crops | Look-alikes, transparent thin tools, distractors; object boxes do not provide action semantics | When VLM naming works but localization/instance search fails |
| E3 user-initialized tracking/segmentation | A user marks target mask/box/frame, then a tracker or SAM 2 propagates identity | Specific physical instance continuity | Occlusion/re-entry, drift, appearance similarity, possible manual reinitialization | When sample/tool continuity is the bottleneck |
| E4 curated few-shot adapter | Train specialized recognizer or LoRA on verified user equipment views and negatives | Potentially adapts to novel equipment/environment | Data, validation, forgetting, GPU and release management | When frozen/exemplar methods demonstrably fail on reviewed held-out views |

These options are not synonyms: E1 conditions language generation; E2 recognizes/localizes a category or exemplar; E3 tracks an initialized instance; E4 changes learned weights. Some can be combined, but that is additional scope requiring controls.

A prospective equipment registry should store user name, canonical parent, reference images/angles, metadata origin, model/spec values, optional object-instance ID, status/aliases, validated recognition examples and revision/permission history. Store provenance so visual predictions do not inherit unverified technical specifications. Uploading images can support immediate next-call inference without modifying weights.

### 23.3 Equipment-enrollment evaluation, if implemented later

Enroll a tool using one/few user-approved images, then test against different viewpoints, lighting, occlusions, sessions and similar distractors, including **no registered equipment present**. Score category correct, subtype, individual-instance identification, box/mask alignment where applicable, rejection/false-positive rate, and downstream hand-object/event correctness. Controls: text-only generic name, labeled exemplar in prompt, exemplar detector/tracker, then an adapted model when justified. Avoid leakage of the test video frames into the enrollment gallery or adapter examples.

### 23.4 Model updating during deployment

**Registry updates:** Change names, references and metadata without training. These are reversible and auditable, but do not inherently improve a neural representation.

**Periodic human-reviewed adapter training:** Accumulate consented verified corrections, build a curated dataset, train an adapter candidate offline, compare new-equipment and old-task performance, record version and deploy only after validation. This can be laboratory-specific without mutating the base checkpoint. Retrain/merge carefully; adapter composition does not guarantee retained capabilities.

**Continuous online fine-tuning:** Technically possible as a research direction but **not recommended for initial deployment**: unverified self-label feedback, catastrophic forgetting, data drift, annotation bias, GPU contention and poor reproducibility. If studied later, use chronological train/test evaluation, frozen audit checkpoints and delayed approved updates; record which model version generated each assertion. A system that updates weights mid-recording must preserve its complete prediction chronology.

Deployment additionally requires secure storage, upload consent, lab IP/privacy policies, model/data licenses, export policies and protection against cross-user equipment leakage. Do not assert that a visual exemplar alone establishes the chemical contents, calibration or success of a tool operation.

## 24. Staged execution plan, conditional branches and explicit gates

This sequence refines the previous S0-S7 roadmap for a **near-term offline deliverable**. No milestone below is an autonomous instruction to run experiments; **all implementation, GPU spending, annotation and new data processing need task-specific authorization**.

### Stage P0: narrow the minimum contract, **design only**

Deliver a versioned *proposal* of canonical event/state/step/evidence types, minimal native FineBio category mapping, source and sampled timestamp conventions, null/review-completeness policy, step-to-event relation rules, raw prediction storage and acceptable unknowns. Define a common evaluator interface that never equates parser failure with semantic failure.

Predeclare recordings/participants; source vs sampled observability review; exactly which semantic and native metrics will be primary/secondary; one-to-one event matcher; tIoU/absolute-time tolerances; human review rubric; model/hardware/prompt/sampling/output budgets; stop conditions. Retain old pilot cases as nonblind diagnostics.

**Gate:** Every candidate claim can be traced to original video and native reference or a declared reviewed overlay; no evaluation metric requires unannotated facts to be treated as negatives.

### Stage P1: frozen 8B continuous-video J0/H0, once separately approved

Implement the simplest working offline decoder/window/extractor/ledger skeleton. Use fixed natural windows without native action boundaries. Record raw and parsed generations, provenance, invalid/truncated responses, window offsets and full recording IDs.

Run **J0** one-call scene/atomic/tentative-step output and **H0** independent short-window scene/atomic plus longer-window steps, with identical frozen Qwen3-VL-8B-Instruct checkpoint. Reconcile into a source-linked execution history and reviewable draft log. Include a small fixed semantic/evidence review rather than scoring entirely from native labels.

**Gate:** A complete recording yields an inspectable timeline with source evidence links. Report separate action/step/scene, timing, parser and cost metrics; no claim that all visible events are recovered without independent review.

### Stage P2: diagnose failure source before training

Classify omissions/false events by source sampling versus VLM perception, action-role semantics, temporal localization, joint-prompt interference, output/schema degeneration, procedural context and reference annotation uncertainty. Use a bounded matched-input task-prompt comparison and/or source-rate versus sampled-input review where it can isolate a specific hypothesis; do not reflexively run many near-identical prompts.

**Gate:** Identify the principal targeted deficit and exactly what an additional model component or training objective can test.

### Stage P3: first native-supervised LoRA only if justified

Prepare train-only natural video windows with original FineBio operations/steps and optional canonical mappings. Select **one** T1/T2/T3a/T3b task according to observed deficits and supervision; compare the adapted model to the same frozen base and same input policy. Before expenditure, approve full model revisions, frozen/trainable parts, LoRA/QLoRA recipe, image/video processor, batch/activation settings, epoch/checkpoint strategy, rental budget and stop rules. First complete a technical backward/save-resume smoke.

**Gate:** Measured improvement on task-relevant held-out validation and independently reviewed semantic/evidence cases, or a clearly documented negative result. Training loss and schema validity alone do not satisfy the gate.

### Stage P4: expand the reviewed reference and model comparison

Incrementally review complete validation recordings and dense intervals, with original annotation overlay and source/sampled visibility states. Report both native and reviewed-reference scores, uncertainty, error examples, correction burden and comparison at actual/matched resource costs where appropriate. Larger manual annotation effort depends on measured marginal value and staffing.

**Gate:** Errors and metric sensitivity can be audited; benchmark claims are not determined solely by incomplete native annotations or a repeatedly inspected shortlist.

### Stage P5: one targeted extension

| Observed failure in P1-P4 | Prefer first controlled response | Additional method if needed |
| --- | --- | --- |
| Valid empty or truncated/repetitive generations | Inspect prompt/schema/token budget; matched task-specific generation | Constrained decoding or alternate output strategy, without hiding semantic omissions |
| Atomic motion absent in sampled frames | Compare source frames/greater local FPS and crops | High-rate local sampling or dedicated temporal perception |
| Objects visible but mislabeled | Parent-category and role audit; inspect visual input | Vision/merger LoRA, equipment exemplars, open-vocab detection |
| Correct local actions but poor step context | Longer independently sampled step windows | T2 step adaptation or procedure-level memory |
| Step identification relies on protocol expectations | Video-only, correct/swapped protocol controls | Evidence-aware neutral procedure verifier |
| Event duplicates or conflicts across windows | Audit deterministic source-time reconciliation | Instance tracking or an explicit temporal graph if still unresolved |
| Unsupported functional outcomes | Separate visual motion from inferred physical changes; audit evidence | Source reinspection, instrument/ELN facts, reviewed verifier training |
| Poor end-to-end throughput | Account actual visual tokens, generation length, calls and GPU | Task-specific scheduling, smaller student, faster backend or conditional specialist |
| Many action misses caused by coarse selector | Uniform fallback and selector recall measurement | More reliable temporal trigger or hybrid periodic/event scheduler |
| Poor cross-lab transfer | Test unseen tools/operators and registry examples | Equipment-specific few-shot adaptation or broader authorized training data |

**Gate:** A measured improvement in the intended failure mode relative to a simpler control; preserve unchanged baseline and all negative findings. Do not add four LoRAs, a TAG predictor, a detector cascade or continual learning merely to resemble current literature.

### Stage P6: later causal streaming and broader contribution

After offline correctness, develop the two-speed causal fast/detail paths, periodic coverage, delayed revisions, queue service targets and causal replay. Evaluate timely correct step state, event discovery under latency constraints, false alerts, missed triggers, model memory/cost, and optionally camera/AR interface. Advance to protocol deviations and custom equipment personalization only with relevant reviewed reference evidence.

**Gate:** New claims must match task-specific independent references and actual service conditions; no real-time safety or cross-lab generalization claim from offline FineBio alone.

## 25. Explicit unresolved decisions, research references, and governance

### 25.1 Decisions required **before the next implementation/inference request**

1. **Minimal event fields and semantic definitions:** Which observation/state/action/step kinds must J0/H0 emit, and what distinguishes unknown, not-applicable, unobserved and unreviewed? Version the native label hierarchy and object parent mapping.
2. **Output format:** Exact prompt targets, field names, allowed free text, action/step temporal fields, uncertainty/evidence pointers, parser recovery policy and generation ceiling. Do not silently reuse restrictive ten-verb A0/B0 contract as a comprehensive scene representation.
3. **Dataset sample:** Source recording IDs, grouping, selected untrimmed validation clips, video rights, fixed exploratory/challenge vs more natural subset; test partition embargo.
4. **Sampling policy:** J0/H0 per-branch window span, stride, FPS, video resolution, source time and frame availability semantics, processor visual-token budgets, handling of source end and boundary-partial events.
5. **Evaluation:** Primary/secondary exact native and reviewed metrics, one-to-one temporal matching thresholds and absolute tolerances, reference completeness and human annotation budget, unknown/unobservable policy, step and event matching rules, confidence/mAP conditions, semantic review rubric.
6. **Fairness/cost:** Same base model/revision, prompt snapshots, processor/quantization, number of calls and frames, output limit, hardware, output schema compatibility, both real-cost and controlled diagnostic comparisons.
7. **Implementation and spending authorization:** Explicitly approve any repository code change, selected data preparation or annotation, GPU model/download, Vast.ai rental ceiling, training run or inference execution. Documentation approval alone is insufficient.

### 25.2 Deferred questions, deliberately **not** blocking J0/H0

- Exhaustive new wet-lab verb set, final action family boundaries and complete equipment subtype ontology.
- Which trainable Qwen modules and exact LoRA/QLoRA recipe, and whether to train T1/T2/T3/T4 at all.
- Whether a learned temporal head, object detector, tracker, TAG or verifier actually outperforms a simpler VLM/algorithmic baseline.
- Best adaptive/triggered temporal policy, fast-backend 2B/4B/8B shortlist, service p95 and wearable topology.
- User-defined equipment registry, visual few-shot recognition, object-instance tracking, lab-specific periodic LoRA adaptation and real-time continual learning.
- Full protocol/deviation and real experimental-outcome verification, which require sources beyond ordinary FineBio action intervals.
- External benchmark mixture, formal cross-lab transfer and publication-level novelty claim.

### 25.3 Reading and source-status guide

The new decisions were formulated from the project's earlier literature reviews and ongoing J0/H0 discussions, not from a new completed experimental comparison. Cite and inspect the **original primary source and actual evaluator code** before transferring any benchmark number or claim.

**Primary internal sources:**
- [Consolidated model-selection synthesis](../../../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md); [expanded frozen 8B report](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md); [4B A0/B0 report](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md).
- [Dataset, annotation and transfer literature review](../../references/06_datasets_evaluation_generalization.md); [hand-object and perception review](../../references/04_hand_object_perception.md); [procedural error and evidence review](../../references/05_procedural_reasoning_errors.md).
- [Broader November 22 VLM-first plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md) and Sections 0-16 above.

**External work by mechanism, for future verification (not equivalent benchmark evidence):**

| Topic | Relevant source | Transferable insight and limitation |
| --- | --- | --- |
| Native lab hierarchy | [FineBio paper and official release](https://github.com/aistairc/FineBio) | Dense step/hand/object annotations, but constrained mock experiment and incomplete open scene truth |
| Protocol context | [ProBio](https://probio-dataset.github.io/) | Protocol-driven activity interpretation and transparent-solution ambiguity; distinct native tasks |
| Monitoring and errors | [LSV/LabOS](https://huggingface.co/datasets/cong-lab/lsv) | Step advancement and pipette-error prompts, not dense universal interval ground truth |
| Dense per-hand free text | [EgoActionBench](https://arxiv.org/abs/2611.03646) | Open-language hand-specific manipulation and temporal semantics; different domain and annotation coverage |
| Expanded lab action/state data | [LabProc](https://huggingface.co/datasets/LabProc/labproc) | Equipment/state/action vocabulary, but AI-assisted annotation and release/rights caveats |
| Generated temporal events | [Vid2Seq](https://arxiv.org/abs/2302.14115) | Multiple interval-caption outputs in one sequence; not fine-grained lab hand grounding |
| Hierarchical video summaries | [Video ReCap](https://arxiv.org/abs/2402.13250) | Multiscale descriptions with recursive context; not equivalent to one-call exhaustive action discovery |
| Shared-base role adapters | [VideoMind](https://videomind.github.io/) | Independent LoRA task roles and grounding; question-conditioned rather than all-event video discovery |
| Two-speed streaming | [OpenHOUSE](https://openaccess.thecvf.com/content/ICCV2025/html/Kang_Open-ended_Hierarchical_Streaming_Video_Understanding_with_Vision_Language_Models_ICCV_2025_paper.html) | Fast temporal monitoring and selective semantic descriptions; trigger errors remain |
| Task-specific VLM components | [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631) and [Qwen fine-tuning source](https://github.com/QwenLM/Qwen3-VL) | Architecture and supported fine-tuning methods must be checked against exact repository version |
| Parameter-efficient tuning | [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [PEFT documentation](https://huggingface.co/docs/peft/index) | Trainable low-rank updates, quantized training and adapter routing are distinct from new prediction heads |
| Reference-image localization | [OWL-ViT](https://arxiv.org/abs/2205.06230), [YOLOE](https://arxiv.org/abs/2503.07465) | Text/exemplar-based object queries, with look-alike and licensing constraints |
| Video instance tracking | [SAM 2](https://arxiv.org/abs/2408.00714) | Prompt-initialized segmentation/propagation, not action or physical-content recognition |

**Research governance:** The user approved the **plan and evaluation framework** and explicitly authorized writing/updating this roadmap on GitHub. That is the only implementation-like action authorized in this conversation. Do not initiate model downloads, GPU spending, training, annotation or further repository code changes without a subsequent explicit request. Preserve the active experiment contracts and all original/invalid outputs. New research revisions should be dated, and the native-vs-reviewed source of every claimed score should be visible.

