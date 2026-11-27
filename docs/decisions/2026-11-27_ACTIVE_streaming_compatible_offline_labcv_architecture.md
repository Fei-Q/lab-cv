# [ACTIVE] SteMy Lab-CV: Streaming-Compatible, Evidence-Grounded Video Understanding and Offline Execution Logs

**Decision date:** 2026-11-27  
**Status:** APPROVED RESEARCH DIRECTION AND DESIGN PRINCIPLES. IMPLEMENTATION CONFIGURATIONS, NEW GPU RUNS, TRAINING, MODEL DEPLOYMENT, AND COSTS REQUIRE EXPLICIT TASK-SPECIFIC AUTHORIZATION.  
**Owner:** COMS 4991-10 Computer Vision / SteMy laboratory video understanding  
**Supersedes for immediate execution planning:** [2026-11-26 expanded Qwen3-VL pilot evaluation decision](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md). This does **not** invalidate its research/evidence principles or erase its completed pilot; it changes the next practical workstream from frozen-model prompt comparisons to a streaming-compatible system.  
**Build orientation:** Offline-first deliverable, streaming-compatible data and interfaces, eventual selective real-time benchside guidance and AR-glasses integration.  
**Primary background:** [November 22 VLM-first research execution plan](../2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [current Qwen pilot findings](../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md), [Lab-CV research literature matrix](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0), and verified external primary sources in Section 15.

> **Read this first, including by future AI agents:** The user has approved the architectural direction and requested thorough documentation. The user has **not** authorized implementation, repository code edits, inference, training, rental GPU spending, dataset reannotation, model downloading, or changes to the empirical evaluation contract by this approval alone. Do not turn this architecture document into an autonomous execution order. Research validity, transparency about consequential assumptions, and delivery of a working offline system take precedence over optimizing a narrow FineBio F1. Preserve the full research scope.

---

## 0. Executive decision

The project will pursue a **two-speed, modular, video-first architecture**. It decouples continuously operating, lower-cost perception and procedure-state estimation from slower, selectively invoked, more detailed vision-language interpretation and evidence verification. Both pathways write to a shared, versioned, source-grounded execution ledger.

- **Fast path:** Maintain a causal video buffer, compact visual/motion/event features, provisional current-step state and candidate activity/transition alerts. Use a lightweight VLM or a specialist temporal/visual component when justified. It must keep consuming incoming frames without waiting for a full 8B VLM answer.
- **Detailed path:** Use more expensive video interpretation, potentially Qwen3-VL-8B-Instruct and independently trained task-specific LoRA adapters, for ambiguous intervals, dense action extraction, verification, procedure reconstruction and retrospective/full-recording analysis. Work may run asynchronously, producing delayed revisions with immutable evidence lineage.
- **Common evidence interface:** Timestamped observations, operations, steps, objects/roles, event hypotheses, uncertainty/evidence statuses, sources and revisions. Separate observed execution from protocol expectation and guidance.
- **Initial deliverable:** A working **offline video -> source-linked timeline -> inspectable execution log** that can be evaluated and corrected. Streaming-compatible interfaces are an architectural constraint; an independently validated real-time safety system is **not** an initial acceptance criterion.
- **Future deployment:** Event-triggered and/or periodic responsive procedure alignment and guidance from camera/AR glasses, with local/edge or remote GPU processing and a documented end-to-end latency and false-alert profile.
- **Model strategy:** Freeze the completed initial Qwen3-VL-8B-Instruct zero-shot work as a reusable baseline; **do not continue Instruct-versus-Thinking screening**. Evaluate whether 2B or 4B fits the fast path and retain 8B as a candidate for detailed inference. Training 8B adapters before resolving serving constraints is not an automatic next action.
- **LoRA strategy:** VideoMind's shared-backbone, independently trained role adapters remain a promising research direction, especially for deep retrospective analysis. **Multiple serial 8B calls on every window are not the proposed streaming critical path**. Initial task-specific training, if authorized, should start with **one** well-motivated adapter; a second adapter is conditional. No requirement to train Planner/Grounder/Verifier/Answerer copies immediately.
- **Optional hybrid CV:** Learned boundary/actionness models, object tracking/contact cues, dual-rate motion features or neural temporal segmentation may replace or augment fast perception after targeted evaluation. No YOLO/optical-flow/temporal-detector cascade is mandatory at inception.
- **Evaluation:** Measure offline reconstruction and time-causal online performance separately; evaluate factual scene understanding, hierarchical operations, evidence fidelity, temporal/procedural accuracy, partial/unobservable events, latency, throughput, stale responses, alert precision, and cost. FineBio is a **starting annotation resource**, not a complete truth or optimization objective.
- **Decision checkpoint:** Define interfaces and hardware/latency targets, then test the **minimum streaming-compatible skeleton** and bounded model-serving feasibility before extensive LoRA training. This is an implementation planning decision, not an authorization to start GPU jobs.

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

Refer to the [full November 27 pilot report](../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) for denominators, raw artifacts, visual-review qualifications and scores. Selected measurements:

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
- **Qwen3-VL-4B:** candidate fast semantic inference model, possibly better throughput at acceptable quality; **not yet evaluated on our laboratory task**.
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

Compare a limited **2B/4B/8B** serving set only if warranted by available hardware, with one representative real-time replay plus challenging laboratory objects/step contexts, concise output limits and measured service times. Compare batching/caching and frame budgets only as controlled configurations. Do not re-open the broad Thinking vs Instruct model-ranking experiment.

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
4. Evaluate 2B/4B/8B feasibility at a bounded engineering checkpoint before expensive adapter development; model choice remains contingent.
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
- [November 22 research execution / SteMy plan](../2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md) and [prior November 26 expanded pilot](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md).
- [Frozen Qwen3-VL pilot findings](../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md).
- [One-shot preparation status](../../experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/prompt_versions/one_shot_v1/README.md).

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

**Architecture now selected at the conceptual level:** streaming-compatible two-speed pipeline, low-cost continuous monitoring, selective fast/detailed VLM reasoning, common evidence ledger, 8B retained as detailed reference, smaller model and CV specialists conditional, Chain-of-LoRA as future independent specialization, offline execution log as first useful output.

**First practical planning deliverable:** an explicit S0 service/data interface and a minimal S1 skeleton plan, plus a fixed-budget S2 serving-feasibility specification. Before actual implementation or GPU work, present the exact task definition, sampling policy, source recordings, latency thresholds, model list, resource ceiling, reference/metrics and alternative approaches for user agreement.

**Do not re-enter a prolonged A0/B0/Thinking prompt-selection loop.** Do not declare 8B, 4B, event-triggering, temporal specialists or Chain-of-LoRA intrinsically superior before the corresponding task-relevant evidence. Do not confuse progress toward a working offline system with an established real-time benchside assistant.
