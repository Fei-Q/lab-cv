# LabCV next-system design and experimental priorities

**Discussion checkpoint: 2026-12-25.** This document distinguishes user-confirmed deployment preferences, empirical findings, and proposals that still require agreement. It supersedes the earlier interpretation that Stage 4 would decide whether to use FPV or TPV and the proposal to optimize an entire specialist suite before VLM adaptation. No training, architecture migration, quota increase, dataset change or new GPU work is authorized by saving this document.

## 1. Research objective and deployment decisions

Build a practical lab video understanding system that reconstructs actually performed experiments in a time-ordered execution history, preserves scientifically meaningful evidence, and supports reliable verification and on-demand detailed documentation. Atomic labels and protocol step prediction are useful intermediate supervision and performance measures, not the complete task. A result can be structurally valid and match annotated steps without independently verifying actual execution.

Confirmed directions from discussion:

- **TPV is the primary deployment modality**: hood-mounted cameras because FPV glasses overheat and have very short battery life. FPV remains optional and useful for training or complementary views.
- **Mixed-view training** is preferred, with TPV predominance matching deployment. Stage 4 is a transfer diagnostic for previous FPV-only training, not a device/camera competition.
- Prioritize improving independent VLM perception, useful both for routine processing and detailed inspection; minimize dependence on specialists where justified by actual performance. No requirement to train a separate model for every operation.
- Retain persistent compact historical progression as a core design idea. Code should manage history; avoid requiring the model to reproduce administrative fields or all prior events.
- Aim for efficient, deterministically consumable semantic output using a pragmatic hybrid vocabulary. Scientific precision versus verbosity is a genuine trade-off. R0 remains a control, R1 a useful working baseline; do not treat failure of untuned R2 as a definitive rejection.
- Focus on experiments with high expected marginal utility. Do not exhaustively test every edge case or overinterpret early, undertrained results. Seek agreement on consequential design decisions before implementation.

Unresolved: exact event schema and grain, training proportions and data size, whether discovery/inspection share an adapter, vision layer adaptation, initialization, specialist heads, timing/ROI policy, real-time latency and error tolerances, and cross-lab evaluation.

## 2. Empirical evidence guiding the design

- [Stage 1–2](../): E5 specialist-conditioned training confers some useful transfer but independent full-tuple and temporal grounding remain weak. LabOS7 comparison is scope-specific and not directly end-to-end. The CPU audit in [Stage 5](../2026-12-25_stage5_schema-and-incremental-progression/) reveals cap-driven latency and a biased boundary panel. More precise timing, altered speed and pauses, and abandoned interactions are needed to test visual dependence.
- [Stage 3](../2026-12-24_stage3_specialist-fusion/): E5 joint verb/manipulated object/hand 3/60 video-only to 20/60 fusion, M0 3/60 to 23/60. Fusion can improve joint outputs yet lower verb/object agreement relative to evidence alone. With deliberately mismatched evidence both models follow wrong top-candidate verb in 34/48 comparisons. Step fusion does not exceed the 27/30 deterministic MS-TCN++ midpoint baseline. Specialist availability is not evidence of VLM use or causal verification.
- [Stage 4](../2026-12-25_stage4_cross-view-perception/): independent perception weak in FPV and TPV; E5 joint 2–3/60, step MCQ 7–12/30 across arms. Press bias persists. Current checkpoints not trained for TPV independent event detection; no inference-only transfer result establishes trained potential. Approximate sync, view-specific occlusion, letterboxing and matched dual sampling constrain attribution.
- Stage 5 V2: E5 R1 24/24 valid, 83.61% step F1@.5 (B0 83.61%), 17.93s/24s window and 299 tokens versus R0 25.05s and 467 tokens. R1 preserves B0 label sequence 24/24, 0/8 recoveries. No demonstrated independent discovery. R1 bounded history adds two timing matches on 16 paired windows but reduces strict .7 overlap; future true incremental updates are untested. R2 0/40 valid for E5 in frozen prompt setting. No blind semantic rating completed.
- Historical [Phase I/II reports](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/evaluation/results_summary.md): shared M1 425 examples/epoch, 3 epochs/162 updates; focused-action F1 45.2→55.0 and queried temporal grounding 69.6→81.5 while joint dense action recovered F1 42.96→25.61. Dense detection/reconstruction consumed 85.1% supervised tokens vs 2.1% focused/grounding. Four cases produced 470/695 predictions at epoch 3. Both exposure bias/repetitive schema and task interference plausible; no causal isolation. Phase II separate action/object/temporal adapters trained on only 105/50/75 examples, 42/21/30 updates. Untimed verb F1 23.95→54.01, complete-action 4.39→21.70, timed F1 0→3.45; object category F1 54.14→12.10; temporal grounding F1 1.85→26.09 but fixed priors competitive. Neither joint nor separately trained pilots are sufficient evidence of inherent capacity limits.
- All historical adapter experiments above used decoder-only LoRA, frozen visual encoder and merger. E5 is a strong format/context-adapted reconstruction baseline, not a trained independent perception model. Consider visual-side adaptation, but compare against a matched decoder-only setup before attributing gains.

## 3. Candidate architecture

```mermaid
flowchart TD
    C[Fixed TPV cameras, optional FPV] --> B[Timestamped raw buffer and shared ingestion]
    B --> S[Optional continuous lightweight perception]
    B --> P[TPV-trained independent perception VLM]
    S --> P
    S --> H[Provisional visual evidence and execution history]
    P --> H
    H --> R[Protocol-aware reconciliation and verification]
    R --> D[On-demand inspection request]
    D --> B
    R --> O[Execution log and deviation/documentation queries]
```

Routine processing can use global low-cost video, activity and boundary signals, and compact VLM event discovery. Detailed inspection retrieves high-resolution ROI and temporal segments from the retained buffer when needed. Keep periodic global observation to mitigate motion-trigger blind spots. Maintain uncertainty/visibility explicitly; do not equate an expected step, candidate hypothesis, tool pickup or unobserved state with verified completion. Code keeps current execution state, observations, entity/event identities, timestamp transforms, history and provenance; model generates only relevant observations and updates. No automatic guaranteed precise identity or biochemical state.

Architectural alternatives:
- VLM-only: simplest baseline, independent recognition and reasoning, potentially high decoding/prefill cost and missed transitions.
- VLM-centric hybrid (preferred working hypothesis): optional inexpensive temporal/spatial perception provides localization, continuity and evidence; VLM semantic responsibility. Does not require exhaustive specialist suite.
- Specialist-heavy: may be accurate on closed labeled tasks yet brittle on new workflows, expensive training/maintenance, and prone to copying hypotheses; previous system remains fallback/reference.
- Shared Qwen vision features with non-autoregressive lightweight heads: potentially one visual encoding with low-cost boundary, object-presence or interaction predictions. Requires extraction/runtime/causality design and independent comparison; correlated errors and vision cost remain. Defer until need is demonstrated.
- Separate perception and reconstruction adapters sharing backbone, with optional targeted inspection mode; avoid loading multiple full VLMs. Adapter switching saves model storage, not all visual encoding or generation; separate calls can add latency.

## 4. Focused VLM training objective

**Independent temporally grounded event extraction** is the initial priority. Given footage only, predict meaningful observable interactions, affected entities/roles, temporal extent and state changes. Treat recognition and timing jointly, not as mandatory separately benchmarked heads. Object detection coordinates, hand laterality and exhaustive atomic label lists are optional when necessary for observation, not default. No specialist predictions, SOP context, ground-truth history or expected operation hints in the independent objective.

Illustrative (provisional) record:
```json
[
  {"time":[0.5,2.1],"action":"pick_up","object":"micropipette"},
  {"time":[2.1,4.8],"action":"attach","object":"pipette tip","target":"micropipette"},
  {"time":[5.2,7.0],"action":"insert","object":"pipette tip","target":"microcentrifuge tube"}
]
```
Not a final schema or actual annotation. Prefer meaningful interactions; retain fine detail when distinguishes actual outcomes or supports verification. Classify motion/use of equipment without inventing solution movement, identity/quantity or completed biochemical outcomes. Hybrid vocabulary: canonical common actions and scientifically meaningful objects/roles, normalized synonyms where equivalent; allow open terms when canonical set inadequate. Do not conflate instrument with tip, aspiration with dispensing, tube with reagent, evidence with inference. Avoid pedantic variants irrelevant to reconstruction; maintain aliases outside the model and evaluate ambiguity. Explicit uncertainty/occlusion can be useful but not a compulsory verbose chain of reasoning. Compare granularity and sufficiency with protocol-execution needs and visual references.

Training options:
A. Dense structured event extraction (recommended first): discover what/with what/when without queries. Closely related perceptual attributes form a single objective, unlike unrelated detector/QA/correction targets.
B. Focused visual inspection: direct short questions about object, event, occurrence/time, whether an operation completed, number of repetitions, or visibility. Lower output and excellent targeted supervision, but may not learn spontaneous discovery and needs query selection.
C. One perception adapter with discovery and inspection modes. Same underlying clips, comparable budget, same semantic targets. Candidate second arm; compare with A instead of broadly mixing all abilities prematurely.
D. Shared visual features + prediction heads; non-autoregressive candidate boundary/activity/interaction outputs. More engineering and requires validating learned vision features; defer.
E. Staged training/branching: train common perception adapter P1, preserve checkpoint, branch P2 for discovery+inspection and reconstruction adapter for history/protocol/context. Retain E5 baseline. Compare combined adapter only if the roles compete or switching overhead matters. Sequential training can forget old abilities; replay a representative earlier subset, retain checkpoints and measure prior competence. No assumption joint training or separate adapters wins.

Trainable parameter options: matched decoder-only QLoRA baseline (historical rank16/alpha32/dropout .05) vs decoder + visual-language merger LoRA or selective vision-side LoRA. Qwen3-VL's SigLIP2-derived vision transformer and multilevel merger may encode useful generic features; adaptation could improve laboratory domain detail but not guaranteed. Full vision fine-tuning more expensive. Compare limited visual adaptation after initial learning curve, monitor overfitting and trainable parameters/throughput.

## 5. Dataset construction and supervision

- Preserve official FineBio train 161 / validation 30 / test 35 trial split; all views of a trial must stay together. Audit available footage, frame counts, view IDs, alignment and camera geometry before sampling. Do not assume all official files available; report actual scope, counts and hashes. FineBio normal mock procedures do not adequately cover genuine error scenarios.
- Mixed-view strategy: sample TPV predominantly, supplementary FPV and varying perspectives. Treat views of one trial as correlated, not new independent events. Train same event semantics across co-visible views; when a single view is occluded, avoid treating a different view's evidence as visually observed on that input. Multi-view can aid annotation review or teach via privileged evidence; single TPV student should report uncertainty for invisible detail. Separate paired-view teacher approach only if valuable after baseline.
- Use atomic/step/object annotations as starting references, not exact complete task semantics. Merge repeated fragments only when evidence supports one operation; preserve genuine repetitions and simultaneous events. Audit temporal overlaps, label semantics, missing evidence, ambiguous roles. Human-reviewed targeted subset for scientific sufficiency and real/aborted actions. No annotation-negative means absent. No label-positive means visible.
- Candidate 500–1,000 distinct train windows (pilot design, not approved count or ready dataset), expanded through views/crops; participant/protocol balanced sampling. Short 2–5s fine interaction, 5–15s operation, 15–30s progression, variable behavior and not always target-centered. Train/validation selection independent of model outcomes. Avoid counting correlated views/crops as distinct windows.
- Full frame + ROI crops using synchronized local times and sufficient context. Fixed TPV improves ROI repeatability but people/objects still move and mounts vary. Global perception plus periodic context; train both crops and full frames and evaluate at matched token/cost budgets. No pixel hallucination from upscaling.
- Targeted negative/contrast examples: pick up pipette then put down without transfer; insert but do not dispense; pause mid-operation; repeat one vs two operations; genuine errors vs correct normal variation; correct transfer with faster/slower motion. Use vetted edits (time warp, idle frame repeat, remove/repeat a complete supported interval) with annotations/timestamps transformed and edit provenance. Do not imply a fabricated event or label if manipulation creates impossible transitions; check visual artifacts and use unedited controls. FPV/TPV watchability and actual error labels must be reviewed.
- Keep a moderate representation of existing FPV and preserve prior competence through replay when warm-starting or expanding. Initial objective proportions to be decided; earlier 45/20/20/15 four-task mixture is superseded as immediate proposal, not an approved recipe. Do not multiply objectives simply because annotations exist.

## 6. Efficient specialists and inference design

A specialist's incremental utility is the reduction in end-to-end compute/time or improvement in evidence/reconstruction, not maximization of its niche F1. Start with simplest useful support. Earlier idea of training an optimized model for every subtask is deferred.

### S1: Cheap spatial attention and tracking
Frame differencing, background subtraction, fixed ROI masks, hand/object tracking and lightweight detector as necessary. Tracks and activity regions identify where to retrieve detailed footage; a detector+tracker such as ByteTrack is dependent on detection quality and may fail under occlusion and tiny or identical tools. No claim motion means action; stationary state changes can matter. Use global watchdog, coarse periodic sampling and retained raw pre/post-event buffer. Prototype without new model training where possible.

### S2: Efficient RGB temporal features
Existing frozen MS-TCN++/ActionFormer consume released two-stream I3D features, not real-time raw video. I3D centered windows/optical flow and offline temporal heads can add delay. Profile the actual current raw-to-features path first, then consider economical replacements:
- DINOv2-Small frozen image embeddings + small causal TCN; cheap feature reuse, no inherent fine motion understanding.
- X3D-S frozen RGB video features + causal TCN; motion-aware but still processes clip context and needs caching/latency audit.
- TSM online temporal shift or MoViNets streaming buffer as alternatives if first options do not suffice.
- Single temporal feature stream with optional event/class/role/boundary heads, not separate backbone per task. Distill from same-view I3D predictions or multiview teacher only when trustworthy; same-view trained I3D reference if available under authorized access and budget, otherwise view and encoder effects are confounded. Do not assume pretrained TPV assets exist.
- OnlineTAS reports 33.8 fps with I3D/flow on an A40 (4.8ms flow, 20.5ms I3D, 4.2ms segmentation). Not our FineBio RAFT/high-res implementation or shared/multi-camera workload. Causal or bounded-lookahead online segmentation (OnlineTAS, ProTAS, TeSTra, LSTR) addresses temporal head latency; feature extraction still separate. Profile decoding, each encoder, heads, queue, VLM prefill/decoding and postprocessing.

### S3: Event proposals without exact action labels
Predict activity changes, interaction onset/offset, persistence and candidate inspection locations. VLM assigns semantics. Can use low-cost motion or learned feature differences, simple causal heads, optional camera ROIs. Less dependence on closed procedure vocabulary, good for triggering/buffering; proposal recall and false trigger rate must be evaluated, periodic review avoids missing subtle changes. Event-driven streaming video research supports this hypothesis, not a proven lab implementation.

### VLM efficiency
Stage 5 mean R1 17.9 s / 24s, 20,736 visual tokens; nominal processing/video ratio 0.75 ignores capture, multiple views, specialist extraction, overlapping calls and queue. Native-density quarter-area crop could roughly quarter tokens at same FPS (actual processor rounding/resizing). Not measured latency. Routine lower-cost view followed by high-res ROI, denser sampling, alternate view or extended context on uncertainty. Illustrative rates 4–8 Hz global, 8–16 Hz detail, event-scale updates; choose after measured evidence. Reusing frame features/KV cache requires explicit architecture and correct positional/context handling, not automatic Qwen behavior. Consider streaming VLM approaches and bounded event memory after perception competence established. Avoid converting real-time throughput into a fixed promise.

## 7. Highest-value experimental plan (proposal, not launch instructions)

| Order | Question | Minimal informative comparison | Decision enabled |
|---|---|---|---|
| 6A dataset and pilot / integrated perception | Can model learn actually depicted events from mixed-view footage? | P0 frozen M0 (and E5 diagnostic); P1 direct structured event extraction from M0; P2 same semantic task with limited focused-inspection supervision if compute permits | Whether independent perception improves and whether adding closely related prompts helps |
| 6B bottleneck localization | What limits learned P1? | Diagnose held-out cases and learning curves; one targeted change: data scale, visual merger/vision LoRA, boundary supervision, resolution/crops, or output stability | Which adaptation merits more budget |
| 6C complementary specialists / routine efficiency | What external evidence or scheduling actually helps trained model? | V periodic, V+ROI, V+temporal proposals, V+semantic specialist hypotheses; cheap raw I3D profile before replacement | Which specialists to keep, replace, or omit |
| 6D history/procedural integration | Can observed events support persistent history and protocol checks? | Compact full-window versus delta output, history and no-history, fallible evidence; E5 baseline vs perception-initialized reconstruction adapter | Whether separate functional adapters and history improve meaningful execution reconstruction |
| 6E targeted genuine/controlled deviations and streaming | Are distinctions and corrections grounded and timely? | Balanced pairs, actual aborted/repeated/omitted/reordered operations, fixed vs adaptive scheduling at matched recall | Error detection and real-time trade-off under realistic use |

Alternative E5 vs M0 warm-start: small matched pilot using equal underlying training footage, outputs, trainable parameter scope and optimizer/compute budget; M0 clean causal baseline, E5 retains reconstruction skills but copying bias may interfere. Do not fund two full runs before pilot. Compare learning curves and schema adherence separately from semantic correctness. Fine-tuning may improve initially poor untrained formats, visual/detail behavior and TPV transfer. If current task-specific data are too limited, expand deliberately; no overinterpretation of early failure.

Metrics: separate syntax/termination, event-semantic precision/recall, meaningful omissions/unsupported/indeterminate facts, roles/state transition accuracy, event interval IoU/boundary error, temporal ordering/multiplicity; procedural reconstruction and opportunity-conditioned correction recovery/damage; human-reviewed contrast-pair response sensitivity; view-specific visibility and independent evidence. Evaluate same trials/views, report correlated uncertainty at trial/participant level, not pseudo-replicated view/clip counts. Efficiency: token counts, full video decode+encoding+heads+generation time, memory, throughput per camera and GPU, median/p95 delay, event trigger recall and false trigger/alert rate per time. Use validation for development, untouched test only after decisions. Error detection requires genuine and controlled errors and protocol-specific judgment; no inference from normal step F1 alone.

## 8. Literature and transfer rationale

Sources researched in discussion; reported metrics are external and not directly comparable with LabCV. Architecture candidates are hypotheses, not claimed implementation.

- [FineBio extended IJCV 2025](https://link.springer.com/article/10.1007/s11263-025-02523-2): multiview dataset and trained per-view specialist comparisons; TPV can support step/action recognition after training; see Stage 4 context.
- [Vid2Seq, CVPR 2023](https://arxiv.org/abs/2302.14115), [TimeChat, CVPR 2024](https://arxiv.org/abs/2312.02051), [VTimeLLM, CVPR 2024](https://arxiv.org/abs/2311.18445), [HawkEye](https://arxiv.org/abs/2403.10228): jointly ground temporal descriptions, timestamp supervision, boundary-focused staged curriculum and negative span grounding. No requirement to independently predict every conventional CV task.
- [VideoMind](https://arxiv.org/abs/2503.13444): role-specific LoRAs for grounding, verification, planning on shared model; supports exploring functional roles, does not prove the optimal lab split.
- [Standley et al. ICML 2020](https://proceedings.mlr.press/v119/standley20a.html): task cooperation and interference motivate grouping related objectives, not universal separation.
- [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631): timestamp encoding, multilevel visual features and mergers; motivates controlled visual-side adaptation.
- [Ego-Exo4D](https://arxiv.org/abs/2311.18259), [EgoExoLearn](https://arxiv.org/abs/2403.16182): synchronized egocentric/exocentric knowledge transfer, including procedural learning; co-visibility matters for single-view supervision.
- [OnlineTAS](https://arxiv.org/abs/2411.01122), [ProTAS](https://github.com/Yuhan-Shen/ProTAS), [TeSTra](https://arxiv.org/abs/2209.09236), [LSTR](https://arxiv.org/abs/2107.03377): causal temporal segmentation, streaming attention and memory; avoid offline feature latency conflation.
- [DINOv2](https://arxiv.org/abs/2304.07193), [X3D](https://arxiv.org/abs/2004.04730), [TSM](https://arxiv.org/abs/1811.08383), [MoViNets](https://arxiv.org/abs/2103.11511), [ByteTrack](https://arxiv.org/abs/2110.06864): economical recognition/feature extraction or tracking, candidates rather than proven FineBio replacements.
- [Streaming Dense Video Captioning](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhou_Streaming_Dense_Video_Captioning_CVPR_2024_paper.pdf), [VideoLLM-online](https://arxiv.org/abs/2406.11816), [StreamForest](https://arxiv.org/abs/2509.24871), [Event-VStream](https://arxiv.org/abs/2601.15655): incremental visual memory and event-driven generation; useful precedents for persistent history and efficient stream processing.
- [LabOS](https://www.biorxiv.org/content/10.1101/2025.10.16.679418v2.full): laboratory VLM adaptation and procedural monitoring baseline; evaluation scope differs from independent visual reconstruction.
- [Agentic laboratory proteomics](https://pmc.ncbi.nlm.nih.gov/articles/PMC12954122/): protocol errors and documentation in real laboratory workflows; supports evaluating actual execution and omissions, not merely expected step labels.
- [ProBio](https://arxiv.org/abs/2311.00556) and [EgoOops](https://arxiv.org/abs/2410.05343): potential supplementary procedure/state and mistake examples; external access, fit and splits must be reviewed before integration.

**Next consensus checkpoint:** finalize event granularity/schema, mixed-view selection and view-observability protocol, pilot compute/data size, initialization and trainable scope, validation panel, and acceptable cost. No architecture or resource commitment implied. Focus the immediate experiment on independently grounded perception; postpone exhaustive schema and specialist optimization until a trained perception baseline reveals actual failure modes.
