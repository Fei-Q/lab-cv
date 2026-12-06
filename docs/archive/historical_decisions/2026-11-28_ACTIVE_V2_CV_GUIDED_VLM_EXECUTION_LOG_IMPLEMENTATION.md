> **DOCUMENT STATUS: [SUPERSEDED predecessor] (2026-11-28).** This is the preserved historical implementation draft, **not** the current research roadmap. Its previous limitations on spatial CV, 30-video validation status, CV-first-only reasoning and external evaluation have been superseded by **[[ACTIVE v2] Four-Task FineBio Audit and CV-Qwen Integration Roadmap](2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md)**. The original v2 decisions and historical assumptions below remain for provenance; do not treat its stages as current instructions.

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md). Original status labels below are retained as historical context.

---

# [SUPERSEDED predecessor] SteMy Lab-CV: CV-Guided VLM Laboratory Execution Reconstruction

**Date:** 2026-11-28  
**Status:** **[SUPERSEDED predecessor] Historical architecture and implementation direction, replaced 2026-11-28**  
**Project:** COMS 4991-10 Deep Learning for Computer Vision; SteMy laboratory video understanding  
**Historical predecessor:** [[DEFERRED v1] Streaming-Compatible, Evidence-Grounded Video Understanding and Offline Execution Logs](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md)  
**Authority:** Historical v2 decision only, not current near-term design or priorities. Actual code/checkpoints/outputs establish what is implemented. This document does not itself authorize additional paid GPU runs, training, or code changes.

> **Executive decision:** Build a working **offline laboratory video → specialist CV candidate evidence → Qwen3-VL-8B procedural reasoning → evidence-grounded chronological execution log** system. Qwen receives **original video plus fallible candidate predictions**, and may verify, revise, reject, augment, or abstain. Reuse FineBio checkpoints, features, mappings, splits and annotations. Do not begin LoRA training, custom annotation, a 4B benchmark, a general agent framework, or full 30-recording evaluation as prerequisites. Optional *bounded temporal reinspection* only after a working core pipeline. The streaming-compatible SteMy vision remains deferred, not abandoned.

---

## 1. Goals, evidence standard, and project deliverable

**Main scientific question:** Can temporal/action/step predictions from pretrained specialist CV modules help a pretrained VLM reconstruct a more coherent, visually grounded laboratory execution history while reducing repeated generative inference? This is a **hypothesis**, not a demonstrated accuracy or latency improvement.

**Core deliverable:** An inspectable offline pipeline that accepts actual lab video and produces a time-ordered log of scene context, atomic actions, actors, manipulated/affected objects where recoverable, higher-level functional activities and procedural steps, temporal relationships, evidence references, model disagreement, uncertainty and omissions. It must distinguish **observed operations** from **model hypotheses**, **inferred functions**, **expected SOP behavior**, and **unobservable outcomes**. It must retain raw predictions and source video timestamps.

**Course contribution:** Integration and evidence conditioning across pretrained models; a unified temporal representation, original video-grounded Qwen verification and hierarchical reconstruction; analysis of the practical tradeoffs and failures; and a reproducible Jupyter notebook report. The class expressly permits public pretrained code and models with attribution and encourages creative, working CV systems. A new neural architecture or publication-level novelty is not required. Original implementation and contribution must be clearly delineated.

**Out of scope for core:** Training a foundation model; required LoRA fine-tuning; exhaustive full-val benchmarking; bespoke new annotation datasets; real-time guarantees; an end-to-end protocol-deviation detector; new hierarchical feature pyramids; all available detectors simultaneously; an autonomous laboratory agent or general multi-agent tool framework. Later SteMy streaming, AR, procedure monitoring and intervention goals remain alive under v1.

## 2. Why the former VLM-only route was demoted

Historical frozen Qwen3-VL-8B Instruct/Thinking studies on limited FineBio windows were exploratory; exact label agreement, strict schemas and incomplete reference observations do **not** measure all visual understanding. Preserve their configurations, source videos, results and predictions.

The subsequent J0/H0 full-video experiment attempted \`P05_02_02\` (approximately 170.44 s): J0 85 overlapping 4-second windows at 6 FPS; H0-A 85 matching atomic windows; H0-S 17 overlapping 20-second windows at 2 FPS: **187 independent VLM calls for one recording**. J0/H0 branches were run serially on one L4 GPU. The early H0-S 512-token cap truncated JSON; increasing the cap to 4,096 did not fix its tendency to output atomic actions until a revised prompt targeted functional operations. Those two example functional predictions were **not visually verified**. A recorded J0 progress sample had 47 attempts, 29 \`ok\`, 17 \`parse_failed\`, one \`schema_invalid\`, and 61.9 seconds median reported J0 inference. Progress later reached H0-A window 61; **this plan does not claim the full 187 calls completed**.

The large runtime might include redundant video decoding and encoding on overlapping windows, unbatched serial inference, long autoregressive decoding, and frequent GCS listing/file synchronization. **The amount attributable to each bottleneck has not been measured.** The previous ~2.4-hour remaining-time estimate was incorrect. Do not project full-dataset runtime without measured per-stage/per-branch wall times.

The user can fund more/larger GCP or Vast.ai GPUs, so avoid choosing a weaker architecture simply to avoid compute cost. Nevertheless, engineering turnaround and a final working project within approximately 10 days favor released specialist models and fewer contextual Qwen calls.

### Options considered and decisions

| Candidate | v2 status | Reason |
| --- | --- | --- |
| Frozen 8B VLM-only J0/H0 | **Historical baseline** | Many redundant overlapping calls; schema failures; retain results |
| Smaller Qwen3-VL-4B/2B | **Deferred** | May improve speed but model-size benchmarking is not our contribution |
| Qwen3-VL LoRA | **Deferred** | Not needed for the working core, training objective not yet frozen |
| Qwen hidden states and temporal heads / latent-only decoding | **Research extension** | Feature alignment and model surgery add risk; interesting later |
| New video encoders + temporal classifier | **Research extension** | Promising feature reuse, but not necessary for v2 |
| FineBio CV models *alone* | **Supporting fast path, not principal contribution** | Reusing their outputs is not an original full procedural-understanding system |
| FineBio CV → evidence timeline → video-and-candidates Qwen → grounded log | **[ACTIVE v2]** | Coherent deliverable retaining VLM scene/procedural reasoning |
| Dedicated streaming causal/AR architecture | **[DEFERRED v1]** | Preserve future SteMy objective |
| Temporal/spatial tool-based reinspection | **Optional extension** | Investigate only after core end-to-end pipeline works |

## 3. Selected system architecture

\`\`\`text
Original laboratory recording
  |-- decode/index with original timestamps, source-frame references
  |
  +--> Pretrained ActionFormer (atomic event intervals, labels, scores)
  +--> Pretrained MS-TCN++ initially (procedural step segmentation)
  +--> OPTIONAL hand-object / DINO / Deformable DETR evidence
                  |
                  v
      Unified fallible evidence timeline
      (timed candidates, raw provenance, native label IDs, confidences,
       object/hand roles if grounded, disagreements, coverage gaps)
                  |
          Original video + candidate timeline + contextual prior events
                  |
                  v
      Frozen Qwen3-VL-8B-Instruct procedural reasoner
      (verify/reject/modify/add candidates; group action→step; interpret
       functional activity; correct times when visually supportable;
       preserve observations vs inferences vs unresolved uncertainty)
                  |
                  v
      Chronological evidence-linked execution log / optional event graph
                  |
             OPTIONAL after success
      bounded targeted temporal resampling and re-evaluation
\`\`\`

Qwen is the **semantic integrator and procedural reasoner**, not a final prose formatter. It **must receive original video as well as candidate predictions**, so it can dispute incorrect CV labels and identify missed activity. CV model agreement does not constitute independent proof; all candidate sources may share biases.

### Required models first

1. **ActionFormer:** atomic action candidate segments (native classes, intervals and confidence).
2. **One** step segmentation checkpoint. Start with **MS-TCN++** if released files and pretrained features match, otherwise **ASFormer**. No need to run both by default.
3. **Qwen3-VL-8B-Instruct**, frozen, with model revision and processor configuration pinned where available.

### Conditional additions

Hand-object detector and optionally DINO/Deformable DETR may provide spatial boxes, manipulated versus affected object evidence, and actor linkage. Their compatibility and timing must be checked before use. If unavailable, the pipeline should still work with explicit unknown object/hand identities. Do not infer object instance IDs from action verbs alone.

The user's \`models/fact/full_run_01/{best.pt,latest.pt}\` appears to be a **prior locally trained FACT smoke experiment**, not an official FineBio pretrained checkpoint; exclude it from v2 core unless training provenance, classes and feature compatibility are checked.

## 4. FineBio asset inventory and reuse rules

Available or uploading, according to user screenshots: \`ckpts/actionformer.pth.tar\`, \`ckpts/mstcn.model\`, \`ckpts/asformer.model\`, \`ckpts/dino.pth\`, \`ckpts/deformable-detr.pth\`, a hand-object checkpoint with a truncated screenshot filename, I3D FPV \`.npy\` features, \`prepared/tridet\`, \`prepared/fact\`, official \`annotations\`, \`videos_fpv\`, \`videos_tpv\`, class mappings and prepared splits. **Exact full paths, dimensions, pretrained model settings and coverage for \`P05_02_02\` are not yet verified.**

Check checkpoint architecture/config, dataset view (FPV/TPV), raw label/class IDs, feature extractor variant (RGB/flow), tensor dimensions, feature stride/timebase, normalization, positional length, expected network outputs and confidence interpretation. Possession of checkpoints does not prove they can be executed directly. **Inference must use model outputs, never oracle FineBio annotated action boundaries**.

Use FineBio's official **161 train / 30 validation / 35 test** recordings and existing native annotations/split files. No custom annotation project; do limited manual video review when indispensable for judging visually recoverable evidence. Preserve the official labels unchanged. An event missing from reference annotations is **not automatically absent from footage**. Verify the training exposure of released checkpoints before asserting evaluation independence on official validation/test clips.

**Feature caching caveat:** Already extracted I3D features lower iteration time on these recordings, but new-video deployment still incurs source decode, RGB/optical-flow extraction if required, encoder processing, specialist heads, optional object detection, VLM inference and output serialization. Benchmark the **whole original-video-to-log** path separately from cached-feature model inference. Do not assume the hybrid is faster until measured.

## 5. Evidence normalization contract

Preserve the native outputs separately, then write a minimal typed evidence timeline. Proposed conceptual record, **illustrative, not measured**:

\`\`\`json
{
  "id": "candidate_42",
  "recording": "P05_02_02",
  "interval_s": [42.1, 44.0],
  "level": "atomic_candidate",
  "label_native": "insert",
  "label_normalized": "insert",
  "source": {"model": "ActionFormer", "raw_id": "raw_42"},
  "score_native": 0.73,
  "actor_hand": null,
  "manipulated_object": null,
  "affected_object": null,
  "parent_step_candidates": [],
  "evidence_video_interval_s": [42.1, 44.0],
  "evidence_status": "model_hypothesis",
  "conflicts": []
}
\`\`\`

The score is a raw model score unless calibrated, **not a 73% probability that the event truly occurred**. Maintain original versus normalized labels, timestamp conversion and confidence semantics. Do not flatten concurrent actions to one label; never silently delete contradictions or null object roles. Candidate step membership can use temporal overlap for proposal, **not automatic semantic confirmation**.

Keep absolute video times in the persistent log. VLM input may use local window times, but conversion to absolute times must be explicit, checked, and recorded.

## 6. Video-conditioned Qwen procedural reconstruction

Each contextual request contains (a) original sampled video frames at known global timestamps, (b) relevant CV candidate events/steps, (c) optionally adjacent evidence context and unresolved hypotheses, and (d) an output schema with source links, time intervals and uncertainty.

Qwen should be instructed to:
- Identify visible scene elements and hand/object relationships independent of CV suggestions.
- Consider every supplied CV event **a hypothesis**, then **accept, revise, reject, leave unresolved, or merge** as evidence permits.
- Identify visible events absent from the candidate list.
- Distinguish directly visible actions from likely functions, protocol expectations, hidden fluid volumes/outcomes or assumed experimental intent.
- Link atomic actions to functional operations and procedural steps, preserving overlapping and concurrent actions.
- Report incomplete visibility or low-confidence object identity rather than inventing precise identities.
- Output structured events and concise evidence/rationale with video interval references; retain rejected candidates as audit records.

**Temporal processing strategy:** Replace 187 tiny overlapping VLM calls with **a small number of longer contextual requests**. Provisional 15–40-second windows and a sparse global synthesis are feasibility candidates, **not frozen frame/FPS/token configurations**. Define and record sampling FPS, resolution, frame cap, overlap, token ceiling, context budget, per-call latency and number of calls before execution. One dense 170-second VLM request may be expensive and may miss short interactions due to sparse sampling. Specialist predictions should guide selective attention **without removing periodic visual coverage**, as detector recall may be incomplete.

A global synthesis pass may reconcile cross-window ordering and names using the compressed evidence timeline plus optional sparse overview. It cannot upgrade an unsupported prediction into observed fact by narrative plausibility.

## 7. Log structure and reconciliation

Minimum event/log fields:
- Stable event ID, recording ID, \`start_s\`, \`end_s\`; actor/hand, action, manipulated object, affected object, contextual scene state and unknown values.
- Event level (state, atomic, functional, step), parent-step/operation link, temporal ordering/containment/overlap.
- Evidence source: original video intervals/frame references; raw CV prediction IDs; Qwen decision; any independent instrument/user confirmation only when actually available.
- Evidence status with operational definitions: \`supported_observation\`, \`tentative_inference\`, \`conflicted\`, \`unresolved\`, \`rejected_candidate\`.
- Candidate-to-final mapping and revision history. Keep initial candidate even if Qwen rejects it.

Reconciliation is jointly **algorithmic and semantic**. Deterministic code normalizes timestamps, sorts, checks intervals, proposes temporal matches, removes exact duplicates if justified, and enforces schema validity. Qwen provides grounded interpretation, semantic matching, conflict resolution and step grouping. No assumption that a purely deterministic interval matcher can infer laboratory intent; no assumption that Qwen's explanation is automatically correct.

Render a chronological execution log as the core artifact, with optional graph/timeline visualization. Preserve each raw module response and exact video frame manifest, especially parse/schema failures.

## 8. Optional refinement and deferred streaming

**Extension after core:** One bounded *temporal zoom* pass for ambiguous intervals. VLM may request \`inspect_interval(start_s, end_s, fps, max_frames)\`; deterministic executor samples original frames and logs the request; VLM can confirm, revise or abstain. Triggers should include missing evidence, object-role ambiguity, CV/VLM conflict, temporal inconsistency and low detector score, **not self-reported VLM confidence alone**. Enforce a maximum number of tool calls and evidence budget. Never claim that increased FPS reveals hidden liquid transfer when optical evidence is absent.

Spatial crop/zoom, object-specific detector re-query, feature pyramids, richer agent planning and asynchronous real-time streams are **deferred**. These ideas remain valuable SteMy research goals; the optional agent loop is **not required** for the course deliverable.

**Two-mode conceptual design:** CV-only candidate timeline as an inexpensive fast precursor; full CV-guided Qwen offline reconstruction as the required detailed mode. The fast path is **not claimed real-time** until complete latency measurements establish it.

## 9. Milestones and exit criteria

| Gate | Implementation task | Verifiable exit criterion |
| --- | --- | --- |
| **G0: Assets** | Verify official scripts/configs/checkpoints/features/mappings for \`P05_02_02\` | Known model config, feature format, video timebase, validation split and source provenance |
| **G1: CV inference** | Run pretrained ActionFormer and one step model | Actual raw model predictions, scores, temporal intervals; **no ground-truth leakage** |
| **G2: Evidence contract** | Normalize, align and preserve CV hypotheses | Inspectable candidate timeline with original timestamps, conflicts and raw IDs |
| **G3: Qwen reasoning** | Pass original video **and** candidate timeline to frozen Qwen | Parseable structured output that accepts/rejects/revises candidates and identifies observed steps |
| **G4: Full execution log** | Reconcile windows, preserve uncertainty, export | Complete single-recording chronological, source-linked log |
| **G5: Report/evaluation** | Demonstration notebook, small held-out comparisons | Clearly attributed methods, results, runtime and error analysis |
| **G6: Optional** | One-round bounded temporal zoom | Traceable evidence request, review and revision/abstention |

**Priority:** Reach a working G4 before attempting new training, model shopping, many additional CV modules or a full multirecording benchmark. If an optional module becomes an integration blocker, omit it and document limitations rather than delay the system.

## 10. Targeted evaluation and controls

Start with \`P05_02_02\` as a complete case study, optionally 3–5 preselected validation recordings across different participants/procedures if feasible. Use the original FineBio labels for native metrics, supplemented by a small manual **audit of ambiguous visible evidence**, not a fresh annotation project. The official test partition remains untouched for a final frozen evaluation if time allows. Disclose pretrained-checkpoint training data/exposure.

Planned conditions: **CV-only candidate timeline**, **CV-guided Qwen one pass**, and preserved **Qwen-only J0/H0 baseline** on the same recording, with explicit differences in input windows/FPS/output and compute. Do not call comparisons causally controlled when their input budgets differ. If extension implemented, separately compare **with/without targeted reinspection** at stated extra cost.

Evaluate at distinct levels: object/hand roles; atomic action identity and omission; temporal boundaries/order/concurrency; procedural grouping; grounded support versus unsupported inference; completeness; JSON/schema validity; errors/abstention; native FineBio label agreement where comparable; runtime, video preprocessing, feature extraction, VLM decoding, GCS I/O and GPU-memory footprint. One good example demonstrates functionality, **not generalization**.

Do not assume 30 full validation videos are required. Do not treat strict FineBio exact-label F1 as the whole research objective.

## 11. Engineering and reproducibility

- Pin Qwen revision, CV checkpoint SHA/config, feature encoder provenance and normalization, class map, dataset view/split, sampling manifest, prompts, schema, decoding settings, inference engine and GPU.
- Preserve all raw outputs and error cases; distinguish generation validity from semantic correctness. The 4,096-token cap was an experiment-specific maximum, not necessarily a sensible new default.
- Use distinct v2 output directories/GCS prefixes from historical J0/H0 baselines. Do not overwrite predictions, reference annotations or checkpoints.
- Use batched local writes and periodic bounded GCS synchronization rather than expensive repeated whole-prefix listings per window. Benchmark before claiming I/O is dominant.
- If using more GPUs, partition recording/windows and use separate output prefixes; multiple \`tmux\` sessions on a single 24-GB L4 do not create capacity.
- The previous Flex-start VM was deleted after its 2-hour lifetime; STANDARD VMs accrue charges until stopped. Verify checkpoint sync, and stop unneeded GPUs.
- The Jupyter notebook should clearly present visual inputs, source models, student-written integration, runnable inference (or reproducible precomputed example), quantitative/qualitative results and limitations.

## 12. Explicit decisions and open questions

| Topic | State |
| --- | --- |
| CV-guided frozen Qwen3-VL-8B as **core** | **Approved** |
| Reuse official FineBio checkpoint/features/annotations/splits | **Approved** |
| ActionFormer and one step segmentation model first | **Approved priority**, checkpoint compatibility to verify |
| Qwen gets CV predictions **and original video** | **Approved** |
| Evidence-linked chronological log and candidate provenance | **Approved** |
| No new annotations/training/4B size benchmark as prerequisite | **Approved** |
| FineBio FACT local smoke model as official module | **No**, exclude pending provenance |
| Object detector/hand-object modules | Conditional |
| Exact long-window length, FPS/resolution, maximum tokens, prompting format | **Not yet finalized**; choose after assets and a bounded feasibility check |
| Targeted validation recording selection | **Not yet frozen**; no all-30 prerequisite |
| Deliberative temporal reinspection | **Optional extension** |
| Streaming/AR/real-time and larger agent framework | **[DEFERRED v1]** |
| Claims that CV+VLM is faster/more accurate | **Not established** |
| New code/GPU jobs/training authorized by this Markdown | **No**; request separately |

## 13. Attribution and historical navigation

- [FineBio official dataset and implementation](https://github.com/aistairc/FineBio), including ActionFormer, step segmentation, hand-object/object checkpoints, class mapping and features as licensed.
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), existing frozen model.
- Historical [November 27 streaming-compatible v1](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md) is **deferred**; earlier [VLM-first research plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [expanded pilot](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md), and [modular CV planning](2026-11-13_SUPERSEDED_modular_temporal_roadmap.md) are **superseded for implementation**, but remain historically informative.
- Repository \`experiments/\` outputs and exact run configurations are empirical records, not superseded facts. Literature reviews under \`docs/references/\` remain sources for attribution, not active implementation directives.

**Change-control principle:** This document records consensus as of 2026-11-28. Do not silently modify architecture, sampling, supervision, annotation scope, held-out splits or resource allocation. Implement the smallest working system first, then review results before further changes.
