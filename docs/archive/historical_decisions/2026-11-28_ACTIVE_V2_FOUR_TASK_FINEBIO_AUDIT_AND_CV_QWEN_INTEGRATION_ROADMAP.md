# [SUPERSEDED v2] SteMy Lab-CV: Four-Task FineBio Audit, CV-Qwen Ablations, and Evidence-Grounded Execution Logs

> **Navigation note (2026-12-06):** Historical roadmap or decision; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md). Original status labels below are retained as historical context.

**Date:** 2026-11-28  
**Status:** **[SUPERSEDED v2] Historical roadmap; no longer authoritative**  
**Project:** Columbia COMS 4991-10 Deep Learning for Computer Vision and the longer-term SteMy laboratory-video research program  
**Supersedes:** [[SUPERSEDED predecessor] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)  
**Historical context:** [November 27 streaming-compatible research plan](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md), [November 22 broader research plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md).

> **November 28 decision:** First audit FineBio's *remaining spatial object-detection and manipulated/affected hand-object benchmarks* alongside the already executed temporal models. Then, **after agreement on precise experiment settings**, compare raw-video Qwen against controlled combinations of step, atomic-action, object and hand-object evidence. Retain or remove CV modules based on incremental correctness, completeness, grounding and cost, not on the number of integrated models. Broader datasets (including LabOS/LSV) and targeted fine-tuning are **planned research avenues, not authorized runs**. Independently discovering visible events remains essential: no CV module or protocol label is an oracle.

> Superseded on 2026-11-28 by the [ACTIVE v2 procedure-conditioned CV-Qwen architecture and training roadmap](2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md). The following historical plan and empirical records are preserved; its next-stage priorities are no longer current.

---

## 1. Scientific scope and deliverables

**Primary scientific question:** Which specialized temporal, spatial and interaction predictions, if any, improve a VLM's reconstruction of what actually happened in laboratory footage, compared with the same VLM receiving video alone? Distinguish improvement from better temporal sampling, semantic priming, larger prompt/context budgets and extra model calls. A claim that a model improved execution-log understanding requires measured **semantic correctness, event coverage, temporal relationships, and evidence support**, not just FineBio native mAP/F1.

**Near-term deliverable:** A working, inspectable **offline video-to-execution-log** pipeline. The log should capture objects, visible hands, spatial relationships, atomic actions, concurrent operations, temporal intervals, functional activities, procedural steps, object-state changes, uncertainty and exact video evidence. Reconstruct **observed execution** separately from inferred intent, expected protocol behavior, unobserved absence and visually unrecoverable outcomes. Preserve source predictions and rejected alternatives.

**Broader research scope:** Open-vocabulary scene comprehension, temporal/action graphs, protocol verification/deviations, generalization across labs, adaptive sampling, alternative VLMs and specialist fine-tuning all remain in scope. The existing FineBio labels are useful supervision and benchmark conventions, **not** a complete definition of what happened. Future causal streaming/AR assistance remains a research goal, without an immediate real-time guarantee.

**Near-term sequencing agreement:** Audit remaining FineBio models first; assess their spatial contribution; design controlled Qwen ablations; build an evidence-grounded end-to-end log; evaluate transfer; only then choose targeted adaptation based on observed failures. This order is a research plan, **not a requirement to execute every optional branch**. The course deliverable must remain achievable even if a specialist model fails compatibility testing.

**Approval boundary:** This roadmap documents decisions only. It does not authorize code edits, model runs, checkpoint downloads, new annotations, GPU/cloud expenditure or training. Each experiment still needs agreed clips/splits, FPS/resolution, model revisions, prompt/format, scoring and resource bounds.


## 2. Verified progress and what the evidence establishes

### Frozen Qwen context and historical bottlenecks

Earlier Qwen3-VL-8B-Instruct/Thinking FineBio studies (original 25-case/model pilot and later 45-case diagnostic work) measured limited strict label/schema agreement, not comprehensive scene understanding. The J0/H0 video-only experiment attempted repeated overlapping atomic/step windows and had observed inference and JSON-validity difficulties. Preserve raw outputs, prompt versions, malformed responses and timing records; do not call these results a definitive indictment of VLM perception or infer an unconditional speed advantage for CV guidance.

### Newly completed pretrained temporal CV baselines (2026-11-28)

**MS-TCN++:** All **30/30 official FineBio validation recordings** completed with zero failures. Official validation metrics: frame accuracy **88.90%**, Edit **95.77**, F1@10 **97.22%**, F1@25 **97.22%**, F1@50 **91.66%**, F1@75 **68.59%**. Saved under `MyDrive/lab-cv/v2_outputs/mstcn_valid_batch/`. The earlier single-video `P05_02_02` result (93.01% frame accuracy) is not a replacement for cross-recording evidence.

**ActionFormer:** All **30/30 official validation recordings** completed with zero failures. Official native validation mean mAP over temporal IoU 0.3–0.7: **verb 60.87%**, **manipulated object 46.87%**, **affected object 50.14%**, **fused atomic operation 40.62%**. Classifiers include **10 verb, 35 manipulated, 36 affected and 244 fused operation output categories** (236 atomic-operation classes present in this validation reference). Each head exported the native **2,000 candidate cap/video**, 240,000 predictions total; **169** were boundary-clipped zero-duration detections, flagged and retained in native records but ineligible as positive-duration timeline events. Predictions and evaluation saved under `MyDrive/lab-cv/v2_outputs/actionformer_valid_batch/`.

These metrics demonstrate reproducible **native FineBio validation** inference and indicate coarse procedure segmentation is easier than strict atomic detection. They **do not** establish end-to-end event completeness, independent visual truth, calibrated action probabilities, hand-instance grounding, speed from original pixels or cross-dataset transfer. Published FineBio figures commonly concern its **test** split, so do not treat validation-versus-test numbers as matched comparisons. Released-checkpoint training exposure should be confirmed before claiming independence. Original postprocessing, head mappings, feature provenance and zero-duration caveats must remain auditable.

**Already satisfied:** earlier temporal asset/inference gates G0/G1 for MS-TCN++ and ActionFormer. **Not yet established:** native spatial-model inference, fused candidate filtering, Qwen benefit, execution-log quality or cross-dataset generalization.

Sources: [FineBio implementation](https://github.com/aistairc/FineBio), [MS-TCN++ validation output](https://drive.google.com/drive/folders/1JPbbd40T21K6kG6XUdGdOBOudP62IuFo), [ActionFormer validation output](https://drive.google.com/drive/folders/1a4XvSNpwwGFIHyR6kgeJJK0qd4kGZ7Ky).


## 3. Audit all four FineBio benchmark capabilities

| Capability | Released candidates | Nature of information | November 28 state |
| --- | --- | --- | --- |
| Procedural-step segmentation | MS-TCN++, alternative ASFormer | Frame/interval step identities and coarse activity context | **MS-TCN++ 30-video validation complete**; ASFormer not required by default |
| Atomic-operation detection | ActionFormer | Timestamped verb, manipulated, affected and fused operation hypotheses | **30-video validation complete** |
| Frame-level object detection | DINO, Deformable DETR | 35 FineBio hand/equipment classes with per-frame bounding boxes | **Repository/config and Drive asset audit begun; inference pending** |
| Hand-to-manipulated/affected-object detection | Modified DINO hand-object detector | Hand manipulation states and object relationship/offset proposals | **Repository/Drive asset audit begun; inference pending** |

**Verified Columbia Drive assets** at `MyDrive/lab-cv/FineBio_data/ckpts/`: `dino.pth` (579,232,009 bytes), `deformable-detr.pth` (515,194,905), `dino_checkpoint_e30.pth` (561,278,348), and `handobj_checkpoint_e5.pth` (188,348,734). COCO-style `annotations/coco_annotations/v1_{train,valid,test}_fpv.json` and `object_detection_images/` are present. These facts verify possession, **not** checkpoint compatibility, strict loading or completed spatial inference.

**Audit tasks before any GPU execution:** inspect exact state-dict keys/configs, category and state mappings, required input geometry/normalization, dependency/CUDA builds, native output schemas, score/postprocessing policies, FPS/frame-to-video mapping, evaluation metrics and ground-truth isolation. The ordinary detector configs use MMDetection and 35 object/hand categories; **DINO and Deformable DETR are alternatives**, with published FineBio test AP of **53.3** and **56.1**, respectively, not proof of best performance for our videos. The modified hand-object model uses a separate older DINO stack and extra relationship branches, whose published full hand–manipulated–affected correctness is weak. Do not equate object detections with verified contact or causal interaction.

**Source-code compatibility findings:** the public DINO FineBio config has an apparent `v1_test_fpv..json` typo and a COCO `load_from` default; explicitly load the released FineBio checkpoint. The published hand-object demo primarily saves rendered images and may read ground-truth metadata for a comparison overlay; construct a **label-free structured export** and keep validation annotations out of inference. The respective instructions cite older PyTorch/CUDA versions; a modern Colab compatibility test is still pending.

**Spatial-temporal interface questions:** frame sampling density, selection without reference-event boundaries, object role grounding, detection-to-action temporal alignment and optional identity tracking require explicit design. Do not silently infer persistent object IDs or merge spatial objects simply because category names match ActionFormer labels. If DINO and Deformable DETR yield redundant predictions, keep a single detector unless comparison shows complementary error reduction.

Sources: [FineBio object detector implementation](https://github.com/aistairc/FineBio/tree/main/object_detection) and [modified hand-object detector](https://github.com/aistairc/FineBio/tree/main/manipulated_affected_object_detection/DINO_ver).


## 4. Candidate architecture and alternatives (not yet frozen)

```text
Source video, verified timestamps and frame index
 |                                     |
 +-- TEMPORAL CV                       +-- INDEPENDENT QWEN VIDEO PASS
 |   MS-TCN++ steps                    |   scene / objects / relations /
 |   ActionFormer action hypotheses    |   open-vocabulary action discovery
 |
 +-- SPATIAL CV (after audit)
     DINO or Deformable DETR boxes
     modified DINO hand-object links
             \                            /
              \                          /
           Typed, provenance-linked hypothesis ledger
            (CV proposals + independent VLM observations)
                           |
                  Evidence inspection/reconciliation
             original frames + alternatives + missing events
                           |
              Temporal event/state graph (optional view)
                           |
            Evidence-grounded, chronological execution log
```

**Principle:** Original video remains the evidence authority. CV and independent VLM results are fallible hypotheses. The verifier can accept, reject, revise, add or leave unresolved. Neither FineBio's taxonomy nor a protocol template can prevent an out-of-vocabulary observed event from being logged.

**Alternatives worth comparing rather than assuming a winner:**
- **A. Video-only Qwen:** independent descriptions and events, no specialist assistance.
- **B. CV-first verification:** lowest integration complexity, but is exposed to candidate omissions and anchoring.
- **C. Dual-lane discovery:** Qwen independently describes the frames before seeing specialist hypotheses; later reconciliation handles disagreements and missed events. **Preferred initial hybrid research architecture.**
- **D. Adaptive second-look:** selective higher-density frames or crops in contested/missing intervals, only if a simpler approach establishes value and cost bounds.
- **E. Future learned integration:** train specialist CV models, Qwen LoRAs or learned fusion only after the ablations identify a specific gap.

All candidates are evaluated on their **incremental** contribution. Adding every model by default is not a design requirement. Keep systematic background visual coverage so CV false negatives do not become invisible to Qwen. Operational inference can be offline and batch-based; future causal streaming remains possible with timestamped, provenance-preserving interfaces.


## 5. Evidence normalization contract

Preserve the native outputs separately, then write a minimal typed evidence timeline. Proposed conceptual record, **illustrative, not measured**:

```json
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
```

The score is a raw model score unless calibrated, **not a 73% probability that the event truly occurred**. Maintain original versus normalized labels, timestamp conversion and confidence semantics. Do not flatten concurrent actions to one label; never silently delete contradictions or null object roles. Candidate step membership can use temporal overlap for proposal, **not automatic semantic confirmation**.

Keep absolute video times in the persistent log. VLM input may use local window times, but conversion to absolute times must be explicit, checked, and recorded.

**Current-roadmap spatial extension:** Optional object candidates must include source frame timestamp, image size, coordinate system, category ID, bounding box, native score and checkpoint/config provenance. Hand-object edges reference spatial candidate IDs with state/offset confidence and an `unverified_relation` status, not the fact that an object was touched. Temporal/action-to-box association is itself a hypothesis. Preserve conflicts, missing objects, unannotated proposals and native classifier heads separately, even when labels resemble one another. Do not interpret two related ActionFormer heads as independent corroborating sources.


## 6. Controlled raw-video + Qwen ablations

**Design goal:** Quantify which *information type* improves observed actions, object roles, temporal grounding and execution-log quality, and whether adding CV harms through false-positive priming. Proposed conditions below are a menu for an explicitly approved study, **not a committed exhaustive factorial run**.

| ID | Inputs | Primary diagnostic |
| --- | --- | --- |
| C0 | Raw video only | Qwen-only semantic/event baseline |
| C1 | Raw video + MS-TCN++ (S) | Added procedural-step context |
| C2 | Raw video + ActionFormer (A) | Added temporal atomic/action hypotheses |
| C3 | Raw video + one object detector (O) | Added boxes, visible object identities |
| C4 | Raw video + hand-object detector (H) | Added candidate hand/object relations |
| C5 | Raw video + S + A | Complementarity of coarse and fine temporal models |
| C6 | Raw video + A + O + H | Complementarity of atomic and spatial signals |
| C7 | Raw video + S + A + O + H | Full candidate set; complexity versus marginal gain |

Start with a **small controlled subset** selected from visually reviewed development clips and first compare **C0 versus one guided condition** on identical frames, frozen Qwen, identical answer requirements and generation settings. Add individual-module and combined conditions based on findings; avoid spending GPU budget on a full 16-way factorial by default.

**Differentiate two CV benefits:** (i) **semantic guidance**, in which identical video frames are used and only candidate text/boxes differ; (ii) **temporal frame guidance**, in which CV-selected frames replace or augment baseline samples. For (ii), match total frame/pixel budgets and include an equally dense video-only sampling control. A third factor is independent Qwen discovery **before** versus **after** reading CV labels (anchoring test). Record token counts, wall-time, latency, GPU memory, source frame manifests and multi-call counts.

**Candidate selection is not yet specified.** ActionFormer has 2,000 post-NMS predictions/head/video; native scores are uncalibrated and the 0.10 display threshold was not tuned for downstream verification. Compare coverage-aware/diversity-preserving top-K, rank-based and calibrated-threshold methods only after inspecting candidate recall/precision and rare events. Keep original dense native outputs intact.

**Qwen/model status:** Frozen Qwen3-VL-8B-Instruct is a default *control backbone*, not a claim of optimality. Reuse or explicitly revisit the earlier direct (A0), observation-first (B0), graph-first (C0), zero-shot and genuine one-shot pilot design when justified; do not mistake a historical J0/H0 run with different frame budgets for a controlled C0. Output representation (natural-language observations, event JSON or graph) and one-pass versus multi-pass reasoning remain measured alternatives. No exact FPS/window/resolution/token setting is approved by this roadmap.


## 7. Log structure and reconciliation

Minimum event/log fields:
- Stable event ID, recording ID, `start_s`, `end_s`; actor/hand, action, manipulated object, affected object, contextual scene state and unknown values.
- Event level (state, atomic, functional, step), parent-step/operation link, temporal ordering/containment/overlap.
- Evidence source: original video intervals/frame references; raw CV prediction IDs; Qwen decision; any independent instrument/user confirmation only when actually available.
- Evidence status with operational definitions: `supported_observation`, `tentative_inference`, `conflicted`, `unresolved`, `rejected_candidate`.
- Candidate-to-final mapping and revision history. Keep initial candidate even if Qwen rejects it.

Reconciliation is jointly **algorithmic and semantic**. Deterministic code normalizes timestamps, sorts, checks intervals, proposes temporal matches, removes exact duplicates if justified, and enforces schema validity. Qwen provides grounded interpretation, semantic matching, conflict resolution and step grouping. No assumption that a purely deterministic interval matcher can infer laboratory intent; no assumption that Qwen's explanation is automatically correct.

Render a chronological execution log as the core artifact, with optional graph/timeline visualization. Preserve each raw module response and exact video frame manifest, especially parse/schema failures.

**Current-roadmap graph semantics:** A graph is a *representation* of time-indexed actors, objects, actions, containment, overlap, state changes and unresolved alternatives, not proof of inferred causal mechanism. Include `observed` / `inferred` / `unsupported` / `unknown` field-level provenance. Downstream protocol mapping must never change an observed event into a planned one or claim a missing annotation means a step did not occur.


## 8. Evaluation on FineBio, visual audits and external laboratory benchmarks

Three complementary evaluation layers are required; do not pool incompatible scores:

1. **Native benchmark reproduction (FineBio).** Preserve frame accuracy/Edit/F1 for steps, temporal mAP for atomic operations, COCO-style AP/AP50 and manipulated/affected subset AP for object detection, and the hand-object detector's progressively stricter hand/state/relation AP. Use each model's official annotation schema and exact split. These numbers assess *native tasks*, not log factual completeness.
2. **Visually reviewed execution-log quality.** Construct a bounded development set spanning participants, procedures, tiny tools, occlusions, concurrency, missed CV predictions, annotation-negative windows and protocol-relevant state changes. Score scene semantics, event presence/omissions, actor/hand, manipulated/affected roles, temporal boundaries/order, justified step grouping, unsupported assertions, meaningful abstention and provenance. Human review must distinguish **unannotated**, **not visible**, **visibly absent** and **clearly observed**. Version any review corrections separately from source labels. Include semantic/hierarchical partial credit only with prespecified matching rules.
3. **External transfer/monitoring.** Audit [LabOS LabSuperVision (LSV)](https://huggingface.co/datasets/cong-lab/lsv) for its available video, multiview/egocentric perspective, protocol-context, step identification/progression and pipetting-error tasks. Compare native LabOS benchmark performance separately from our own event-log evaluation; error recognition is not the same as dense temporal action or box accuracy. Assess [LabProc](https://huggingface.co/datasets/LabProc/labproc) as another *candidate* source for temporal/state tasks after verifying access, licenses, annotation definitions and subject overlap.

**Split discipline:** FineBio train for demonstrations/fine-tuning, validation for iterative development, and untouched FineBio test for frozen final assessment. Avoid cross-video/participant leakage and overlapping frames across train/evaluation datasets. Audit LabOS/related releases for protocol, participant, video and pretraining overlap. Hold out an external dataset when tuning on another one. If published checkpoints' training exposure is ambiguous, describe limits instead of calling validation results unbiased generalization.

**Report:** Per-capability metrics, hard examples, omissions, hallucinations, calibration, actual pixel-to-log end-to-end throughput, preprocessing/feature extraction cost, frame/prompt/decoding budgets, memory and failure modes. Matched video/Qwen conditions support stronger causal conclusions about *information added* than comparisons with different FPS, prompt length or call counts. No generalization claims from one recording.


## 9. Broader-dataset adaptation and training (research avenue, not a prerequisite)

Broader supervised adaptation remains **in scope**: fine-tune the released FineBio detectors/temporal models on compatible laboratory datasets, expand the instrument/action taxonomy, investigate new interaction labels or specialist Qwen LoRAs, and evaluate across labs. The decision to train must follow a failure diagnosis and a data/label/compute plan, not the mere availability of a checkpoint.

**First verify task compatibility.** Box detectors need box labels with class identities. Hand-object models need source/target hand/object and state relationships. Atomic temporal detection needs timestamped action/object operations. Procedural models need step segment annotations. LabOS's step/error tasks do **not** automatically provide all these supervision targets. Mapping taxonomies across datasets demands a versioned crosswalk that distinguishes exact equivalents, semantic parents, unknowns and unsupported labels; do not silently conflate verbs or object roles.

**Training protocol:** Keep original released checkpoints as frozen references; version every fine-tuned model, weights/optimizer/config, original/revised labels and augmentation; isolate training examples and group-separated validation/test; measure in-domain performance, external transfer and forgetting on FineBio. Compare against frozen specialists and Qwen-only/hybrid baselines using identical evaluation conditions. Report improvements in outcome measures and compute/memory cost, not just native benchmark gains.

**Possible alternatives:** fine-tune only one poorly transferring model, use open-vocabulary spatial grounding (e.g., Grounding DINO, which is distinct from FineBio's DINO detector), train a relation verifier, use smaller task-specific LoRAs, or leave specialized CV frozen while changing Qwen evidence selection. Every alternative needs an explicit testable hypothesis; none is authorized here.


## 10. Updated gates, status and priority

| Gate | Work package | Status / evidence-based exit |
| --- | --- | --- |
| **G0–G1 Temporal baselines** | Check official FineBio assets; run MS-TCN++ and ActionFormer | **COMPLETED 2026-11-28:** strict ActionFormer checkpoint loading, source timebase checks, 30 validation recordings/model, native outputs and metrics |
| **G2 Spatial model audit** | Audit DINO, Deformable DETR and hand-object checkpoint/configs/labels/dependencies/metrics/export | **NEXT agreed research task; preliminary repository and asset audit completed**, no spatial runtime inference yet |
| **G3 Spatial smoke/validation** | On approval, run label-free fixed-frame inference, native evaluators, small visual inspection; compare alternative box detectors | **NOT STARTED**; precise frame selection, environment and budgets to agree first |
| **G4 Evidence interface** | Align temporal intervals and per-frame boxes/relations with video timestamps; preserve raw IDs, conflicts and coverage gaps | **PROPOSED** |
| **G5 Frozen-Qwen ablations** | Visually reviewed matched-frame C0/CV-guided conditions, later combination and anchoring/sampling controls | **AGREED COMPARISON DIRECTION; designs/compute pending consensus** |
| **G6 Offline execution log** | Independent Qwen discovery, reconciliation, grounded event/step graph and time-ordered log | **REQUIRED NEAR-TERM DELIVERABLE; NOT YET IMPLEMENTED AS END-TO-END SYSTEM** |
| **G7 External evaluation** | LabOS/LSV and potential LabProc task audit, appropriate external generalization checks | **PLANNED research extension; data/access/metric audit pending** |
| **G8 Targeted fine-tuning** | FineBio/supplemental supervised adaptation or Qwen specialization only if diagnosed need | **CONDITIONAL; no training approved** |

**Priority constraint:** Do G2 first as agreed; do not treat all optional CV models or external dataset benchmarks as blockers to achieving G6. If limited time requires parallel design, define G4 interfaces without assuming spatial models will be usable. Proceed to new code and GPU work only with task-specific authorization and pinned evaluation conditions.


## 11. Engineering and reproducibility

- Pin Qwen revision, CV checkpoint SHA/config, feature encoder provenance and normalization, class map, dataset view/split, sampling manifest, prompts, schema, decoding settings, inference engine and GPU.
- Preserve all raw outputs and error cases; distinguish generation validity from semantic correctness. The 4,096-token cap was an experiment-specific maximum, not necessarily a sensible new default.
- Use distinct v2 output directories/GCS prefixes from historical J0/H0 baselines. Do not overwrite predictions, reference annotations or checkpoints.
- Use batched local writes and periodic bounded GCS synchronization rather than expensive repeated whole-prefix listings per window. Benchmark before claiming I/O is dominant.
- If using more GPUs, partition recording/windows and use separate output prefixes; multiple `tmux` sessions on a single 24-GB L4 do not create capacity.
- The previous Flex-start VM was deleted after its 2-hour lifetime; STANDARD VMs accrue charges until stopped. Verify checkpoint sync, and stop unneeded GPUs.
- The Jupyter notebook should clearly present visual inputs, source models, student-written integration, runnable inference (or reproducible precomputed example), quantitative/qualitative results and limitations.

**Current-roadmap reproducibility additions:** Store object/hand predictions with frame timestamps, image resolution, raw per-box/class scores and native state/offset branches. Keep the original 30-video temporal validation outputs immutable. Separate native model evaluation from Qwen-output evaluation and label-driven candidate selection. Log missing-frame coverage and any detector-generated frame selection, with per-condition pixel and token counts. New inference and fine-tuning runs must have distinct versioned result prefixes.


## 12. Explicit decisions, proposals and unresolved choices

| Item | Current decision state |
| --- | --- |
| Broad scientific scope and evidence-grounded offline execution-log deliverable | **AGREED**; do not reduce to FineBio labels |
| Audit all four FineBio benchmark capabilities before choosing modules | **AGREED NEXT DIRECTION**; spatial audit incomplete |
| Preserve MS-TCN++ and ActionFormer 30-video results | **DONE**, immutable research baseline |
| Make Qwen inspect original video alongside fallible CV hypotheses | **AGREED** |
| Keep independent Qwen event discovery, rather than only postprocessing CV proposals | **PREFERRED architectural proposal**; ablation needed |
| Compare different raw-video + S/A/O/H combinations, remove low-incremental-value components | **AGREED research question**; exact subset/configs not approved |
| Deformable DETR versus DINO selection, whether to include hand-object model | **OPEN**, native performance and integration value to test |
| Candidate threshold/top-K, frame sampling, output schema, prompt, zero/one-shot, token budget | **OPEN**, declare before inference |
| Cross-dataset evaluation including LabOS/LSV and possible LabProc | **AGREED exploration**, benchmark/data audit pending |
| Fine-tuning released models on broader compatible datasets | **LONGER-TERM RESEARCH OPTION**, not approved training or guaranteed availability of labels |
| Optional temporal zoom, tracking, specialized LoRAs, fast/streaming SteMy branch | **RETAINED OPTIONS**, not mandatory initial architecture |
| New code, model runs, GPU expenses, annotation modifications or training authorized by this roadmap | **NO**. Require separate explicit instruction |

Avoid calling an evaluation design or module necessity “approved” unless it is actually agreed. Future change requests should identify how they alter evidence semantics, data splits, model configurations, resource use or interpretation.


## 13. Sources, provenance, and navigation

- **Immediate predecessor:** [[SUPERSEDED predecessor] CV-Guided VLM Execution Reconstruction](2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md). Its full content is retained for history and its implementation priorities are superseded by this document.
- [FineBio dataset and all benchmark implementations](https://github.com/aistairc/FineBio); [object detection](https://github.com/aistairc/FineBio/tree/main/object_detection); [manipulated/affected hand-object detection](https://github.com/aistairc/FineBio/tree/main/manipulated_affected_object_detection/DINO_ver).
- [LabOS LabSuperVision](https://huggingface.co/datasets/cong-lab/lsv), [LabProc](https://huggingface.co/datasets/LabProc/labproc). Verify current licensing, source data, task definitions and overlap before use.
- [Original VLM-first project plan](2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md), [historical streaming-compatible architecture](2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md), [Qwen expanded pilot](2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md), [document status index](../../decisions/README.md), [research-agent rules](../../../AGENTS.md).
- The actual source of computed metrics is the saved native manifests, prediction JSON and evaluator output in Columbia Drive. Documentation is not a substitute for run artifacts. Preserve exact model checkpoints, feature files, source commits, split identities, raw frame manifests, annotations and prior results.

**Change control:** Record every consequential research-direction change as a dated new document; explicitly mark the previous document superseded, update navigation pointers, and do not overwrite earlier experimental evidence.

