# [ACTIVE v2.10] Lab-CV / SteMy setup and research handoff

> **Navigation note (2026-12-06):** Historical design or setup record; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-01_ACTIVE_LabCV_v2.10_Setup_Handoff.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-01_ACTIVE_LabCV_v2.10_Setup_Handoff.md). Original status labels below are retained as historical context.

**Date:** 2026-12-01 (ET)  
**Purpose:** Continuation brief for the next research/setup conversation. This is a dated operational handoff, not a new research-plan version or authorization to execute experiments.

## 1. Start here

The project is transitioning from specialist inference and research design to preparation of a real, reviewable training/evaluation dataset and verified Qwen training environment. The user reports that dense DETR and BoT-SORT inference has finished. The next conversation should take ownership of the remaining setup, starting from the existing implementation and saved artifacts, rather than restart the model-selection or architecture-design phase.

**Read these in order (repository `Fei-Q/lab-cv`, branch `main`):**

1. [AGENTS.md](../../../AGENTS.md): mandatory research conduct, evidence standards, reproducibility and execution authorization.
2. [ACTIVE v2.10 consolidated research, evaluation and implementation plan](design.md): authoritative high-level design, research questions, comparisons, provisional defaults and milestones.
3. [Current pipeline README](../../../scripts/labcv_pipeline/README.md), [host preparation](../../../scripts/labcv_pipeline/qwen/HOST_PREP.md), [dataset readiness](../../../scripts/labcv_pipeline/qwen/READINESS.md), [Qwen runner](../../../scripts/labcv_pipeline/qwen/README.md): current executable interfaces, actual preparation artifacts and gating conditions. Read the latest status blocks before older instructions.
4. [Dense CV runner and receipt format](../../../scripts/labcv_pipeline/cv/dense_v1/README.md), [data staging](../../../scripts/labcv_pipeline/docs/DATA_AND_EXECUTION.md): source/cache contracts, verification, and existing storage. Some status paragraphs are historical.
5. [Detailed living roadmap](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md), especially §9 (data and specialist experiments), §16 (training decisions), and §13 (literature). Read selectively when rationale or historical details are needed; do not substitute old candidate designs for the active plan.
6. [November 27 zero-shot findings](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md), [FineBio source implementation](https://github.com/aistairc/FineBio), and [project literature matrix](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0) for deeper evidence and research background.

**Source precedence:** latest user clarification → dated handoff and current implementation guides for progress → consolidated v2.10 design for agreed methods → detailed roadmap for history/rationale. This ordering is for resolving stale status statements, not overriding approved methods. On December 1 the implementation README and READINESS.md are more up to date than the November 29 49-example status summary in the main research documents. Inspect live code/configs and current artifacts before implementation. No actual model training, code execution, cloud provisioning, data modification or new experiments were performed for this handoff.

## 2. Scientific goal and active architecture

The system should recover what actually happened in recorded laboratory experiments: objects, anatomical acting hands, manipulated/affected objects, fine-grained operations, temporal boundaries and concurrent actions, state changes, procedural steps, semantic activities and evidence/uncertainty. Near-term deliverable: a working offline video-to-reviewable-chronological-execution-log pipeline with defensible empirical evaluation. FineBio is the initial dataset, not the complete task specification. Longer-term scope retains protocol deviations, open-vocabulary activity understanding, full-recording synthesis, cross-lab generalization and streaming/AR bench guidance.

```mermaid
flowchart TD
  V[Original laboratory footage] --> O[Deformable DETR: spatial objects and hands]
  O --> T[Optional BoT-SORT: predicted track associations]
  V --> A[ActionFormer: atomic operation intervals]
  V --> S[MS-TCN++: procedural step segments]
  V --> F[Task-specific full-frame samples]
  O --> R[Canonical evidence record]
  T --> R
  A --> R
  S --> R
  F --> R
  P[Independent expected protocol] --> R
  R --> Q[Qwen3-VL-4B-Instruct + one shared QLoRA]
  Q --> J[Hierarchical evidence-grounded JSON]
  J --> L[Validation and recording-level aggregation]
  L --> E[Reviewable chronological log and derived action graph]
```

- Three frozen specialists (Approach B): Deformable DETR for object boxes/classes, ActionFormer for operation categories and intervals, MS-TCN++ for step categories/segments. ActionFormer fused operation head is primary; separate heads are optional. It does not predict anatomical acting-hand identity. Preserve laterality in Qwen targets.
- Dense DETR at original checkpoint resize (~1067 × 800), 8 FPS, all native candidates stored in original-image coordinates. BoT-SORT recommended at 8 FPS, class-aware, camera-motion compensation on, ReID off; optional downstream evidence. Tracker IDs are fallible associations scoped to recording/class, not verified object identities. Independent raw detections and tracks.
- Qwen receives actual video, compact independent specialist hypotheses and full independent expected protocol. Minimal preprocessing, no mandatory cross-specialist association, no oracle links, no mandatory separate graph generator, no initial modality dropout. Expected protocol does not prove execution. Specialist scores are uncalibrated and not comparable across models.
- One shared Qwen3-VL-4B-Instruct decoder-only QLoRA adapter, focused and joint generative SFT examples. One joint generation request per inference window (not one pass per capability). No auxiliary heads, separate adapters, mandatory multi-stage inference or accumulated Qwen history initially. Derived graph/log from canonical JSON.
- Distinguish candidate assessment retain/revise/reject/unresolved from evidential status observed/inferred/unresolved. Preserve concurrent intervals and explicit censoring, output-local object/action/step references, normalized XYXY 0–1000 and clip-relative seconds; convert to recording time deterministically. Actual step occurrence ID is not expected protocol-step ID.

## 3. How we arrived here and what evidence establishes

| Work completed or reported | Result and decision | Interpretation boundary |
|---|---|---|
| Initial frozen Qwen 8B Instruct vs Thinking exploration | 25 validation cases per model from five recordings; hand+verb F1 about 26.1% vs 27.3%; Thinking roughly 6× slower. | Exploratory narrow-label evaluation, reference/visibility/prompt/schema limitations; not a definitive capability ranking. |
| Subsequent A/B/C/F0/D frozen VLM diagnostic pilots | 54 outputs on only two 6 s clips. 4B vs 8B both 8/8 valid JSON in F0; 2B 6/8. Allocated peak memory approximately 3.79 vs 7.58 GiB (8B cumulative peak caveat), 4B showed some corrections but also omissions. | 4B selected as practical initial backbone, not proven more accurate. No fine-tuning result. |
| Frozen temporal specialist baselines | 30/30 official validation recordings each; MS-TCN++ frame accuracy 88.90%, segmental F1@50 91.66%; ActionFormer fused operation mAP 40.62% across temporal IoU 0.3–0.7. | Native benchmark metrics, not end-to-end execution-log accuracy or directly comparable to Qwen complete hand-specific event F1. |
| Initial sparse spatial and temporal inference | All five original specialist train outputs: 161 MS-TCN++, 161 ActionFormer, 950 each DINO/DETR/modified DINO image records; 3,172 native records with reported archive integrity checks. Validation sparse outputs include 183 images per spatial model. | Existing temporal and exact-image outputs can be reused; no rerun needed for new Qwen windows. |
| Spatial model diagnostic | 950 train JPEGs, 34,226 reference boxes, 2,006 interaction-linked boxes: DETR recall 90.6% overall/91.4% linked, DINO 90.3%/90.2%, all-three retrospective union 93.0%/93.8% (same class, IoU≥0.5, score≥0.3). | In-sample annotation agreement, not detection AP or a fusion implementation. DETR alone selected for initial baseline. |
| Modified DINO relation diagnostic | 260/856 reference pairs recovered; 0/425 complete linked triplets under evaluated native configuration. State predictions pathological; scaling adjustment did not fix. | Cause not isolated (checkpoint, export, implementation or compatibility possible). Defer relationship specialist, not relationship understanding. |
| ActionFormer fused head diagnostic | Seven train recordings, 1,722 reference events, score 0.2 and tIoU≥0.5: fused recall 85.7%, three separate-head intersection 75.8%; fused precision 33.7%. Four train/four validation recordings at score 0.3: fused recall 74.7% vs 55.2%. | Small exploratory samples, hand-agnostic. Cleaner train candidates motivate verification and dependence analysis, not a causal overfitting claim. |
| Seven-clip spatial pilot | Seven 30 s clips, 5,040 detector records, 126 tracker configs, 42 reviewed sampled scenes. Original vs 800×600/640×480 detection agreement overall 95.9%/92.5%; yellow tips 72.3%/62.1%; red tips 36.7%/28.1%. BoT-SORT at 8 FPS mean visible track duration 3.90 s vs ByteTrack 1.83 s, single-frame IDs 8.9% vs 17.9%. | Agreement to original-resolution predictions, not independently annotated accuracy; longer tracks do not prove identity correctness. Original resize/8 FPS selected, optional BoT-SORT preferred. |
| Full dense inference | User reports finished December 1; archives now present on Columbia Drive (see §5). | Completion reported and archive inventory confirmed; no independent payload/receipt validation in this handoff. |

The empirical upstream screening phase is closed. Do not initiate more specialist optimization simply because the numbers are imperfect. Future alternatives remain preserved: DINO/YOLO comparison, relationship model improvement, adaptive/multiscale sampling and crops, visual encoder/merger adaptation, modality dropout, synthetic corruption, out-of-fold specialist predictions, auxiliary heads and richer semantic supervision. Revisit only when downstream evidence and agreed research question justify it.

## 4. Dataset and train/evaluation design

Official FineBio split: **161 train / 30 validation / 35 test**, 226 first-person recordings across seven protocols. Training ~10.3 h, 36,941 atomic annotations, 950 exact annotated JPEGs, 34,226 boxes. All seven independent protocols prepared (124 step instances, 122 native class runs after adjacent class merges). Do not equate class runs with actual step instances. About 68.7% of atomic annotations are shorter than one second, and 47.3% overlap another operation. Preserve role semantics and concurrency. Original source and native vocabulary mapping are separate from predicted evidence.

| Family | Objective | Provisional share / M1 slots | Current visual default (provisional) |
|---|---|---:|---|
| A (T1) | Scene/object grounding, observable relationships | 10% / 50 | Exact JPEG, 1280×960 |
| B (T2) | Atomic actor/verb/manipulated/affected roles | 15% / 75 | 4 s, 8 FPS, 768×576 |
| C (T3) | Locate queried operation | 15% / 75 | 8 s, 4 FPS, 768×576 |
| D (T6/T8) | Verify/correct real specialist candidates | 15% / 75 | 6 s, 4 FPS, 768×576 |
| E (T4/T5/T7) | Discover and jointly reconstruct events (primary) | 30% / 150 | 16 s, 4 FPS, 768×576; 30 s/4 FPS/640×480 extension |
| F (T9/T10) | Action-to-step and procedure reasoning | 15% / 75 | Local and whole-recording coarse context; global candidate up to 96 frames at 640×480 |

Shares are examples, not loss weights. Current materialized M1 plan uses all 150 E slots as joint (provisional implementation choice); F has 44 global and 31 local. Preserve open capability scope, but dedicated deviation training T11 and exhaustive full-recording training T12 deferred. Keep genuine full-video context for coarse understanding while retaining dense windows for subsecond operations.

Supervision: original annotations, deterministic derived labels with provenance, targeted human review. A exact JPEGs; B/C randomized annotation-centered windows; D real prediction-centered; E primarily uniform windows; F step/transition/global. Explicit task-specific target projection, not false empty arrays for unavailable annotations. A matching annotation is not necessarily visually recoverable; unmatched prediction not necessarily false. No pseudo-labels or synthetic errors initially. Ground truth may select training windows but never filter candidates by correctness or enter model-facing evidence. Preserve test split, use only train demonstrations; validation for development/selection.

The independent expected protocol is a contextual input; actual annotations are targets. Treat source labels, derived temporal overlap, human verification, and model evidential status as separate. Preserve original data and version corrected targets. Important audit: only 10/950 train JPEG anchors were pixel-matched earlier, two recordings showed different index conventions; do not transfer boxes to approximate video frames. Use exact JPEGs where possible and verify actual sampled frame/PTS for video grounding.

## 5. New dense and held-out cache artifacts (December 1)

User-provided [Drive parent folder](https://drive.google.com/drive/folders/1U-_FSAJpd0BcvanbHVvt35T8YJdEy4hp?usp=drive_link). Inspected directly using the Columbia Drive connector. It contains [full_cv_v1](https://drive.google.com/drive/folders/13ZlvVBcAwF49GPb-3JU5rpN3n6YQGa3R). The folder inventory and checksum text were retrieved, but the large TAR contents were **not** downloaded or verified here.

| File | Drive size (bytes) | Purpose |
|---|---:|---|
| [dense_spatial_v1.tar](https://drive.google.com/file/d/1Kzmkvau3XdmBg7a5NrUxIILclsHCsKUG/view?usp=drivesdk) | 885,145,600 | Dense DETR/BoT-SORT archive; intended train/valid/test scope per dense runner |
| [specialists_test_v1.tar](https://drive.google.com/file/d/15SRWcgJdQoCIvEBo7VL6qMsg5iGXbYaA/view?usp=drivesdk) | 296,960,000 | Separate prediction-only held-out specialist archive; reserve for final evaluation |
| [SHA256SUMS.txt](https://drive.google.com/file/d/1H8DlA9z4vNUT1KmcvNwgecr0A0OXC0jo/view?usp=drivesdk) | 177 | Expected archive checksums (read directly) |

```text
b55243738957b78c0f431bd25c8c561c124f0ea7597a9b331ab9e6144508ac69  dense_spatial_v1.tar
50424cfcd84b45e1b8a87954550017235ec67b92627a52e000dba460604c2b88  specialists_test_v1.tar
```

Expected dense archive structure (verify actual TAR root before staging): `dense_spatial_v1/{train,valid,test}/{detections,tracks}/VIDEO_ID/{data.npz,receipt.json}`, manifest and detector/tracker provenance. The dense runner's intended scope was expanded from train/validation to all 226 recordings, including prediction-only test preprocessing. Expected coverage 161/161, 30/30, 35/35 for detection and tracking. The separate test archive was intended to contain 35 recordings per temporal model and 213 exact test images per spatial model. Presence is not verified completeness. Do not open or score held-out predictions/labels during development; stage only train/valid subtrees, leave test outputs sealed. This does not change official split or permit test-based selection. Earlier inadvertent retrieval of one test annotation was reported excluded without parsing/scoring.

Verify SHA-256 of downloaded dense TAR, inspect member names/root and safely extract only required development records. Run existing `cv/dense_v1/verify.py` separately for train and valid, then Qwen host preflight for the exact required draft recordings. Check provenance, recorded source-video digest, frame indices, PTS, array offsets, classes, candidate/track correspondence and per-recording receipt checksums. Distinguish incomplete/mismatched receipts from absent optional tracks. Do not rerun GPU inference until a specific defect requiring it is identified and approved. Verification is integrity/coverage, not accuracy. Use existing immutable backup and new output roots; no overwriting native arrays.

Other key data links:
- [Existing train specialist archives](https://drive.google.com/drive/folders/1RvCRr_9ymos_BohV7MjnpEbpVjPwLyOE), [validation outputs](https://drive.google.com/drive/folders/12BZeGCVbC6q0BuoRAyXpjsiFO2_Mzku7), [full spatial pilot](https://drive.google.com/drive/folders/1aicN72YJBQX9wweCmJ2UekIB6UTYYni4), [earlier generated artifacts](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm).
- [M1 train500 inspection draft](https://drive.google.com/file/d/1dkyNEKB_t3TRifGY9hHPbtxlSf_pShW-/view?usp=drivesdk), [validation74 inspection draft](https://drive.google.com/file/d/1jyP6JlcZvzgYVQskoSNqob5skyIymBpG/view?usp=drivesdk).
- **Use [boundary-corrected train500/valid74 drafts](https://drive.google.com/file/d/1hcnHxjt3GslYZsCHzgoeP_bk8KHKe3zH/view?usp=drivesdk) as the before/after comparison reference**, as instructed in HOST_PREP.md, not older drafts.
- [Latest actual dense integration smoke and host-preflight artifacts](https://drive.google.com/file/d/1Acxl9uK9CWG-tqkfXX5LDxugZNV50Y7r/view?usp=drivesdk).
- Original assets under Columbia Drive `lab-cv/FineBio_data`; follow DATA_AND_EXECUTION.md and READINESS.md for exact native files, split-specific media directories, AF/MS/sparse caches and vocabulary/protocol reference copies. Large raw data and generated outputs are intentionally outside Git. Use existing storage, do not regenerate unnecessarily.

## 6. Actual implementation and preparation status

The code is already in [scripts/labcv_pipeline](../../../scripts/labcv_pipeline). The latest README supersedes earlier 49-example, 63/74-validation and 27-diagnostic snapshots; those remain historical. These are prior reported/tested results from the repository guides, not new tests performed in this handoff.

| Component | Status | Evidence / remaining gate |
|---|---|---|
| Research architecture and specialist selection | Agreed | v2.10 consolidated design, §16.1–16.3 |
| Numerical training/visual/evaluation defaults | Provisional | v2.10, confirm actual operational settings |
| Specialist train/validation sparse and temporal caches | Completed previously | Reuse existing archives |
| Dense DETR/BoT-SORT | User-reported complete; Drive inventory confirmed | Verify final archive/receipts and development-split coverage |
| Canonical schemas, task views, source adapter, exact decode and builder | Implemented, CPU-tested | Read current code/config; rebuild with full dense evidence |
| 500 M1 slots | Materialized inspection draft, **0 released** | 50/75/75/75/150/75; 152 recordings, 22 participants, 7 protocols; 149 train recordings needed for video, 450 video examples initially dense pending |
| 74 validation slots | Materialized inspection draft, **0 released** | 10/10/10/10/24/10, 23 video recordings; 64 video examples initially dense pending; two proposed image substitutions |
| Real dense integration smoke | Passed on two actual training examples | TD0006 and TE0135, P02_01_02; 918 cached frames, 91,800 DETR candidates, 31,090 track observations; 24+64 decoded frames match PTS, unchanged supervision |
| Host preflight | Implemented and CPU-tested | Eight tests reported, including corruption/partial receipt/missing media/changed supervision and P0 selection. Prior local staging was 1/149 train and 0/23 validation video caches, not final VM coverage. |
| Review/release framework | Implemented and CPU-tested | No real releases; all 75 train D and 10 validation D require human review; other annotation-grounded targets not automatically accepted |
| Evaluation code | Core window scorer, specialist recovery metrics, paired comparison, recording aggregation and sampled-media export implemented/CPU-tested | Verify on released refs and actual outputs; human-reviewed claim metrics, full-recording quantitative evaluation and operational rules still outstanding |
| Qwen inference/QLoRA runner | Implemented and CPU-tested | No actual pinned processor or GPU integration verified; P0/T0/M1 not run |
| End-to-end model performance | Pending | No trained adapter, no integrated validated execution log, no held-out accuracy |

Specific known blockers: validation A05 P24_05_01 → P05_05_01 and A08 P24_02_01 → P09_02_01 are same-protocol proposed replacements because original recordings have zero annotated FPV images. They were used in inspection drafts only, not approved. Original 74-slot plan remains unchanged. Seek explicit approval, preserve original manifest and 24 E windows. M1 D: 38 reference-agreement and 37 other candidates; all 75 need review. Validation D: 5+5; all 10 need review. The 425 other train examples are annotation-grounded, not approved. Seven native annotation issues retained in manifest. Prior local media coverage incomplete; recheck exact file identity. Legacy image cache lacks some JPEG hashes; confirm identity before release. Only one training image had verified temporal alignment in the earlier draft. Do not fabricate missing modalities or silently mark unresolved as a training label.

## 7. Next conversation: ordered setup workflow

This sequence operationalizes the existing plan. It is a proposed work order, not authorization to execute downloads, code, GPU or cloud actions. Before a material operation, state scope, source/config, why, expected deliverable, validity checks and resource consequences, obtain user approval. Do not ask the user to repeat details already documented.

**A. Verify and stage completed cache (immediate priority).** Use existing host or choose suitable storage; confirm filesystem space and immutable backup. Verify dense archive checksum, train/valid receipt completeness with existing verifier. Do not retrieve held-out labels or use test predictions. Identify the exact source root, video/JPEG directories and previous drafts from HOST_PREP.md. First run before-preflight on boundary-corrected drafts. Do not restart the dense VM or rerun CV by default.

**B. Re-materialize and audit (CPU).** Run `qwen/materialize_dataset.py` with original fixed train plan and current development split data, temporal/sparse caches and final `--dense-root`; validation inspection with same plan and separately tracked proposed A repair. Existing `build.py` is historical train-only pilot, not current scalable entry point. Create new train/valid draft directories. Run `preflight_host.py --previous ...` after rebuilding. Require matching IDs, windows, questions, target projections, supervision, temporal evidence and expected protocols for unchanged plans; inspect actual PTS/sample-lattice differences and spatial cache linkage. Resolve missing, partial or corrupt cache/media blockers. Regenerate review packets bound to the **new** evidence hashes. Do not reuse stale decisions.

**C. Decide remaining review and release policy.** Approve or reject the A-slot repairs; confirm fixed example allocation, joint/local/global mix, candidate selection limits, exact schema/prompt budget and review plan. Select representative 30–60 inspection examples spanning task families, protocol diversity and difficult cases; inspect actual sampled media and source footage separately. Prioritize all D target review, ambiguous events and annotation/visibility issues; review other samples and explicitly accept eligible annotation-grounded IDs only after agreed review. Use `prepare_review_media.py`, `release_dataset.py export/apply/batch-accept`; no synthetic reviewer/receipt, no blind batch acceptance, no hand editing of readiness flags. Preserve rejected and corrected records. Decide how to treat unfit slots (no silent backfill). Freeze the validation reference manifest, scorer policy and human-review rubric before comparisons.

**D. Real processor and host preparation.** Separate Qwen environment from specialist environments. Use existing requirements as candidate pins; verify installation and record resolved package/driver versions. Pin immutable 40-hex Qwen revision; do not use moving branch or assume inference-only checkpoint compatible. Run actual `probe_processor.py` on staged real examples (TD0006/TE0135 useful for initial mechanical checks, not full P0). Verify selected frames, exact PTS, token grid, response labels/shift, target round-trip, termination, no silent truncation, actual processed input/output tokens and media hashes. Full release requires actual audit for each selected reviewed example on the current dataset hashes, not just a smoke receipt. If reviewed targets change, audit again.

**E. P0 feasibility (separate approval).** Recompute the P0 proposal on final integrated drafts. Confirm 6–12 representative examples covering A–F, local/global, longest joint/global input configurations and target lengths. Existing proposal deliberately prioritizes max estimated visual length, not normal task frequencies. `train.py --stage P0 --allow-unreleased-probe` is disposable mechanics only, no retained adapter or training-result claim; normal T0/M1 require actual releases. Verify exactly 252 decoder projections targeted for quantization per current model assumptions, adapter-only finite/nonzero gradients, finite forward/loss, actual update, deterministic reload check, runtime and memory. Actual Qwen selective-logit kernel compatibility is unverified. Choose adequate hardware after measurement; **L4 is not a ceiling**. Use a larger VM if needed rather than compromise relevant resolution, FPS, context or supervision. Confirm specific resource allocation before spending. No silent precision or frame reductions.

**F. Release + frozen baselines.** Apply explicit review decisions, complete real processor audit, run `release_dataset.py release` on immutable reviewed outputs; verify release receipt and accepted IDs. Train release enables `sft_ready` through the actual release tool only. Validation release requires finalized 74 slots and is validation-only. Establish B0/B1/B2 on fixed released validation references with matched processing, precise scopes and raw output preservation. B0 uses existing predictions on shared capabilities, not artificial joint reconstruction. Exact sequencing of P0 and frozen generation can overlap with independent review work once approved; do not gate unrelated setup on exhaustive metadata work.

**G. T0 then M1 (separate approval).** T0 intentional overfit 32–64 released diverse examples, default 50 updates (proposal range 50–100), verify actual learnability, no generalization claim. Fresh M1 adapter from original base, 500 released train examples (current runner enforces counts), three epochs, ~189 optimizer updates; monitor generation and loss. Do not train M1 on T0 checkpoint. Compare B0/B1/B2/M1 with frozen conditions; use held-out validation and reviewed factual reliability for checkpoint selection. Preserve all epoch checkpoints, raw outputs, run manifests and failure cases. Expand and ablate only after evidence. Final test scoring only after configuration/metric/aggregation selection frozen.

## 8. Model, training and evaluation contracts

Existing `qwen/train_config.json`, `modeling.py`, `train.py`, `infer.py`, `data.py`, `probe_processor.py` are the executable source. Read them as needed before invoking. Current proposed implementation: Qwen3-VL-4B-Instruct, NF4 double-quantized decoder projections; BF16 frozen vision/mergers, FP32 adapters, rank16/alpha32/dropout .05; seven decoder projection types; assistant-response-only token CE including termination, mask prompts/visual placeholders/padding; selective logits at supervised predecessor positions, normalize accumulated gradients by total supervised tokens, not microbatch means. Paged AdamW8bit LR 1e-4, weight decay .01, beta .9/.999, clip norm1, cosine/5% warmup, microbatch1/accum8, checkpointing non-reentrant, cache disabled, default SDPA with compatible FA2 option, provisional total cap 32768 with **no truncation**. Package candidate pins in runner README are not validated lockfile. P0 checks full actual stack. Record any proposed change and justification. Do not tune rank/LR/architecture prematurely. Longer inputs may dominate activation memory despite QLoRA.

| Comparison | Scientific question |
|---|---|
| B0 frozen specialists | Native specialist reference on applicable shared fields |
| B1 frozen Qwen, video only | Native visual capability |
| B2 frozen Qwen, video + CV + protocol | Combined additional-context effect vs B1 |
| M1 adapted Qwen, same full evidence | SFT effect vs B2, overall improvement vs B1, correction/recovery vs B0 |

B1/D candidate query is an explicit exception: supply same queried candidate or mark not applicable; no reference answer. Match backbone precision, revision, actual visual frames, prompts/tasks, generation limits, evaluation scope. Do not conflate individual source contribution with B1/B2 joint effect. No separate initial modality-dropout training. Fixed validation pilot 74: 10 each A/B/C/D/F, 24 E joint; exploratory not strong statistical inference. Primary automated atomic endpoint: complete hand/verb/manipulated/affected F1 at tIoU≥0.5. Hierarchical P/R/F1 at verb, hand+verb, +manipulated, +affected and thresholds .3/.5/.7. One-to-one max cardinality then total tIoU tie resolution, preserve duplicate unmatched events. Separate temporal MAE/misses, concurrency/order, step accuracy/edit/segment F1, spatial IoU/class P/R, candidate correction/recovery/retention/introduced errors, human claim correctness/completeness/evidence/uncertainty, JSON/schema/ref validity, latency/memory/tokens. No artificial zero for absent specialist capability. No unmatched=hallucination, no unsupported negative labels. Human review, score coverage, report uncertainty and paired recording/participant cluster comparisons. Keep frozen original references separately from reviewed version. Recording aggregation is implemented in code but full-system validation pending. Exact evaluation rules, review budget, checkpoint tie-break and aggregation policy must be agreed before comparisons.

## 9. Collaboration rules for the next chat

Read repository AGENTS.md and user project instructions. Act as a critical research collaborator, not autonomous implementer. For each consequential decision, establish the scientific question, intended capability, alternative approaches, assumptions, what the experiment does/does not establish, and get consensus before materially changing method or resources. No code edits, dataset generation, new downloads, GPU inference, training, purchases or cloud actions merely because a plan exists. Specific authorization governs the action. Use current artifacts and bounded checks; do not repeat completed upstream benchmarks or reopen architecture without downstream rationale. Prioritize actual understanding and the end-to-end deliverable. Preserve raw predictions, invalid/truncated outputs, original annotations, configurations, source hashes, code commits, seeds and historical results. Disclose all uncertainty and any unexpected deviations. Keep documentation v2.10 unless user requests new version.

## 10. Immediate first response to the new chat

Start by reading this handoff and the current HOST_PREP.md, READINESS.md, Qwen README and dense runner. Summarize the exact remaining tasks and propose a concrete bounded cache verification/staging plan (including which source locations, which split-only checks, how to use final archive and how to avoid test access). Identify any assumptions about actual VM/storage availability rather than invent paths. Ask for authorization only where necessary; the user has already reported inference complete, so do not restart it. Then work through §§7–8 with the user. Keep the consolidated v2.10 design and broader objectives intact.

**As-of verification:** December 1 readback of GitHub main showed roadmap blob `301fbe6caa6a567289ff99fa75cb5f7deef873fd`, consolidated plan blob `f6d195aa0e4c31c5f9a6e6eef138353ce4a7ad62`, READINESS blob `f4c75f9236e795533a3bfac55af056284ca98619`, HOST_PREP blob `7755cfc9f2d29264fa10a013f9899c3098e90aad` and Qwen README blob `c605cbca62da3b9fea4226dab231b3110347903e`. Drive metadata and checksum text confirmed; large archives, actual code runtime, full cache contents and latest VM state not independently validated in this handoff. The older pending-cache/49-example statements in research docs are superseded by this dated status update and latest module guides, not by a new empirical result. No new experiments executed.
