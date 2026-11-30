# Lab-CV v2.10 dataset readiness pass (2026-11-29)

## Current host handoff (2026-11-29)

Real dense-cache integration passed for TD0006 and TE0135 (P02_01_02); all 88 sampled frames decoded with matching PTS and unchanged supervision. New [host preflight](preflight_host.py) checks cache receipts, media hashes, draft invariants and proposed P0 coverage. Eight tests passed; [full host guide](HOST_PREP.md), [inspection report](reports/host_preflight_inspection.json), [provisional P0 proposal](p0_host_proposal.json), [Drive artifacts](https://drive.google.com/file/d/1Acxl9uK9CWG-tqkfXX5LDxugZNV50Y7r/view?usp=drivesdk). The 500/74 full drafts remain unreleased; the audit reflects local staging only (1/149 train and 0/23 validation video caches), not live VM progress. Actual processor/GPU tests remain pending. All earlier status sections below describe their historical passes.

## Latest preparation status: 2026-11-29 (full M1 and validation inspection drafts)

**Current stage: materialized drafts, not released datasets.** The historical readiness tests below remain valid for their original subsets. The following runs supersede the earlier draft counts; no change to v2.10 methodology, model configuration, or approved split.

| Split | Slots materialized | Family counts A/B/C/D/E/F | Dense spatial pending | Explicit visual-review queue | Released |
|---|---:|---|---:|---:|---:|
| Train (M1) | 500/500 | 50/75/75/75/150/75 | 450 | 75 | 0 |
| Validation (inspection) | 74/74 | 10/10/10/10/24/10 | 64 | 10 | 0 |

- M1: staged the 149 required native training action/step TXT annotations, using the official train split and the existing fixed seed-42 manifest. The builder consumed the existing train ActionFormer, MS-TCN++ and sparse DETR archives. All 500 slots passed schema and reference-integrity validation, with no blocked slots or substitutions. 152 recordings, 22 participants, all seven protocols; all 150 E examples joint under the existing provisional default; 44 global and 31 local F examples. All 450 video examples have both temporal specialist sources; all 50 annotated images have sparse DETR evidence. Only one image has verified temporal alignment. All 500 have protocol evidence.
- M1 review: 38 unique-reference-agreement D slots, 37 other-candidate slots. All 75 require human visual review; remaining 425 are annotation-grounded, not approved. Seven source annotation issues are preserved in the source manifest. Local media present for only 5 video examples and 1 image example during construction; media availability and content hashes must be checked again on the training host.
- Validation: 23 recording-level cache pairs (ActionFormer + MS-TCN++), 10 exact annotated-image DETR caches. All 64 video examples have temporal evidence; all 10 image examples have spatial candidates. A05 and A08 use the **proposed, unapproved** same-protocol replacements in the inspection draft only; original primary plan is unchanged. All 24 E windows unchanged. Ten D slots (5 reference agreement, 5 other) await review.
- Both drafts include the fixed plan, example/evidence JSONL, review packets and queue, source manifest, slot report and file checksums. Do not put raw media or large specialist caches into Git. Download the generated drafts from Columbia Drive:
  - [M1 train500 draft](https://drive.google.com/file/d/1dkyNEKB_t3TRifGY9hHPbtxlSf_pShW-/view?usp=drivesdk) (1,415,425 bytes; SHA256 `8302cedaaabb1dfb22d99b2d7f78c3a23dfdb5e41fc909ed4383c70d31515b30`). ZIP integrity, manifest checksums, exact slot coverage and evidence statuses checked locally; uploaded size verified.
  - [Validation74 inspection draft](https://drive.google.com/file/d/1jyP6JlcZvzgYVQskoSNqob5skyIymBpG/view?usp=drivesdk) (6,060,706 bytes; includes staged validation temporal/image caches).
- Reproduce M1 using the train materialization command below and the committed `train_plan_500.json`; omit `--dense-root` to reproduce this incomplete inspection draft. Run `python release_dataset.py export --dataset "$TRAIN_DRAFT" --out "$TRAIN_DRAFT/review_packets.jsonl"`. Re-materialize in a new directory with dense receipts when ready. Review packets are bound to evidence hashes; regenerate them after evidence updates.
- Remaining gates: completed dense DETR cache integration for train/validation, optional BoT-SORT, media staging/identity, approval of validation image substitutions, supervision decisions, genuine pinned Qwen processor audit, P0/T0/M1. No processor receipts, released examples, GPU experiments, or model scores were produced during this pass. No held-out test annotation content was read during this pass.

## Purpose and scientific boundary

This pass operationalizes the approved v2.10 dataset construction and validation plan. It does not change the backbone, specialists, SFT objective, task-family allocation, or evaluation split. `build.py` remains the original historical train-only pilot builder; `materialize_dataset.py` is the new split-aware entry point. No GPU execution, processor/model download, manual visual verification or training release occurred. Missing caches are pending, not empty predictions. Reference agreement is not visual truth.

## What was tested

- The original validation plan was materialized with native action/step TXT annotations for all 23 represented recordings, validation COCO FPV labels, and a staged real ActionFormer and MS-TCN++ validation cache for P32_06_01. 63/74 examples: A8, B10, C10, D1, E24, F10. All 24 fixed E windows were preserved exactly. Nine D slots lack their locally staged ActionFormer file. Two A slots have no COCO FPV images. All 63 spatial packets are pending in this exact primary-plan draft. No claim of complete model input.
- Default 500-slot training plan A50/B75/C75/D75/E150/F75, seed 42, spans 152 training recordings. An independently tracked 27-slot diagnostic subset (seven staged train recordings) materialized all 27 using real training specialist archives. All six task families represented; three image spatial packets available, 24 dense packets pending. No full 500-example dataset claimed.
- Separate one-image diagnostic tested actual legacy validation DETR cache format; not a primary validation slot. Validation cache does not contain the input JPEG hash; release requires independent identity confirmation or regenerated exact-image cache with hash. No temporal alignment assumed from the JPEG name.
- Seven readiness tests passed, plus 9+7 prior regression tests. The release success test uses a synthetic review/processor receipt in a temporary fixture only, not an actual processor run. No real release receipt exists.
- `compare_paired.py` adds paired participant/recording cluster bootstrap on common window-level metrics and matching reference denominators. Does not implement recording-level deduplication, human evidence verification, or actual correction/recovery rates. Those remain next tasks.

## Source staging

Use isolated Python environment (CPU requirements in `requirements-cpu.txt`). Stage exact split sources and original media, do not inspect test annotations. `SOURCE/annotations_verb.json`, `train.split1.bundle.bin`, vocabulary, protocol mapping, timebase audit, and `v1_train_fpv.json` or `v1_valid_fpv.json` are required. `ANNOTATIONS_DIR/VIDEO_ID.txt` contains native hand/object/step annotations; `VIDEO_DIR/VIDEO_ID.mp4`, `IMAGE_DIR/FILENAME.jpg` are exact media.

Train caches: existing compressed tar archives, passed explicitly via `--af`, `--ms`, `--sparse`. The builder reads matching members once into a temporary directory (disk-space requirement, bounded memory per recording). Validation cache directory convention:

```
VALID_CACHE/
  actionformer/VIDEO_ID/candidates_all.json
  mstcn/VIDEO_ID/segments_steps_only.json
  deformable_detr/VIDEO_ID/IMAGE_STEM.json
```

Also accepts sparse archive-style `deformable_detr/VIDEO_ID/IMAGE_STEM/prediction.json`. Existing Drive directories `lab-cv/v2_outputs/actionformer_valid_batch`, `mstcn_valid_batch`, `spatial_three_model_audit_v1/deformable_detr` are the source for these validation files. Stage contents into separate model subdirectories; do not overwrite same-basename files from different recordings. Dense cache uses `DENSE/{train,valid}/{detections,tracks}/VIDEO_ID/{data.npz,receipt.json}`. Receipt validation and timestamp/class correspondence remain strict. No completed dense cache was accessible for testing this pass. Tracking remains optional; dense detector evidence required for video release.

## Plan and materialize

Commands run from this `qwen/` directory. Use new output folders on every run. Variables are paths to user-staged sources.

```bash
python materialize_dataset.py --source "$SOURCE" --split train \
  --plan-only --out train_plan_500.json
# Optional --counts counts.json (A–F integer counts) and --e-atomic-fraction 0.25.
python materialize_dataset.py --source "$SOURCE" --split train \
  --plan train_plan_500.json --annotations-dir "$TRAIN_ANNOTATIONS" \
  --video-dir "$TRAIN_VIDEO_DIR" --image-dir "$TRAIN_IMAGE_DIR" \
  --af "$TRAIN_AF_ARCHIVE" --ms "$TRAIN_MS_ARCHIVE" --sparse "$TRAIN_DETR_ARCHIVE" \
  --dense-root "$DENSE" --out "$TRAIN_DRAFT"
python materialize_dataset.py --source "$SOURCE" --split valid \
  --plan validation_plan_74.json --annotations-dir "$VALID_ANNOTATIONS" \
  --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --cache-dir "$VALID_CACHE" --dense-root "$DENSE" --out "$VALID_DRAFT"
```

The planner assigns the agreed family counts. Focused tasks spread across recordings, protocols and participants; E uniformly samples nonoverlapping 16s grid windows without replacement, default all joint (atomic-only fraction is configurable, a provisional allocation, not an experiment decision). F mixes local and global. B uses quantized approximate recognition intervals instead of exact target boundaries. C returns all matching same-label occurrences. D alternates reference-agreement and other candidate strata where feasible, with explicit review-required targets; unmatched candidates are not automatically rejected or marked unresolved. A single candidate correction may contain one linked corrected action; richer corrections remain deferred. E empty reference windows require visual review. Multiple slots may share a recording; duplicate visual/query combinations are blocked. No silent backfilling. The current M1 runner still enforces approved 500 counts; other allocations require separate explicit training config/design approval. Do not interpret a 500-slot manifest as 500 usable examples.

### Proposed scene slot repair (not approved)

A05 P24_05_01 → P05_05_01; A08 P24_02_01 → P09_02_01. Both originals have zero annotated FPV images in validation COCO. Replacements use same protocol and annotation availability only; no model scores consulted. All other 72 slots are unchanged. Run:

```bash
python repair_validation_plan.py --plan validation_plan_74.json \
  --coco "$SOURCE/v1_valid_fpv.json" --metadata "$SOURCE/annotations_verb.json" \
  --out validation_plan_74_image_repair_proposed.json
```

Only after explicit approval, regenerate into a separate file with `--approved-by <reviewer> --approval-note <approval>`; the recorded slot hash and original plan hash bind the approved revision. Re-materialize from the approved plan. Do not relabel prior results or approve automatically. Primary release checks original 74 slots and authorized same-protocol A substitutions.

## Review and release (no approval implied)

1. Export `review_packets.jsonl` for a draft. Use actual model-facing sampled media for visual review; original full video separately for input observability analysis. `materialize_preview.py` or `Dataset(..., mode='inspect')` can help inspect frames; the new 63/27 drafts do not include decoded previews. Reviewer records `decision`, `reviewer`, `basis`, `notes`, and optionally `corrected_target` and `media_identity_confirmed`. `human_verified` requires `basis=sampled_visual_review`. D needs exactly one queried candidate assessment; revise requires a linked corrected action. `accept_annotation` is annotation-grounded, not human-verified, and only allowed for eligible non-D, non-review-required examples. `exclude` preserves provenance and blocks release. An explicitly approved batch of annotation-grounded IDs can be recorded using `batch-accept`; this is not an automatic decision. For legacy image caches, independently confirm exact image identity before release. For review changes, export new packets from the current draft; stale hashes fail. Retain raw/corrected targets via new immutable directories and receipts. Review receipts are integrity checks and reviewer attestations, not digital signatures or proof of correctness.
2. Apply decisions to a new reviewed dataset. Then run the actual pinned Qwen processor for selected IDs. This checks exact frames, timestamps, visual grid, assistant-only token mask and target token round-trip. Report includes dataset and vocabulary hashes. Processor must be the real pinned Qwen revision and Transformers version. Full-input audit is used for release; matched baseline generation still independently enforces its token budget. Use larger hardware if needed, no silent truncation.
3. Release only accepted IDs with complete relevant evidence and matching actual processor audit. Train release sets `sft_ready=true` for selected IDs; validation release is validation-only, all 74 finalized slots required. Missing dense receipt, media hash mismatch, unreviewed D, stale decisions, exceeded budget or absent processor result blocks release. Do not create mock receipts outside tests. No actual release performed in this pass.

```bash
python release_dataset.py export --dataset "$DRAFT" --out review_packets.jsonl
# Optional batch acceptance after human inspection and explicit approval:
python release_dataset.py batch-accept --dataset "$DRAFT" --ids approved_annotation_ids.json \
  --reviewer "$REVIEWER" --notes "$REVIEW_BASIS" --out accepted_annotation_decisions.jsonl
# Combine explicit annotation and visual review decisions, no duplicate IDs.
python release_dataset.py apply --dataset "$DRAFT" --decisions decisions.jsonl --out "$REVIEWED"
python probe_processor.py --dataset "$REVIEWED" --vocab "$VOCAB" \
  --video-dir "$VIDEO_DIR" --image-dir "$IMAGE_DIR" --revision "$QWEN_REV" \
  --split "$SPLIT" --examples $(python -c 'import json; print(" ".join(json.load(open("selected_ids.json"))))') \
  --out processor_audit.json
python release_dataset.py release --dataset "$REVIEWED" --processor-report processor_audit.json \
  --ids selected_ids.json --revision "$QWEN_REV" --vocab "$VOCAB" --out "$RELEASED"
```

Train and infer runners now require release receipts, model/vocab/budget match, and verify actual media hashes at decode. P0 inspection override remains a deliberate disposable mechanical probe; T0 and M1 require release. `infer.py --allow-incomplete-inspection` and `evaluate.py --inspection` are diagnostics, not primary comparison. Evaluation API can still score inspection fixtures for regression tests.

## Paired evaluation

Run `evaluate.py` on matched released validation IDs; compare reports via `python compare_paired.py --a B2/metrics.json --b M1/metrics.json --unit participant --samples 2000 --out paired.json`. Hash and ID set must match. Reports stratify all/family, use only common capability metrics, resample participant or recording clusters jointly, and show pooled F1 difference with percentile interval. Five validation participants imply very imprecise exploratory intervals; not a claim of statistical significance. B0 comparison uses shared handless projections only. Full recording merging and reviewed correction/recovery metrics remain pending.

## Reproduce tests

```bash
export LABCV_SOURCE=/path/to/source
export LABCV_PILOT=/path/to/original/pilot_final
export LABCV_VALID_INSPECTION=/path/to/validation_inspection_final
export LABCV_TRAIN_INSPECTION=/path/to/train_inspection_subset
python test_readiness.py
python test_next.py
python test_runner.py
```

`reports/test_readiness.txt`, `readiness_previous_next.txt`, `readiness_previous_runner.txt` record actual CPU test runs. Tests rely on the draft datasets in external artifact archive and original pilot, not committed raw data. Actual processor and GPU stack remain untested; next work: stage all val caches, approve A replacements, integrate actual completed dense outputs, construct full training allocation, review and audit, then P0/T0/M1 per separate authorization. Never use held-out test labels in development.

## Specialist recovery and correction diagnostics (2026-11-29)

Implemented [evaluate_specialist.py](evaluate_specialist.py), with [regression tests](test_specialist.py). This is a supplementary window-level diagnostic; it does not replace the primary evaluator or the native specialist benchmark.

- Family E: use the exact filtered prompt ActionFormer candidates via B0 projection, clip to the evaluation window, and independently match B0 and Qwen events to the same reference events. Maximum-cardinality one-to-one matching followed by tIoU tie-breaking, exact verb/manipulated/affected labels, default tIoU >= 0.5. Hand excluded from this shared comparison. Report reference coverage, recovered baseline misses, retained baseline matches, lost matches, unmatched events, ambiguous assignments and conservative ambiguity-excluded recovery. The recovery denominator is baseline-missed reference events; the retention/loss denominator is baseline-matched events. Report by reference supervision status. Window counts can duplicate events across overlapping windows.
- Family D: only human-verified reference assessments enter the correction denominator. Enforce the queried-candidate response contract and check linked revised action content, known roles and tIoU; correct assessment alone is insufficient for revise credit. Retain, revise, reject and unresolved are separate; report correct decisions/content, erroneous revise/reject on retained candidates, and invalid/missing outputs separately. Do not treat unmatched candidates as false or hallucinated events.
- Baseline-only mode reports coverage, not a recovery rate. Actual Qwen predictions are required for recovery and correction performance. Default CLI requires a released dataset; explicit inspection is diagnostic only.

```bash
python evaluate_specialist.py --dataset "$TRAIN_DRAFT" --split train --inspection --out train_coverage.json
python evaluate_specialist.py --dataset "$VALID_DRAFT" --split valid --inspection --out valid_coverage.json
python evaluate_specialist.py --dataset "$VALID_RELEASED" --split valid \
  --predictions "$QWEN_PREDICTIONS" --out specialist_recovery.json
LABCV_VALID_FULL_DRAFT="$VALID_DRAFT" python test_specialist.py
```

Actual inspection results (no model generation):

| E reference diagnostic | Train500 | Valid74 |
|---|---:|---:|
| Windows | 150 | 24 |
| Reference events | 2519 | 336 |
| Filtered B0 candidates | 5830 | 858 |
| Matched reference events | 2132 | 227 |
| Reference coverage | 84.64% | 67.56% |
| Baseline-missed reference events | 387 | 109 |
| Unmatched B0 candidates | 3698 | 631 |
| Ambiguous reference events | 287 | 32 |

These are annotation-agreement counts, not visual truth, not evidence of generalization by themselves, and not Qwen results. Train and validation windows have different sampling and participant compositions. No verified candidate judgments exist yet, so correction rates are unavailable. The validation draft still uses two unapproved image replacements (unrelated to E). Eight tests passed, including synthetic correction fixtures and a real validation-draft oracle/missing-output integration test; oracle outputs are test fixtures only, not model predictions. Reports: [train](reports/specialist_coverage_train500_inspection.json), [validation](reports/specialist_coverage_valid74_inspection.json), [test log](reports/test_specialist.txt).

Remaining implementation: recording-level aggregation/deduplication and sampled-media review packets; dense cache integration, human review, release and processor/P0 remain pending.

## Recording-level aggregation (2026-11-29)

[aggregate_recording.py](aggregate_recording.py) produces recording-time observation logs from E joint/atomic and F procedural predictions. B/C/D outputs answer narrower questions and are not complete event lists. Sparse global F steps are maintained separately from local/joint step occurrences. All IDs and original window-level rows are retained in source provenance; output IDs are recording-stream-local.

Provisional deterministic postprocessing: convert clip-relative intervals to recording time; require equal known role signatures (hand included for Qwen, excluded for B0), overlap in the common observation window with projected tIoU >= 0.5, complete-link consistency across cluster members, and unambiguous one-to-one cross-window association. Never merge same-window events, unknown roles, disjoint intervals or ambiguously repeated events. Prefer a fully bounded observation, then longest visible interval, as representative; do not union truncated intervals or fabricate continuity. Distinct step occurrences remain distinct unless the same cross-window matching criteria hold. Retain original links/statuses and recompute geometric action-step overlaps only. No GT-dependent merging. Conflicting signatures remain separate hypotheses; temporal matching is not identity proof. This heuristic requires later dense overlapping-window evaluation and is not a trained component.

```bash
python aggregate_recording.py --dataset "$VALID_DRAFT" --split valid --mode b0 --inspection --out b0_recording_logs.json
python aggregate_recording.py --dataset "$VALID_RELEASED" --split valid --predictions "$QWEN_PREDICTIONS" --out qwen_recording_logs.json
LABCV_VALID_FULL_DRAFT="$VALID_DRAFT" python test_aggregation.py
```

Actual B0 inspection on the boundary-corrected versions of the same 500/74-slot drafts (see subsequent frame-plan correction entry): 122 train / 23 valid recordings, 225 / 34 E/F windows. Atomic rows 5830 / 858, no cross-window merges because the E windows do not overlap. Local/joint step rows 480 -> 462 / 75 -> 71; global step rows 766 / 76 unchanged. All 8 regression tests passed (including overlapping synthetic clips, truncation, simultaneous hands, ambiguity, transitive chains and failed/missing predictions). [Train summary](reports/recording_train_b0_inspection.json), [valid summary](reports/recording_valid_b0_inspection.json), [test log](reports/test_aggregation.txt).

Only successful-window coverage is counted. Global step coverage is nominal temporal span, not dense atomic observation. Missing/invalid/generation-limit responses create explicit uncovered regions; duration comes from FineBio metadata, not verified decoded duration. These outputs are not full-recording accuracy or actual Qwen results. Recording-level quantitative evaluation requires dense predefined windows, unique full-recording reference occurrences, and reviewed matching rules; current fixed pilot stays unchanged.

## Sampled-media review and nominal frame-plan correction (2026-11-29)

[prepare_review_media.py](prepare_review_media.py) exports actual model-facing decoder RGB arrays as lossless PNGs, with frame indices, original PTS, clip-relative timestamps, explicit padding, source and pixel SHA256 hashes, prompt, proposed supervision and immutable input digest. Open the local index.html after extracting the bundle; inspect samples before revealing specialist hypotheses and reference targets. Playback is for review, not real-time simulation. Fill the separate decisions.jsonl after adjudication; no decisions are generated automatically. Regenerate media packets whenever evidence or targets change. No processor audit or release is implied.

The initial smoke exposed a nominal frame planning bug: requested lattice times fell inside the clip but their nearest actual native frame could be just before its start. The verified dense-cache branch already excludes such frames; the nominal branch did not. Corrected build.py to apply the same half-open interval constraint using the nominal CFR time. The decoder's strict timebase checks remain unchanged. Rebuilt both original fixed plans in separate directories, with all 500 training and 74 validation examples, same targets, windows, IDs and temporal candidate records. 198 train and 26 valid nominal records each lost exactly one out-of-window boundary frame. No replacement frame, FPS change, window movement, or annotation change. Materializer now also carries source-metadata recording duration and its basis. Old drafts and review digests remain archived; use the new versions for further inspection. Dense receipts still determine actual decoded times at release.

- [Boundary-corrected train500/valid74 drafts and B0 recording logs](https://drive.google.com/file/d/1hcnHxjt3GslYZsCHzgoeP_bk8KHKe3zH/view?usp=drivesdk), 3,091,977 bytes, SHA256 `48b28a3633e2a4eb4fcd685bdd92c2dbfd87ae20c7b96e727173063089a61921`. These are unreleased inspection drafts; the two proposed validation A replacements remain unapproved.
- Actual sampled-media smoke: six successfully decoded training examples (TD0006, TE0135, TA0038, TB0073, TD0066, TE0037), 209 lossless frame files including 3 explicit repeated padding frames; one deliberately selected missing-media case TC0030 blocked. Source media available locally for these six only. No validation media staged for this smoke. No human review performed. The combined local review ZIP is 126,637,586 bytes, SHA256 `47ccb4ac8a615f38a249a1e45eb1e55874a4b385b2d972526073cf089a110860`; Drive upload could not register the large local file reference. Generate on the media host or use the local conversation archive; do not interpret this as a complete review set.
- Three new review tests passed (nominal/dense boundary parity, explicit padding, all 209 PNG and pixel hash/shape checks against actual output, source/input digest and no-review status). The two relevant prior builder regression tests passed. Initial pre-fix review run blocked three clips on boundary mismatch; corrected runs succeeded for all six staged examples. See [test log](reports/test_review_media.txt) and [inspection report](reports/review_media_inspection.json).

```bash
# Run on the host with staged exact source media, after final dense-cache materialization.
python prepare_review_media.py --dataset "$TRAIN_DRAFT" --split train \
  --vocab "$VOCAB" --video-dir "$TRAIN_VIDEO_DIR" --image-dir "$TRAIN_IMAGE_DIR" \
  --review-required-only --out train_review_media
python prepare_review_media.py --dataset "$VALID_DRAFT" --split valid \
  --vocab "$VOCAB" --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --review-required-only --out valid_review_media
# Optional --ids review_ids.json selects a reviewed scope. All frames are exported for each selected example.
LABCV_REVIEW_BUNDLE=/path/to/combined_smoke LABCV_REVIEW_DRAFT="$TRAIN_DRAFT" python test_review_media.py
```

Current next gates: integrate complete dense DETR outputs and optional tracking, regenerate immutable review packets (75 training and 10 validation D slots plus chosen A/E and other capability checks), adjudicate actual sampled and original footage, approve/resolve two validation image substitutions, verify actual Qwen processor and release, then P0/T0/M1. Aggregation and review export are implemented and CPU-tested. No GPU run, training, full-recording Qwen accuracy claim or automatic human-review acceptance.
