# Lab-CV v2.10 dataset readiness pass (2026-11-29)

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
