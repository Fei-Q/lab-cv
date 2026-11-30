# Lab-CV v2.10: training-host preparation and dense-cache handoff

Status: CPU preparation, not a dataset release or training authorization. The dense runner on the existing VM must not be modified or restarted for this workflow. Use a completed, immutable snapshot of the required train/validation cache files. Never read held-out test labels or include test predictions in development audits.

## Inputs

Use the [boundary-corrected drafts](https://drive.google.com/file/d/1hcnHxjt3GslYZsCHzgoeP_bk8KHKe3zH/view?usp=drivesdk) as the reference for before/after comparison. The M1 manifest contains 500 slots; the 74-slot inspection validation draft includes two proposed image substitutions, which are not yet approved. Keep the original plans and caches read-only. `READINESS.md` documents native source formats and the review/release policy.

Set the following paths on the host, not in the running specialist environment:

- `SOURCE`: original development metadata, vocabulary, split bundle, protocol mapping, timebase audit and train/valid COCO FPV annotations, as specified in `READINESS.md`.
- `TRAIN_ANNOTATIONS`, `VALID_ANNOTATIONS`: native action/step TXT files for the respective split only.
- `TRAIN_VIDEO_DIR`, `VALID_VIDEO_DIR`, `TRAIN_IMAGE_DIR`, `VALID_IMAGE_DIR`: exact basename media directories (not their common parent).
- `TRAIN_AF_ARCHIVE`, `TRAIN_MS_ARCHIVE`, `TRAIN_DETR_ARCHIVE`: existing training specialist tar archives; `VALID_CACHE`: validation temporal and sparse-image caches.
- `DENSE`: completed dense cache root, including `detector_provenance.json`, optional `tracker_provenance.json`, and `{train,valid}/{detections,tracks}/VIDEO_ID/{receipt.json,data.npz}`.
- `PREVIOUS_TRAIN`, `PREVIOUS_VALID`: directories `train500` and `valid74` in the boundary-corrected archive. `TRAIN_DRAFT`, `VALID_DRAFT`: new output directories. `RUNS`: new audit/report directory. `VOCAB="$SOURCE/finebio_vocabulary_v1.json"`.

Use the isolated CPU environment specified in `requirements-cpu.txt` for the following checks; use normal Python (not `-O`). No GPU is needed. Do not treat a missing or partially copied cache as an empty prediction. If data are copied while the original job runs, audit only complete snapshot pairs with matching checksums, and re-run on a final stable copy before release.

## 1. Audit available data before rebuilding

```bash
mkdir -p "$RUNS"
python preflight_host.py --split train --dataset "$PREVIOUS_TRAIN" \
  --source "$SOURCE" --video-dir "$TRAIN_VIDEO_DIR" --image-dir "$TRAIN_IMAGE_DIR" \
  --dense-root "$DENSE" --out "$RUNS/train_before.json"
python preflight_host.py --split valid --dataset "$PREVIOUS_VALID" \
  --source "$SOURCE" --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --dense-root "$DENSE" --out "$RUNS/valid_before.json"
```

This validates metadata hashes, split membership, dense receipt identity, data checksums, source media hashes, frame/timebase mapping and candidate-to-track correspondence via the existing Dense adapter. It reports missing, partial and inconsistent caches separately. Scope is the recordings needed by the existing drafts (149 train and 23 validation video recordings), not the entire dataset. The dense module's `verify.py` remains the full split coverage tool. A malformed provided tracker cache blocks that recording conservatively; a genuinely absent tracker is optional. Legacy image identity without a cache hash is noted rather than certified, and must be confirmed before release. The preflight's input count is the number of examples without mechanical blockers, not a reviewed or processor-verified count.

## 2. Rebuild with actual dense receipts and audit the differences

Once the needed cache files and media are available, use the original fixed manifest for train; for validation preserve the proposed inspection plan unless the two A-slot substitutions have been explicitly approved. Only the approved validation plan may eventually be released.

```bash
python materialize_dataset.py --source "$SOURCE" --split train \
  --plan "$PREVIOUS_TRAIN/plan.json" --annotations-dir "$TRAIN_ANNOTATIONS" \
  --video-dir "$TRAIN_VIDEO_DIR" --image-dir "$TRAIN_IMAGE_DIR" \
  --af "$TRAIN_AF_ARCHIVE" --ms "$TRAIN_MS_ARCHIVE" --sparse "$TRAIN_DETR_ARCHIVE" \
  --dense-root "$DENSE" --out "$TRAIN_DRAFT"
python materialize_dataset.py --source "$SOURCE" --split valid \
  --plan "$PREVIOUS_VALID/plan.json" --annotations-dir "$VALID_ANNOTATIONS" \
  --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --cache-dir "$VALID_CACHE" --dense-root "$DENSE" --out "$VALID_DRAFT"
python preflight_host.py --split train --dataset "$TRAIN_DRAFT" --previous "$PREVIOUS_TRAIN" \
  --source "$SOURCE" --video-dir "$TRAIN_VIDEO_DIR" --image-dir "$TRAIN_IMAGE_DIR" \
  --dense-root "$DENSE" --out "$RUNS/train_after.json"
python preflight_host.py --split valid --dataset "$VALID_DRAFT" --previous "$PREVIOUS_VALID" \
  --source "$SOURCE" --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --dense-root "$DENSE" --out "$RUNS/valid_after.json"
```

Inspect each report. For the same plan, require identical slot IDs, supervision, questions, component projections, recording/windows, visual configuration, temporal evidence and expected protocol. Sample lattice differences are reported separately for inspection; actual PTS can legitimately change boundary inclusion, but do not accept unexpected changes silently. An intentionally approved plan repair is a separate versioned operation and requires its own explicit comparison. Verify tracker evidence is materialized if the approved input configuration calls for it; optional missing tracks do not imply absence of objects. Check that all required input blockers are resolved before proceeding. Regenerate review packets after the final materialization. Old reviews cannot transfer automatically across updated evidence hashes.

## 3. Prepare actual processor and mechanical P0 checks

The new `p0_host_proposal.json` is a **proposal** from the incomplete M1 draft, not a runnable list of IDs. The audit recomputes a deterministic proposal on the current draft. It selects one maximum-visual-length example per A/B/C/D/E/F-local/F-global stratum, then prioritizes large estimated visual grids on different recordings for up to 12 cases. It never ranks examples by scores, target correctness or availability. This deliberately overrepresents long F-local clips, not the M1 task proportions. Estimated visual tokens use the 32-pixel merged spatial stride and two-frame temporal patch; text, targets and special tokens are not included. Refine/confirm the selection after actual processor measurements. If comparison flags or input blockers remain, resolve them first. Do not extract blocked IDs into a runnable manifest.

Use the separate Qwen environment setup in `README.md` (candidate package pins, actual installation not verified here). Record a verified immutable 40-character Qwen3-VL-4B-Instruct revision and actual installed versions; do not default to a moving branch. CPU processor audit can run before GPU execution. For an inspection subset with all required inputs staged, e.g. the two actual dense smoke examples:

```bash
python probe_processor.py --dataset "$SMOKE_DATASET" --vocab "$VOCAB" \
  --video-dir "$TRAIN_VIDEO_DIR" --image-dir "$TRAIN_IMAGE_DIR" \
  --revision "$QWEN_REV" --examples TD0006 TE0135 \
  --out "$RUNS/processor_smoke.json"
```

These two cases exercise real integrated evidence, not a complete P0 set. TD0006 has an unresolved supervision target; its use here would check mechanics only. The actual processor must verify token count, exact visual grid and timestamp metadata, assistant masking and target round trip. Do not reduce frames or truncate evidence to fit a hardware constraint without review. `probe_processor.py` currently stops on a failed example; use a small explicit subset first. The final release requires a genuine audit covering every selected reviewed example and bound to that dataset's hashes, not a smoke report from another draft. In particular, run the actual processor again after any review corrections that alter target content. No GPU model load or optimizer step is part of this preparation guide.

After full integration, actual processor checks, and separate authorization for GPU execution, P0 can use the existing disposable `train.py --stage P0 --allow-unreleased-probe` route for mechanical testing only, with a separately confirmed 6–12 ID JSON manifest. No P0 adapter is retained. Normal T0 and M1 require release receipts, accepted supervision and a fresh adapter. Do not turn on the inspection override for ordinary training. Validation substitutions still require explicit approval. Follow `READINESS.md` for the review, actual processor receipt and release workflow.

## 4. Verified results for this preparation pass

The interim Drive archive `dense_audit_20261129_114945.tar.gz` was fetched, and only its P02_01_02 train cache and shared provenance files extracted. Its 918 sampled frames, 91,800 native DETR candidates and 31,090 track observations pass the actual adapter; the original source MP4 SHA-256 matches. Two exact M1 slots (TD0006 and TE0135) were rebuilt with the real dense cache, unchanged questions, targets, windows and record IDs. Decoding succeeded for 24 and 64 frames, respectively. These are full-input inspection examples, not released training data. Raw caches and media stay outside Git.

Eight CPU tests passed, including real cache and media verification, deliberate corrupted checksum, partial receipt, missing media, changed supervision comparison and deterministic P0 selection. Reproduce real-cache fixture tests with `LABCV_PREFLIGHT_FIXTURE` pointing to a directory containing `dense/`, `dense_smoke/`, `drafts/train500/`, and `LABCV_SOURCE` pointing to the exact staged source/MP4 directory. `python test_preflight_host.py` runs the self-contained tests without those fixtures and skips real-cache tests. See the [test log](reports/test_preflight_host.txt) and [inspection report](reports/host_preflight_inspection.json).

The [external artifact archive](https://drive.google.com/file/d/1Acxl9uK9CWG-tqkfXX5LDxugZNV50Y7r/view?usp=drivesdk) contains the two dense smoke examples, full local coverage reports, P0 proposal and test log (29,394 bytes; SHA256 `5c55b118d145e2ddb9ed63eecb9b5f12ba4ec17137b78fdcd73734c52d63d643`). The full draft audit found 1 of 149 train video caches and 0 of 23 validation video caches locally available, with only one existing train image mechanically verified before rematerialization. These counts describe staging here, not the live VM job's progress. No full cache integration, actual Qwen processor execution, GPU feasibility result, human review, release or accuracy result is claimed.
