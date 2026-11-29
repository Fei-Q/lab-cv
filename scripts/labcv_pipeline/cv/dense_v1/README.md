# Lab-CV frozen specialist completion and dense spatial cache v1

## Agreed scope

- Official FineBio split lists at pinned revision: 161 train, 30 validation (`valid`), 35 test. No split mixing. All checkpoints remain frozen.
- Dense object detection for all 226 first-person videos: existing Deformable DETR checkpoint, original test resize `(1333,800)` with aspect ratio preserved (actual H×W 800×1067 for 1920×1440 inputs), 8 FPS, FP32, all native returned candidates. No new detector training.
- BoT-SORT at 8 FPS, same class-aware implementation/settings as the completed pilot; camera motion compensation (sparse optical flow), no appearance embeddings. IDs scoped to recording and class, not verified physical identities. Track and detector caches independent. Tracker-only sanitation clips coordinates and drops invalid boxes / scores ≤0.05; raw detections unaltered.
- Original five specialist test predictions: MS-TCN++, ActionFormer on existing I3D features, DINO/Deformable DETR/modified DINO on 213 original test annotation images (32 recordings). These are separate from dense video detections. No train/validation sparse reruns. Corrected modified DINO metadata names to `magnitude, direction_dx, direction_dy`; this does not fix the unreliable binary-state predictions observed earlier.
- Test image identities/dimensions were extracted from the COCO test JSON's `images` field only; no boxes, action labels or relationship ground truth is included or used. No test accuracy assessment or qualitative review. Test is a cache-generation task only.
- Test dense run precedes sparse test run so the same verified source headers can supply exact recording durations and frame counts for temporal models, avoiding a separate video download pass. Train and validation metadata originate from the prepared training/validation timebase audit. All 226 IDs checked against pinned repository split files on VM. Inventory uses verified Drive folder IDs (avoids duplicate empty test folder) and exact feature/image paths.

## Execution on the existing VM

```bash
export PATH="$HOME/.local/bin:$PATH"
export WORK="$HOME/labcv-work"
export DATA="$HOME/labcv-data/FineBio_data"
export REMOTE="columbia:lab-cv/FineBio_data"
export DENSE="$HOME/labcv-results/dense_spatial_v1"
export TEST="$HOME/labcv-results/specialists_test_v1"
cd "$HOME/labcv_full_cv_v1"
```

No reinstall of CUDA, MMDetection, PyTorch, or original specialist environments. Reuse the already-installed tracker target. Check exact remote inventory and dependencies, then run the entire first training recording as an end-to-end smoke test:

```bash
nvidia-smi
df -h "$HOME"
"$WORK/env_mmdet/bin/python" inventory.py "$REMOTE"
bash setup_tracker.sh "$WORK"
bash run_dense.sh "$WORK" "$DATA" "$DENSE" "$REMOTE" smoke
```

After the smoke succeeds, run the following in order (stop on any error). `tmux` is useful for SSH disconnects. Dense test results must exist before generating sparse test manifest. No test content inspection.

```bash
bash run_dense.sh "$WORK" "$DATA" "$DENSE" "$REMOTE" test && \
bash run_sparse_test.sh "$WORK" "$DATA" "$DENSE" "$TEST" "$REMOTE" smoke && \
bash run_sparse_test.sh "$WORK" "$DATA" "$DENSE" "$TEST" "$REMOTE" full && \
bash run_dense.sh "$WORK" "$DATA" "$DENSE" "$REMOTE" train && \
bash run_dense.sh "$WORK" "$DATA" "$DENSE" "$REMOTE" valid
```

Separate stages supported: `bash run_dense.sh ... train detect` (GPU), then `bash run_dense.sh ... train track` (CPU, reads the detection cache, redownloads source video if needed). Default `all` runs detection then tracking per video while it is staged; minimizes video transfer/storage, not GPU idle time. If the run fails, rerun the same command; validated completed stages skip. Resume is per recording, not per frame. Do not change code/config in an existing output root. Failed source video remains in `_video_spool` for retry; only script-owned staged video is removed after successful per-recording completion. `test_sparse/run.sh` supports individual model arguments, preserving the old receipt layout. Stop if inventory or timebase assertions fail; no silent fallback to different sampling.

## Dense cache format

`dense_spatial_v1/{train,valid,test}/{detections,tracks}/VIDEO_ID/{data.npz,receipt.json}`. One receipt per completed video and stage, written last, SHA-256 of the compressed payload. Manifest, detector and tracker provenance, and checkpoint audit at root. Each stage stores source video hash, exact timebase, frame count, resize/algorithm fingerprint and actual PTS. No permanent extracted frames. Frames use nearest PTS to requested `k/8` within half-open `[0, frame_count/fps)`, earlier frame on ties. H.264 source packet count/FPS must match prepared metadata where known, and every selected decoded PTS must match the expected PTS; original dimensions and nominal FPS checked. FFmpeg writes raw BGR frames to memory, not PNG files. Test header timebase `duration_s=frame_count/fps` matches prior training convention. Source videos are not retained in this cache. Timing fields exclude video transfer, decode and serialization.

Both NPZ files use `source_frame_index` (zero-based), `source_pts` (integer in receipt `time_base` units), `frame_offsets` (length n_frames+1), `bbox_xyxy_px` float32 (original image pixels), `class_id` uint8 (zero-based, ordered `input_manifest.json/classes`) and `elapsed_s` per sampled frame. Detector adds `score_native` float32. Tracker adds `track_id` int64 and `matched_native_candidate_index` int32, the **frame-local** row index into the original detector cache. Track boxes are smoothed, raw detector coordinates preserved separately. Same class plus track ID identifies a hypothesized track within one recording. To access frame k:

```python
with np.load('data.npz', allow_pickle=False) as z:
    a, b = z['frame_offsets'][k:k+2]
    boxes = z['bbox_xyxy_px'][a:b]
    classes = z['class_id'][a:b]
    scores = z['score_native'][a:b]  # detection file only
```

Timestamp = `(source_pts[k] - receipt['timebase']['first_pts']) * Fraction(receipt['timebase']['time_base'])` seconds relative to first source frame. Requested timestamp = k/8. No track-based filtering of raw candidates. Candidate order preserved exactly. Tracker IDs are imperfect; no association across recordings.

## Verify and back up

```bash
"$WORK/env_mmdet/bin/python" verify.py --out "$DENSE" --split all --mode all
"$WORK/env_temporal/bin/python" test_sparse/coverage.py --out "$TEST" --scope full --model all
```

Expected dense coverage 161/161, 30/30, 35/35 each for detections and tracking. Expected sparse test coverage 35/35 for each temporal model and 213/213 for each spatial model. The verification checks checksum, coverage, timestamps, native candidate-to-track linkage, and matching provenance, not test accuracy.

Copy verified results to a new Drive location (requires read/write OAuth already configured). Do not transfer staging folders, locks, or redundant hand source/work copies. Use exact same filters for verification:

```bash
export BACKUP="columbia:lab-cv/FineBio_data/specialist_predictions/cv_cache_v1"
rclone copy "$DENSE" "$BACKUP/dense" --exclude '/_video_spool/**' --exclude '/.run.lock' --exclude '*.partial*' --progress
rclone check "$DENSE" "$BACKUP/dense" --exclude '/_video_spool/**' --exclude '/.run.lock' --exclude '*.partial*' --one-way
rclone copy "$TEST" "$BACKUP/test_sparse" --exclude '/hand_object_dino/_hand_work/**' --exclude '/.run.lock' --exclude '*.partial*' --progress
rclone check "$TEST" "$BACKUP/test_sparse" --exclude '/hand_object_dino/_hand_work/**' --exclude '/.run.lock' --exclude '*.partial*' --one-way
```

For provenance and future reconstruction, back up generated `test_sparse/input_manifest.json`, `assets_full.txt` and `assets_smoke.txt` separately, plus source package. `dense_manifest.json` and class order included in source package. Existing training and validation sparse caches remain untouched.

## Verification status and constraints

Local: old pilot unit tests (3), new streaming/cache tests (2), synthetic test manifest generation, 12-second and 400-second H.264 decode tests with actual selected PTS verified (97 and 3,200 frames), Python and Bash syntax checks. Real VM GPU/actual video integrated execution and test sparse model smoke remain unverified. No new GPU jobs launched here. Inventory will check all remote assets; Drive metadata queries only exposed partial feature listings. Frozen model inference, no model training. Test source metadata is extracted without examining targets; no test accuracy or configuration selection. Storage bounded by one source video plus compact caches and existing staged test features, not 226 videos or hundreds of thousands of PNGs. Per-video tracking uses CPU on GPU VM by default; run detect-only and track separately if compute cost warrants. Runtime estimates from pilot exclude decode, transfer, compression and verification, so actual wall time can be materially longer.

```bash
for f in input_manifest.json assets_full.txt assets_smoke.txt; do
    rclone copyto "$PWD/test_sparse/$f" "$BACKUP/test_sparse_manifest/$f"
done
```
