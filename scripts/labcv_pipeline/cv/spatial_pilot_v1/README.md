# Lab-CV spatial tracking pilot v1

Purpose: compare the existing FineBio Deformable DETR checkpoint at three input sizes and ByteTrack vs BoT-SORT on nested frame rates before committing to full video inference. This is a diagnostic pilot, not a benchmark or a new model training run.

## Scope and decisions

- Seven 30-second training clips, one per protocol, selected purposively using the existing action annotations. See `pilot_manifest.json`. Labels are not passed to either detector or tracker.
- 240 requested frames per clip at 8 Hz; 1,680 unique frames, 5,040 detector calls across the three resolutions. Smoke = first complete clip (720 calls). Full reuses smoke detections.
- Source frames are decoded losslessly to PNG. Timestamp selection uses nearest presentation timestamp (relative to first video frame) with earlier-frame tie break; actual selected decoder PTS are verified against FFmpeg showinfo, not inferred from filenames. H.264 source packet/frame count and nominal FPS must agree with training manifest. No annotated JPEG frame-origin assumption is used.
- Original checkpoint configuration uses resize bound (1333,800); lower bounds (800,600), (640,480). Aspect ratio preserved, padding handled by existing MMDetection. Original-pixel boxes, actual resized shapes, all returned native candidates (native top-k cap still applies), original scores, checkpoint hash and frame timestamps are saved. FP32, same weights; no detector training or threshold optimization.
- ByteTrack and BoT-SORT (Ultralytics 8.3.40) at 2/4/8 FPS. Lower rates use exact subsets of cached 8 FPS detections. One tracker per class to prevent cross-class assignments; BoT-SORT shares one global sparse optical flow camera-motion transform per frame across class trackers, no ReID model. Track buffer 30 reference frames at 30 FPS (~1 second, upstream scales by FPS). High/new threshold 0.3, low threshold 0.05, match threshold 0.8, score fusion enabled. These are provisional parameters, not optimized. Clip-local IDs; never treat as verified physical identities or compare numeric IDs across configurations. Track boxes are smoothed, linked to raw detection index. No tracker training.
- Report detector latency (includes resize/forward/postprocessing and transfer of returned detections, excludes file decode and output writing), counts, track duration/count/gaps, tracker compute time (excluding file I/O); these are proxies, not measured identity-switch accuracy. Manual review is required for actual identity errors and missed relevant objects. Do not select configurations solely by fewer tracks.
- Default preview videos compare raw detection-only (score >= 0.3), ByteTrack and BoT-SORT side-by-side for all three rates at native resolution and all three resolutions at 8 FPS. All 18 tracker configurations per clip are cached. Use `pilot.py render ... --render-all` only if additional previews needed.

## Existing VM

Reuse `~/labcv-work/env_mmdet` (PyTorch 2.1.0 + CUDA 12.1, MMDetection 3.3.0, MMCV 2.1.0) and staged `~/labcv-data/FineBio_data/ckpts/deformable-detr.pth`. Package includes unchanged `common.py`, `spatial.py` and `input_manifest.json` from corrected specialist inference runner; this avoids changing the previous scripts. `setup_tracker.sh` installs tracker-only dependencies in separate target directory, not into existing env. Actual tracking smoke runs before ready marker. No automatic model download, VM creation, uploads or credential changes. FFmpeg (with libx264), ffprobe, rclone, unzip, uv required; install missing OS utilities separately.

```bash
export PATH="$HOME/.local/bin:$PATH"
export WORK="$HOME/labcv-work"
export DATA="$HOME/labcv-data/FineBio_data"
export REMOTE="columbia:lab-cv/FineBio_data"
export OUT="$HOME/labcv-results/spatial_tracking_pilot_v1"
cd "$HOME/labcv_spatial_tracking_pilot"
nvidia-smi
rclone listremotes
df -h "$HOME"
bash setup_tracker.sh "$WORK"
bash stage.sh "$REMOTE" "$DATA" smoke
bash run.sh "$WORK" "$DATA" "$OUT" smoke
```

Inspect smoke detector_summary.csv, tracker_summary.csv, logs and `review/` before proceeding. On a successful smoke run:

```bash
bash stage.sh "$REMOTE" "$DATA" full
bash run.sh "$WORK" "$DATA" "$OUT" full
```

Stages `extract`, `detect`, `track`, `summarize`, `render` may be selected as optional fifth argument. Raw results stay separate; existing frames and prediction JSON are reused with provenance checks. Use new output directory after changing settings or script code. If a stage fails, stop and inspect logs before continuing. Do not blindly rerun setup of the original inference environments. The pilot has no access to validation/test recordings. Local storage for original videos, sampled PNGs and output previews is required; check disk space. User may upload the compact detection/tracker CSVs, provenance and preview MP4s for review (not the large frame PNG directory). Suggested backup to the existing authorized GCS bucket (explicit command, no auto upload):

```bash
export DEST=gs://lab-cv-515508-j0h0-20261127/spatial_tracking_pilot_v1
gcloud storage rsync "$OUT" "$DEST" --recursive --exclude='frames/.*\.png$|\.run\.lock$'
```

## Test status

Local: Python compilation, shell syntax, three unit tests (training manifest, nested sampling and box handling), 1-second real-video extraction and resume on P02_01_02 (8 selected frames; exact decoder PTS verified). Full GPU inference, actual installed Ultralytics tracker test, and preview rendering not yet exercised on VM. First attempted full-source ffprobe decode timed out locally; replaced with packet PTS + selected decoded PTS verification. No new GPU experiment or model training performed here. The script does not claim dense tracking ground truth, and the 7-clip sample is not an unbiased estimate of generalization.
