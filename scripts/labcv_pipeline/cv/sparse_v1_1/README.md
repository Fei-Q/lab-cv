# Lab-CV: GCP frozen specialist training-split inference, v1

## 2026-11-29 GCP compatibility revision (v1.1)

The original v1 package required live fixes on Ubuntu 22.04 / NVIDIA L4. The user reported successful smoke execution for all five models (15/15 outputs, no missing/invalid receipts) after importing torch before native NMS, installing matplotlib/seaborn/scikit-learn/joblib, and permitting only tracked generated binaries and bytecode in the source integrity check. This revision consolidates those fixes, adds a complete temporal import and CPU Soft-NMS check during setup, and avoids skipping the checks based on old ready markers. Python bytecode writes are disabled during setup and inference. No model, checkpoint, input selection, or prediction format changed. The consolidated revision is CPU-tested, not independently re-run on the GPU.

**Do not replace scripts or reinstall dependencies during the ongoing `specialists_train_v3` run.** The runner hashes its Python source and environment; switching revisions requires a new output root and new smoke receipts. Keep the existing successful outputs and their logs. Use this package for fresh deployments or a separately versioned run only. The integrity check validates tracked source changes; it is not an exhaustive security audit of untracked files.


## Scope and status

Prepare actual training-split CV hypotheses for the active procedure-conditioned Qwen pipeline. This is **inference only**, not specialist retraining, QLoRA, feature extraction, evaluation, or final execution-log reconstruction. FineBio's official training split is retained: 161 FPV recordings, 950 annotated FPV JPEGs from 144 recordings. Test data are not used. The package includes an annotation-free selection and timebase manifest derived from the previously audited training manifest and COCO image identities, not bounding boxes, triplets, reference operations, or protocols. The supplied JPEGs are annotation-selected sparse observations; they are not exhaustive video coverage and must not be treated as an unbiased sampling policy.

**Local tests:** five synthetic CPU tests passed using the local PyTorch 2.10 CPU installation; Python and shell syntax checked. No model checkpoints were loaded, no upstream packages installed here, and no GPU inference was executed. Actual compatibility and inference equivalence on the L4 remain to be tested. Do not mistake an output-coverage check for measured accuracy.

## Which upstream code is reused?

- FineBio `cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3` (https://github.com/aistairc/FineBio/tree/cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3), the same pinned source as the validation notebooks.
- MS-TCN++: native `step_segmentation/MS-TCN2/model.py`, mapping and exact checkpoint dimensions; new standalone forward/export runner, not the training script.
- ActionFormer: native model builder, dataset, learned operation head, `inference_multi_prediction_each`, compiled C++ Soft-NMS. Require strict weight loading, the actual 10/35/36 classifier dimensions, the learned 244-operation head, and the exact validation-run `test_cfg` in the bundled manifest. One video at a time, original 16-frame context / 4-frame stride / 8-frame native offset. Returned seconds already include the offset; do not convert again.
- DINO and Deformable DETR: native FineBio configs and MMDetection `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a` (v3.3.0), `init_detector` / `inference_detector`. Check exact taxonomy order and missing parameter/shape mismatches. Record any other missing or unexpected keys in the checkpoint audit.
- Modified DINO: adapt the official `demo_finebio.py` in an isolated compatibility copy. Use native preprocessing, checkpoint, postprocessor, object/hand thresholds (0.1 each), states and offsets. Force the author's pure PyTorch reference deformable-attention forward (as in prior validation); bypass plotting and GT overlay; add `torch.inference_mode()` and JSON export. Numerical parity with original compiled CUDA kernels and native hand-relation mAP are not established. These are post-threshold arrays, not all logits and not verified object relations.

## VM requirements

Use an existing Linux x86-64 GPU VM if available, e.g. G2 L4 24 GiB VRAM with at least 16 GiB RAM and 60 GiB free disk. The existing 100 GB disk may work if free space is adequate; check `df -h`, `nvidia-smi`, and `free -h`. The package does not start or create a VM, reserve resources, change IAM, install drivers, or authenticate Drive/GCS. CUDA 12.1 wheels require a compatible NVIDIA driver. Use a trusted official checkpoint; legacy checkpoint loaders deserialize pickle.

The previous spatial environments used Python 3.10 / PyTorch 2.1.0 + cu121, so those versions are reused. The temporal environment is **a new compatibility choice** using the same torch 2.1.0 pin, rather than the prior Colab torch 2.14.1; it must pass the smoke test, including native Soft-NMS compilation. Do not silently change model parameters or native postprocessing if it fails. Package versions are pinned at the top level, not a complete transitive lock; the resolved versions are exported. For all three environments, `setup_env.sh` requires `uv`, `git`, `g++`, and system build tooling. On Debian/Ubuntu (only if needed, with appropriate permissions):

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl libgl1 libglib2.0-0 unzip util-linux
# Install uv if absent (official installer; inspect before running if desired)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Set paths on a durable disk, not a transient `/tmp` volume:

```bash
export WORK="$HOME/labcv-work"
export DATA="$HOME/labcv-data/FineBio_data"
export OUT="$HOME/labcv-results/specialists_train_v1_1"
```

Run commands below **from the extracted `labcv_gcp_inference` directory**. `setup_env.sh` may take time and downloads packages; run on a compatible CPU VM/disk or prepare the disk before provisioning the GPU if practical. Do not keep an expensive GPU idle unnecessarily.

## 1. Transfer the required data

`assets_smoke.txt` specifies exactly 14 files (five checkpoints, six feature arrays, three JPEGs). `assets_full.txt` specifies 1,277 files (five checkpoints, 322 feature arrays and 950 JPEGs). Estimated feature bytes 11.38 GB, checkpoints 1.83 GB, images additional approximately 0.13 GB; total approximately 13.4 GB, not 43 GB of video. Exact input headers are verified during preflight. No need to transfer original videos or GT labels for this stage. The package preserves the existing `FineBio_data` relative paths.

If already staged on the VM, use that directory as `DATA` and skip the transfer. Otherwise use a configured **existing** rclone remote with access to the Columbia Drive data or to a GCS copy of the data. Example (replace remote path with your actual configured remote; not an assumed existing remote):

```bash
rclone listremotes
export REMOTE='columbia:lab-cv/FineBio_data'
bash stage_assets.sh "$REMOTE" "$DATA" smoke
```

For GCS, use a configured rclone GCS remote pointed at the corresponding data prefix. If no remote is configured, establish authorized access separately; this package contains no secrets and does not bypass OAuth or IAM. `rclone copy` does not delete the remote files. The transfer helper may require installing rclone. No automatic cloud uploads are performed.

## 2. Set up environments and run engineering smoke

```bash
bash setup_env.sh "$WORK"
nvidia-smi
bash run.sh "$WORK" "$DATA" "$OUT" smoke
```

Smoke cases are P02_01_02, P22_01_02, P27_07_01 (three distinct training participants; one selected JPEG per recording). This is compatibility testing, not balanced accuracy evaluation. Every model is loaded once per batch, serially, to avoid GPU memory contention. The smoke must produce 3 outputs per model (15 total); `coverage_smoke_all.json` must report 3/3 for each and no invalid files. Inspect model logs, checkpoint audits, sample JSON, class IDs, native interval validity, and hand backend. If GPU memory or dependencies fail, preserve logs and diagnose; do not proceed to full inference until reviewed. No automatic escalation from smoke to full.

## 3. Run the full training split after smoke review

```bash
bash stage_assets.sh "$REMOTE" "$DATA" full  # skip if assets already staged
bash run.sh "$WORK" "$DATA" "$OUT" full
```

Run a specific model by appending `mstcn`, `actionformer`, `dino`, `deformable_detr`, or `hand_object_dino` to `run.sh`. Rerun the same command after an interruption. It skips completed records only if checksums, input hash, model/environment fingerprint, and requested record identity match. A changed environment/config/checkpoint/code requires a new output root; never mix incompatible runs. Partial exports without completion receipts are regenerated; the hand worker saves native raw exports persistently and recovers them by input hash and run fingerprint after interruption. Do not run parallel writers. Full mode requires matching smoke receipts for the corresponding model. The user must still inspect the smoke, since the code only checks coverage and structural validity.

## Output contract

```
$OUT/
  mstcn/<video_id>/
    segments_all.json
    segments_steps_only.json
    framewise_labels.txt
    framewise_scores.npz
    run_manifest.json
    receipt.json
  actionformer/<video_id>/
    candidates_all.json
    run_manifest.json
    receipt.json
  dino/<video_id>/<jpeg_stem>/prediction.json, receipt.json
  deformable_detr/<video_id>/<jpeg_stem>/prediction.json, receipt.json
  hand_object_dino/<video_id>/<jpeg_stem>/prediction.json, receipt.json
  logs/
  coverage_full_all.json
```

This new run layout nests spatial records in per-anchor directories to accommodate receipts; downstream consumers of the previous validation layout need to use the new paths. Full coverage is 161 MS-TCN++, 161 ActionFormer, 950 each of the three spatial models: 3,172 complete records. ActionFormer keeps every native post-NMS candidate (up to 2,000 per head/video, about 1.29 million total) and flags degenerate intervals instead of silently deleting them. Its learned operation head is not a hand-specific prediction. MS-TCN++ preserves all framewise labels, logits and softmax scores as well as contiguous segments. Spatial predictions keep original pixel coordinates and native thresholds. All scores are uncalibrated hypotheses. Raw files and metadata are not ground truth. Preserve `environment.json`, per-record `receipt.json`, logs and coverage JSON when exporting to permanent storage.

Verify completion independently:

```bash
"$WORK/env_temporal/bin/python" coverage.py --out "$OUT" --scope full --model all
```

Use your authorized existing destination, e.g. `rclone copy "$OUT" remote:lab-cv/v2_outputs/specialists_train_v1_1`, or `gcloud storage rsync "$OUT" gs://YOUR_BUCKET/lab-cv/specialists_train_v1_1 --recursive` if an authorized bucket exists. Check the remote copy before stopping a VM if the disk is ephemeral. No transfer destination is assumed.

## Synchronization and methodological limits

- Use reported rational FPS 30000/1001 and reported duration from the prior audit. Only two training MP4 headers were directly probed; raw video checks and full spatial pixel correspondence are deferred. Actual step/atomic I3D header shapes must match `N x 2048` and `ceil(N/4) x 2048` respectively, float32, and finite. Do not silently crop or pad mismatched features.
- Exact JPEG identity is preserved; filename-based anchor seconds remain approximate until source frames are independently matched. `timebase_frame_origin_uncertain` is true. Do not attach reference boxes to a different video frame. The four source annotation tail exceptions are irrelevant to this annotation-free inference; censor endpoints when later preparing supervision.
- Training data may have been seen by the released specialist checkpoints. These outputs are in-sample specialist hypotheses, not independent validation estimates or out-of-fold predictions. Train/validation/test separation remains intact. No new candidate selection threshold or semantic revision policy is implemented.
- Runtime estimates from earlier T4 validation do not guarantee L4 throughput. ActionFormer raw output volume depends on candidate counts; expect about 0.9–1 GB for its full run. Setup and I/O are separate from inference time; inspect real timings and disk use. No pricing or credit assumptions are embedded.
- No source data, existing notebooks, GitHub repository, or historical outputs were modified by preparing this package. No model was run on GCP.
