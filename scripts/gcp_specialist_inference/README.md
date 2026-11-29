# GCP frozen specialist training-split inference: compatibility revision v1.1

**Date:** 2026-11-29. The user-reported Ubuntu 22.04 / NVIDIA L4 smoke test passed all five specialists (15/15 records, no missing or invalid receipts) using the live-patched v1 package. This directory records the consolidated corrections, not a new GPU run.

## Artifacts

- [Full corrected executable package (Columbia Drive)](https://drive.google.com/file/d/1kdg8NiXAaEXNJOldOjexixYtu9GUyE36/view?usp=drivesdk), `FineBio_data/scripts/labcv_gcp_inference_v1_1.zip`, 55,802 bytes.
- Archive SHA-256: `7fe3dcd0b14789269fc048ae17923ff264e900b865c1f9ffc32d051124b59d7e`.
- [v1.1.patch](v1.1.patch): exact tested unified diff against the original `labcv_gcp_inference_v1.zip` package. The original package is not tracked in this repository; use the complete archive for a fresh deployment rather than treating the patch alone as a standalone runner.
- Patch SHA-256: `deeaaf2888206d2875a3eea20de6ac51836c8e6c6fb40a8a60a07784781f7365`.

## Changes

- `setup_env.sh`: import torch before the compiled NMS module; install pinned matplotlib 3.8.4, seaborn 0.13.2, scikit-learn 1.5.2 and joblib 1.4.2; check the actual ActionFormer imports and run the native CPU Soft-NMS probe. Revalidate even when old ready markers exist.
- `common.py`: permit only tracked generated .so/.o files in the ActionFormer build directory and .pyc files under __pycache__; reject other tracked changes. Preserve pinned commit, official split, environment and receipt checks.
- `run.sh`: disable Python bytecode writes.
- `test_local.py`: regression test for generated artifacts versus modified source.
- No model architectures, weights, inference configs, manifest inputs, label schemas or prediction formats changed.

## Usage

**Do not update the environment or code while the existing `specialists_train_v3` run is active.** The code and dependency hashes enter the run fingerprint; do not mix outputs across revisions. Preserve its completed smoke receipts, raw predictions and logs. For future deployments, use a separate extraction directory and a new output root.

On an authorized VM with the existing read-only rclone remote:

```bash
mkdir -p ~/labcv-gcp-v1_1
cd ~/labcv-gcp-v1_1
rclone copyto columbia:lab-cv/FineBio_data/scripts/labcv_gcp_inference_v1_1.zip ./labcv_gcp_inference_v1_1.zip
echo '7fe3dcd0b14789269fc048ae17923ff264e900b865c1f9ffc32d051124b59d7e  labcv_gcp_inference_v1_1.zip' | sha256sum -c -
unzip labcv_gcp_inference_v1_1.zip
cd labcv_gcp_inference
```

Follow the package README for setup, smoke testing and full inference. Alternatively, apply `v1.1.patch` with `git apply --check` and `git apply` in a freshly extracted, unmodified v1 package. Do not apply it to the manually patched live VM copy.

## Validation and limits

Six CPU-only contract/regression tests passed; Bash and Python syntax checks passed; ZIP integrity passed; applying the patch to a clean original archive reproduced the revised files byte-for-byte. The consolidated package has not been independently installed or rerun on GCP; the reported successful smoke test applies to the user's live-patched version. Top-level dependencies are pinned, not a complete lockfile. The source integrity check validates tracked changes, not all untracked files. Modified DINO still uses the official reference PyTorch deformable-attention backend, with parity to the original CUDA extension unverified. In-sample specialist training predictions are not independent accuracy evidence.

No GPU resources or current inference outputs were modified during this revision.
