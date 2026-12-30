# LabCV Phase 4: training-ready Stage 1A + Stage 1B (D1)

This package supersedes the two separate preparation ZIPs for **starting D1 training**. Stage 1A audits the dataset and Stage 1B trains the paper-based DualDETR reimplementation with the official FineBio FPV atomic-operation joint vocabulary. Stage 2 role-factorized output adaptation remains deferred.

## Run on the GPU VM

Extract the package, then:

```bash
cd LabCV_Phase4_Training_Ready
nohup ./start.sh --launch --fetch-source > ~/phase4_d1_launch.log 2>&1 &
tail -f ~/phase4_d1_launch.log
```

This command explicitly authorizes a full 30-epoch D1 run after all checks pass. It does not launch D0, extract new features, install dependencies or inspect test labels. Default output: `/mnt/disks/labcv/phase4-atomic/ready-v2`. The launcher selects the existing Qwen3 GPU Python environment if import-compatible, otherwise system Python. Override with `PYTHON=/path/to/gpu/python`.

- The launcher finds a clean pinned FineBio checkout, or clones the official source if authorized with `--fetch-source`.
- It searches `/mnt/disks/labcv` and the home directory for existing extracted I3D features, checks expected IDs, shape and temporal length, and links matching files without copying them. If there are multiple nonidentical candidates for an ID, it refuses to choose.
- **Verify feature provenance:** array geometry alone cannot prove the actual backbone, view or RGB/flow order. Use the official FPV atomic-operation RGB+flow I3D release. Supply its directory explicitly if known: `./start.sh --launch --fetch-source --features /actual/path/to/official/features`. Repeat `--features` for split directories. See `input_discovery.json` for missing IDs or conflicts. Features are not bundled; [official feature folder](https://drive.google.com/drive/folders/1AtolcxANmL-ZEtxUnJoeV5V9YrH6W0Dt).
- Stage 1A audits all 161 train and 30 validation recordings, hashes source/feature files, checks finite arrays, and writes immutable input manifests.
- D1 builds temporal windows, checks 150-query capacity and writes the resolved plan. The GPU preflight runs a real, high-density training batch forward/backward.
- If preflight succeeds, the runner starts the full training job with the exact approved plan hash. It evaluates every five epochs and saves latest/best checkpoints.

Use `./start.sh --fetch-source` without `--launch` to prepare only. Re-run with `--launch` and the same output directory to start afterward (omit explicit repo/features arguments once the immutable Stage 1A plan exists).

## Monitor

```bash
watch -n 5 ./monitor.sh
```

The monitor reports actual worker progress, elapsed time, update rate, ETA, liveness and stale warnings. Before the worker starts, inspect the launcher log. The worker log is at `/mnt/disks/labcv/phase4-atomic/ready-v2/d1/runs/d1/worker.log`. Training writes `last.pt`, `best.pt`, epoch summaries, validation predictions and metrics.

If a run is interrupted, preserve the original run directory. To resume an existing checkpoint, use the instructions in `dualdetr/README.md` with a **new** run ID. Never overwrite a run or change its frozen configuration.

## Configuration / verification

Default: 244 joint classes, hidden dimension 256, 6 encoder layers, 5 decoder layers, 150 queries, batch size 2, FP32, 30 epochs, frozen 2048-dimensional I3D arrays. AdamW; validation every five epochs. Model initialization is random, not a pretrained DualDETR checkpoint. D0 comparison is separate and required before attributing any performance advantage to D1. The architecture and its deviations from the paper are detailed in `dualdetr/README.md`.

An actual release annotation ends 0.1853 s beyond recording duration. The audit now permits recorded rounding up to 0.25 s, reports the discrepancy, preserves original annotation intervals and clips targets to available training windows. No original annotations are modified. See `ANNOTATION_CHECK.json` for verified annotation counts and estimated window capacity; those estimates do not substitute for real feature checks.

Locally verified: pinned official source and annotation checksum; all 43,399 train/validation rows; 5 Stage 1A and 8 D1 synthetic CPU tests, including a complete tiny training/checkpoint run; launcher source selection, feature discovery, conflicting duplicate rejection and test exclusion. No actual I3D arrays or GPU were available locally. Actual dataset preflight, memory use, speed, accuracy and full training remain unverified.
