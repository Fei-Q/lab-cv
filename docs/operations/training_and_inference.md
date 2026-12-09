# Training and inference execution guide

> **December 9 status:** Five correction-supervised epochs completed through checkpoint 644. All training commands below are historical, not instructions to restart. The exact E4/E5 continuation scripts and manifests are in the external results archives. See [completed run](../phases/correction_supervised/completed_epochs_1_5.md) and [submission plan](../COURSE_SUBMISSION.md). Standalone inference entrypoint and clean environment reproduction remain unverified.

**2026-12-06 ET.** This guide separates actual historical commands from the implemented correction runner. Run only after explicit authorization. Repository scripts for the older v2.10 pipeline are not drop-in replacements for run-local Phase IV sources.

## Workflow

1. Identify run, immutable dataset, package source, starting adapter and planned config. Verify source manifest, IDs/splits, video hashes, exact timeline mapping, adapter hash, pinned environment and storage.
2. Prepare/reuse exact media; keep reference-only fields out of model inputs. Count actual processor and supervised target tokens. For native videos verify frame indices, geometry, temporal grouping and timestamp order; no silent frame dropping or context truncation.
3. Normal correction-run launch automatically performs worst-case representative preflight, including actual training forward/backward when training, then immediately continues if checks pass. Optional preflight-only flag is for debugging. The implemented runner uses this workflow; GPU checks must pass in the actual environment.
4. Run in separate terminal/tmux, monitor real progress, preserve checkpoint/optimizer/scheduler/RNG state for reproducible continuation, validate at agreed boundaries, distinguish local and verified remote saves.
5. Export raw logs, source/config snapshots, predictions and scores. Preserve invalid/truncated outputs and any fallback policy; no unapproved change to hyperparameters or dataset to force completion.

## Historical P4 training (completed)

The downloadable LabCV_Phase_IV_Training.zip was extracted on the VM. Its launch, preflight and monitor commands belong to the historical package. The executed run p4-v1 used 2 epochs, 400 presentations/epoch, accumulation 8, 100 optimizer updates, LR 5e-5, 65,536 context, 1,024 output cap. The source snapshot in Phase_IV_Results.tar.gz is authoritative; see [training record](../phases/04_counterfactual_training/results.md). Do not launch historical training again merely because it appears in this guide. P4 E2 is a starting adapter for the next experiment, not a resumed optimizer state.

## Historical A3 inference (completed)

Recorded package commands, from the extracted LabCV_A3 directory:

```bash
cd ~/LabCV_A3
bash launch.sh --preflight-only --budget-minutes 30
bash launch.sh --execute --budget-minutes 120
# separate SSH session:
bash launch.sh monitor
```

The historical two-command workflow paused after preflight. The execute path reused completed passes; the user explicitly requested one automatic preflight-and-continue workflow in future. The recorded A3 run completed, so these commands are reference only. Budget is a run ceiling, not VM shutdown. See [A3 results](../phases/04_counterfactual_training/visual_input_experiments.md). Its sequential revision is inference-only; later training will initially fit the full log in a single call.

## Historical correction training (initial launch)

The training-only CPU Colab audit has completed; see [finalized data and run record](../phases/correction_supervised/implementation_and_run.md). The runner is the complete delivered LabCV_Correction_Training_Run.zip; the Git source-only snapshots do not contain its generated inputs. The base launch performs automatic preflight, then trains; do not rerun an existing directory as fresh. The current VM has both ordered resume patches applied. Original run manifest and checkpoint hashes must remain intact.

### Monitor and pause

In a separate VM SSH session:

```bash
cd ~/LabCV_Correction_Training_Run
bash launch.sh monitor
# One snapshot:
bash launch.sh monitor --once
# Request graceful pause only when needed:
touch /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE
```

The monitor is read-only. Ctrl+C exits it, not the training worker. Before resuming or applying a patch, confirm the worker is no longer live and stage paused. Install only the exact ordered patch packages using their provided apply.sh; both require an existing paused run and verify predecessor hashes and locks. The GPU patch follows the CPU prefetch patch. Do not use a fresh clone as a substitute for the run-local package.

### Resume (already-patched current run)

Use a new or stopped tmux session on the VM; do not start a second worker. From within tmux:

```bash
cd ~/LabCV_Correction_Training_Run
rm -f /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE
bash launch.sh --execute --resume --cache-gib 110 --feature-cache-gib 16 \
  --budget-minutes 720 \
  --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
```

The GPU patch performs real-device profiling and then automatically resumes, reusing a compatible completed profile when possible. Optional --gpu-profile-only, --reprofile, --feature-cache-gib 0, and --disable-gpu-optimizations are documented in the [exact patch guide](../../scripts/labcv_pipeline/phase4/correction_supervised/patches/gpu_speed/README.md). The latter is a fallback to continuous CPU prefetch and original GPU computation; no silent reduction of data or frame quality. Cache expansion is allowed by the explicit patch; other experimental settings remain strict. The original base runner is documented [here](../../scripts/labcv_pipeline/phase4/correction_supervised/base/README.md). The 720-minute cooperative budget does not stop the VM or guarantee all work finishes.

Training checkpoints every five updates (and graceful pauses), 52-case annotation-guided screens at 50/100/148, verified backup attempts, continuation automatically after intermediate screens, then full 136-case overview evaluation of selected checkpoint. Latest reported step 28 while profiling; inspect actual status and outputs before claiming progress or selecting additional work.

### Export while training continues

After step-50 evaluation completes, in another SSH session:

```bash
RUN=/mnt/disks/labcv/phase4/runs/p4-correction-v1
tar -czf ~/LabCV_Step50_Results.tar.gz -C "$RUN" \
  validation/B0 validation/screen-step-00050 \
  updates.jsonl microbatches.jsonl gpu_optimization_profile.json
```

Confirm paths exist and screen completion first; if a profile report is absent, omit it and record that limitation. Logs may grow during read-only export; completed predictions are stable. Download via browser SSH. This does not include large checkpoint or media caches. See [monitoring and backups](monitoring_and_backup.md).
