# Stage 6E: lower-LR continuation

Goal: improve routine and focused visual perception by continuing the Stage 6D final adapter (step 450) for one further epoch, without expanding or re-labeling the data. This is a development experiment, not a causal ablation. No test footage, specialist inputs, protocol history, or new negative examples.

## Frozen training design

- Exact copies of 6D's 3,600 training rows and 120 integrated + 60 focused validation rows. All archived parent plan files and final evaluation output hashes are checked. Parent weights must match both the 6D checkpoint receipt and the archived 6D final evaluation fingerprints. The original parent plan hash remains unchanged.
- 2,400 integrated examples and 300 each object/action/interaction/temporal; T1/T2/T5/FPV 900 examples each. The original 96.81% timeline coverage and weak-label status are unchanged.
- 6D-450 visual and decoder LoRA. Qwen3-VL-4B-Instruct, rank 16, alpha 32, dropout .05. BF16; 4 FPS, 640px long edge, 32768 context; assistant-only per-example normalized loss; accumulation 8; clipping 1.0.
- New AdamW optimizer (no momentum carryover), decoder peak LR 1e-5, vision peak LR 5e-6, same 5% warmup and decay schedule. Shuffle seed 45 (next epoch rather than replaying 6D's seed 44). 450 additional updates.
- Save every 50 updates and at 225, 450. Evaluate 225 and 450 on the identical validation panels; 360 cases total. Compare with archived 6A, 6BA, 6BC, and 6D-450 without rerunning baselines.
- Estimated 10.3 hours training based on 6D, 1.2–1.5 hours validation, plus startup/preflight/export. Actual times vary. Check disk; checkpoints include optimizer state; no automatic deletion.
- Monitor is read-only and explicitly excluded from the science hash. All science/execution source dependencies and config remain hashed. No exception to plan/code integrity checks is required.

## VM execution

Upload archive to VM home using existing gcloud workflow. On the VM:

    cd ~
    unzip -o LabCV_Stage6E_VM.zip
    cd ~/stage6e_package
    ./stage6e.sh test
    ./stage6e.sh prepare

Default parent /mnt/disks/labcv/lsv-stage6d-v1; new run /mnt/disks/labcv/lsv-stage6e-v1. If using other locations, pass prepare --parent PATH --run PATH and use same --run for later commands. Preparation requires original 6D frozen data, checkpoint step-000450 and final raw evaluation predictions on VM. It validates them and copies inputs; it does not modify parent data or require new videos.

    R=/mnt/disks/labcv/lsv-stage6e-v1
    cat "$R/continuation_summary.json"
    df -h "$R"
    PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)
    nohup ./stage6e.sh queue --gpu 0 --approve-plan "$PLAN" > "$R/queue.log" 2>&1 &

Queue runs GPU preflight, training, two checkpoints × two evaluation panels, report and ZIP. Default GPU Python is /mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python; pinned versions unchanged.

    cd ~/stage6e_package
    watch -t -n 10 ./stage6e.sh monitor

Dashboard uses local VM timezone explicitly, actual worker-progress / completed-work timestamps, independent dashboard refresh timestamp, PID identity/liveness, stage-adaptive stale thresholds, error and exit code, active log, progress and ETA. Stale warning is not proof of a deadlock; inspect logs/GPU. No automatic process termination. Monitor repairs may be made in place without invalidating a plan.

Resume with the SAME queue command/checksum after inspecting failure and verifying no old worker is alive. Completed training is verified and skipped, partial training resumes at last checkpoint, completed evaluation panels are fingerprint checked. No plan regeneration. If preflight fails, inspect logs/00.log; monitor shows failed job log. Do not bypass safeguards or edit frozen inputs.

After queue completes:

    cat "$R/report/summary.md"
    ls -lh "$R/LabCV_Stage6E_Results.zip"

Report/export can also be re-run using ./stage6e.sh export. Archive contains manifests, parent plan, baselines, raw predictions, logs, summaries, blind review and package code; excludes weights and MP4s. Keep checkpoints on VM.

## Testing and limitations

Seven local CPU unit tests. Archive-based integration with actual Stage 6D frozen inputs and baseline outputs, mock adapter bytes and media-path checks, fake GPU subprocesses. An induced evaluation failure was recovered without repeating preflight/training; final report and ZIP verified. Real parent adapter fingerprint and media receipts are checked at VM prepare; live CUDA and LoRA updates were not executed locally. No new evaluation scores are produced by mock tests. Weak labels and repeatedly used validation panel limit inference; compare learning trajectories, not causal claims about half LR.
