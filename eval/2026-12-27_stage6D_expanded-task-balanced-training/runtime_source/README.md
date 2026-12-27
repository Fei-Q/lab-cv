# Stage 6D: coverage-expanded, example-normalized visual continuation

## Goal

Improve independent laboratory video understanding and focused inspection through expanded footage and equal-example supervised loss. Single continuation of completed Stage 6BC, not E5 or M0. No separate control, specialist, protocol context, history, synthetic counterfactuals or test footage. Changes data and objective simultaneously, so their individual causal effects cannot be separated.

## Dataset

- Keep all 800 integrated camera clips from 6A (600 underlying windows) with exact original labels.
- Select 1,200 new windows from 161 official training recordings using checksum-verified annotations and original media inventory.
- Coverage-first 6/12/24-second candidates, gap-directed starts, rare-event opportunities. After 92% coverage, favor rare tuples and shorter windows. Hard minimum 85%; actual coverage may exceed 95% and is measured at preparation.
- Add 1,200 TPV and 400 FPV clips. Total: 1,800 windows; 2,400 integrated camera clips (1,800 TPV, 600 FPV); balance T1/T2/T5 where available.
- Generate 1,200 focused examples on the integrated clips, 300 per task (object, action, interaction, temporal), 75 per task per camera. Avoid repeated ambiguous temporal descriptions and boundary-touching temporal targets in new training; distribute event midpoints over quartiles where eligible. Exact quotas checked, no silent fallback.
- New targets use conservative Stage 6A v2 conversion, including omission of unverified TPV plunger motion. New labels are weak annotation proxies, not visually verified. Identity TPV timebase remains provisional; duration agreement does not establish frame-level sync.
- Export annotation-empty candidate windows for future review; no unverified negatives enter training. An annotation gap alone is not a negative label.
- Keep 120 integrated and 60 focused validation cases unchanged; no validation/test clips in training. Existing 6A/6BA/6BC predictions reused where present, 6BC required. No GPU baseline reruns.

## Training

Qwen3-VL-4B-Instruct; existing 6BC visual + decoder LoRA rank 16/alpha 32/dropout .05; BF16, new AdamW, visual LR 1e-5, decoder LR 2e-5, 5% warmup then decay, 4 FPS, 640px long edge, gradient accumulation 8, 1 epoch = 450 updates. Native video; assistant answer plus EOS only. Integrated output cap 768 and focused cap 128 unchanged for evaluation. Training has no answer truncation; context 32768.

Loss: backpropagate each example's summed supervised cross entropy divided by its supervised-token count. Divide accumulated gradients by number of examples before gradient clipping. Nominal example weight over the epoch: 2/3 integrated and 1/12 per focused task, not equal gradient magnitude. Log example-normalized and old token-mean losses overall and per task. Previous losses not directly comparable to new objective.

Save resumable checkpoints every 50 updates and at 113, 225, 338, 450. Train once, then fixed validation of four checkpoints (720 cases total). Training approximately 9h based on prior per-example timing; evaluation ~2.5–3h, plus preflight. Actual rates depend on duration and output length. Check disk; checkpoints include optimizer state, archive excludes weights. No automatic deletion.

## VM commands

Upload ZIP from local computer using existing gcloud workflow. On VM:

    cd ~
    unzip -o LabCV_Stage6D_VM.zip
    cd ~/stage6d_package
    ./stage6d.sh test
    ./stage6d.sh prepare

Default parents:
- /mnt/disks/labcv/lsv-stage6a-v1
- /mnt/disks/labcv/lsv-stage6b-v1/C

If custom paths, use prepare --parent6a PATH --parent6bc PATH --run PATH, then use same --run for all commands. Checks parent completion, hashes against archived runs, matching source identities, validation, quotas and coverage. CPU only. Do not overwrite frozen plans; choose fresh directory for design changes.

Review output before spending GPU time:

    R=/mnt/disks/labcv/lsv-stage6d-v1
    cat "$R/selection_summary.json"
    df -h "$R"
    nvidia-smi
    PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)

If summary confirms 3,600 examples, 85%+ temporal coverage and unchanged split, run:

    nohup ./stage6d.sh queue --gpu 0 --approve-plan "$PLAN" > "$R/queue.log" 2>&1 &

Default pinned Python: /mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python. Existing transformers 4.57.3, peft 0.18.0, qwen-vl-utils 0.0.14. Actual GPU preflight tries six task/view examples and a disposable optimizer update, training starts only if successful. Do not start other GPU jobs concurrently.

Separate monitor terminal:

    cd ~/stage6d_package
    watch -n 10 ./stage6d.sh monitor

Resume: identical queue command with same plan checksum after fixing failure and verifying no worker is active. Completed preflight/training skipped; eval fingerprint independently checked. Incomplete training resumes at last atomic checkpoint; uncommitted logs beyond checkpoint preserved separately. Run-level lock prevents duplicate queue. For preflight failure inspect logs/00.log. Do not delete frozen plans or checkpoints.

Results:

    cat "$R/report/summary.md"
    ls -lh "$R/LabCV_Stage6D_Results.zip"

Regenerate using ./stage6d.sh report; complete eval panels only are scored. Archive contains dataset manifests, original labels/provenance, coverage summary, baseline outputs, raw checkpoint predictions, training logs, per-task loss trajectories, evaluation reports and scripts. No MP4s or weights. Download via gcloud compute scp from local terminal.

## Evaluation

Same validation panel across checkpoints and baselines. Strict JSON validity, untimed and temporal F1, tIoU .3/.5/.7, boundary error, order, latency, output tokens and focused metrics. Breakdowns by camera, protocol, duration, annotation status, task. Reference recall grouped by exact phrase exposure (previously seen/newly introduced/still unseen), not novel visual concepts. Raw predictions and blinded semantic review retained. Exact label agreement is not equivalent to visual correctness.

## Local verification

CPU unit tests and full-size sampler simulation using archived Stage6A inventory/durations plus synthetic events. Tests validate structure and mechanics, not actual new label coverage or quota feasibility. VM builder measures actual coverage and verifies each source receipt. GPU preflight and full training have not been run here.
