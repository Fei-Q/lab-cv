# Phase IV monitored runner

## Deploy

Upload `LabCV_Phase_IV_Monitoring.zip` through the SSH browser. Extract it into your home directory. It is a new package, not a patch to a running Python process. The Phase IV dataset, earlier software packages and completed preflight directories remain unchanged. No dataset rebuilding is required.

```bash
cd ~
unzip LabCV_Phase_IV_Monitoring.zip
cd LabCV_Phase_IV_Monitoring
```

The default `bash launch.sh` remains CPU-only. `--execute` is still required for GPU work. The launch script unsets strict Hugging Face offline variables while the model loader retains pinned revision and local files only. The training objective, model, dataset, sample schedule, hyperparameters, evaluation and checkpoint/backup cadence are unchanged. The changes instrument the actual runner, including preprocessing, forward/backward, optimizer update, validation, checkpoint, backup and report packaging. Use a new run directory for this version: the manifest intentionally rejects resumes with changed code hashes. For an already-started run, use its original code to resume; the new monitor can read its legacy status/logs without modifying it.

## GPU smoke test (no optimizer update)

Terminal 1:

```bash
cd ~/LabCV_Phase_IV_Monitoring
bash launch.sh --execute --preflight-only \
  --validation-bases 8 --budget-minutes 30 \
  --out /mnt/disks/labcv/phase4/runs/p4-monitor-preflight
```

Terminal 2:

```bash
cd ~/LabCV_Phase_IV_Monitoring
RUN=/mnt/disks/labcv/phase4/runs/p4-monitor-preflight bash launch.sh monitor --interval 3
```

The monitor may be started before the runner; it displays NOT YET STARTED. Check `status.json` for `preflight_complete`, `smoke.json` for `passed: true`, and confirm that the monitor observed the loading/preprocessing/smoke stages. The earlier real GPU preflight passed on the original code, not on this monitored runner. Do not treat the CPU fixtures as new GPU verification.

## Full training (only after smoke passes and runtime budget is approved)

Terminal 1:

```bash
tmux new -s p4-training
cd ~/LabCV_Phase_IV_Monitoring
bash launch.sh --execute \
  --epochs 2 --examples-per-epoch 400 --validation-bases 8 \
  --budget-minutes 360 \
  --out /mnt/disks/labcv/phase4/runs/p4-v1-monitored \
  --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
```

Terminal 2:

```bash
cd ~/LabCV_Phase_IV_Monitoring
RUN=/mnt/disks/labcv/phase4/runs/p4-v1-monitored bash launch.sh monitor --interval 3
```

Use `--once` for a single snapshot; `--follow` keeps refreshing after a terminal status. In a noninteractive terminal the default is one snapshot to avoid log flooding. Ctrl-C in the monitor only exits the monitor. The monitor never writes a pause flag, sends a signal or changes run state. The training process continues in its own tmux session. If stopped by the runtime budget or PAUSE, resume using the same package and identical arguments plus `--resume` (remove PAUSE if appropriate). Do not use this version to resume a run created using a different code hash. A runtime budget does not stop the VM.

For preparation status (already completed in the current project):

```bash
OUT=/mnt/disks/labcv/phase4/datasets/phase4-v1 bash prepare.sh monitor
```

Future preparation jobs can use `bash prepare.sh all` with a separate dataset destination via OUT. No need to rerun the current dataset. The old preparation run does not contain the new stage event records, so detailed historical timings/cache counters may be unavailable.

## Data sources and semantics

- `status.json`: atomically replaced current operation, process PID, Linux process start ticks, boot ID, hostname, latest real progress timestamp and counters.
- `events.jsonl`: append-only, session-tagged stage starts/ends, measured stage durations, current operation and counter updates. No artificial periodic timer masquerading as progress. A progress heartbeat may become old during a legitimate blocking operation; stale live status is a suspicion, not a failure diagnosis. Thresholds are per stage (e.g. training 180 s, frame extraction 900 s, backup 660 s). PID identity is verified on Linux; legacy runs have weaker identity evidence. The monitor does not kill a stalled process.
- `launch_status.json` and `launcher_logs/*.log`: capture the actual child process and early failures, even before the training lock/status is initialized. Run-specific stdout/stderr retained.
- `updates.jsonl`, `microbatches.jsonl`: update count and token-weighted loss, latest LR used, preclip gradient norm, duration, current sample counts. Rolling loss weights by supervised tokens across last 10 completed updates. Epoch loss is also token-weighted; this is not the simple arithmetic update loss mean reported historically. Input tokens include the supervised suffix during training. Visual-token counts use the existing encoder's verified 432 image tokens per frame contract. Resumes archive the original logs before rolling back records after the verified checkpoint. Active microbatches are not counted as committed optimizer updates.
- `validation/<tag>/cases/*.json` and `metrics.json`: count completed case files and show only metrics actually computed. B0 EOS is N/A. Correct-candidate retention = 1 - reference-match damage rate. Combined correction = (recovered initially unmatched reference occurrences + rejected initially unmatched specialist predictions) / sum of those denominators; this is a derived annotation-agreement measure, not visually verified correctness. Repeat column is repeat-flag recall. Metrics have the same scoring definitions as the existing Phase IV evaluator.
- `checkpoints/step-*`: committed directories containing weights and hash manifest, not in-progress temporary directories. Presence is a local-save indicator, not a new full checksum verification. `backups.jsonl` marks verification only after `rclone check` succeeds. A local checkpoint is distinct from a remote copy; report backup failure does not erase a completed training marker. `backup_logs/*-copy.jsonl` and `*-verify.jsonl` capture actual rclone JSON statistics for each operation; no simulated throughput or assumption that a transfer equals verified backup. If the installed rclone does not emit structured counters, display N/A. Full remote transfer/check has not been exercised locally.
- System: `/proc/stat`, `/proc/meminfo`, filesystem disk usage, optional NVML and fallback nvidia-smi. Physical GPU memory is labelled separately from MIG memory. MIG utilization is N/A when unsupported. Run disk usage is sampled no more than once/minute and may be N/A on large directories. No recursive hashing or GPU model import in the monitor.
- ETA: last 10 completed update durations estimate training-only remaining time. Validation uses measured case preparation + generation durations. Remaining checkpoint and backup estimates require measured stage durations. Run ETA is shown only once necessary component averages exist and is explicitly approximate (unmeasured final report packaging excluded). Current stage ETA is N/A until sufficient observations exist. Preparation ETA is stage-local; future unknown frame/edit workload prevents defensible whole-pipeline ETA. Frame extraction advances when a recording's verified receipt is committed, not every decoded packet. Cache hit/miss counts are recording jobs, with separate ready/reused/decoded unique frame counts. Virtual edits are timeline transformations, not physically re-encoded videos. Ineligible edit candidates are counted separately from actual processing exceptions, which abort the stage and are reported with tracebacks.

## Verification

`MONITOR_TESTS.txt` records the 23 passing local tests (15 existing + 8 new). The new tests exercise a live synthetic-video preparation run with actual FFmpeg decoding and rerun cache hits, a live subprocess, real SIGSTOP/SIGCONT and termination, PID reuse, stale heartbeat, early exception logging, checkpoint commit visibility, simulated verified backup receipts/stats, partial logs, rollback file replacement, completion and read-only behavior. `PHASE_III_MONITOR_PREVIEW.txt` was rendered from the actual completed Phase III export. Local fixtures do not test actual MIG access, real GPU model execution, or real rclone transfers. Verify those on the VM. No full GPU training was started to produce this package.

Run local tests again with:

```bash
python3 -m unittest test_cpu test_training_cpu test_monitor -v
```
