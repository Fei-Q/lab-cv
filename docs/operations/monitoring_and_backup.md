# Monitoring, resumption and backups

> **December 9 update:** The correction worker completed all 644 updates and both E5 evaluation scopes. Archive receipts record verified checkpoints 50/100/148/272/396/520/644, full overview validations 396/520/644, and E4/E5 reports. The final monitor indicated stage completed, worker not live. This is successful completion, not a stalled run. See [archive record](../phases/correction_supervised/completed_epochs_1_5.md) for hashes and limitations; earlier snapshots below are historical.

**2026-12-06 ET.** Based on the Phase IV monitoring requirements and executed run observations. A3/Phase IV package monitors were implemented and used; this is the shared operational contract for subsequent runners, not a claim every feature exists in every historical version.

## Dashboard requirements

Read-only in a separate SSH session; refresh ~2–5 s without flooding. Closing the monitor must not stop training. Read structured events, atomic status files, saved progress, actual process identity/liveness and raw logs. Distinguish not-started, progressing, potentially stalled, paused, completed, failed, unexpectedly terminated and stale prior-run state. Use PID with process start/boot identity where available; legacy status may lack verified identity. Heartbeats must represent progress or explicitly labeled activity, not a synthetic timer masking a stall. Thresholds stage-aware.

| Stage | Essential measurements |
| --- | --- |
| Preparation / media | Recordings, unique windows vs augmented records, edits and rejected examples, annotation transforms, extracted/expected frames, cache hits/misses, disk, throughput |
| Training | Epoch and committed updates, examples, accumulation progress, current case/variant and operation, aggregate update loss and rolling/epoch loss, LR, preclip gradient norm, input/visual/target tokens, duration and ETA |
| Validation | Checkpoint, cases, current condition/case, generation tokens/latency, valid/invalid/truncated counts, completed metric comparisons only |
| Checkpoint / backup | Last local save, update/timestamp, last verified remote receipt, unbacked updates, transfer progress/failures |
| System | GPU/instance vs physical memory, process GPU memory, utilization where supported (N/A on MIG when unavailable), CPU/RAM/disk, PID/runtime |
| Errors | Current failure, exception/traceback summary, recent warnings, actual log paths |

Separate individual microbatch loss from token-weighted optimizer-update loss. Training-only ETA = remaining committed updates × measured rolling update duration; epoch ETA similarly. Validation ETA from measured completed cases or passes; overall ETA additionally needs remaining validation, media prep, checkpoint and backup timings. Use N/A for unmeasured stage costs, never substitute a training-only estimate for whole-run ETA. Inference pass count and final case count differ in multi-pass A3.

## Historical examples

P4 run directory `/mnt/disks/labcv/phase4/runs/p4-v1` contains status.json, events.jsonl, update/microbatch logs and checkpoint/backup receipts in archived output. At update 51/100, monitor showed 409 examples including one microbatch of uncommitted work; use 408 committed for progress. At 100/100 the runner was still validating epoch 2; training completion is not whole-run completion.

A3 dashboard: `bash launch.sh monitor` inside extracted LabCV_A3. Preflight status `paused (terminal)`, operation "GPU preflight complete; execute to continue", GPU ~1 MiB, old heartbeat meant no active inference. It was not stalled. The completed run had 78/78 saved passes, 52/52 cases, 74 valid passes and 2 earlier-draft fallbacks. Final `completed.json` and comparison.json corroborate completion. Monitor display is not independent verification of every metric. See [visual report](../phases/04_counterfactual_training/visual_input_experiments.md).

## Checkpoint and remote verification

Persist model adapter and, for continued same-run training, optimizer/scheduler, step and RNG state, config and sample order. A warm start in a new run is distinct from exact resume. Save atomically; verify local files before marking successful. Remote transfer completion is not verified backup: compare expected file hashes or the run's explicit verification receipts. Track local saved update vs verified remote update. Never claim remote success from a local checkpoint alone.

Phase III receipts recorded verified updates 19/38/57; P4 receipts recorded step-00050/step-00100 and report-epoch-2. Current remote bytes were not independently checked. A3 had no automatic verified remote backup. Preserve all local and remote historical results. The correction runner implements scheduled saves and backup attempts with verification receipts. Latest supplied monitor at step 28 reported local checkpoint step-00028 and Latest backup: none; no remote success established.

## Export example (historical A3, completed)

```bash
cd /mnt/disks/labcv/phase4/runs
tar --exclude='p4-a3/media_cache' -czf ~/Phase_IV_A3_Results.tar.gz p4-a3
ls -lh ~/Phase_IV_A3_Results.tar.gz
```

Download the archive through browser SSH. Excluding reproducible media cache preserves disk/network resources, but the archive is not self-contained for visual verification; original MP4s and weights remain separate. Keep manifests, exact code, input/target snapshots, raw responses, all pass logs, metrics, completion/error records and receipts. Check archive integrity and record SHA-256. No automatic VM shutdown or file deletion implied.

Before a full future run, check monitor against simulated progress, actual smoke, failed process, stale heartbeat, save and completion. Integrate preflight in normal launch, with optional preflight-only diagnostic flag. Do not wait for manual continuation on successful normal preflight.

## Current correction runner

Use bash launch.sh monitor (or monitor --once) in the installed package. Pause via the run directory PAUSE marker, not killing the worker. After step 50/100 the runner validates, attempts verified backup, and continues automatically. The last supplied worker snapshot was during gpu_speed_profile at step 28. Prior timings in rolling ETA persist until new updates accumulate. The CPU patch changes prepare_s to exposed preparation wait plus transfer; cpu_prepare_s is total CPU work, prefetch_wait_s exposed wait, transfer_s device transfer; prefetch and gpu_speed_patch identify newer rows. Inspect gpu_optimization_profile.json and runtime revision receipts before claiming GPU speedup. See [current instructions and read-only intermediate export](training_and_inference.md).
