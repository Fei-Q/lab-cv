# LabCV correction-supervised native-video training (P4 continuation)

Standalone package containing the finalized, audited inputs and the trainer. It starts from the existing Phase IV epoch-2 adapter and uses a fresh optimizer. It does not modify the source P4 run, original inputs, or existing checkpoints. It does not start a VM, install packages, download model weights, or automatically stop the VM. No actual GPU work was performed during package preparation.

## Start on the existing VM

Upload `LabCV_Correction_Training_Run.zip` using the browser SSH upload control, then:

```bash
cd ~
unzip LabCV_Correction_Training_Run.zip
cd ~/LabCV_Correction_Training_Run
tmux new -s labcv-correction
```

Inside tmux, run this single command (720 minutes is a proposed cooperative session cap, not a prediction of elapsed time; adjust to your budget):

```bash
bash launch.sh --execute --budget-minutes 720 --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
```

Normal launch performs hash/alignment checks, exact tokenizer checks for all train/validation records, source metadata verification, and real GPU forward/backward preflight on up to four distinct cases (maximum total tokens, maximum visual tokens, partial correction mask, steps-only mask). It automatically continues into training after passing. No manual confirmation between preflight and training. There is no optimizer update in the smoke tests. No silent reduction of video FPS, resolution, clip count, or context, and no silent dropping of cases. If a check fails, inspect the traceback and correct the problem before resuming. Optimizer-state memory and all actual training cases cannot be guaranteed by a few smoke tests. A GPU OOM stops the run instead of changing the experiment.

Default output: `/mnt/disks/labcv/phase4/runs/p4-correction-v1`. Explicit `--out` must name a separate run directory under `phase4/runs`. Leave the original `p4-v1` unchanged. Default `--source` is that completed historical run. `BASE`, `PY` and `HF_HOME` defaults match the previous working VM environment. Strict offline environment variables are unset, but the loader uses `local_files_only=True`; no model download is requested. Source MP4s must still exist at the recorded `/mnt/disks/labcv/media/{train,valid}/...` paths, with old frame receipts intact. The source snapshot, checkpoint and receipt hashes are verified. Original video bytes are checked against receipts upon first use. The exact source P4 manifest and model revision are pinned.

Monitor from a second SSH session:

```bash
cd ~/LabCV_Correction_Training_Run
bash launch.sh monitor
```

Detach tmux with Ctrl+B, then D. Reattach with `tmux attach -t labcv-correction`. The monitor reports actual worker identity, progress age, current stage, microbatch/update progress, recent loss, learning rate, gradient norm, GPU/disk/host data, checkpoint and backup status, and training-only ETA calculated from observed update durations. The ETA excludes remaining validation and backups. GPU utilization can be unavailable under MIG. To take one snapshot: `bash launch.sh monitor --once`.

## Pause and resume

Request a pause without killing the process:

```bash
touch /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE
```

The worker finishes the current optimizer accumulation group before stopping (or stops between validation cases / at a generation stopping criterion). Source decoding and checkpoint/backup commands can take time; budget is cooperative, not a hard billing cutoff. A stopped VM must be restarted by the user if desired. No automatic shutdown. Resume once the previous worker is no longer live:

```bash
cd ~/LabCV_Correction_Training_Run
rm -f /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE
bash launch.sh --execute --resume --budget-minutes 720 --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
```

Resume verifies run manifest and latest checkpoint hashes; restores adapter, optimizer, scheduler, and Python/NumPy/CPU/CUDA RNG states; rolls back log entries after the latest saved update. It reuses completed validation cases. A hard interruption may lose up to four completed updates plus the current accumulation group; graceful pause saves the latest complete update. If preflight was interrupted before the first checkpoint, resume starts from E2. A fresh run refuses to overwrite an existing run manifest. Keep all flags identical except the budget and `--resume`. `--remote` is optional, but it must match on resume. Local checkpoints every five updates, and at 148; verified rclone backups of screened checkpoints and the final report when `--remote` is supplied. A remote failure is recorded rather than discarding local results. A completed run cannot be resumed as a new training epoch.

For optional CPU-only manifest check: `bash launch.sh` (no model load). For GPU preflight only: `bash launch.sh --execute --preflight-only --budget-minutes 120 --out /mnt/disks/labcv/phase4/runs/p4-correction-preflight`. That debug run is separate from the normal run; not required.

## Training configuration

| Item | Setting |
|---|---|
| Backbone | Qwen/Qwen3-VL-4B-Instruct; immutable revision `b5de4d4fe33c25175f7c795d8926a4915d264377` |
| Warm-start | `/mnt/disks/labcv/phase4/runs/p4-v1/checkpoints/step-00100/adapter` |
| Model | Existing decoder-only LoRA, frozen base and vision, NF4 double quantization, BF16 compute; rank 16, alpha 32, dropout .05, SDPA, gradient checkpointing |
| Optimizer | Fresh AdamW8bit, LR 2e-5, betas .9/.999, WD .01, cosine decay, 5% warmup (8 steps), gradient clipping 1 |
| Schedule | Exact finalized order, 1,177 examples once, 148 updates (147 groups of eight and final group of one); no optional replay |
| Loss | Sum of assistant supervised-token cross-entropies, normalized by actual supervised tokens per accumulation group; no separate correction weighting |
| Input | Native 4 FPS overview plus optional 12–16 FPS inspection, 768x576; exact original/virtual edited timeline indices and per-pair timestamps |
| Context | 65,536 tokens, no truncation |
| Generation | Shared greedy evaluation ceiling derived from maximum train target including EOS, rounded up to multiple of 128, floor 1,024 and ceiling 4,096; reject rather than silently shorten if ceiling/context exceeded |
| Validation | Same 52 annotation-guided inspection cases at updates 50, 100, 148; selected checkpoint full 136-case overview-only validation |

There are 1,059 enabled and 541 directly masked corrections in the training pool. The full target is preserved verbatim; only assistant target tokens outside flagged correction spans receive direct loss (plus assistant EOS). The processor's actual IDs are compared with the exact expanded-template tokenizer IDs before using labels; if not identical, abort. The fast tokenizer offsets and masks are checked across every record during CPU preflight. Teacher-forced flagged text still conditions subsequent answer tokens, and all steps remain annotation-derived. Masking does not make the reference visually verified. See `INPUTS.md` for full preparation details and data provenance. No change to the supplied prompt, target, clip allocation or order was made.

## Native media cache

The full train + validation plan contains 81,294 distinct source frames across 166 recordings, about 100.5 GiB as raw RGB at 768x576. Avoid storing that entire raw cache. The runner uses the already exercised CFR/PTS verification and exact FFmpeg decoder, then stores each recording's selected RGB frames in a losslessly compressed, indexed zlib file. Each frame is independently compressed; repeated and edited timeline views retrieve the exact sampled frame in the planned order. This is lossless relative to the resized RGB pixels, not the original source video. Cache generation is lazy, per recording, with source hash verification and one raw scratch recording at a time. Default `--cache-gib 48` maximum compressed-cache bytes and `--reserve-gib 8` free-space floor. Only this run's own cache is eligible for eviction. Low space causes LRU eviction (and possible redecoding); if even scratch space cannot fit, the run stops with a diagnostic. No old run or original video is deleted. Cache compression ratio and VM free space are unmeasured; check monitor. On a fresh run you may choose a larger cache only if sufficient free space remains for checkpoints, logs and transient frames. A changed cache flag on resume is refused by the manifest; use the original settings.

## Evaluation and selection

Three 52-case oracle-inspection screens (156 generations) plus a full 136-case overview validation (292 generations total, absent interruption). The 52-case screen uses annotation-guided clip locations from the unchanged prepared validation plan; this assesses recognition given privileged inspection locations, not autonomous inspection selection. The full 136-case overview metric permits comparison with the previous B0/E3/P4 results but visual representation, output schema and adapter are changed together. No new matched E2 baseline or extra ablation scheduled; historical results available. B0 is recalculated CPU-only with the original scorer and historical input snapshot. Checkpoint rank is step F1@0.5, enabled correction F1, object F1, full-schema validity, EOS, earlier checkpoint for exact ties. This prioritizes actual execution reconstruction; inspect recovery, rejection, damage and correction scores before interpreting the selected checkpoint. Full overview evaluation is performed on the selected checkpoint, not necessarily step 148.

Keep separate step-schema validity and full schema validity. Step scores retain the historical evaluator and temporal matching. Correction matching is one-to-one with same operation, same cardinalities, matching from/to labels and tIoU >= .5; report all annotation proposals and enabled-only scores separately (predictions matching flagged reference proposals are excluded from enabled precision denominator). Evidence score is lexical token overlap of matched enabled correction evidence, **not factual visual verification**. Consistency is an approximate global match of corrections' from/to entries to candidates and final log plus unchanged occurrences (tIoU >= .7); does not establish semantic correctness. Strict invalid or unfinished corrections earn no correction matches; old step reconstruction scoring retains its historical policy. The full validation references have 397 proposed corrections, of which 254 pass the original additional checks; none of the `remove` proposals pass those checks in this validation split. Therefore enabled-only removal recall is undefined, not zero; use all-proposal removal diagnostics and the existing false-positive rejection metric, which are still annotation agreement.

## Tests and outputs

`RUNNER_CPU_TESTS.txt` records 22 passing tests: original data tests, finalized inputs tests, synthetic exact CFR video decode/compression and edited-frame-order equality, native-video processor mock and Unicode character-mask alignment, all validation reference schemas and self-matches, and gradient normalization. A separate archive check confirmed all historical metadata hashes and reference equality; self-evaluation of all 136 reference outputs yielded perfect correction matching and consistency. These tests use synthetic media and a mock tokenizer for runner integration. Exact pinned Qwen fast-tokenizer offsets, actual processor expansion, native training GPU memory/throughput, optimizer state, actual Drive backup and live resume are **not** locally verified. They are checked on the VM where possible. The script does not claim GPU feasibility before the automatic preflight.

Outputs: `manifest.json`, `inputs_snapshot`, `code`, `token_preflight.json`, `token_summary.json`, `smoke.json`, `model_audit.json`, `status.json`, `events.jsonl`, `microbatches.jsonl`, `updates.jsonl`, `checkpoints/step-*`, `validation/{B0,screen-step-*,full-overview-selected}`, `selection.json`, `report/`, `completed.json`, `backups.jsonl`, and `error.json` when a failure occurs. Keep raw predictions, token IDs, score denominators and inputs for reproducibility. The report excludes the media cache and full model weights. No held-out test data are used.
