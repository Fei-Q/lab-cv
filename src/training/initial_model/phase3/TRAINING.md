# Overnight three-epoch option (2026-12-05)

New run only: `bash launch.sh train --epochs 3 --budget-minutes 480`. The requested three epochs use a fixed 57-update cosine schedule (three warmup updates), not the former 38-update horizon. This is a changed schedule and code hash; do not overwrite or attempt to resume a run already initialized with the old runner. Preserve the original run and code if it exists. A fresh run with this package uses the existing inputs and frame cache; do not rebuild them.

Local checkpoints every five updates and at steps 19, 38, 57, and when gracefully paused after an update. The 15-case frozen baseline runs once, and the same validation set is evaluated after each epoch. Epoch checkpoints and final reports are backed up as before. Selection uses the existing ranking across all completed epochs; no automatic metric-based early stopping. Pause using `bash launch.sh pause`, then remove the PAUSE sentinel and resume using `bash launch.sh resume --epochs 3 --budget-minutes 480` (same RUN, DATASET, REMOTE and code). The eight-hour budget is soft per invocation, not automatic VM shutdown. If paused, completed epoch metrics and checkpoints remain available; the final selection/report is generated when the requested run completes. The default one-epoch and explicit legacy two-epoch routes remain for new runs initialized with this updated code.

# Execution v1: train and evaluate

This update adds training/evaluation to the original input-preparation package. Extract over the original directory (same builder and prompts); do not rebuild already completed inputs. All commands run on the existing Blackwell VM. No external model calls or new specialist runs.

```bash
cd ~/LabCV_Execution_v1
# Only if inputs have not been prepared:
bash prepare.sh build
bash prepare.sh frames --workers 8
# Once inputs are ready:
bash launch.sh train
```

`train` runs an inexpensive structural preflight, loads the pinned cached Qwen revision, checks target length, performs one real forward/backward smoke without an optimizer update, evaluates frozen Qwen (M0) on 15 fixed validation cases, then trains 150 examples for one epoch (19 updates), evaluates the adapter on the same cases, selects and backs up the checkpoint and report. B0 is CPU-only MS-TCN++ step candidates with ActionFormer-derived objects and templated descriptions. All three receive comparable scoring. No second epoch by default. A real multi-image GPU integration smoke is included because earlier experiments used native video and single-image inputs; CPU tests do not establish actual processor/GPU compatibility.

Monitor in a second SSH session:

```bash
bash ~/LabCV_Execution_v1/launch.sh monitor
```

The default output is `/mnt/disks/labcv/execution/run-v1`. `completed.json` records selected checkpoint, scores and report backup status. `status.json` tracks current work. Check `backups.jsonl` for both epoch checkpoint and report verification before stopping the VM. Local checkpoints are retained every five updates and at the end of an epoch. Remote rclone copies are verified at epoch boundaries and report completion; a failed backup is explicitly logged and does not erase the local files. Default remote: `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/execution`. Set `REMOTE=''` to disable remote copies; use the same configuration on resume.

A soft four-hour budget per invocation (override `--budget-minutes`) stops after the current optimizer update or interrupts generation; it is not a hard billing cap. Pause with `bash launch.sh pause`. Resume with:

```bash
rm -f /mnt/disks/labcv/execution/run-v1/PAUSE
bash launch.sh resume
```

If epoch one warrants another epoch, run `bash launch.sh second-epoch` explicitly. If epoch two was interrupted, run the same command again after removing PAUSE. The schedule is fixed over the maximum two epochs (38 updates, two warmup updates, cosine decay), even when stopping after one; this permits exact continuation. Only trusted local checkpoint optimizer states are loaded. Failed work after the last checkpoint can be repeated; raw logs may include repeated updates. The selected adapter is the best trained epoch by step-label+interval F1@.5, then object F1, valid count, EOS, then earlier epoch. If it does not improve over frozen Qwen the report marks that; retaining a trained checkpoint does not imply deployment superiority.

Optional independent evaluation in a fresh output folder:

```bash
EVAL_RUN=/mnt/disks/labcv/execution/eval-selected bash launch.sh eval \
  --eval-adapter /mnt/disks/labcv/execution/run-v1/checkpoints/step-00019/adapter
```

Omit `--eval-adapter` for frozen Qwen. The main run already evaluates frozen and trained models, so this is unnecessary unless testing another adapter. If the selected epoch is two, use the selected path in `selection.json` rather than hard-code step 19.

Export results without duplicating weights or processor cache (checkpoints remain on disk/Drive):

```bash
cd /mnt/disks/labcv/execution
tar -czf Execution_results.tar.gz --exclude='run-v1/checkpoints' --exclude='run-v1/processor_cache' run-v1
```

## Implementation and limits

Existing pinned modeling implementation from Phase II temporal archive, with only its `require` import changed. Frozen BF16 vision, decoder-only QLoRA NF4 double quantization, rank 16/alpha 32/dropout .05, AdamW8bit, LR 1e-4, effective batch 8 (last batch 6), assistant-only token-normalized CE, greedy generation cap 1024, raised in 128-token increments if required by the longest training target (maximum 2048; validation lengths do not determine the cap). Uses individually timestamp-labeled images in chronological order, native no-resize image encoding, 432 image tokens per 768x576 frame. This differs from earlier native-video collation (no shared temporal patch across separate images); motion information is limited to differences between sampled frames. Processor tensors are cached on persistent disk (several GB depending on frame counts), optional `--no-processor-cache`. Never truncate targets or context. Cache keys include prompt, image digests; run-specific cache and immutable model/config protect against incompatible reuse. The GPU is not accessed by `preflight`.

Metrics: one-to-one maximum-cardinality label+interval matching at tIoU .3/.5/.7, sequence edit accuracy, object F1 and description token-overlap over matched steps and missed/extra occurrences, boundary MAE for matched uncensored boundaries, JSON validity, EOS/cap, generation time. Unknown target fields are not treated as annotated absences. Description token-overlap is only a lexical proxy against deterministic annotation-derived prose, not factual correctness. Non-null results are counted for review, not declared errors or verified outcomes. All target results are null; this pilot cannot establish outcome recognition or deviation detection. Malformed JSON without a complete parse scores empty (raw text preserved); structurally invalid rows in otherwise parseable JSON are excluded, with strict validity separately recorded. This is a development comparison, not held-out generalization. No new test split evaluation. No final recording-level orchestration in this package yet.
