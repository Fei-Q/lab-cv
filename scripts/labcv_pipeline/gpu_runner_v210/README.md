# Lab-CV v2.10 GPU training runner (2026-12-02)

Run-local overlay of pinned repository commit `16966430d03ee0e7e9fe79dbade8bdcfc6b7befd`. The original implementation, earlier runners, pilot data, references, and raw predictions are preserved. No test split access. No cloud allocation or automatic supervision approval. This runner retains the already successful Blackwell cu128, terminal-frame boundary, non-paged AdamW8bit and 65,536-token context settings.

## Training-only execution

Wait for the current pilot to complete, and preserve its local run directory (or restore all its artifacts from Drive). The workflow status must say `inspection_baselines_complete_not_primary_evaluation`. The previous run must have passed P0 using the same backbone, attention, optimizer, token budget, and integrated train dataset. The initial 500 examples and fixed 74 validation examples require real review decisions and explicit A05/A08 repair approval. The runner never creates approval decisions.

Upload/unzip the bundle into `/mnt/disks/labcv/labcv_v210_training_runner`. Use the actual completed pilot path and actual reviewed JSONL files; the following placeholders are not existing files. Run only after supervision release decisions are supplied and training is authorized:

```bash
python3 /mnt/disks/labcv/labcv_v210_training_runner/labcv_v210_gpu_run.py \
    --mode train \
    --work-root /mnt/disks/labcv \
    --drive-root columbia:lab-cv \
    --gpu 0 \
    --max-tokens 65536 --max-new-tokens 8192 \
    --pilot-run /mnt/disks/labcv/runs/COMPLETED_PILOT_ID \
    --train-decisions /mnt/disks/labcv/reviews/train_decisions.jsonl \
    --valid-decisions /mnt/disks/labcv/reviews/valid_decisions.jsonl \
    --approve-image-repairs 'ACTUAL_APPROVER_NAME' \
    --cache-gib 40 --epochs 10 --patience 3 \
    --backup columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs
```

`train` verifies the existing pilot and reuses B1/B2 raw outputs when released validation inputs, IDs, original source hashes and generation contracts match. It rescores B0/B1/B2 against released references, retaining original inspection manifests and recording hashes in `baseline_reuse.json`. If inputs/settings differ it stops; never substitute unmatched predictions. It still performs environment kernel checks and actual processor release audit of all released examples, T0 (48 examples, 50 updates, no numerical learnability claim), T0 inference, then M1 from a fresh adapter. M1 uses the agreed initial 500 examples, maximum 10 epochs, evaluation of all 74 released validation examples at each epoch, patience 3 on family E complete action F1 at tIoU .5, and best-checkpoint selection. Add `--stop-after-t0` for explicit inspection before M1. `continue` accepts released train/valid paths plus `--warm-start` (existing M1 weights, fresh optimizer/schedule) or `--resume-checkpoint` (exact same run manifest and completed checkpoint validation). `full` repeats baselines; `pilot` does not train a retained adapter. No new architecture, prompt, sampling, or supervision policies.

## Local cache

`--cache-gib 40` (default; 0 disables) stores lossless uint8 RGB arrays and actual frame metadata on the local working disk, not on Drive, with a 35 GiB free-space reserve. Estimated raw payload: ~27.0 GiB train and ~3.95 GiB validation for the initial drafts. Cache key includes source SHA256, exact visual plan, split, window, decoder source and versions. Entries written atomically; RGB checksum verified on read. Invalid/corrupt entries fail closed, and changes to source or decoder invalidate old keys. Cache only decoded pixels; prompts, targets, tokenization, visual features, and Qwen forward passes still run normally. Source hashes are reused within a process only if file stat identity is unchanged. No performance speedup is claimed until measured. Assumes a single runner writer; do not launch concurrent runs against the same cache. Cache entries are outside the per-run backup. Remove `/mnt/disks/labcv/cache/decoded_rgb` only when no active runner uses it and storage is needed. Existing sources and checkpoints are not removed automatically. Full GPU compatibility and cache parity on actual source media still require execution.

## Monitoring

In a separate VM SSH terminal:

```bash
python3 /mnt/disks/labcv/labcv_v210_training_runner/labcv_progress.py --interval 3
```

Reports active stage, baseline progress and family counts, release audit progress, cache size, epoch and update counts, running token-weighted loss, validation progress, primary F1 and patience. ETA based on observed work; excludes unobserved families and overhead where indicated. Ctrl+C stops monitor only. The original pilot can be monitored without restarting it. For exact resume, epoch and per-family counts refer to microbatches recorded in the current run and do not reconstruct missing historical rows.

## Tests

`python3 -m unittest -v test_boundary test_monitoring test_training_reuse_cache` (numpy required). Actual archive test uses `/mnt/data/train500_inspection.zip` and `valid74_inspection.zip` if present. Set `LABCV_PINNED_QWEN` to the pinned Qwen directory for full source-overlay regression. CPU tests only, no GPU runs or actual releases performed. The results of the packaging-time tests are in TEST_RESULTS.txt.
