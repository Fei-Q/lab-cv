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
    --cache-gib 40 --epochs 10 --patience 5 \
    --backup columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs
```

`train` verifies the existing pilot and reuses B1/B2 raw outputs when released validation inputs, IDs, original source hashes and generation contracts match. It rescores B0/B1/B2 against released references, retaining original inspection manifests and recording hashes in `baseline_reuse.json`. If inputs/settings differ it stops; never substitute unmatched predictions. It still performs environment kernel checks and actual processor release audit of all released examples, T0 (48 examples, 50 updates, no numerical learnability claim), T0 inference, then M1 from a fresh adapter. M1 uses the agreed initial 500 examples, maximum 10 epochs, evaluation of all 74 released validation examples at each epoch, patience 5 on the versioned format-tolerant composite score, and best-checkpoint selection. Add `--stop-after-t0` for explicit inspection before M1. `continue` accepts released train/valid paths plus `--warm-start` (existing M1 weights, fresh optimizer/schedule) or `--resume-checkpoint` (exact same run manifest and completed checkpoint validation). `full` repeats baselines; `pilot` does not train a retained adapter. No new architecture, prompt or sampling policies.

## Local cache

`--cache-gib 40` (default; 0 disables) stores lossless uint8 RGB arrays and actual frame metadata on the local working disk, not on Drive, with a 35 GiB free-space reserve. Estimated raw payload: ~27.0 GiB train and ~3.95 GiB validation for the initial drafts. Cache key includes source SHA256, exact visual plan, split, window, decoder source and versions. Entries written atomically; RGB checksum verified on read. Invalid/corrupt entries fail closed, and changes to source or decoder invalidate old keys. Cache only decoded pixels; prompts, targets, tokenization, visual features, and Qwen forward passes still run normally. Source hashes are reused within a process only if file stat identity is unchanged. No performance speedup is claimed until measured. Assumes a single runner writer; do not launch concurrent runs against the same cache. Cache entries are outside the per-run backup. Remove `/mnt/disks/labcv/cache/decoded_rgb` only when no active runner uses it and storage is needed. Existing sources and checkpoints are not removed automatically. Full GPU compatibility and cache parity on actual source media still require execution.

## Monitoring

In a separate VM SSH terminal:

```bash
python3 /mnt/disks/labcv/labcv_v210_training_runner/labcv_progress.py --interval 3
```

Reports active stage, baseline progress and family counts, release audit progress, cache size, epoch and update counts, running token-weighted loss, validation progress, composite score, strict E F1 and patience. ETA based on observed work; excludes unobserved families and overhead where indicated. Ctrl+C stops monitor only. The original pilot can be monitored without restarting it. For exact resume, epoch and per-family counts refer to microbatches recorded in the current run and do not reconstruct missing historical rows.

## Tests

`python3 -m unittest -v test_boundary test_monitoring test_training_reuse_cache test_epoch_backup` (numpy required). Actual archive test uses `/mnt/data/train500_inspection.zip` and `valid74_inspection.zip` if present. Set `LABCV_PINNED_QWEN` to the pinned Qwen directory for full source-overlay regression. CPU tests only, no GPU runs or actual releases performed. The results of the packaging-time tests are in TEST_RESULTS.txt.

## Incremental Drive backups (epoch uploader revision)

With the existing `--backup columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs` argument, M1 automatically publishes results after **every completed validation epoch**. No extra flag is needed. The maximum of ten epochs and patience five are set explicitly in the command above; the default patience is five. The optional formal-release path retains review gates; annotation-only mode does not require manual review.

The trainer creates a small atomic ready receipt after saving the validation output, checkpoint and monitor state. A separate parent-owned CPU thread copies immutable files and verifies them with `rclone check --one-way`. The subsequent epoch can train while the transfer runs. Each `M1/validation-XXXXX/` contains `responses.jsonl`, `metrics.json`, `manifest.json`, `completed.json`, `epoch_snapshot/` (frozen training statistics and monitor state), and `epoch_upload_complete.json` only after successful transfer verification. Each corresponding `M1/checkpoint-XXXXX/` contains the adapter, processor, run manifest and completed monitor state. Released reference datasets, vocabulary, and compatible baseline raw responses/reports are available for retrospective scoring. The training monitor displays transfer status and retry counts. A failed upload does not stop training; the worker retries, and drains its queue on exit before final backup. Transfers are bounded per command; a network outage can delay final exit. Final backup reconciles all selected run files even if a completion marker was not uploaded. No media or caches are uploaded.

The remote `latest_resume/` directory contains a rolling optimizer/scheduler/RNG state and `manifest.json`, uploaded last. Verify the state SHA-256 against the manifest and pair it with the indicated immutable checkpoint directory before use. A transfer in progress may temporarily invalidate the previous rolling receipt. This is not an atomic multi-file remote transaction. Local optimizer checkpoints are never deleted. The final run backup retains the latest and best M1 optimizer states (also the last validated state if the newest checkpoint is unvalidated); other M1 adapters and all metrics are retained. A resumed run's best checkpoint from a prior run remains in that prior run. The 20 GB backup guard remains, including the rolling-state copy; if exhausted, local artifacts remain intact and transfer errors are reported. `--no-epoch-backup` disables incremental transfers and restores full end-of-run backup. Do not run two writers against the same run directory.

The upload tests emulate the rclone filesystem operations, including failure/retry, marker ordering, frozen training logs, rolling state and best/latest selection. Live Drive transport and GPU integration are not yet tested. Because the training-control source hash and monitor policy are part of the exact-resume fingerprint, older checkpoints are not automatically exact-resume compatible. Released M1 weight-only warm start remains supported; exploratory continuation needs an explicit migration path. The completed frozen pilot is unaffected.

## Explicit exploratory mode (unreleased targets)

`--mode exploratory --pilot-run <completed-pilot>` is an alternative to formal `--mode train`, not a dataset release. Selects the 425 existing annotation-grounded non-D training examples, excludes the 75 D review-required examples, retains all 74 inspection validation slots (no D correctness claim and unconfirmed A image identity/substitutions). T0 selects 40 examples (8 per represented family; 50 updates), then fresh M1 runs up to ten epochs, 54 updates/epoch at accumulation 8. T0 reports zero valid outputs as a warning and continues to M1; mechanical failures remain errors. Reuses matching frozen baseline outputs, no P0/baseline generation repeated. Per-example processor, media and token checks remain; full release audit is deferred, no truncation. The explicit exploratory flag/config and excluded IDs are preserved; epoch uploads include inspection references. No review receipts are generated. The current exploratory path starts fresh only; exact resume and transfer into a formally released phase require a separately verified continuation path. No test split access. CPU-tested; real GPU training not yet verified. No changes to formal release mode.

## Composite monitoring (labcv-composite-v1)

The default stopping/selection metric is a [0,1] weighted score, with patience 5 and maximum 10 epochs. No changes to loss, LoRA architecture, optimizer, sampling, or generation. `metrics.json` remains the original strict evaluator output. `semantic_metrics.json` contains per-example recoveries, hierarchical F1, soft and thresholded temporal IoU, boundary errors, generation statistics, duplicate records, extraction coverage, reference counts, and the composite. Both reports and all epoch adapters are backed up. B1/B2 are rescored from saved predictions, and T0 is scored without a strict-quality gate.

Weights and aggregation (micro counts within a family, then equal family weight within each dimension):

- 35% actions: B and E, mean of verb, hand+verb, hand+verb+manipulated object, exact complete action, coarse-object complete action F1, ignoring time. Coarse taxonomy is fixed lexical grouping for pipettes, tips, tip racks; exact metrics retained.
- 25% temporal: equal mean of C (interval soft tIoU F1, interval F1@0.5) and E (verb F1@0.5, complete-action F1@0.5, complete-action soft tIoU F1). Fractional one-to-one IoU credit exposes improvement below a hard threshold.
- 20% procedure: E and F, mean step-label F1 ignoring time, soft tIoU F1, segment F1@0.5.
- 10% objects/relationships: A class F1, class+box IoU>=0.5 F1, complete relationship semantic F1 (no object-ID constraint).
- 10% compliance: mean of original parse rate and schema-valid rate on non-D examples.

All five dimensions are required for selection. D is excluded from the composite, because its inspection reference is unadjudicated. D predictions are retained and the evaluator reports reference status and assessments; verified D references can be scored separately. Missing/unrecoverable fields receive no true positives; repeated records are not deduplicated. Explicitly uninterpretable items in recognized arrays count as false-positive slots. Extraction permits explicit bare arrays, complete prefixes of truncated arrays, fixed field aliases and explicit vocabulary step labels in id fields. It never uses targets to reconstruct missing predictions, infer times or choose an interpretation. These scores measure annotation agreement, not independent visual correctness. General natural-language understanding and unsupported-vs-unannotated events still require separate evaluation.

Optional `--validation-loss` performs additional teacher-forced no-gradient validation forwards (excluding review_required targets). It is logged, not used in selection, and disabled by default to avoid extra GPU work.

Retroactively rescore any prior completed epoch without inference:

```bash
python labcv_semantic_eval.py --dataset /path/to/inspection/valid74 \
  --predictions /path/to/M1/validation-00054/responses.jsonl \
  --strict /path/to/M1/validation-00054/metrics.json \
  --vocab /path/to/finebio_vocabulary_v1.json --out /path/to/new_semantic_metrics.json
```

An already running process uses its run-local code and is unaffected by installing this revision. Do not replace in-use code or erase checkpoints. Old exact-resume manifests will fail closed because the selection metric and code fingerprints changed; migration of optimizer/scheduler state is not yet supported for exploratory runs.
