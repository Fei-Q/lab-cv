# Phase IV training and evaluation continuation

This standalone package is derived from the executed Phase III runner and the Phase IV preparation package. Do not replace or modify the running preparation directory. It consumes `phase4-v1` in place, without changing it. No GPU execution is implied by installation or the CPU audit.

## While preparation runs

After uploading and extracting the training ZIP on the VM, enter `~/LabCV_Phase_IV_Training`. Once `build_complete.json` exists (frame extraction may still be running), run the optional CPU-only audit:

```bash
/mnt/disks/labcv/env_qwen_v210_blackwell_cu128/bin/python inspect_pool.py --out /mnt/disks/labcv/phase4/audits/p4-v1
```

This computes the full validation deterministic B0 baseline from model-visible candidates and reports achievable sampling mixture, base/recording counts and a historical throughput reference. It needs scipy/numpy, no model or video decoding. It writes under the separate audit directory. The old throughput is not a prediction of actual P4 runtime.

Once `summary.json` has status `frames_materialized`, run:

```bash
bash launch.sh
```

This validates the dataset, prints the provisional epoch plan and validation groups, and exits before importing the model/GPU libraries. Defaults in this dry run are two epochs, one presentation per base per epoch on average, eight validation base groups with all their variants, and the 25/35/25/15 soft mixture. These are planning defaults, not a finalized allocation. Pass `--examples-per-epoch N --epochs E --validation-bases V` to explore alternatives. A validation base group can contain several variants; do not mistake base count for generation count. The actual selected IDs are saved in a run manifest when executing.

## GPU work: approval required

No command above starts GPU work. After approval of processor feasibility work, `bash launch.sh --execute --preflight-only --validation-bases V --budget-minutes M --out /mnt/disks/labcv/phase4/runs/p4-preflight` performs one actual forward/backward with E3 on a largest-frame sample (no optimizer step). Replace V and M with approved numbers. It verifies pinned environment, adapter files/config and actual image grids, checks target lengths, and records GPU peak allocation. A largest-frame sample does not necessarily have the longest text or peak memory over all records. No native video processor integration is added.

After separate training approval, the launch requires explicit `--execute --epochs E --examples-per-epoch N --validation-bases V --budget-minutes M`. Use a distinct `--out` under `/mnt/disks/labcv/phase4/runs/`. Optional `--remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4` enables immutable epoch/report backup. Use approved values, not placeholders. No automatic VM shutdown. Runtime cap is cooperative, not a hard billing limit.

The warm-start is `/mnt/disks/labcv/execution/run-v2/checkpoints/step-00057/adapter`. The runner checks adapter files/config and hashes, initializes a fresh optimizer, keeps the pinned decoder QLoRA and frozen vision encoder, and evaluates the E3 baseline on the fixed screen before any update. The default LR is the provisional 5e-5; accumulation 8; assistant-only token-normalized CE. Checkpoints every five optimizer updates and at epoch boundaries; pause/resume with identical run configuration. The optional `--stop-on-ordinary-drop` guard is an absolute F1 difference threshold and is not enabled automatically. Checkpoint ranking retains the historical step F1@.5, object F1, strict-valid, EOS rule as a provisional heuristic; inspect condition-specific damage/recovery before accepting a model. A fresh run does not overwrite Phase III. Processor tensor caching is opt-in because repeated large pixel tensors can exhaust disk.

## Evaluation

The CPU evaluator reports one-to-one equal-label temporal matching at .3/.5/.7, sequence edit similarity, objects and lexical description overlap, unclipped endpoint MAE, schema validity, termination, and occurrence recovery/damage/rejection relative to the exact model-visible deterministic baseline. Recovery = newly matched reference occurrences / initially unmatched references; damage = lost initially matched references / initially matched references. Rejection is absence of an initially unmatched candidate among unmatched outputs (same label and tIoU >= .5); report newly unmatched predictions alongside it, since changing a false label or moving it can mimic rejection. Malformed or unfinished outputs receive no recovery/rejection credit. Undefined denominators are null. All metrics are annotation agreement, not visual adjudication. Synthetic repetitions have separate flag metrics; ordinary correctness is unknown. Null-time local assertions are counted separately, not included as timed occurrences. Exact shared-evidence pair metrics require both sequences correct, valid and completed. Group-level confidence intervals and recording-level reconciliation remain future work.

Use `--eval-only --eval-adapter PATH` with an explicitly approved GPU execution and fresh run directory for E3/P4 matched full validation, setting `--validation-bases` to the total number of available base groups. `--text-only` removes visual tensors while keeping the evidence text and timestamps as a diagnostic; same selected IDs and generation policy should be used. Without `--eval-adapter`, eval-only loads the frozen base. E3 may produce its old schema; a separate deterministic legacy projection diagnostic reports compatible fields without claiming strict Phase IV validity. No actual new model output was generated locally.

The sampling schedule uses soft condition deficits and one variant per base before a second pass. It does not guarantee exact ratios, exact paired examples in the same minibatch, or complete pool coverage over two epochs. Validation selects whole base groups so paired evaluation remains possible. Adjust based on actual dataset inventory; no fixed budget authorized here.

## Tests and limitations

`python -m unittest -v test_training_cpu` passed 6 tests locally, including native preparation fixture generation, actual FFmpeg decoding, loader, scheduling, B0 scoring and dry-run CLI, plus schema projection and correction/repetition metrics. See `TRAINING_CPU_TESTS.txt`. `inspect_pool.py` and `monitor.py` are supplementary utilities, not live VM tested. GPU loading, memory, adapter reload, checkpoint/backup, resume and end-to-end training are untested on Phase IV. Full real dataset and E3 weights were not locally accessible. No paid work started; no prior dataset/checkpoint/result modified. Native mixed video input, full recording inference and retrospective visual audit remain outstanding.
