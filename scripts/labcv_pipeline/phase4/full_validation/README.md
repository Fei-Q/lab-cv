# Phase IV full development validation

Uses the completed p4-v1 run's exact archived encoder, evaluator, prompts, vocabulary, and model loader. Existing 136 validation records (45 base windows, 23 recordings, 12 exact-evidence pairs) are already materialized on the VM. No dataset reconstruction, GPU training, or checkpoint modification. This is development validation, not official test evaluation.

## Run on VM

Upload LabCV_Phase_IV_Validation.zip, extract separately:

```bash
cd ~
unzip LabCV_Phase_IV_Validation.zip
cd LabCV_Phase_IV_Validation
bash launch.sh
```

The default CPU preflight checks the source manifest, archived predictions and data metadata, live media paths and receipts, adapter hashes, software versions. It does not load CUDA or write to the previous run. After confirming the inference budget, use:

```bash
bash launch.sh --execute --budget-minutes 150
```

Optional immutable remote result backup: append `--remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4`. The budget is a cooperative pause gate for inference, not a hard VM billing limit or backup timeout. The same command resumes finished case files in the evaluation directory; maintain identical arguments (budget can change). Remove the output `PAUSE` marker if used. Existing source data and checkpoints remain untouched. Output directory defaults to `/mnt/disks/labcv/phase4/runs/p4-full-validation`.

```bash
# separate terminal
cd ~/LabCV_Phase_IV_Validation
bash launch.sh monitor
```

The monitor distinguishes reused cases from new inference. ETA is inference-only, based on actual new case times, excluding loading/backup. Ctrl-C stops only the monitor. `--once` prints one snapshot. To pause evaluator between or during generations, `touch /mnt/disks/labcv/phase4/runs/p4-full-validation/PAUSE`; remove before restarting. Signals also request cooperative pause.

## Evaluation contract

B0 is recalculated on all 136 records. E3, P4 epoch 1 (step-00050), P4 epoch 2 (step-00100) each reuse their 35 compatible archived predictions, after verifying the source manifest, references, parsing, scores and model/dataset receipt hashes. 101 new generations per checkpoint, 303 total. Existing scores and case files are preserved; copied cases are marked `reused_training_screen`, new cases `new_generation`. The 35 original screen records are not independent from the 101 remaining records in general, since the dataset contains grouped variants. All 45 base groups are evaluated. `--rerun-screen --out /mnt/disks/labcv/phase4/runs/p4-full-validation-fresh` instead generates all 408 learned-model responses; use a fresh output directory for a different plan. No text-only ablation in this run.

Same pinned Qwen backbone, NF4/BF16, SDPA, greedy decode, 1024-token ceiling, same timestamped-image prompts. Adapters load frozen, model eval, inference_mode, no optimizer. The original run evaluated trainable-loaded adapters in eval mode; frozen reload is intended to reproduce the inference behavior but numerical identity of reloaded weights on GPU is not yet tested. Cached frame receipts verify source/timestamp identity, not PNG byte identity against historical predictions (the original archive did not store image content hashes). Live media and adapters are not in the uploaded archive; verified on VM by preflight. Reused results do not claim fresh inference. Optional full rerun removes this reuse dependency. The exact original evaluator and its limitations are preserved, including strict-schema effects, lexical description overlap, and annotation-based error measures. Full-pool B0 CPU metrics included; all 105 saved learned-model case scores independently reproduced with floating-point tolerance.

`comparison.json` contains metrics for all conditions, views, pairs, legacy schema diagnostics and the 101 previously unevaluated records. The completion marker is written only after all 136 cases per model are present. An optional remote backup checks the validation subtree; its receipt does not independently certify every other result file. No actual GPU inference or remote transfers tested here. CPU regression checks in `test_validation_cpu.py` and `CPU_TESTS.txt`.

## Export

```bash
cd /mnt/disks/labcv/phase4/runs
tar -czf ~/Phase_IV_Full_Validation_Results.tar.gz p4-full-validation
```

Upload that tarball for analysis. No weights or media are duplicated inside the evaluation output.
