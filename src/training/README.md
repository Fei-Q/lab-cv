# LabCV training and additional fine-tuning

There are two workflows. The original Phase III → E0 → E1–E5 experiment is preserved in [initial_model/](initial_model/README.md) and [correction_supervised/](correction_supervised/README.md), with exact source snapshots, schedules and external checkpoint/run dependencies. For a new fine-tuning experiment without the original VM's backup and lineage requirements, use [LabCV_training.ipynb](LabCV_training.ipynb) or `finetune.py`.

The new workflow initializes from a verified E0, E3 or E5 adapter (or an explicitly supplied compatible custom adapter), uses the original finalized prompts, native-video frame plans, reliability masks, quantized model loader and masked causal loss, and starts a **fresh optimizer and schedule**. It is not exact optimizer-state resumption and does not change the reported historical experiment. It currently accepts only the original finalized dataset, not arbitrary new input schemas. No remote upload or original-run mutation is performed.

## 1. Set up assets and environment

Use Python 3.10+ with NumPy and SciPy for CPU planning. For GPU training, use the original BF16 CUDA-capable environment (Torch 2.8.0+cu128, torchvision 0.23.0+cu128), or a compatible environment with the pinned [GPU dependencies](../../demo/requirements-gpu.txt). FFmpeg and FFprobe are required for GPU training. The historical model uses long video contexts; smaller GPUs may run out of memory even at accumulation 1. GPU execution of the new runner has not been tested.

Download the authorized [training handoff](https://drive.google.com/file/d/1Sjj0U24UwxcHnnD6XvNSzoea3ycM4PpP/view). Extract the outer handoff and place its original `LabCV_Correction_Training_Run.zip` under the chosen data root. Obtain the adapter files and original train/validation recordings according to [assets/README.md](../../assets/README.md) and the [asset manifest](../../assets/manifest.json). The demo-only ZIP does not contain the training set or original full recordings. FineBio access restrictions apply.

Default layout (the root can be anywhere, including an external drive or mounted Colab Drive):

```text
DATA_ROOT/                       # defaults to the repository's assets/
  archives/LabCV_Correction_Training_Run.zip
  finebio/prepared/LabCV_Correction_Training_Run/  # verified and extracted automatically if absent
  finebio/media/train/<recording>.mp4
  finebio/media/valid/<recording>.mp4
  checkpoints/E0/adapter/        # adapter_config.json and adapter_model.safetensors
  checkpoints/E3/adapter/
  checkpoints/E5/adapter/
  checkpoints/hf_cache/         # pinned Qwen backbone/processor
  runs/<new-run>/
```

Only the selected adapter is needed. Set `LABCV_DATA_ROOT` to share the same root with the inference notebook. Original recordings can also be in a flat folder or the official `videos_fpv_<split>/` layout. Override any path with `--trainer`, `--trainer-zip`, `--media-root`, `--adapter` and `--hf-home`; relative overrides are resolved from `--data-root`. The pinned backbone is loaded from the specified cache unless `--allow-model-download` is passed explicitly. This runner verifies the supplied original trainer's code, input and reference hashes against the recorded manifest. Media frame counts and CFR timing are checked before training; source file digests are recorded and compared to inventory hashes when available. Without original pinned media receipts, identity of all recordings to the historical run cannot be established by frame count alone.

## 2. Run a small training experiment

Open the [training notebook](LabCV_training.ipynb) from a repository checkout:

```bash
python -m notebook src/training/LabCV_training.ipynb
```

In Colab, open the notebook from the repository, ensure the checkout is available, select a GPU runtime and set `DATA_ROOT` to your authorized mounted data directory. See the [shared CUDA/Colab environment guide](../../demo/GPU_SETUP.md#colab-or-another-cuda-environment) for pinned dependencies and runtime constraints. Colab execution has not been tested. The notebook uses the same Python environment as the kernel and never installs a CUDA stack or starts training automatically. Run the CPU preflight first, stage the listed missing files, then explicitly set `RUN_TRAINING=True`.

Alternatively, from the repository root:

```bash
# CPU planning only; default selects one training and one validation example.
python src/training/finetune.py --data-root /path/to/LabCV

# GPU execution (new output directory; no remote backups).
python src/training/finetune.py --data-root /path/to/LabCV \
  --checkpoint E5 --max-updates 1 --accumulation 1 \
  --output runs/review-01 --execute
```

The default deterministic seed 46 chooses training case `P4_TRAIN_0069_03` (recording `P04_04_02`) and validation case `P4_VALID_0001_01` (recording `P05_04_02`). These two original full recordings suffice for this default smoke test; the other examples' metadata are loaded to verify the original finalized dataset. Override the selection using repeatable `--train-id` and `--valid-id` flags. Only train-split examples can contribute gradient updates; the original test split is not used.

For one full filtered epoch, use `--epochs 1 --max-updates 124 --accumulation 8`; the 990-example pool produces 123 full groups and one group of six. For a different number of epochs, increase the update cap explicitly. `--pool all` includes all 1,177 E1 examples. The seed, schedule, accumulation, learning rate, validation selection and output directory are configurable. A new experiment has its own deterministic shuffle, not the historical order. The original E1–E5 exact schedule is in the historical runners.

## 3. Outputs and limitations

Each new run writes `plan.json`, `media_receipts.json`, `model_audit.json`, `updates.jsonl`, validation loss before/after training, adapter and processor checkpoints with hashes, and `completed.json`. The default validation is teacher-forced masked token cross-entropy, not generation-based execution-log accuracy; use the [research evaluation implementation](../evaluation/README.md) for report metrics. No test-set examples are used for model selection. Start another warm-start run using `--checkpoint custom --adapter /path/to/new-run/step-00001/adapter`. Exact optimizer-state resume of the new runner is not implemented; use historical runners and full verified checkpoint state to resume the original run. New adapters are saved independently of the historical checkpoints.

## CPU verification (December 16, 2026)

Four tests passed using the exact supplied finalized training package: deterministic filtering and grouping, path resolution, hash/missing-adapter handling, and original-data integration (1,177 train, 990 filtered, 136 validation; 124 groups and 990 presentations at accumulation 8). The notebook was validated and executed in CPU-only planning mode with the original package, without media or weights. Missing assets were reported. No GPU forward pass, optimizer update, new adapter training, full original media identity check or Colab execution was performed.

```bash
cd src/training
LABCV_TRAINER=/absolute/path/to/LabCV_Correction_Training_Run python -m unittest -v test_finetune
```
