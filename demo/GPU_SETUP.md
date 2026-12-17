# LabCV demonstration

One notebook for CPU replay and optional fresh GPU inference, using E3 (step 396), E5 (step 644) or a compatible custom adapter. No external server, API key, database, or training is required. The notebook demonstrates selected-window execution reconstruction, not full-recording reconciliation.

## Before GPU execution

Run CPU replay using [README.md](README.md). The source is plain repository files; the authorized v5 data ZIP is automatically discovered in assets/archives/ (legacy v4 and legacy paths remain supported). The original finalized trainer, source videos and checkpoints remain external. This guide preserves original model/runtime settings and hashes. Use the existing environment; do not install an incompatible CUDA stack on the training VM.

Set overrides in `config.local.json` (copy `config.example.json` or `../assets/demo_config.example.json` first). The notebook exposes just the example and execution mode by default. The launcher's `--current-env --mode vlm --check` prints missing prerequisites, then `--current-env --mode vlm --no-open` starts the notebook. The following detailed requirements apply to fresh inference only.

## Configurable paths and checkpoint selection

Both notebooks accept a common data root. In the inference notebook, set `DATA_ROOT` before archive detection and `CHECKPOINT_NAME` in the configuration cell. The CLI equivalent is:

```bash
python demo/launch.py --current-env --data-root /path/to/LabCV \
  --example P4_VALID_0010_02 --mode vlm --check
# Remove --check to open the inference notebook.
```

The default `--checkpoint auto` selects E3 for Example 4 and E5 for the other examples. Explicitly select `--checkpoint E3` or `--checkpoint E5` to compare them on the same input. To inspect a newly fine-tuned adapter, pass `--checkpoint custom --adapter /path/to/new-run/step-00001/adapter`. The viewer reports the actual selected model; custom adapters are not historical checkpoints. All fresh inference results are separate from the archived replay and aggregate metrics. Controlled omissions (Examples 2 and 4) require saved specialist evidence.

Use the [training data layout](../src/training/README.md#1-set-up-assets-and-environment) for the full trainer, videos, checkpoints and HF cache; place the replay ZIP in `DATA_ROOT/archives/`. Extract the original trainer ZIP first (the training notebook can stage it automatically). An existing `demo/config.local.json` overrides default paths, so remove or update stale explicit checkpoint paths when switching adapters. `--adapter` overrides the checkpoint path. Without a custom data root, legacy original-VM paths remain supported.

## Colab or another CUDA environment

Open the [inference notebook](https://colab.research.google.com/github/Fei-Q/lab-cv/blob/main/demo/LabCV_demo.ipynb) or [training notebook](https://colab.research.google.com/github/Fei-Q/lab-cv/blob/main/src/training/LabCV_training.ipynb) with authorized GitHub access. Use a GPU runtime supporting BF16 (for example A100 or L4; T4 is not supported by the original loader). Mount authorized Drive data or copy the files to local runtime storage, then set `DATA_ROOT` to that directory. Training also needs an authorized repository checkout, original finalized trainer inputs and the selected training/validation recordings. Do not paste tokens in saved cells.

In a compatible CUDA 12.8 environment, the original wheel/dependency versions are:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r demo/requirements-gpu.txt -r demo/requirements-demo.txt
```

Install FFmpeg/FFprobe with the system package manager if absent. Restart the kernel after changing installed libraries. Confirm CUDA and BF16 availability with `torch.cuda.is_available()` and `torch.cuda.is_bf16_supported()`. These commands document the original versions; they are not a verified Colab installer. Colab runtime/driver versions vary, and long video contexts can exceed available VRAM. Enable public backbone download explicitly if the pinned HF cache is missing (`hf_local_only: false` in inference configuration or `ALLOW_MODEL_DOWNLOAD=True` in training). No private data or adapter is downloaded automatically. Run CPU preflight first. The original VM is the preferred environment for historical reproduction and fresh native specialist inference, which additionally needs its separate compiled runtime.

## Modes

| Mode | I3D extraction | Specialists | VLM | Status |
|---|---|---|---|---|
| `replay` | cached | cached | cached | Tested locally with actual saved predictions |
| `vlm` | cached | cached | fresh | Inference wrapper implemented, GPU smoke test pending |
| `specialists_vlm` | cached | fresh | fresh | Integration implemented, GPU smoke test pending; original-input cases only |

The last mode **does not compute I3D features from raw video**. It executes both frozen specialist models on the supplied full-recording features, rebuilds their hypotheses using the original evidence builder, and runs fresh VLM inference on the selected original source-frame window. It uses fresh evidence, not cached predictions as a silent fallback. Full raw-video I3D extraction is a separate unimplemented stage. For controlled corruption cases use `vlm` or `replay`; the unmodified specialist outputs would not reproduce the artificial missing-event condition.

### GPU setup (original VM recommended)

1. Use the existing E5 CUDA environment `/mnt/disks/labcv/env_qwen_v210_blackwell_cu128` (PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, Transformers 4.57.3, PEFT 0.18.0, bitsandbytes 0.48.2, Accelerate 1.11.0). Install only the notebook dependencies if absent, avoiding changing the original runtime. A separate compatible environment is an alternative; `requirements-gpu.txt` pins the non-Torch dependencies. Install matching CUDA Torch wheels separately. The original specialist environment is separate (Torch 2.1.0+cu121 plus native ActionFormer Soft-NMS).
2. Configure `trainer` in `config.local.json` as the original extracted `LabCV_Correction_Training_Run` directory (default `$HOME/LabCV_Correction_Training_Run`). It must contain the original Python files, `reference/` and finalized `data/valid/prompts.jsonl`, `data/valid/video_plans.jsonl`, `data/edit_manifests.jsonl`, `data/recording_inventory.json`. The previous Phase IV steps-only prompt is NOT a substitute. Original data and code hashes are checked against the archived manifest; mismatches stop the run. The wrapper reuses `modeling.load_model`, `native_train.plans_for`, `native_train.encode`, `visual_media.probe/decode`, `prepare_corrections.prompt`, and `correction_eval.parse`. It also verifies adapter hashes and exact prompt reconstruction. The original base source is [in the repository](../src/training/correction_supervised/base/); a source-only checkout does not supply the finalized data.
3. If needed, override `checkpoint` in `config.local.json` with the checkpoint directory (containing `adapter/`) or the adapter directory itself. Do not leave an E5-only override when selecting E3. [E5 Drive checkpoint](https://drive.google.com/drive/folders/14wmUfHBvbckKFJ9su2Kk_4wsfp3X4oyL). Only these two adapter files are required by the inference wrapper. For Example 4 use the verified E3 files listed in the [asset manifest](../assets/manifest.json). For a new adapter select `custom`; its identity is recorded rather than equated with a historical checkpoint. The pinned Qwen3-VL-4B-Instruct backbone and processor revision is `b5de4d4fe33c25175f7c795d8926a4915d264377`. `hf_local_only: true` assumes the original HF cache is configured; set the correct `HF_HOME` before starting the kernel. Set `hf_local_only: false` only if the user wants to download the pinned public model. No download is automatic in replay.
4. Set `media_root` in `config.local.json` to the authorized full source recordings. Fresh VLM uses actual source frames, not the lossy preview. Original CFR timebase and frame count are checked; a source file hash is checked if explicitly supplied by the inventory and always recorded. Native 4 FPS overview, 768×576, greedy decoding, generation cap 1408, context cap 65536; exact-mode input and visual token counts checked against archive. No bit-identical generation promise across hardware/software.
5. Start Jupyter on the GPU VM, e.g. from this directory in the original environment:

```bash
export HF_HOME=/mnt/disks/labcv/hf_cache
/mnt/disks/labcv/env_qwen_v210_blackwell_cu128/bin/python -m notebook LabCV_demo.ipynb --no-browser --ip=127.0.0.1 --port=8888
```

From the local machine, forward `8888` via your existing SSH connection (e.g. `ssh -L 8888:127.0.0.1:8888 YOUR_VM`), then open the notebook token URL shown by Jupyter. Do not expose Jupyter publicly or disable authentication. Select `vlm` on example 3 first. Verify raw response, schema, timing and video alignment; compare to cached result. No new VM or billable job has been created by this package.

### Fresh specialist + VLM mode

Use the existing specialist environment. The original temporal runner source is now directly included under [src/specialists/native](../src/specialists/native/), with its original data manifest staged from the private v5 (or legacy v4) asset archive. No specialist code archive is needed. Stage any available features (does not overwrite existing files):

```bash
python prepare_assets.py --features-zip /path/to/LabCV_demo_features_partial_private.zip \
  --finebio-data /path/to/FineBio_data
```

The partial features ZIP is separate (three arrays; both for example 3). Put official files in `FineBio_data/features/i3d_features_step_segmentation_fpv/<recording>.npy` and `FineBio_data/features/i3d_features_atomic_operation_detection_fpv/<recording>.npy`. Put `mstcn.model` and `actionformer.pth.tar` under `FineBio_data/ckpts/`. [MS-TCN++ weights](https://drive.google.com/file/d/168iE13repGBM1pt6faDb6KxkGkFJzeBQ/view) and [ActionFormer weights](https://drive.google.com/file/d/19Tzfb9EVP7MXZja-jcZlHs6dFtNzHQ0u/view) are private copies; the official FineBio README also links released checkpoints. Check the official distribution terms. The wrapper validates checkpoint SHA-256 and feature shapes, not official feature file hashes. The original temporal environment setup is described in the historical specialist package ([Drive](https://drive.google.com/file/d/1kdg8NiXAaEXNJOldOjexixYtu9GUyE36/view)); prefer the existing temporal environment to avoid extra work. The included temporal source does not install or compile native dependencies. `run_specialists.py` calls the original `load_mstcn`, `mstcn_one`, `load_af`, `af_one` directly for a selected validation recording rather than running the training-split CLI. It records true split metadata, uses no reference labels, and retains the original learned operation head and test settings. ActionFormer's internal annotation-free subset key remains `train` solely because the original loader uses that selector; this is not a training run.

In `config.local.json`, configure `specialist_python`, `specialist_runner` (default included source), `specialist_manifest` (default staged private asset manifest), `finebio_repo` (pinned FineBio commit `cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3`) and `finebio_data` if the default paths differ. Select `specialists_vlm` with example 3. Run only after the original VLM inference smoke test succeeds. The fresh specialist evidence is normalized with the original vocabulary/crosswalk, grouped by the original `core.evidence` cap=96 algorithm, and supplied to the correction prompt; the exact historical prompt comparison applies to the archived inputs before replacement. New outputs are saved to a timestamped `demo_runs/` directory; archived results are never replaced. GPU smoke testing still needs to verify fresh specialist output parity, prompt/feature alignment, and VLM execution; there is no automatic fallback to replay if anything fails.

## Validation and reproducibility

`python test_demo.py` checks the staged example bundles, generates viewers, recomputes the six reported metrics from 272 archived parsed case logs (136 each B0/E5), and compares all case counts and 12 aggregate values with the saved metrics. It does not independently verify original annotation correctness or rerun the strict schema/parser, reliability-weighted correction metrics, boundary MAE or training. The notebook shows correction diagnostics from the archive, labeled as such. The selected examples are not unbiased estimates of performance. Exact original scoring with reliability masks requires the original correction targets and provenance; the GPU wrapper only parses fresh outputs and recomputes the selected metrics. See original research results and source manifests for full evaluation.

## Access and release

See [README.md](README.md). The v5 private data archive is separate from the source. Do not publish restricted assets or change access controls. Fresh inference remains GPU-untested; see [TEST_STATUS.md](TEST_STATUS.md).
