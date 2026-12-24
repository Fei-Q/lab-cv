# Stage 1 v2: LabOS, Cambrian and LabCV transfer evaluation

This revision supersedes the original three-model package. It preserves all official LSV tasks, native prompts, parsing, control-panel definitions, checkpointed SQLite results, retry and monitoring features. No training or specialist integration.

## Model inventory

| ID | Base | Adapter | VM |
|---|---|---|---|
| qwen7 | Qwen2.5-VL-7B | none | labos-small |
| labos7 | Qwen2.5-VL-7B | released LabOS 7B | labos-small |
| cambrian7 | Cambrian-S-7B-LFP | none | labos-small |
| qwen32 | Qwen2.5-VL-32B | none | labos-large |
| labos32 | Qwen2.5-VL-32B | released LabOS 32B | labos-large |
| labcv_m0 | pinned Qwen3-VL-4B | none | Blackstone |
| labcv_e3 | same Qwen3 base | historical E3 | Blackstone |
| labcv_e5 | same Qwen3 base | historical E5 | Blackstone |

All eight models are supported; default model list contains only five public models. Always specify model list for each VM. Native 1,013 examples/model (255 current step + 512 advancement + 246 PMD); controls 200/model (50 matched source clips per monitoring task, text and swap). Five public models: 5,065 native, 1,000 controls. Add M0 and E5: 7,091 native, 1,400 controls. Add E3: 8,104 native, 1,600 controls. E3 is optional and lower priority than comparing E5 with M0.

LabCV adapters were trained for specialist-conditioned execution reconstruction, not LSV QA. This experiment uses the released LSV prompts and Qwen benchmark frame settings with Qwen3's native visual processor and Qwen3 chat template. That is a transfer evaluation of the VLM/LoRA alone; not a full LabCV evaluation and not the original FineBio 4 FPS / 768x576 pipeline. We do not add specialist evidence or alter prompts to fit our adapter. Report raw responses and parsing failures separately from accuracy. Both LabOS and our adapters used lab-domain supervision; LSV is a published benchmark, not proven training-disjoint. Check overlap before claiming generalization.

## VM setup

- Blackstone existing g4-standard-24 (48 GB GPU, 90 GB RAM, 350 GB disk), do not delete/reimage. Reuse verified E3/E5 and pinned base cache where possible.
- labos-large g4-standard-48 (96 GB GPU, 180 GB RAM), 250 GB persistent SSD. Ubuntu 22.04 with appropriate NVIDIA 570+ or 580 driver. Blackwell requires CUDA 12.8-compatible PyTorch. Boot disk persistent; no local SSD dependency. BF16, batch 1 for 32B, no quantization or lower resolution.
- labos-small a2-ultragpu-1g (80 GB A100, 170 GB RAM), 200 GB persistent SSD. Ubuntu 22.04 and current driver, GPU runtime separate from Cambrian native dependencies.
- Flex-start, initial maximum runtime 12–24 h per VM, STOP on termination. Check budget and quotas first. Stop machines when done. No guarantee of specific zone availability. G4 Blackwell and A100 are separate environments.

Upload/unzip this archive on each VM. Use a distinct persistent ROOT on each VM. Do not place inside original training directories except under a new dedicated subdirectory. Below commands assume package directory as working directory.

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv git ffmpeg unzip tmux
nvidia-smi
df -h
export ROOT="$HOME/lsv-stage1-v2" # on persistent boot disk; change if needed
bash setup_env.sh "$ROOT" cpu
export CPU="$ROOT/envs/cpu/bin/python"
```

On **labos-large**:
```bash
export MODELS="qwen32 labos32"
GPU_ARCH=blackwell bash setup_env.sh "$ROOT" qwen
"$CPU" prepare.py --root "$ROOT" --models $MODELS
```

On **labos-small**:
```bash
export MODELS="qwen7 labos7 cambrian7"
bash setup_env.sh "$ROOT" qwen
bash setup_env.sh "$ROOT" cambrian
"$CPU" prepare.py --root "$ROOT" --models $MODELS
```

On **Blackstone**:
```bash
export ROOT=/mnt/disks/labcv/lsv-stage1-v2
bash setup_env.sh "$ROOT" cpu
export CPU="$ROOT/envs/cpu/bin/python"
"$CPU" register_labcv.py --root "$ROOT" --source-root /mnt/disks/labcv
export MODELS="labcv_m0 labcv_e5" # add labcv_e3 if verified and budget allows
bash setup_env.sh "$ROOT" qwen3
"$CPU" prepare.py --root "$ROOT" --models $MODELS
```

register_labcv.py searches historical step-00396 and step-00644 directories and portable checkpoints/E3, E5. Supports explicit --e3 and --e5 paths to the adapter directories; --base-snapshot optionally locates exact HF cache snapshot. No checkpoints overwritten. It verifies both files' SHA256 against GitHub manifest from commit in config.json. It symlinks existing exact snapshot if found, otherwise prepare downloads pinned Qwen3 public base. The original environment /mnt/disks/labcv/env_qwen_v210_blackwell_cu128 remains untouched. New qwen3 environment uses original torch, torchvision, transformers, PEFT and accelerate versions plus qwen-vl-utils 0.0.14.

If an adapter is missing, use original authorized backup, e.g. E5 folder documented at https://drive.google.com/drive/folders/14wmUfHBvbckKFJ9su2Kk_4wsfp3X4oyL . Do not rename another adapter to impersonate E3/E5. If the source root isn't mounted, inspect lsblk and disk mounts before registration. Do not format the old disk.

## Execution on each VM

Select only its assigned MODELS; nvidia-smi first. Preparation verifies 424 required low-resolution videos (12.88 GB) and pins weights (Qwen32 base 68.28 GB, adapter 1.074 GB, Qwen3 base 8.88 GB). Public 7B base and small adapter shared; Cambrian weights 32.19 GB plus 4.54 GB SigLIP2. No media/weights included in ZIP. Authoritative model revisions in config.json.

```bash
"$CPU" audit.py --root "$ROOT" --probe
"$CPU" tests.py --root "$ROOT"
"$CPU" stage1.py preflight --root "$ROOT" --run stage1 --models $MODELS --gpus 0 --conditions native text swap --batch-size 1
"$CPU" preflight_summary.py --root "$ROOT" --run stage1
```

Test long/short/intermediate clips and inspect outputs, actual memory, parsing and errors. Preflight does not count as benchmark results. Run only after successful runtime preflight. For large models use --batch-size 1 (enforced); for small models can increase to 2 or 4 after preflight (repeat preflight with chosen batch size to check memory, generation). Same precision, native FPS/resolution throughout.

```bash
"$CPU" stage1.py run --root "$ROOT" --run stage1 --models $MODELS --gpus 0 --batch-size 1
"$CPU" stage1.py run --root "$ROOT" --run stage1 --models $MODELS --gpus 0 --tasks monitoring_step monitor_next_step --conditions text swap --batch-size 1
```

Use tmux. In a second terminal:
```bash
"$CPU" monitor.py --root "$ROOT" --run stage1 --watch 15
```
--preflight shows separate smoke progress. Repeat identical command after interruption; --retry-errors retries stored failures. 32B uses single-row inference; small batch split automatically on errors, no quantization or resolution reduction. Each row committed in SQLite WAL/FULL. Fingerprint prevents mixing code/attention changes; use new run after changing those. Per-model/task/condition selection; --tasks pmd etc. --gpus 0 1 for independent replicas on multiple GPU VM, not required here. ETA is estimated from completed groups only; model loading, failed retries and storage aren't included. Check provider charges and stop immediately after done.

## Outputs and merging

```bash
"$CPU" report.py --root "$ROOT" --run stage1
```

Native_summary.csv/json, control_summary.json, exports/model/task/predictions.jsonl and controls. Official task.score outputs plus failure-aware denominators. PMD is very imbalanced (15 correct / 231 errors); report balanced accuracy, minority recall. View strata aren't paired synchronized multiview experiments. Advancement cases reuse video across clean and one-step-skipped histories. Official SEM may assume independence, no cluster-corrected significance claims. Controls preserve source prompt, matched donor same protocol/different target; no official error score on swapped history.

Stop workers, then copy entire run directories (including WAL/SHM if present) from VMs to one VM or CPU machine. Keep distinct paths. On merge host, prepare metadata first if not already present:
```bash
"$CPU" prepare.py --root "$ROOT" --metadata-only
"$CPU" merge_runs.py --root "$ROOT" --run stage1-merged --sources /path/to/large/run /path/to/small/run /path/to/blackstone/run
"$CPU" report.py --root "$ROOT" --run stage1-merged
```

Merge checks fingerprints and rejects conflicting duplicate cases. Existing v1 DB must remain separate from v2. New run names for changed settings. Archive results off VM before credit expiry.

## Inference settings and validation

Public Qwen2.5: official prompt, BF16, greedy, 2 FPS monitoring / 8 FPS PMD, 4–128 / 4–512 frame bounds, 50,176–100,352 / 50,176–200,704 pixel bounds, generation 2,048 / 64. SDPA instead of upstream optional FlashAttention; corrected padded output slicing. No quantization. Qwen3 uses same requested LSV FPS/pixel bounds and token limit with native 16-patch video processor, metadata, timestamps and no redundant resizing, so actual grids may differ. Cambrian native FP16, 1 FPS / 128 frames max, MIV64 SI729 anyres9; LSV annotated interval restriction and task generation caps rather than demo 16 tokens.

This is CPU-side preparation. Model inference and dependency installation have not been executed on these VMs. Inspect preflight before renting large amounts of GPU time. 32B and Qwen3 added in this revision, native inference untested. Sources: https://huggingface.co/datasets/cong-lab/lsv , https://huggingface.co/cong-lab/labos-vlm-32b , https://huggingface.co/cong-lab/labos-vlm-7b , https://huggingface.co/nyu-visionx/Cambrian-S-7B-LFP , https://github.com/Fei-Q/lab-cv/blob/b704fe23e69d3d8713b68f20dac3a7215d030089/src/training/finetune_manifest.json .
