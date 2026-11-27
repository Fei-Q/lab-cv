# Transfer map and execution procedure (GCP pilot)

**Current authorization:** Source/script preparation only. The commands for inference are documented for later execution, not permission to incur GPU charges.

## Authoritative storage roles

- **GitHub (`Fei-Q/lab-cv`)**: versioned prompts, graph and evaluation contracts, CPU and GPU scripts, tests, label-free case manifest, and runtime config. Do not put source footage or official/visually reviewed answers into the public repository.
- **Columbia Google Drive (`FineBio_VLM_Benchmarks`)**: private selected 45-clip review ZIP, separately stored original annotation-derived answer ZIP, and exported raw results/evaluation reports. The previously produced `labcv_pilot_45_case_screening_review_lite.zip` or full review ZIP is the input material (not the old 25-case ZIP).
- **Mac/CPU Colab**: extract/validate the 45 clips, stage JPEG frames, maintain labels for scoring, and run the eventual evaluator. This can be done without a GPU.
- **GCP VM**: contains cloned GitHub code, **inference-only** 45×24 frames and manifest, model cache, and raw A0/B0/C0 outputs. No source reference answers.

## Precise files to transfer

| Direction | File/folder | Why |
|---|---|---|
| GitHub -> Mac/Colab/GCP | `experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/` source | Same implementation, configs, prompts |
| Drive -> Mac/Colab (CPU only) | `labcv_pilot_45_case_screening_review_lite.zip` (or full version) | Selected playable MP4s; for frame extraction and human review |
| GitHub -> Mac/Colab | `manifests/selected_45_label_free.jsonl` | Approved 45 case IDs and clip paths, no answers |
| Mac/Colab -> GCP | `pilot_input_45.tar.gz` from `stage_inputs.py` | **Only** 1,080 frozen JPEG frames, `eval_manifest.jsonl`, hashes and freeze metadata |
| GCP -> Drive/CPU | `A0|B0|C0` run folders, especially `predictions_raw.jsonl`, `run_config.json`, `model_load_metrics.json` | All raw outputs and inference costs for offline analysis |
| Private local -> Drive/CPU | `private_reference/official_reference_45.jsonl` and `review_status_45.csv` | Scoring / human adjudication; **never upload to GCP** |
| Optional later CPU -> GCP | verified training example video+worked target for A1/B1/C1 | Not required for zero-shot. No one-shot until independently approved |

## CPU frame packaging (once the approved review ZIP is available)

```bash
# Mac/Colab, outside any GPU runtime; fetch the current scripts from GitHub.
cd lab-cv/experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126
python -m unittest discover -s tests -v

python scripts/stage_inputs.py \
  --source /path/to/labcv_pilot_45_case_screening_review_lite.zip \
  --manifest manifests/selected_45_label_free.jsonl \
  --output /path/to/pilot_inputs_45 \
  --archive /path/to/pilot_input_45.tar.gz \
  --require-45

python scripts/stage_inputs.py --check-only --output /path/to/pilot_inputs_45 --require-45
```

The stage script never copies annotations from the original review ZIP; only explicitly named MP4s are opened, and only their decoded JPEG frames plus a new label-free manifest are packaged. It checks 3-second clip duration, 8 FPS and 448-pixel video height, outputs 24 frames/case, and hashes each JPEG. If the selected ZIP has a different filename/layout or the manifest cannot be reproduced, **stop** and reconcile the contract instead of silently substituting a different sample.

## GCP (only after explicit inference authorization)

Assumes the existing Columbia-managed VM, working Cloud NAT, CUDA/PyTorch and Python environment from the prior screen. No external IPv4 address is required for outbound model downloads once NAT works. Run **one model/condition at a time**; the L4 may not have headroom for concurrent processes.

```bash
source ~/venv/bin/activate
mkdir -p ~/cv_data/pilot_v2 ~/cv_runs/pilot_v2
git clone https://github.com/Fei-Q/lab-cv.git ~/lab-cv  # only if ~/lab-cv does not exist
# If already cloned: git -C ~/lab-cv pull --ff-only
cd ~/lab-cv/experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126

# The archive must be uploaded to the VM first, e.g. through SSH-in-browser Upload File.
tar -xzf ~/pilot_input_45.tar.gz -C ~/cv_data/pilot_v2
python scripts/stage_inputs.py --check-only --output ~/cv_data/pilot_v2 --require-45

# CPU dry-run; loads neither model nor CUDA
python scripts/infer.py --package ~/cv_data/pilot_v2 --output ~/cv_runs/pilot_v2/preflight_A0 \
  --condition A0 --preflight --case-ids VC_003,VC_053 --dry-run

# The next command is a template, NOT yet authorized:
# python scripts/infer.py --package ~/cv_data/pilot_v2 --output ~/cv_runs/pilot_v2/preflight_A0 \
#   --condition A0 --preflight --case-ids VC_003,VC_053 --abort-on-error
```

Repeat the technical preflight for B0 and C0 after CPU checks; inspect generation lengths, video tensor presence, formatted output, actual memory and runtime. The planned scored run is 45 cases each A0/B0/C0, separately, **135** total calls. The `max_new_tokens=4096` setting is a proposal to be tested in preflight. Do not rerun old Condition A/B scripts from the previous experiment. `run_config.json` enforces matching prompt/model/manifest hashes when resuming. If changing a prompt or token limit, use a fresh output directory.

## Offline evaluation and archiving (CPU only)

```bash
cd lab-cv/experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126
python scripts/score.py \
  --predictions /path/to/downloaded/A0/predictions_raw.jsonl \
  --reference /path/to/PRIVATE/official_reference_45.jsonl \
  --output /path/to/reports/A0_official.json \
  --review-queue /path/to/reports/A0_review_queue.csv

# Analogous for B0 and C0
python scripts/compare_conditions.py \
  --reports /path/to/reports/A0_official.json /path/to/reports/B0_official.json /path/to/reports/C0_official.json \
  --output /path/to/reports/paired_comparison.json
```

Keep raw generated text, parse failures and every condition's immutable config. Upload downloaded GCP result files and CPU reports to private Drive; stop the VM when downloads are verified. Preserve original labels and reviewed labels as separate versions. Do not delete model caches or the selected input dataset unless intentionally managing storage.

## Known unresolved handoffs

The previous assistant-generated pilot v1 and 45-clip review ZIPs were not present in the working filesystem of this session and were not found in the connected Columbia Drive folder. The 45-case **annotation** selection and preferred demonstration timestamps were deterministically reconstructed from the original FineBio files and matched the prior aggregate counts, but the short **video** ZIP must be supplied from the earlier download or reconstructed from original MP4s before staging. The new v2 scripts and references must be treated as versioned revisions, not a byte-identical copy of unverified v1 assets.

## Full-run and export templates (future authorized execution only)

After completing the preflight for all three conditions and recording exact Python/model versions, the **planned** scored commands are:

```bash
source ~/venv/bin/activate
cd ~/lab-cv/experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126
python -m pip freeze > ~/cv_runs/pilot_v2/requirements_resolved.txt
nvidia-smi > ~/cv_runs/pilot_v2/gpu_environment.txt
# Do not run until separately authorized:
# python scripts/infer.py --package ~/cv_data/pilot_v2 --output ~/cv_runs/pilot_v2/A0 --condition A0 --quantization nf4_4bit --abort-on-error
# python scripts/infer.py --package ~/cv_data/pilot_v2 --output ~/cv_runs/pilot_v2/B0 --condition B0 --quantization nf4_4bit --abort-on-error
# python scripts/infer.py --package ~/cv_data/pilot_v2 --output ~/cv_runs/pilot_v2/C0 --condition C0 --quantization nf4_4bit --abort-on-error
```

Use three separate output directories. Stopping/restarting a condition with identical parameters resumes incomplete cases. Changing token limits, the prompt, checkpoint revision or input manifest requires a new versioned run folder, **not** overwriting previous results. Do not run concurrent GPU jobs on the L4.

When finished, compress **results only**, not Hugging Face checkpoint caches, frames, or answer keys:

```bash
cd ~/cv_runs
# Include every folder containing raw predictions, configuration and model-load metrics.
tar -czf ~/pilot_results_v2.tar.gz pilot_v2/
sha256sum ~/pilot_results_v2.tar.gz > ~/pilot_results_v2.tar.gz.sha256
```

Use the SSH-in-browser **DOWNLOAD FILE** button with these absolute paths:

```text
/home/yq2469/pilot_results_v2.tar.gz
/home/yq2469/pilot_results_v2.tar.gz.sha256
```

The login name above comes from the user's verified original VM shell. If using a different VM or username, verify `echo "$HOME"` and substitute that path. Upload the ZIP/tar results into the private Columbia Drive pilot folder and verify the SHA256 file after download **before** stopping the VM. Run the CPU scorer against the separate private reference ZIP; it must never be placed alongside GCP inputs.

**Important:** The short review ZIP is not automatically available on GCP, even though the same validation clips were used in older experiments. The new frozen input archive is distinct from the old 25-case archive. `pilot_input_45.tar.gz` must be produced once on a CPU machine and uploaded explicitly.