# SteMy: standalone Qwen3-VL Instruct versus Thinking selection (2026-11-26)

> **Centralized findings:** [Initial selection findings](../findings/qwen3vl_selection_20261126/2026-11-26_INITIAL_SELECTION_FINDINGS.md) and [cross-run decision](../findings/SUMMARY_AND_DECISION.md). This directory contains the historical selection scripts and run instructions.

**Historical experiment status (updated November 26, 2026): The 25-case-per-model FineBio GPU screen was completed and evaluated.** Atomic hand+verb F1 was approximately 26.1% for Instruct and 27.3% for Thinking; Thinking took approximately six times longer. The original scripts and outputs remain historical evidence. **The current expanded pilot is specified separately in [the active decision document](../../../docs/archive/historical_decisions/2026-11-26_ACTIVE_expanded_qwen3vl_pilot_evaluation.md). Do not use this README as authorization to rerun the old selection or to launch a new GPU experiment.**

**Authoring-time note (historical):** At the time this implementation was written, only preparation and CPU contract tests existed. The later real GPU run and evaluation were completed afterward. The purpose is to choose one VLM backbone, then start fine-tuning. This experiment is a **screen**, not the final SteMy benchmark.

This directory is independent of the old FineBio VLM notebook, earlier CV models, and `scripts/finebio_vlm_data_eval.py`. It uses standard FineBio source MP4/annotation files, its own parser and selector, reproducible JSONL schemas, and CPU scoring.

## 1. Explicit design choices (adjust before inference, not after seeing model outputs)

| Choice | Current implementation | Reason and limitation |
| --- | --- | --- |
| Data split | FineBio **validation** only; original 161 train / 30 validation / 35 test kept unchanged | We are selecting a model. Validation footage must **never** be used for fine-tuning. The untouched official test set is for final assessment. |
| Source recordings | **Five videos from five distinct validation participants/researchers**, automatically chosen with seed `20261126` and a preference for different protocols | Simpler, cheaper source-data staging than creating dozens of unrelated video dependencies; five recordings do **not** establish broad generalization. |
| Previously examined `P05_01_01` | Excluded by default via `--exclude-video P05_01_01`; use `--exclude-video ''` to override | Avoid selection of repeatedly diagnosed footage. This exclusion is a transparent *choice*, not a dataset requirement. |
| Task budget | **3 atomic + 1 temporal grounding + 1 procedural excerpt per video** by default, **25 cases**, **50 Condition-A model calls** | Small initial cost; all three counts are CLI options, not universal evaluation standards or hard-coded positive/negative quotas. |
| Selection | Seeded annotation-guided selection *within those five recordings*, preferring atomic `hard`, `clear`, `negative` examples when available; alternating present/absent grounding queries | Provides varied diagnostic difficulties without handpicking on model responses. Actual case kinds and counts are saved in the private labels and selection report. |
| Video frame policy | Atomic 3s @ 8 FPS; grounding 8s @ 4 FPS; procedure 24s @ 2 FPS, each 448px tall | Cheap starting inputs. **Not** established as sufficient for sub-0.25s actions or full long-horizon procedural understanding. Must be visually reviewed and adjusted **for both models before scoring** if needed. |
| Reference | FineBio annotated step/verb/hand/object labels are the **primary available reference**, not a complete truth standard | Unannotated actions, visual ambiguity, procedural dependencies, omissions, evidence validity and external-lab generalization may require manual adjudication and/or separate datasets. |
| Condition B | **Not automatic.** Eight predeclared cases × 2 models only when Condition A shows a meaningful Thinking advantage with unresolved inference-cost tradeoff | If Instruct is similar or better and cheaper, skip it. If Condition A otherwise yields a clear winner, also skip B. |

**Important:** The five videos are reused **across tasks** but each task receives its own extracted clips and output format. Procedural evaluation is on a 24s excerpt, *not* a whole-video protocol reconstruction. The same experimental recordings must not enter supervised training after being selected for validation.

## 2. Files

| File | CPU/GPU | Function |
| --- | --- | --- |
| `common.py` | CPU | Source annotation CSV reader, JSONL, exact-label normalization and event matching |
| `prepare.py` | CPU | Find official validation videos; choose five distinct participants; sample task-specific windows; create private reference labels; optionally extract frames |
| `check.py` | CPU | Verify selection policy, five-video/participant separation, no answer leakage, file hashes, reference consistency |
| `stage.py` | CPU | Write inference-only TAR archive: frames, manifest, train-only vocabulary and selection policy; **no reference labels** |
| `infer.py` | L4 GPU | Independently run Qwen3-VL-8B-Instruct and Thinking, save outputs, tokens, timing and memory; resumable |
| `score.py` | CPU | Report per-case and overall metrics on downloaded predictions. Optional reviewed-label input via `--labels`. |
| `tests/` | CPU | Unit tests including selection, case integrity, ambiguous parsing and metric behavior |

## 3. Data root and selection on CPU-only Colab or Mac

Use the existing Columbia Drive `lab-cv/FineBio_data` folder. It must contain:

```text
FineBio_data/
  videos_fpv/videos_fpv_train/*.mp4
  videos_fpv/videos_fpv_valid/*.mp4
  videos_fpv/videos_fpv_test/*.mp4        # NEVER opened by this experiment
  annotations/action_annotations/*.txt
```

The **full historical audit is already complete**. Preparation only checks source files relevant to this new selection (and reads the training annotations to derive legal vocabulary). Source videos are not altered. `ffmpeg`/`ffprobe` are required.

```bash
cd experiments/qwen3vl_comparisons/qwen3vl_selection_20261126
python -m unittest discover -s tests -v

python prepare.py \
  --dataset-root /path/to/FineBio_data \
  --output /path/to/PRIVATE/selection_five_videos \
  --recordings 5 \
  --atomic-per-video 3 \
  --grounding-per-video 1 \
  --procedure-per-video 1 \
  --extract

python check.py --package /path/to/PRIVATE/selection_five_videos
```

A fixed `seed` and ordered source listing make the selection reproducible. The original official splits stay unchanged. The `selection_report.json` records the five chosen video IDs, participants, protocols and case-type mix. **Inspect the selected frames/videos before accepting the selection:** annotation alignment, real absence of actions in selected negatives, observable short motions and recognizable step transitions. If clips are unsuitable, change/explain the selection **before** viewing either Qwen output, and generate a new versioned output folder.

`--resume --extract` recreates frames for the **same** saved selection. Changed selection settings require a fresh output directory; the script refuses mismatched resume configurations.

### Stored artifacts (local/private)

```text
selection_five_videos/
  eval_manifest.jsonl         # video ID, participant, protocol, task, clip bounds, frames/hashes, query; NO truth or 'negative' tag
  eval_labels.jsonl           # evaluation reference, case ID, selection stratum, provenance, GT annotations; private
  vocabulary.json             # only derived from the 161 FineBio TRAIN recordings
  selection_policy.json       # seed, number of videos, task budget, intended use, limitations
  selection_report.json       # selected video IDs, stratum counts, provenance
  frames/<case_id>/frame_0001.jpg ...
```

**Input/output for each task:** Atomic clips are ~3s and the model outputs all observed `{verb,hand,manipulated,affected}` events, **without timestamps** so the recognition score is separate from localization. Grounding clips are ~8s plus an action query; output `present`/`absent`/`uncertain` and intervals relative to clip start. Procedural clips are ~24s, output ordered observed step labels. Each model receives **identical frames and timestamps** for the same case.

FineBio's official labels are evaluation references, **not always a sufficient answer key**. Use visual review to flag annotation omissions/ambiguity. If necessary create an independently reviewed `eval_labels_reviewed.jsonl` with the **same case IDs and schema**, using `reference_source: finebio_manual_adjudicated` and a separate provenance/annotation log. Keep the original `eval_labels.jsonl` unchanged; independently report scores against both references. Do not revise labels based on which model is favored. Additional datasets will need separate dataset adapters and scoring contracts in a later phase.

## 4. Stage inference-only inputs and run GPU preflight

```bash
python stage.py --package /path/to/PRIVATE/selection_five_videos \
  --archive /path/to/stemy_qwen3vl_five_video_inputs.tar.gz
```

Transfer only the archive to the GCP VM, outside the Git repository. It contains **no full source MP4s or answer labels**. On GCP, unpack it to `~/stemy_eval_input`, clone this repo, and install the pinned compatible GPU runtime. Check `nvidia-smi` and `torch.cuda.is_available()` first. Use an L4 with 4-bit loading if needed.

```bash
python check.py --package ~/stemy_eval_input --inference-only
python infer.py --package ~/stemy_eval_input --output ~/runs/preflight \
  --variant instruct --condition A --four-bit --case-ids A_001,C_001 --abort-on-error
python infer.py --package ~/stemy_eval_input --output ~/runs/preflight \
  --variant thinking --condition A --four-bit --case-ids A_001,C_001 --abort-on-error
```

The GCP runner uses Qwen3-VL's documented `sample_fps` for pre-extracted frame lists, preserves Thinking answer delimiters, records one-time model load cost, and saves resumable raw predictions. The scorer checks each run's frozen manifest hash, model/condition/revision, and prompt hashes before comparing scores. It will mark partial/invalid output coverage rather than declare a winner.

The Qwen video-loader path is not yet verified on our L4. **Do not launch the full run until both preflights complete** with correct video tensors, memory use, timestamps, and full JSON outputs. If input FPS/resolution must change for memory, make the **same** documented policy change for both models and regenerate the frozen package. Do not silently switch to a text-only or image-sequence input.

### Minimal VM setup (after inputs have been prepared and transferred)

Use a Linux VM with an L4 24 GB GPU and a CUDA-compatible PyTorch installation. This code does not install a driver, create a GCP VM, or access private Drive directly. These commands assume the inference-only archive has been placed at `~/stemy_qwen3vl_inputs.tar.gz`:

```bash
nvidia-smi
python3 -m venv ~/stemy-venv
source ~/stemy-venv/bin/activate
python -m pip install --upgrade pip
# Check your CUDA driver/installed torch version first; install the matching CUDA-enabled PyTorch from https://pytorch.org/get-started/locally/
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
git clone https://github.com/Fei-Q/lab-cv.git  # authenticate if private
cd lab-cv/experiments/qwen3vl_comparisons/qwen3vl_selection_20261126
python -m pip install -r requirements-gpu.txt
mkdir -p ~/stemy_eval_input
tar -xzf ~/stemy_qwen3vl_inputs.tar.gz -C ~/stemy_eval_input
python check.py --package ~/stemy_eval_input --inference-only
```

**Important:** The exact PyTorch/CUDA and Transformers versions are not yet verified on the L4. Install them deliberately and record `pip freeze`, `nvidia-smi`, driver/CUDA, model revisions and Git commit after the successful preflight; do not substitute an unverified environment lock. Use `tmux` for unattended inference. Never combine preflight and scored outputs in the same run directory. Back up `run_config.json`, `model_load_metrics.json` and `predictions_raw.jsonl` before stopping the VM.

## 5. Condition A: compare untrained variants (not fine-tuned)

```bash
python infer.py --package ~/stemy_eval_input --output ~/runs/selection \
  --variant instruct --condition A --four-bit --abort-on-error
python infer.py --package ~/stemy_eval_input --output ~/runs/selection \
  --variant thinking --condition A --four-bit --abort-on-error
```

The default **25 cases × 2 checkpoints = 50 inference calls**. Actual count comes from the manifest, not a hard-coded 28-case requirement. Record raw outputs, model revision, token counts, latency and GPU VRAM. Stop the GPU after preserving output files.

**Condition B remains optional**; if Instruct matches/outperforms Thinking in primary atomic-action quality and costs no more, skip it. If Thinking is materially better but expensive, use eight explicitly chosen cases at `max_new_tokens=512` for a limited-output comparison, and stop after that.

## 6. Score and analyze locally / CPU-only Colab

Download both `predictions_raw.jsonl` and run configs. With the original selection folder on your CPU machine:

```bash
python score.py \
  --package /path/to/PRIVATE/selection_five_videos \
  --instruct /download/A/instruct/predictions_raw.jsonl \
  --thinking /download/A/thinking/predictions_raw.jsonl \
  --output /path/to/PRIVATE/scorecard_official
```

The scorer **rejects mismatched model IDs, model revisions, Condition A/B runs, input-manifest hashes, and task-prompt hashes**, instead of silently pooling incomparable runs. It distinguishes missing/runtime/truncated requests from completed but invalid model-generated answers and reports model-load time separately from steady-state per-case inference time.

The primary metric is atomic event-presence **hand+verb F1** with one-to-one matching. Diagnostics include object-role agreement (conditional on matched events), negative-window false positives, grounding tIoU and boundary errors, step-set F1 and sequence edit distance, invalid/truncated answers, inference time, VRAM and generated tokens. This **small selected sample does not justify generalization claims**.

If visual review establishes that FineBio annotations are inaccurate/incomplete, produce a versioned and independently documented corrected reference and run a **second, explicitly labeled** scorecard, not a silent replacement:

```bash
python score.py \
  --package /path/to/PRIVATE/selection_five_videos \
  --labels /path/to/eval_labels_reviewed.jsonl \
  --instruct /download/A/instruct/predictions_raw.jsonl \
  --thinking /download/A/thinking/predictions_raw.jsonl \
  --output /path/to/PRIVATE/scorecard_reviewed
```

### If Condition B is justified later

Condition B is **not** part of the default run. Only if Thinking has a meaningful accuracy benefit with unresolved cost, select **four atomic, two grounding and two procedure case IDs** from the frozen manifest, and run both variants with the identical `--case-ids` string and `--condition B` (512-token budget is enforced). Then score the two eight-case files with `score.py --condition B`. The scorer rejects different sets or incompatible configurations. Never use B to prolong model shopping once Condition A identifies a clear winner.

## 7. Boundaries and next steps

**This is a model-selection screen, not the SteMy system.** A good FineBio label score does not establish visual evidence quality, procedural error detection, external-lab generalization, physical assay success, or long-video performance. We will add human-reviewed evidence, procedure context/relations, other suitable datasets or annotations, and full-video review as needed. Select the backbone after Condition A (Condition B only when justified), then train a task-specific LoRA using **train split only** and build a first video-to-evidence-linked-log deliverable.

**Historical authoring-time note:** No GPU results or visually approved real-data selections had been produced *during script authoring*. Subsequent real-video inference and CPU evaluation have been completed, but the small selected sample and method limitations prevent a definitive model-selection or general-understanding claim. See the active expanded pilot document.