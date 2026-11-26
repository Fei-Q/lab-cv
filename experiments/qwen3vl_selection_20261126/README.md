# Standalone Qwen3-VL FineBio model-selection screen (2026-11-26)

**Purpose:** Compare `Qwen/Qwen3-VL-8B-Instruct` and `Qwen/Qwen3-VL-8B-Thinking` using the frozen **Condition A** design from the [active project roadmap](../../docs/decisions/2026-11-26_ACTIVE_vlm_first_model_selection_and_delivery_roadmap.md).

**Independent implementation.** This folder does not import `scripts/finebio_vlm_data_eval.py`, prior notebooks, or their generated manifests. It reads **original FineBio** annotation `.txt` files and the original FPV MP4s. Nothing from previous CV checkpoints is required.

**Status:** CPU unit tests and deterministic selection logic tested; **actual video extraction and Qwen GPU inference have not yet been run**. Run the visual-review and GPU preflight gates before using this as a scored evaluation. The automatic selection is a *proposal*, not yet an approved frozen benchmark.

## What each file does

| File | Role | GPU? |
| --- | --- | --- |
| `common.py` | Independent FineBio annotation reader, JSON I/O, schemas and matching utilities | No |
| `prepare.py` | Deterministic stratified case selection, training-only vocabulary, optional frame extraction | No |
| `check.py` | Validate 28-case quotas, participant coverage, label separation and frame hashes | No |
| `stage.py` | Export **inference-only** `.tar.gz` (frames + manifest + vocabulary, **no labels**) | No |
| `infer.py` | One Qwen3-VL-8B checkpoint at a time, native Qwen video input, 4-bit loading, raw outputs, timing and VRAM | **Yes** |
| `score.py` | Local/CPU-only per-case and aggregate action, temporal, procedure and runtime scoring | No |
| `tests/` | Synthetic CPU contract tests | No |

## 0. Confirm source dataset structure

The full FineBio inventory was already audited (161/30/35 train/validation/test videos, 226 annotation files). **Do not repeat all expensive historical experiments.** The only new checks are selected-case annotation suitability, verified negatives, frame integrity and timestamp consistency.

~~~text
FINEBIO_ROOT/
  videos_fpv/
    videos_fpv_train/*.mp4  (161)
    videos_fpv_valid/*.mp4  (30)
    videos_fpv_test/*.mp4   (35; never opened here)
  annotations/action_annotations/<video_id>.txt
~~~

The source is in the Columbia Drive `lab-cv/FineBio_data` directory. Use a CPU-only Colab session with that account's Drive mounted, or download the needed source videos to local disk. **Do not rename/move the source dataset.** `ffmpeg` and `ffprobe` must be installed.

## 1. Prepare on CPU, with GPU turned off

~~~bash
cd experiments/qwen3vl_selection_20261126
python -m unittest discover -s tests -v

python prepare.py \
  --dataset-root /path/to/FineBio_data \
  --output /path/to/PRIVATE/selection_20261126 \
  --extract

python check.py --package /path/to/PRIVATE/selection_20261126
~~~

Selection is seeded (`20261126`) and annotation-stratified, **not pure random**: 6 clear atomic, 6 difficult/overlapping atomic, 6 windows with no annotated atomic operations, 4 present and 2 absent target-grounding cases, and 4 multi-step cases. The greedy sampler prioritizes distinct participants/protocols but limits each recording to at most three clips to reduce source-video transfers. It excludes repeatedly diagnosed `P05_01_01` by default. Labels are never used by the inference runner.

**Must manually inspect before freezing:** (i) all six negative clips really lack a relevant observable atomic operation, (ii) the four procedural clips have discernible step transitions, (iii) target-positive grounding intervals are unambiguous, and (iv) video frame timestamps correspond to FineBio annotation times. Annotation silence is **not proof of physical inactivity**. If any candidate is unsuitable, revise selection logic or predeclared exclusions **before** evaluating either model. Do not replace cases based on model errors.

### Output format by task

**All tasks use the same RGB frame/JPEG media**, in a native video message with fixed FPS and an identical frame sequence for each model. Only the **question, output schema, and evaluation target** differ:

- **Atomic:** short ~3 s clip, model predicts all `{verb, hand, manipulated, affected}` operations; no timestamps are required in its answer. Multiple simultaneous/repeated operations are allowed.
- **Grounding:** ~8 s clip **plus specified action query**, model predicts `present/absent/uncertain` and interval(s) relative to clip start.
- **Procedure:** ~24 s clip, model predicts ordered FineBio step labels. We do **not** infer absent protocol steps from task priors.

Preprocessor defaults are 8 FPS/448 px atomic; 4 FPS/448 px temporal; 2 FPS/448 px procedure, subject to an **identical** adjustment for both models after L4 preflight. These are experimental choices, not optimal frame rates. In particular, sub-0.25-s actions may be missed even at 8 FPS.

Selection files:

~~~text
PRIVATE/selection_20261126/
  eval_manifest.jsonl        # ID, provenance, query, timestamps, frame files/hashes; NO GT
  eval_labels.jsonl          # GT only for local CPU scoring; NEVER upload to GPU
  vocabulary.json            # labels extracted from 161 TRAIN annotations only
  selection_report.json      # seed/stratum/source summary
  frames/A_001/frame_0001.jpg ...
  frames/B_001/...
  frames/C_004/...
~~~

**Avoid leakage:** These cases belong to the official 30-recording validation split. Use them to select a baseline and later for carefully labeled diagnostic comparisons. **Do not train on them.** Fine-tuning examples must come from the 161 training recordings; the 35-video test partition stays untouched.

## 2. Stage only the inference inputs

~~~bash
python stage.py --package /path/to/PRIVATE/selection_20261126 \
  --archive /path/to/stemy_qwen3vl_inference_only.tar.gz
~~~

The archive contains **no ground-truth labels and no full MP4 recordings**. Transfer this archive to persistent GCP storage outside GitHub, unpack it on the VM, and verify:

~~~bash
mkdir -p ~/stemy_eval_input
# transfer file here, then:
tar -xzf stemy_qwen3vl_inference_only.tar.gz -C ~/stemy_eval_input
python check.py --package ~/stemy_eval_input --inference-only
~~~

## 3. On the existing GCP L4 GPU: short preflight first

Install a CUDA-enabled PyTorch build compatible with the VM driver, confirm `nvidia-smi` and `torch.cuda.is_available()`, then install the other dependencies from `requirements-gpu.txt`. Record `pip freeze`, Python, CUDA, driver and Qwen checkpoint revisions. You may need extra disk space for two 8B model downloads even though only one is loaded at a time.

Qwen3's official `qwen-vl-utils` API accepts a **list of extracted frame URIs as a native video item** and provides video metadata to the processor; this runner uses that path, not a text-only or image-sequence fallback. Sources: https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/README.md and the official model cards.

~~~bash
# In the copy of this experiment folder on GCP:
python infer.py --package ~/stemy_eval_input --output ~/runs/preflight \
  --variant instruct --condition A --four-bit --case-ids A_001,C_004 --abort-on-error
python infer.py --package ~/stemy_eval_input --output ~/runs/preflight \
  --variant thinking --condition A --four-bit --case-ids A_001,C_004 --abort-on-error
~~~

**Before full inference:** inspect model outputs for correct video tensor loading, complete responses (especially Thinking), 4-bit fit, time-to-first/total generation, and both short/long input memory. If either variant cannot run the frozen frame policy, change the *shared preparation policy*, regenerate the package **before the scored run**, and save the new run configuration. No unannounced per-model input reductions.

## 4. Run Condition A only

~~~bash
python infer.py --package ~/stemy_eval_input --output ~/runs/selection \
  --variant instruct --condition A --four-bit --abort-on-error
python infer.py --package ~/stemy_eval_input --output ~/runs/selection \
  --variant thinking --condition A --four-bit --abort-on-error
~~~

Each model produces one row per case in `~/runs/selection/A/{instruct,thinking}/predictions_raw.jsonl`, plus `run_config.json`. Runs are resumable and record raw responses, parsed answer status, generated tokens, elapsed time, model revision, and peak VRAM. `--retry-errors` is explicit and preserves attempt history; scoring uses the last attempt per case. Do not silently rerun poor-quality responses.

**Condition B is not automatic.** If Condition A resolves the accuracy/cost decision, stop here. If B is warranted, use eight *predeclared* IDs and the runner enforces a 512-token limit. The current research plan favors skipping B when Instruct performs similarly or better at lower cost.

## 5. Export small outputs; score on Mac or CPU-only Colab

Download the two `predictions_raw.jsonl` files (and their `run_config.json` metadata) to the machine containing `selection_20261126`. No GPUs or model weights are needed for this analysis.

~~~bash
python score.py \
  --package /path/to/PRIVATE/selection_20261126 \
  --instruct /path/to/download/instruct/predictions_raw.jsonl \
  --thinking /path/to/download/thinking/predictions_raw.jsonl \
  --output /path/to/PRIVATE/scorecard
~~~

The CPU scorer reports hand+verb event F1, verb-only descriptive F1, object correctness on matched operations, negative false-positive windows, query-tIoU and endpoint errors, step-sequence F1/edit, parser failures, wall time and generated tokens. It also exports per-case CSV for further analysis. **The 28-case screen is small and not a final benchmark.** Model choice must consider specific errors, and final system quality requires broader held-out validation after SFT.

## Pre-GPU completion checklist

- [ ] Data paths and annotation parsing succeed without legacy scripts.
- [ ] Frozen manifest includes 18 atomic, 6 grounding, 4 procedure cases from >=3 participants.
- [ ] Manually review selected negatives, target queries, procedures, and timestamp alignment.
- [ ] Identical extracted frame files and hashes are prepared for both checkpoints.
- [ ] All CPU unit tests and `check.py` pass.
- [ ] Create the inference-only archive without ground-truth labels.
- [ ] Code is committed, model/dependency revisions recorded, and output storage exists.
- [ ] Run both model preflights on L4 before any 56-case scored job.

**Not yet established:** The complete 28 real clips have not been extracted/visually reviewed during script creation, and the CUDA/Qwen runtime path has not been executed. Do not claim model-selection results until both are done.