# Lab-CV v2.10 Qwen training and baseline runner, preparation pass 1

**Current implementation update (2026-11-29):** All 500 M1 slots and 74 validation inspection slots materialized; boundary-corrected drafts preserved. Review/release framework, window and specialist recovery metrics, paired comparison, recording aggregation and sampled-media export are implemented and CPU-tested. Dense DETR/BoT-SORT integration verified on two actual M1 examples (P02_01_02); full dense integration, visual review, processor audit, P0 and releases remain pending. See the [host preparation guide](HOST_PREP.md), [readiness guide](READINESS.md) and [latest inspection artifacts](https://drive.google.com/file/d/1Acxl9uK9CWG-tqkfXX5LDxugZNV50Y7r/view?usp=drivesdk).


**Status:** implementation and CPU regression testing complete for the modules below; actual Qwen processor, GPU quantization, optimizer, and adapter restore remain P0 integration gates. No GPU work or model downloads occurred in this pass. Preserve the previous 49-example dataset and original CV caches. This is a new standalone runner directory, not an overwrite of earlier artifacts.

## Archived preparation inputs

[Generated artifacts backup (Columbia Drive)](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm) contains the original pilot and earlier runner snapshots. Extract the original nested archives without changing their contents or directory names. The active project and implementation version is v2.10; earlier v3 filenames are historical only. See [data staging](../docs/DATA_AND_EXECUTION.md).

## Contents

- `preflight_host.py`, `HOST_PREP.md`, `p0_host_proposal.json`: host cache/media checks, rematerialization comparison, provisional mechanical P0 selection and execution handoff.
- `prepare_review_media.py`, `aggregate_recording.py`, `evaluate_specialist.py`, `compare_paired.py`: review export and evaluation extensions; see `READINESS.md`.

- `modeling.py`: shared frozen NF4 decoder / BF16 vision loader, adapter attachment, strict module and precision audit, selective assistant-position loss.
- `train.py`, `train_config.json`: P0 disposable feasibility, T0 sanity training, M1 training with token-weighted gradient accumulation, optimizer and scheduler, logging, resumable epoch-boundary checkpoints.
- `infer.py`: matched B1/B2/T0/M1 generation, immutable model revision, raw responses and termination/memory/latency metadata.
- `plan_validation.py`, `validation_plan_74.json`: reproducible 74-slot validation sampling plan on official metadata, 24 fixed 16-second joint reconstruction windows, 50 focused/procedural slots materialized in the 74-example inspection draft (two unapproved A replacements). Not a released dataset.
- `p0_inspection_ids.json`: seven existing P02_01_02 examples, all six task families, including atomic and joint reconstruction and full-recording procedural reasoning. Only a mechanical probe on one recording; not evidence of generalization or all task/sequence variants fitting.
- `evaluate.py`: prior evaluation engine with optional explicit example-ID subset; original metrics preserved.
- `test_runner.py`: seven new CPU tests; `test_next.py`: nine prior regression tests. `reports/` contains actual logs.
- `data.py`, `build.py`, `render_examples.py`, `probe_processor.py`, `config.json`, `schemas/`: prior interface code unchanged. `previous_README.md`: previous contracts, limitations and CPU test instructions.

## Model and optimization contract

One Qwen3-VL-4B-Instruct model; exact immutable 40-hex Hugging Face revision required for all runs. For M1 and matching B1/B2, decoder projections are 4-bit NF4/double quantized with BF16 compute; vision/mergers stay BF16, frozen. The runner checks that exactly 252 decoder projections (36 layers × seven projection types) are quantized and that adapter parameters are decoder-only FP32. Embeddings, output head, norms, visual modules and original decoder weights are frozen. If installed quantizer behavior violates these assumptions, fail before training rather than silently adapt different modules. We manually freeze the base and enable non-reentrant gradient checkpointing rather than use `prepare_model_for_kbit_training`, which may cast frozen nonquantized vision weights to FP32.

The selective-logit implementation follows the pinned upstream Qwen3-VL model API, which accepts a tensor of positions in `logits_to_keep` (https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py). For each supervised token at index j, use logits at j-1. Sum CE in FP32 over those positions, backward per microbatch, then divide accumulated gradients by the total supervised token count before clipping and optimizer step. This is exactly token-averaged causal SFT, including response termination, not an auxiliary objective. Avoid computing vocabulary logits for masked prefix tokens. This saves logit memory, not all long-context activation memory. CPU toy-model loss and gradient parity tested; actual Qwen kernel behavior is not verified yet.

Rank 16, alpha 32, LoRA dropout .05, no bias; paged AdamW8bit, LR 1e-4, weight decay .01, beta .9/.999, max norm 1, cosine decay and 5% warmup for T0/M1, physical batch 1, accumulation 8. P0 uses single-example updates with no warmup for mechanical checks; not a meaningful learning experiment. SDPA default is a compatibility choice, not a claim of memory-efficient kernel dispatch. Optional `flash_attention_2` must be installed/tested separately; do not silently switch precision or reduce visual detail. Single GPU only; choose larger hardware if required. Configurable cap 32768 tokens, never truncate.

T0 defaults to 50 optimizer updates on 32–64 released examples, repeated deterministic shuffled epochs. M1 is 500 released examples, allocation A50/B75/C75/D75/E150/F75, 3 epochs, 189 updates with final partial accumulation group flushed each epoch. T0 and M1 start from fresh adapters unless resuming the same run. M1 checkpoint selection is external: run the fixed small validation subset against each epoch checkpoint and select using agreed metrics, not just loss. No automatic selection/early stopping. Per-microbatch loss and sequence stats, per-update gradient norms/LR, memory and timing are logged; stage report records completed updates. Checkpoints contain adapter, processor, local optimizer/scheduler/RNG state, exact input/config/code hashes. Resume only from a locally trusted checkpoint with identical manifest into a new output directory. Do not use foreign pickle files. Epoch boundary resume only (plus final T0 partial epoch); no mid-update recovery. Reproducibility across GPU/kernel changes is not guaranteed.

P0 supports an explicit `--allow-unreleased-probe` flag to test actual tensor processing, backward, nonzero gradient, weight update and temporary adapter reload on inspection examples. Such a probe is not SFT release, not training results, and retains no adapter checkpoint. The reload test compares deterministic last supervised predecessor logits on the same loaded base; not full generation parity nor a proof of full resume correctness. T0/M1 always require released examples and complete relevant evidence, and D requires human-verified supervision. Never flip readiness flags merely to bypass a gate.

## Environment and execution (pending explicit GPU execution)

For new datasets, first follow the [readiness guide](READINESS.md), including immutable review, processor audit and release receipt. Earlier commands below are the historical inspection workflow; primary validation and normal training now enforce a release receipt.

Create a **new** Qwen environment separate from all CV environments. Python 3.10/3.11. Proposed core versions: torch 2.8.0 / torchvision 0.23.0 CUDA 12.6 wheel pair; Transformers 4.57.3, PEFT 0.18.0, bitsandbytes 0.48.2, Accelerate 1.11.0. These are candidate pins, not an installed and validated dependency lock. Check driver compatibility on chosen GPU; actual resolved package versions recorded by model audit. FFmpeg/ffprobe required. No install was executed in this pass.

```bash
python3 -m venv ~/labcv-work/env_qwen_v2_10
source ~/labcv-work/env_qwen_v2_10/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-gpu.txt
python -m pip check
```

Set `DATASET` to prior `pilot_final` folder or a new released dataset, `VOCAB` to original finebio_vocabulary_v1.json, `VIDEO_DIR`/`IMAGE_DIR` to directories with exact MP4/JPEG basenames (not the parent containing split folders). Set `QWEN_REV` to the verified immutable commit. For repeated tests use local cache (`--local-files-only` after staging). Pin and record it before generating any baselines. First run the CPU processor probe in this environment (downloads processor/tokenizer only if absent):

```bash
python probe_processor.py --dataset "$DATASET" --vocab "$VOCAB" \
  --video-dir "$VIDEO_DIR" --image-dir "$IMAGE_DIR" --revision "$QWEN_REV" \
  --examples P02_01_02_A_image P02_01_02_B_focused P02_01_02_E_joint \
  --out processor_probe.json
```

Once actual processor verified and GPU allocation authorized, a disposable P0 check is possible using existing seven examples (including pending supervision, not SFT-ready). Ensure all seven media references available and allow-unreleased flag is used only for P0. This example is for preparation, do not run alongside ongoing DETR without verifying resources.

```bash
python train.py --stage P0 --dataset "$DATASET" --vocab "$VOCAB" \
  --video-dir "$VIDEO_DIR" --image-dir "$IMAGE_DIR" --revision "$QWEN_REV" \
  --ids p0_inspection_ids.json --allow-unreleased-probe --out runs/p0_inspection
```

After completed dense cache integration and release, select a more diverse 6–12-example P0 covering long/extended local windows, global and all task families. Run without the inspection override. T0/M1 use `--stage T0` or `--stage M1`, and `--ids` pointing to JSON array of released example IDs, unique, train split only. The fixed M1 plan is materialized but not released; T0 selection must use reviewed and released examples. For resume, pass `--resume runs/m1/checkpoint-00063` and a new `--out` directory with identical original run configuration. Do not reuse T0 adapter for M1.

## Baselines and scoring

For released validation dataset (not the 74-slot sampling plan):

```bash
python infer.py --condition B1 --dataset "$VALID_DATASET" --vocab "$VOCAB" \
  --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --revision "$QWEN_REV" --out runs/B1
python infer.py --condition B2 --dataset "$VALID_DATASET" --vocab "$VOCAB" \
  --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --revision "$QWEN_REV" --out runs/B2
python infer.py --condition M1 --dataset "$VALID_DATASET" --vocab "$VOCAB" \
  --video-dir "$VALID_VIDEO_DIR" --image-dir "$VALID_IMAGE_DIR" \
  --revision "$QWEN_REV" --adapter runs/m1/checkpoint-00189 --out runs/M1
python evaluate.py --dataset "$VALID_DATASET" --split valid \
  --predictions runs/M1/responses.jsonl --out runs/M1/metrics.json
```

For T0 sanity generation use `--condition T0 --split train --ids <T0 ids> --adapter <T0 checkpoint>`. For any subset pass same ID list to infer and evaluate (otherwise missing outputs on full split are scored as missing). B1 strips all auxiliary CV/protocol but preserves the query itself. D needs the single candidate named in question; B1 D is video + queried candidate, not literally video only. Report D separately; without that exception verification query is undefined. B2/M1 enforce full relevant source availability by default; `--allow-incomplete-inspection` marks diagnostic incomplete-input runs, not primary results. Image tasks may legitimately omit temporal evidence when alignment unresolved. No deliberately missing modality training.

Greedy decoding, same model revision/quantization/processor/sampled frames, same max-new-token allowance across B1/B2/M1. Proposed cap 8192 generation tokens, 32768 total incl. reserved output; overly long inputs fail rather than truncating silently. This is provisional until output length and P0 memory measurements; long input may need a higher shared total budget on larger GPU. Raw output text (no cleanup other than stripping final expected EOS), generation-limit status, token counts, timings and memory saved. Fail fast on runtime errors, preserve partial output directory. No automatic inference resume; rerun in new directory. `evaluate.py` measures strict structural validity and semantic reference agreement separately; invalid/missing outputs counted as missed. B0 is previous filtered-candidate projection, not raw native benchmark; no new accuracy conclusions.

## Validation sampling plan

`validation_plan_74.json` is generated from official validation IDs/durations in `annotations_verb.json`, seed 42. Contains 10 slots each A/B/C/D/F and 24 E windows, 23 recordings, all five validation participants and seven protocols. The E windows are nonoverlapping 16-second grid windows selected with protocol stratification (4 each protocol 1–3, 3 each 4–7), independently of labels/specialist quality. A/B/C/D/F are allocated source recordings but not final queries, visual records or targets. Actual annotated image availability, candidate eligibility and media/CV coverage must be checked; record any required substitutions before model evaluation. Challenge set not selected yet. A valid reviewed D target must be created, not simply inferred from unmatched predictions. No test labels queried/scored. The existing builder is train-only; do not relabel train outputs to validation. A separate adapter/generalization of builder plus validation source staging is next. Freeze final manifest and review targets before B1/B2/M1 comparisons. `python plan_validation.py --metadata <annotations_verb.json> --out <new_path>` regenerates sampling plan.

## Tests and outstanding gates

Actual CPU tests: 7/7 new tests and 9/9 existing regressions passed. New tests: selective CE vs full masked CE including gradients; global token-weighted gradient; M1/T0 schedule and checkpoint boundaries; P0/M1 eligibility; B1 evidence projection on actual 49 pilot examples; validation-plan determinism/split/counts; evaluator explicit subset. Previous tests include exact-frame source decode, oracle outputs and schema parsing. CPU toy-model tests do not exercise Qwen or bitsandbytes. Actual model GPU loading, quantization exclusion checks, gradient checkpointing, paged optimizer, checkpoint save/reload/resume, actual processor metadata and token budgets still untested. No real training metrics exist.

Outstanding: full dense-cache integration, final evidence review and dataset release; actual processor/P0 checks; authorized frozen B1/B2 and B0 comparisons, T0 and M1; human-reviewed and full-recording evaluation. See the [current host preparation guide](HOST_PREP.md). No released examples or actual training metrics exist.
