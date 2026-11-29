# Lab-CV v2.10: Qwen input adapter and evaluation (rev 1)

Independent extension of `labcv_dataset_v3_pilot_rev1.zip` and the agreed 2026-11-29 v2.10 plan. The nested archive filename is historical, not an active version. Source artifacts are read-only. No model weights downloaded, no new model inference/training or GPU allocation. Not a training dataset release.

## Files

- `data.py`: dataset joins, exact frame decoding, Qwen3-VL native video collation, response-only label mask, token/visual grid checks, SFT readiness guard.
- `probe_processor.py`: CPU-only actual Hugging Face processor/tokenizer probe. Requires immutable model commit and Transformers 4.57.3. Does not load model weights, optimize or mark records ready.
- `evaluate.py`: window-level scorer accepting raw response JSONL or projecting cached prompt-visible specialists (B0 diagnostic). Strict JSON parsing, schema and interval/reference checks, hierarchical action F1 and tIoU, object class/box F1, relationship metrics, temporal grounding, step segments/edit/annotated-time accuracy, verification classification where reviewed, boundary/concurrency/order diagnostics, per-family and per-example output.
- `test_next.py`: 9 CPU regression tests, including real MP4/image decoding, oracle and missing-prediction evaluation, exact maximum-cardinality matching and assistant-mask tensor construction.
- `reports/`: actual test log, environment, oracle fixture results and B0 candidate diagnostic on previous 49-example train inspection dataset.
- `build.py`, `render_examples.py`, `config.json`, `schemas/`: exact copies of previous builder/interface dependencies; do not replace the prior pilot dataset with this directory.

## Usage (CPU tests)

Unpack this package and the previous pilot archive. Python 3.10+; FFmpeg/ffprobe on PATH. Install requirements-cpu and a compatible PyTorch/torchvision pair in an isolated environment. Previous run used CPU Torch 2.10.0, torchvision 0.25.0, Python 3.13.5 (see actual environment report); these are local test facts, not a prescribed VM training environment.

```bash
export LABCV_PILOT=/path/to/labcv_dataset_v3_pilot/pilot_final
export LABCV_SOURCE=/path/to/original_media_and_vocabulary
python test_next.py
```

Tests assume original local P02_01_02.mp4 and P02_01_02_000402.jpg, plus finebio_vocabulary_v1.json. The source MP4 hash in the prior source manifest is checked. Other original source files are not duplicated. The test suite exercises the actual mask helper, NOT the installed Hugging Face processor or model.

## Actual processor probe (pending)

Use a separate environment, not the running DETR/tracker environments. Install a compatible Torch/torchvision pair, then `pip install -r requirements-processor.txt`. Obtain an immutable Hugging Face commit for the same Qwen3-VL-4B-Instruct model intended for B1/B2/M1. Set `QWEN_REV` to that commit. Do not use `main` or silently mix checkpoint revisions. CPU probe downloads processor/tokenizer assets only if not cached; use `--local-files-only` if already staged. No GPU needed.

```bash
python probe_processor.py \
  --dataset "$LABCV_PILOT" \
  --vocab "$LABCV_SOURCE/finebio_vocabulary_v1.json" \
  --video-dir "$LABCV_SOURCE" --image-dir "$LABCV_SOURCE" \
  --revision "$QWEN_REV" \
  --examples P02_01_02_A_image P02_01_02_B_focused P02_01_02_E_joint \
  --out /tmp/labcv_processor_probe.json
```

Processor design is based on **version 4.57.3** implementation, not on assumptions about the latest library:
- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py
- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/video_processing_utils.py

Frame plans are decoded from original MP4 with exact source indices. Packet PTS correspondence, CFR and nearest-frame selection verified; actual FFmpeg output PTS checked. This is a strict FineBio CFR reader, not a general variable-frame-rate video implementation. The decoder uses full frames resized once with bicubic interpolation (PIL for JPEG, FFmpeg for MP4); no preview JPEGs are reused as video input. `do_sample_frames=False` and `do_resize=False` prevent silent shrinking or resampling. Grid and expanded token count must agree with the requested dimensions. Odd frame counts explicitly repeat the final frame once, with provenance. Native timestamp tags are pair-averaged, rounded relative to the first sampled frame. The exact clip offset and timestamps are given in text and checked against the native tags. Metadata frames_indices describes native source indices relative to that first frame, not the number of samples. Processor output must match this contract; otherwise stop, inspect, and fix before training. Reading a full video from the start per example is intentionally conservative and not throughput-optimized; cache verified decoded frames or seek with exact PTS checks before large-scale training.

The collator processes the generation prompt once, appends independently tokenized target JSON and `<|im_end|>`, and masks all prefix tokens with -100. This deliberately preserves the inference prefix; the trailing template newline is not supervised. It checks the template boundary, round-trip target text, no embedded special tokens and EOS. Concatenated tokenization can differ from encoding the full template in one call at a token boundary; this explicit continuation policy is intentional. Actual Qwen template/processor API behavior still requires the probe. Physical batch size one; no padding or packing. The 32,768 token cap fails rather than truncates. `mode='train'` refuses unreleased examples or review-required supervision. `inspect` allows constructing labels for CPU inspection but does not authorize their use for SFT. `inference` returns only model inputs; dataset currently still reads references for task bookkeeping. No optimizer/training runner yet. P0 will verify actual gradient flow and global token normalization over accumulation.

## Evaluation

```bash
python evaluate.py --dataset "$LABCV_PILOT" --split train --mode b0 \
  --out /tmp/labcv_b0_diagnostic.json
python evaluate.py --dataset /path/to/validation_dataset --split valid \
  --predictions /path/to/raw_responses.jsonl --out /tmp/labcv_eval.json
```

One JSONL row per example: `{"example_id":"...","raw_response":"{\"actions\":[...]}"}`. No repair, no fenced-code stripping, no partial schema recovery. Invalid/missing responses are counted as empty for requested-component recall and explicitly flagged; precision may be undefined for no predictions. Strict schema validation is separate from semantic metrics. This strict policy is conservative; optional predetermined semantic-recovery comparison remains to implement. Reference labels are used only during scoring. B0 only projects available filtered candidate components, no hand labels from ActionFormer. It is not equivalent to full raw native AP/mAP and is not a final B0 benchmark. Sparse scene prompt budget is capped at 16 boxes; low recall is expected. B0 must ultimately be evaluated with the native raw output baseline too. Do not interpret unmatched predictions as hallucinations.

Event assignment maximizes number of eligible one-to-one pairs first, then summed IoU. Match separately per semantic level and threshold; these are hierarchical criteria, not one weighted partial-credit metric. Boundary errors are conditional on matching; truncated reference endpoints excluded. For focused grounding, recall/F1 at 0.3/0.5/0.7 plus errors on positive-overlap matches. IoU=0 missed intervals do not enter conditional mean, so interpret alongside recall. Grounded relationships use class/IoU box matching at the annotated image instant, not persistent identity accuracy. Step duration-weighted accuracy is on reference-labeled time only; conflicting overlapping predictions are incorrect. Edit is on time-ordered step labels with touching identical labels collapsed; background and full-recording benchmark handling still need the published FineBio scorer. Window aggregates may repeat source events across tasks/windows; report by family. No final recording merger or participant bootstrap yet. D verification scoring only on human_verified targets; unmatched/missing classes explicitly distinguished. Correction success/error introduction, instance associations, action-step link accuracy, free-text claim-level review and recording-level metrics remain pending. No held-out test access enabled.

### CPU results

9/9 tests passed. Original 49 training-pilot references passed output constraints; oracle fixture achieved F1=1 wherever defined, verifying basic scoring consistency rather than model performance. Seven provisional D assessments excluded. Exact raw RGB decode: A one image, B 31 distinct frames (+1 explicit repeat), E 64 distinct frames. Real Qwen processor not installed in analysis runtime, so processed token counts and actual template integration remain unverified. For the two video examples, expected visual tokens are 6,912 and 13,824; image expected 1,200. These are grid estimates, not measured token counts.

The B0 diagnostic uses actual cached prompt candidates: 14 E windows, 255 reference actions, 557 predicted fused operations, 202 matches (no hand) at tIoU 0.5; F1 49.75%, recall 79.22%. Step segment F1@0.5 98.41% (93/95 reference segments, 94 predicted across 14 E/F examples). DETR object-box F1@0.5 62.54% (111/243 matched; 112 selected boxes across 7 A images). These are exploratory **train** window results under prompt selection and are NOT unseen-data accuracy estimates; no conclusions about improved Qwen performance can be drawn.

## Outstanding gates

1. Verify actual dense cache receipts and rebuild pilot, resolve media hashes for remaining recordings.
2. Run actual CPU processor probe; then P0 GPU backward/gradient/optimizer/restore check. Full long-context memory and throughput not established.
3. Human review and defensible verification targets; freeze release criteria; scalable 500-example allocation.
4. Validation loader and fixed 74-example manifest, raw specialist baseline, frozen Qwen inference runner, human claim review rubric, paired recording-level stats/aggregation and full evaluation extensions above.
5. Implement training runner, pinned model/PEFT/bitsandbytes environment and global token-normalized accumulation. No M1 authorized or executed here.
