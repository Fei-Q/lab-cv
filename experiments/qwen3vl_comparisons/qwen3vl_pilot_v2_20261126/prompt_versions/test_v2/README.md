# Frozen zero-shot A0/B0 pilot (test_v2, 2026-11-27)

This is the current pilot contract. **C0 is explicitly excluded from the pilot**, although its historical prompts, tests and raw predictions remain archived. The root `prompts/` directory and `prompt_versions/test_v1/` are not changed.

## Primary scientific comparison

Run the **same 45 FineBio validation clips** under each pair of:
- Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking (frozen checkpoint revisions);
- A0: direct video-to-atomic operation extraction, V3 prompt;
- B0: hand-state / chronological observations followed by atomic extraction, frozen selected prompt.

There are four model × prompt conditions, **no C0**. The task measures zero-shot video interpretation under this input/prompt/output configuration, not the intrinsic ceiling of either backbone. Keep all raw outputs, including schema-invalid outputs and hallucinated operations, for analysis.

## Prompt freeze

The exact composed prompt is `prompts/common_contract.txt` (stripped) + two newlines + the condition file (stripped), as implemented by `scripts/pilot_common.py`.

- A0 V3: `2da58b39bd9700e9f8e9ac7e175a28c481c340e9ea237a63c435905f617560bb` (SHA256 of composed prompt).
- B0 hand-state: `5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1`.
- No C0 prompt exists in this version.

Do not add timestamped A0 operations or make further prompt adjustments during this pilot. Timestamped operations constitute a subsequent temporal-grounding experiment with a different output contract.

## Fixed experimental conditions

- 45 preselected validation clips, each 3 seconds, 24 sampled frames at 8 FPS (448px staged source).
- NF4 4-bit quantization, greedy decoding (`do_sample=False`), seed 20261126, 4,096 maximum new tokens, single GPU.
- Same prompt, frame sample, resolution, schema and token ceiling for both model variants. The Thinking model may devote part of its budget to reasoning; track truncation and tokens explicitly rather than treating the 4,096 limit as equivalent effective answer budget.
- Instruct model revision: `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- Thinking model: the requested HF revision is resolved to a commit SHA before a full run. Pin this revision in subsequent calls with `REV=<resolved SHA>` to avoid moving-target comparisons.

`scripts/infer_ab_v2.py` preserves the complete raw model output. For Thinking, it separately parses the section following the closing `</think>` marker into `final_answer_text` while retaining the full response in `raw_output` and `decoded_clean`. It does not silently repair malformed JSON.

## Commands on Vast.ai

```bash
cd /workspace/lab-cv
git pull --ff-only
cd experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126

# Zero GPU calls: view frozen prompt hashes
bash scripts/run_prompt_test_v2.sh

# Small smoke test first, especially for Thinking (GPU inference)
MODEL_VARIANT=Thinking RUN_CONDITIONS=A0 CASE_IDS=VC_003,VC_053 bash scripts/run_prompt_test_v2.sh

# Preview full-run commands without starting inference
bash scripts/run_pilot_ab_v2.sh

# Explicit full pilot runs, one model and condition at a time
RUN_FULL=YES MODEL_VARIANT=Instruct CONDITION=B0 bash scripts/run_pilot_ab_v2.sh
RUN_FULL=YES MODEL_VARIANT=Thinking CONDITION=A0 bash scripts/run_pilot_ab_v2.sh
RUN_FULL=YES MODEL_VARIANT=Thinking CONDITION=B0 bash scripts/run_pilot_ab_v2.sh
```

Each full invocation checks the staged 45-case input, runs a CPU-only dry run, pins the model revision, snapshots the exact prompts and resumes within a deterministic output directory if interrupted. Full runs require `RUN_FULL=YES`, `MODEL_VARIANT` and `CONDITION`; the launcher never runs C0.

### Existing Instruct A0 result

The completed 45-case A0 Instruct run (44/45 schema-valid, one invalid record retained) is located at:

`/workspace/pilot_v2/pilot_v3fix_20261127/runs/full_A0`

It uses the same A0 prompt SHA256 and Instruct model revision. The launcher verifies that this result matches the current staged input manifest, model SHA, quantization and generation settings before reusing it. Do **not** rerun it by default or reinterpret an invalid record as missing output. If the VM directory is missing, use the archived raw output ZIP from the previous run and verify its provenance.

## Evaluation and limitations

- Retain official FineBio annotation agreement, schema compliance, semantic/visual correctness review, per-case omissions, and inference costs as separate metrics.
- Run `scripts/score.py` for each condition on a CPU computer with private references. `scripts/compare_conditions.py` already supports two input reports; provide only A0/B0, not archived C0.
- Never send private labels/references to the inference VM. Unannotated events are not necessarily absent; annotated events can be visually ambiguous or outside the sampled window.
- These 45 cases are coverage-enriched and correlated within recordings and participants, not a prevalence-random independent test set. Keep original train/validation/test splits. This pilot is exploratory.
- Preserve all earlier C0 results as a separate investigation of zero-shot graph-generation reliability. Dropping C0 from this pilot is not evidence that temporal action graphs are unsuitable for the broader project.
