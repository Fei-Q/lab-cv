# Genuine one-shot A1/B1 package and runner (TR_010, draft v1)

**Status:** Prepared for user review and CPU preflight; no GPU run has been executed. The demonstration JSON remains **human-review pending**, particularly the annotated pipette-tip `insert` operation. Do not interpret this package as adjudicated visual ground truth.

## Scientific purpose

Compare previously frozen zero-shot A0 and B0 prompts against *genuine multimodal one-shot* A1 and B1 on identical FineBio validation cases. A1 retains A0 V3 prompt, B1 retains B0 hand-state prompt. One training demonstration video, `TR_010`, is supplied in its own user turn, followed by the corresponding example JSON in an assistant turn. The held-out 3-second validation video appears in a subsequent user turn.

C0/C1 are excluded from the initial pilot. No model fine-tuning, label leaks, or textual-only pseudo-examples are involved.

## Download and staging

Download **`finebio_one_shot_TR010_v1.zip`** from the chat attachment. Upload it to the Vast.ai instance as `/workspace/finebio_one_shot_TR010_v1.zip`.

```bash
mkdir -p /workspace/pilot_v2
unzip -o /workspace/finebio_one_shot_TR010_v1.zip -d /workspace/pilot_v2
```

**Exact directory required by `scripts/infer_one_shot_v1.py`:**

```
/workspace/pilot_v2/one_shot_demo_v1/
    demo_manifest.json
    frames/TR_010/frame_0000.jpg ... frame_0023.jpg
    answers/A1_TR_010.json
    answers/B1_TR_010.json
    preview/TR_010_8fps_448px.mp4
    review/
        TR_010_24frames.jpg
        TR_003_24frames.jpg
        AUDIT_AND_INTEGRATION_NOTES.md
    README.md
```

The inference script reads only `demo_manifest.json`, the **24 JPEG frames**, and the two answer JSONs (for consistency checking). The preview and review materials are informational; the preview MP4 is not substituted for the 24 frozen frames. Every consumed file is checked against its manifest SHA256, and both answers are checked against A0/B0 schemas. Demo is train split `P02_04_01`, clip `[0.930, 3.930)` sec, 8 FPS, 448 px high. Validation clips remain in `/workspace/pilot_v2/frames/`.

## Commands

```bash
cd /workspace/lab-cv
git pull --ff-only
cd experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126

# Verify all demo/validation files, hashes, JSON, and planned inference inputs. NO GPU.
bash scripts/run_one_shot_v1.sh

# Small, explicitly requested GPU smoke test, two clips (A1)
ACTION=smoke CONDITION=A1 bash scripts/run_one_shot_v1.sh

# Equivalent B1 smoke test
ACTION=smoke CONDITION=B1 bash scripts/run_one_shot_v1.sh

# Only after human approval of the demo JSON, explicit full 45-case inference:
ACTION=full RUN_FULL=YES DEMO_APPROVED=YES CONDITION=A1 bash scripts/run_one_shot_v1.sh
ACTION=full RUN_FULL=YES DEMO_APPROVED=YES CONDITION=B1 bash scripts/run_one_shot_v1.sh
```

These commands use the pinned Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NF4 quantization, greedy decoding, 4096 max new tokens, frozen shared contract and A0/B0 prompts. For an intentional Thinking run later, set `MODEL_VARIANT=Thinking` and `REV=<immutable SHA>` separately.

The runner writes raw predictions, model metadata, exact prompt/answer snapshots and schema validation results under `/workspace/pilot_v2/one_shot_v1/runs`, in directories separated by model, condition, prompt hash, demo hash and case selection. Existing zero-shot results are never reused or overwritten by this runner.

## Scoring separately from GPU inference

The new `scripts/score_one_shot_v1.py` adapts A1/B1 records to the unchanged A0/B0 schema validator for comparison. It retains A1/B1 labels in the resulting reports, allowing `scripts/compare_conditions.py` to compare A0/A1 and B0/B1. Original reference annotations stay on a CPU environment, **not** on the Vast.ai input machine.

## Uncertainties and interpretation

- The pipette-tip engagement is small in the sampled video. The `insert` operation follows the original FineBio annotation with supporting motion; human verification remains necessary before final demo approval.
- Observation timestamps in B1 are approximate visual estimates rather than precise benchmark reference boundaries.
- This single demonstration is selected for its multi-hand interaction and clarity. It does not cover all ten verbs, object classes, or procedural events.
- Differences between one-shot and zero-shot include added example frames and additional input context tokens, not merely the existence of a textual example.
- Do not revise the demonstration based on validation model failures; archive any corrections and update hashes/version IDs explicitly.
