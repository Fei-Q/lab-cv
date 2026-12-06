# Qwen3-VL-4B-Instruct: paired A0/B0 zero-shot diagnostic (2026-11-27)

> **Centralized findings:** [4B A0/B0 evaluation and decision](../findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md) and [cross-run summary](../findings/SUMMARY_AND_DECISION.md).

**Decision: pilot closed.** The full ten-case A0 run and one-case B0 smoke were executed on a Vast.ai GPU. Both returned almost entirely empty, although structurally valid JSON. No additional 4B screening is planned. Qwen3-VL-8B-Instruct is the **provisional** next offline-pipeline backbone, not a scientifically proven universally better model.

## Read this first

**[Findings, evaluation, methodological caveats, and decision](../findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md)**

This report summarizes exact terminal-observed 4B metrics and separately audits the matching ten cases from archived 8B A0/B0 raw outputs, while distinguishing actual semantic evaluation from output-format compliance.

## Experiment folders

| Source | Status | What it contains |
|---|---|---|
| [a0/](a0) | **Completed:** one-case smoke + ten-case A0 | Frozen selected-case manifest; original direct-extraction prompt integration; runner, CPU evaluator, tests and condition README |
| [b0/](b0) | **Partially executed:** one-case B0 smoke only | Original description-first B0 prompt integration; runner, expanded observation/evidence evaluator, tests and condition README |
| [Centralized 4B findings](../findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md) | Reported | Evaluation, limitations, and the decision to pause 4B screening |

Both scripts reuse the unchanged inference engine and frozen prompts from [the 8B pilot](../qwen3vl_pilot_v2_20261126/README.md), rather than introducing new extraction logic or changing source video inputs.

## Frozen identification

- Model: Qwen/Qwen3-VL-4B-Instruct, pinned by the runtime to a revision beginning **ebb281ec70b0**.
- Selected cases: **VC_003, VC_006, VC_013, VC_036, VC_053, VC_067, VC_070, VC_086, VC_097, VC_124**.
- Source: 3-second FineBio validation clips, 24 JPEG frames/case at 8 FPS, 448-pixel source height; same source-manifest hash as the 8B frozen A0/B0 comparisons.
- Input manifest SHA256: **a1d3bfad4a3aecff1bab8b0f7bf2299f6b4fe9afa956c856c0347b66110bded6**.
- A0 prompt SHA256: **2da58b39bd9700e9f8e9ac7e175a28c481c340e9ea237a63c435905f617560bb**.
- B0 prompt SHA256: **5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1**.
- Generation: greedy, 4096 max output tokens, NF4 4-bit; targeted validation selection, not a prevalence-random or untouched test set.

## Result snapshot

| Measurement | A0 (10 cases) | B0 (one smoke, VC_003) |
|---|---:|---:|
| Executed cases | 10 | 1 |
| Schema-valid cases | 10 | 1 |
| Valid atomic operations | 0 | 0 |
| Other visible actions | 1 | 0 |
| Chronological observations | Not an output field | 0 |
| Empty responses | 9 | 1 |
| Generated tokens | 229 | 20 |

**Interpretation:** Zero-shot 4B is not currently useful for extracting the required fine laboratory operations under these frozen conditions. This does not disqualify 4B under other prompting, BF16, or training; those hypotheses were not tested. Do not use the tiny generation-time numbers as a matched-quality throughput comparison.

## After source relocation

Only **GitHub source paths** changed. Prior raw VM outputs under /workspace/pilot_v2/qwen3vl_4b_a0_20261127/ and /workspace/pilot_v2/qwen3vl_4b_b0_20261127/ remain historical, immutable run identifiers. Preserve the separately exported private run archive; it is not part of this public repository.

To check the relocated scripts on a machine with the repository and dependencies:

    cd /workspace/lab-cv
    git pull --ff-only
    python -m unittest discover -s experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/tests -v
    python -m unittest discover -s experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/tests -v

The original input/manifest must be available for further --action plan checks. **Do not launch a new GPU run merely to verify the repository reorganization.** The report records why this pilot was stopped and what would warrant reopening it.

## Broader project

The next task, subject to separate agreement and authorization, is a working **offline continuous-laboratory-video to source-linked event/step execution log** pipeline using a provisional 8B backbone. See the [active architectural research plan](../../../docs/archive/historical_decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md). Streaming and AR remain longer-term objectives, not required components of this negative pilot.
