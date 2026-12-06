# Qwen3-VL model selection and zero-shot comparisons

**Study period:** 2026-11-26 to 2026-11-27. **Current decision:** use Qwen3-VL-8B-Instruct as the **provisional** frozen backbone for an offline full-video, evidence-linked laboratory execution-log baseline. No additional prompt-selection or GPU experiment is authorized by this index.

Read the **[concise synthesis and decision](findings/SUMMARY_AND_DECISION.md)** first. Detailed methodological reports and raw-experiment source are grouped separately.

## Experiment source directories

| Experiment | Purpose | Outcome |
|---|---|---|
| [qwen3vl_selection_20261126/](qwen3vl_selection_20261126/) | Original 25-case-per-model 8B Instruct vs Thinking screen (atomic, grounding, procedure) | Similar weak annotation agreement, much slower Thinking; exploratory screening only |
| [qwen3vl_pilot_v2_20261126/](qwen3vl_pilot_v2_20261126/) | 45-case 8B A0 direct vs B0 description-first, partial Thinking A0, historical C0 | Schema, repetition, omissions, and annotation limitations identified; no demonstrated Thinking advantage |
| [qwen3vl_4b_20261127/](qwen3vl_4b_20261127/) | Targeted 4B Instruct A0 10-case run and B0 1-case smoke | Almost entirely empty but schema-valid outputs; pause 4B under these exact zero-shot settings |

## Centralized findings

- [Cross-run summary and research decision](findings/SUMMARY_AND_DECISION.md)
- [Initial 8B selection screen (retrospective extracted findings)](findings/qwen3vl_selection_20261126/2026-11-26_INITIAL_SELECTION_FINDINGS.md)
- [Expanded 8B pilot (relocated original report)](findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md)
- [4B A0/B0 diagnostic (relocated original report)](findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md)

The initial selection findings file is a new digest grounded in its historical README; the other two are migrated, version-preserving source reports with updated relative links. Other experiment documentation stays inside the relevant source directory.

## Data integrity and interpretation

- All three experiments use selected **FineBio validation** footage, with different clips/tasks/denominators. Do not pool their F1 or treat results as three independent matched trials.
- The 4B-versus-8B **paired comparison is restricted to the ten cases reused from the expanded 45-case pool**, with compatible A0/B0 prompts and source-frame manifests. The original 25-case selection experiment is a different design.
- FineBio is not exhaustive observed-video truth; JSON validity is separate from semantic correctness. No zero-shot results here establish end-to-end event localization or procedural reconstruction from untrimmed footage.
- Original raw outputs, model revisions, manifests, archived references, and input frames remain private outside this GitHub tree. Moving source directories does **not** move old VM output paths or rewrite immutable run histories.
- No model runs or training were launched by this repository reorganization.

For current project direction, see the [offline-first, streaming-compatible architecture decision](../../docs/archive/historical_decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md).
