# Summary of Qwen3-VL model comparisons and selection

**Updated:** 2026-11-27. **Purpose:** Concise synthesis of exploratory model and prompt screens and the resulting practical decision. This is not a new experiment or an independent video-grounded accuracy evaluation.

## What we ran

| Study | Model / configuration | Completed | Principal finding |
|---|---|---|---|
| [Initial selection](qwen3vl_selection_20261126/2026-11-26_INITIAL_SELECTION_FINDINGS.md) | 8B Instruct vs 8B Thinking; 3 atomic, 1 grounding, 1 procedural clip from each of five recordings | 25 cases/model; 15 atomic/model | Initial atomic hand+verb F1 ~26.1% Instruct vs ~27.3% Thinking; Thinking ~6× slower. Small selected data did **not** establish a meaningful quality advantage |
| [Expanded frozen pilot](qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) | 8B Instruct A0 direct vs B0 description-first on 45 selected cases | 45 A0 + 45 B0; Thinking A0 only 22/45 | On 23 strict clean positive cases, hand+verb F1 25.88% A0 vs 28.17% B0, with very different precision/recall and duplication patterns. Thinking A0: five truncations, ~9.76× paired Instruct inference time, no established benefit |
| [Targeted 4B diagnostic](qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md) | 4B Instruct A0 on ten selected expanded-pilot clips, then B0 on VC_003 | Ten A0; one B0 smoke | A0: 10/10 schema-valid, **0 atomic operations**, **9 entirely empty**; B0 smoke also empty. One A0 case described writing. |

The three rows are **not** a single matched benchmark: the first run includes three different task types, the second studies A0/B0 on 45 selected three-second clips, and the third targets ten challenging cases from that 45-case collection. The reported hand+verb F1 values are **annotation-agreement diagnostics on different case sets and conditions**, not interchangeable general-comprehension scores.

## Findings that motivated the decision

- **8B Instruct remains usable as a frozen baseline, but weak as an exhaustive atomic-event solution.** Instruct A0 had 44/45 strict-schema-valid outputs and 244 operations in valid rows, including **98 identical-duplicate records**; Instruct B0 had 41/45 valid outputs, 78 operations and one duplicate. B0 reduced repetitions but also reported far fewer events. Neither demonstrates comprehensive visual or temporal accuracy.
- **8B Thinking was not worth its measured inference overhead under the pilot conditions.** Only 17 of 22 expanded-pilot A0 outputs were schema-valid, with five 4,096-token truncations; its paired-time ratio was ~9.76×. The earlier smaller selection screen found ~6× time at similar atomic agreement. This does **not** categorically rule out Thinking on other tasks.
- **4B failed this structured zero-shot extraction configuration.** Its ten-case A0 outputs were nearly always empty. B0 also failed to elicit observations for VC_003, even though 4B described visible writing in VC_086. This does **not** establish that 4B lacks general visual semantics or cannot improve with less conservative prompting, BF16, or SFT/LoRA.
- **Format, annotation and visually observed truth must be separated.** FineBio's ten-verb ontology excludes visible activities such as writing and holding; missing annotations are not necessarily false actions; 8 FPS may miss short motions. Exact-match object scoring and sample-level F1 do not quantify the full video's execution record.
- **Runtime claims require comparable content.** The almost empty 4B generations used very few output tokens, so their low latency is not a quality-matched speed estimate, and we did **not** measure any model's fine-tuning throughput in these experiments.

## Research decision and next step

1. **Select Qwen3-VL-8B-Instruct provisionally** for the first offline end-to-end video-to-evidence-linked execution-log baseline. It is an engineering choice based on observed nonempty lab-activity output, not proof of optimal model size or complete correctness.
2. **Pause the expanded Thinking comparison, further 4B A0/B0 screening, and additional narrow prompt sweeps.** Preserve all prior raw predictions, exact prompts, model revisions, input hashes, configurations, invalid/truncated outputs and human review notes.
3. **Shift the immediate development objective** to continuous video without oracle event boundaries: natural overlapping windows, source timestamps, scene/object/hand observations, atomic operations with temporal intervals, coarse procedural steps, deterministic cross-window reconciliation and an inspectable evidence ledger.
4. **Define the next evaluation contract before GPU work**: independently reviewed video factuality, event/hand/object/interval correctness, omissions and unsupported claims, step reconstruction, inference costs and coverage. Official FineBio annotation agreement remains one separately reported layer.
5. **Decide whether to train one task-specific 8B LoRA only after** the frozen full-video baseline identifies the leading error source and the resource feasibility is checked. Later independently specialized adapters, selective reinspection, temporal CV or smaller models remain open alternatives, not automatic prerequisites.

**Status:** This synthesis documents the existing discussion decision. No additional compute, training, code implementation beyond repository organization, or new dataset labeling is authorized here.

For complete methodology, case IDs and caveats, see the three run-specific findings reports linked above and the [active architecture decision](../../../docs/archive/historical_decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md).
