# Historical findings: original 8B Instruct versus Thinking selection screen

**Origin:** [qwen3vl_selection_20261126/README.md](../../qwen3vl_selection_20261126/README.md), section “Historical experiment status” and its fixed design. This findings note was **created during the later directory consolidation**; it was not a standalone report at the time of the original run, and does not pretend to re-score raw model predictions.

## Design and measured summary

- **Dataset:** FineBio **validation** only, original train/validation/test splits preserved; five chosen recordings from five distinct participants, with seeded annotation-guided sampling. The source notes exclude previously inspected P05_01_01 by default. Selection is heterogeneous/challenge-enriched, not a random prevalence sample.
- **Tasks:** 25 cases per model (50 Condition-A inferences), consisting of 15 atomic-action clips at three seconds/8 FPS, five grounding clips at eight seconds/4 FPS, and five procedural clips at 24 seconds/2 FPS; staged height 448 pixels.
- **Models:** Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking, both untrained for FineBio in this experiment.
- **Reported exploratory result:** Atomic **hand+verb F1 approximately 26.1% Instruct and 27.3% Thinking**, with Thinking approximately **six times slower**. The source explicitly warns against a definitive superiority conclusion because of the narrow ontology, annotation completeness, sampling, video observability and constrained score definitions.
- **Original Condition B:** Optional and contingent, not an automatic extension. No completed Condition-B result is established by the historical source.
- **Reproducibility:** The [original selection README](../../qwen3vl_selection_20261126/README.md) documents scripts, manifest/label separation, vocabulary source, task-specific sampling, source validation, inference and CPU scoring. Private original predictions and references must remain separately archived.

## Interpretation and disposition

The approximately one-percentage-point initial atomic F1 advantage was insufficient to justify Thinking's much greater measured inference time. The screen served as exploratory evidence for preferring Instruct in subsequent work, **not** as proof that either backbone comprehensively understands lab scenes, event times or steps.

Subsequent work used a different fixed expanded-pilot protocol and found that Thinking A0 did not establish a compensating quality benefit there either. Do **not** average these two experiments' F1 scores, mix their task denominators, or count selection cases as independent of source-recording clusters.

**Follow-up decision:** Retain the frozen original runs and move to a continuous-video, evidence-grounded offline baseline with Qwen3-VL-8B-Instruct as provisional model. Refer to the [cross-run summary](../SUMMARY_AND_DECISION.md) and the separate [expanded 8B findings](../qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md).

This note does not include unverified per-case claims or fabricated new statistics.
