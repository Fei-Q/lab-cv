# Project scope and research objectives

Lab-CV / SteMy, COMS 4991-10 Deep Learning for Computer Vision. The research goal is to reconstruct **what actually occurred** in recorded laboratory experiments, yielding inspectable chronological execution histories. The immediate engineering deliverable is a working offline pipeline with defensible evaluation.

## Capabilities in scope

| Capability | Intended output |
| --- | --- |
| Scene and object comprehension | Objects, hand/actor roles, spatial context and relationships |
| Atomic operation recognition | Fine-grained verbs, manipulated and affected objects, concurrent interactions and state changes |
| Temporal understanding | Event localization, boundaries, order, overlap and transitions |
| Procedural reasoning | Map observed operations to step occurrences, including repetition and deviations |
| Evidence verification | Distinguish observed, inferred, ambiguous and unsupported claims; retain timestamped provenance |
| System development | VLM prompting, task adaptation, temporal representations, selective inspection, specialist integration and efficient inference |

Longer-term: recording-level aggregation, protocol verification, uncertainty calibration, transfer to different labs/protocols and streaming/AR support. These are research directions, not assertions of current capability. The narrow five-field execution log and correction representation are practical current interfaces, not the complete definition of video understanding.

## Scientific principles

- Expected SOP is independent normative context, not proof of execution or biochemical outcome.
- FineBio is the initial benchmark, not an exhaustive description of visible activity. Preserve official 161/30/35 train/validation/test recording split; do not tune on test. Missing annotations do not establish absence, and annotated events may be visually indeterminate.
- Separate scene understanding, exact label agreement, temporal localization, evidence support, schema compliance and costs. Preserve raw outputs, including failures.
- Prefer useful end-to-end progress over repeated architecture searches or unapproved expensive controls. Specify the question and consequential assumptions before implementation. Distinguish empirical findings from explanations and proposals.
- Preserve source data, edited-view mappings, original annotations, versions, code, checkpoints and evaluation scopes; record any amended annotation separately.
- Require explicit authorization for implementation, data changes, GPU work and costs. Documentation approval does not authorize training.

## Current versus historical direction

Use [current status](CURRENT_STATUS.md), [architecture](ARCHITECTURE.md), [evaluation](evaluation/metrics.md) and the [current correction-supervised design](phases/correction_supervised/design_and_dataset.md). Earlier v2.10 multitask and modular approaches remain historical evidence, not current launch instructions. The [broader VLM-first plan](archive/historical_decisions/2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md) documents longer-term objectives. See [research collaboration rules](../AGENTS.md).
