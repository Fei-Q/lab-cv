# LabCV: correction-supervised native-video continuation

> **December 9 update:** [Completed epochs 1–5](completed_epochs_1_5.md) supersedes provisional training/status decisions. Preserve this design snapshot for methodological provenance; no new training is authorized.

> **Supersession note:** The [implementation and run record](implementation_and_run.md) now documents completed visual audit, final supervision masks, revised video allocation and interleaved training order, implemented trainer and performance patches, and training in progress. The provisional/pending statements below are the earlier design snapshot, not current operating instructions.

> **Navigation note (2026-12-06):** Current continuation record; preparation and pending work tracked in current status. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-06_LabCV_Correction_Supervised_Training.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-06_LabCV_Correction_Supervised_Training.md). Original status labels below are retained as historical context.

**Date:** 2026-12-06 ET. **Status:** schema and data preparation approved; targets and sampling manifests reported prepared; visual audit notebook prepared; no new model training or independent visual adjudication completed. This is a continuation of Phase IV, not an assigned Phase V designation. Related [Phase IV training results](../04_counterfactual_training/results.md) and [visual experiments](../04_counterfactual_training/visual_input_experiments.md).

## Motivation and agreed changes

A3 gave the existing image-trained adapter detailed footage of known discrepancies without improving missing-step recovery. A generated description can contain action/object evidence while still assigning the wrong procedural step. We want to teach the explicit decision of what to change, based on relevant evidence, rather than supervise only the final execution log. This is a hypothesis motivated by failures; it is not established that the architecture or training objective alone caused them. Keep Qwen3-VL-4B-Instruct, MS-TCN++, ActionFormer, independent SOP and P4 E2 initialization. Do not restart architecture search. Use native video instead of separate images. Detailed inspection remains a capability to learn; autonomous clip selection is deferred.

## Approved output contract

Generate one JSON object, corrections before steps. Use identical field names and types for all operations. Each from/to entry contains the procedural label and recording-relative interval. Example (illustrative, not a visually verified annotation):

```json
{
  "corrections": [
    {
      "op": "insert",
      "from": [],
      "to": [{"step": "vortex", "time": [46.74, 50.80]}],
      "evidence": [
        "place microtube on vortex mixer",
        "pick up microtube from vortex mixer"
      ]
    }
  ],
  "steps": [
    {
      "step": "vortex",
      "time": [46.74, 50.80],
      "objects": ["micro tube", "vortex mixer"],
      "desc": "Placed microtube on vortex mixer and subsequently removed it.",
      "flag": null
    }
  ]
}
```

| Operation | from | to | Meaning |
| --- | ---: | ---: | --- |
| insert | 0 | 1 | Missing occurrence |
| remove | 1 | 0 | Incorrect/redundant occurrence |
| modify | 1 | 1 | Change label, time, or both |
| merge | ≥2 | 1 | Combine fragments of one occurrence |
| split | 1 | ≥2 | Distinguish multiple occurrences |

The agreed `modify` replaces separate relabel/retime categories. Internally distinguish label-only, time-only and combined changes for sampling and evaluation. Empty corrections means no proposed change; do not list unchanged candidates. Evidence is a brief list of relevant atomic actions, interactions or state changes supporting the decision. Do not recite SOP or merely repeat the corrected label; allow empty evidence when unavailable. Reference atomic annotations, not the potentially erroneous atomic specialist predictions, supply training evidence. Annotation agreement does not prove direct observation. Preserve all five existing fields in steps. Corrections and steps should agree subject to the declared timing tolerance. Explicit intermediate targets are meant to teach local verification, not lengthy reasoning narratives.

## Data preparation record and source qualification

The earlier preparation delivered LabCV_Correction_Data.zip, with README, CPU_TESTS.txt, deterministic prepare_corrections.py / audit_extra.py, data/{train,valid}/targets.jsonl, prompts.jsonl, video_plans.jsonl, audit files, summary.json, additional_audit.json, example_corrections.json, edit manifests, and verify_tokens_vm.py / verify_tokens.sh. Those generated files were not available to reopen in the present documentation session (the original Phase IV run archive was reopened). The figures below reproduce the recorded preparation report, rather than claim a fresh independent verification of the correction package. Recheck against that package when recovered; no new dataset was generated for this document.

The historical pool is unchanged: 1,177 train records (400 base windows, 143 recordings) and 136 validation records (45 base windows, 23 recordings). Test untouched. All historical step targets, IDs, split membership and edited timeline maps retained. Compare actual model-visible local procedural candidates with the clipped reference occurrences, including natural discrepancies; do not just invert synthetic corruption. Proposed method: temporal association (overlap at least 50% of shorter occurrence with cross-label safeguards), same-label-first assignment in complex groups, explicit checks for genuine fragments and distinct split occurrences. Corresponding same-label pair considered unchanged when both boundary errors below .5 s and tIoU at least .7. Retain exact reference step times in steps. Each source/reference occurrence accounted for once under the heuristic. Six distinct temporally relevant annotation-derived evidence phrases maximum per correction, chronological ordering, traceable annotation IDs and source intervals. Do not invent reasoning or negative evidence. Use audit-only metadata separate from prompts.

| Correction | Proposed | Passed additional heuristic checks | Flagged |
| --- | ---: | ---: | ---: |
| insert | 363 | 299 | 64 |
| remove | 333 | 112 | 221 |
| modify | 705 | 420 | 285 |
| merge | 31 | 31 | 0 |
| split | 168 | 168 | 0 |
| Total | 1,600 | 1,030 | 570 |

397 validation correction proposals were reported. Modify breakdown: 547 timing-only, 108 label+timing, 50 label-only. 1,326 train corrections have nonempty evidence (4,672 evidence phrases). Reliability flags identify ambiguity or insufficient support, not known false targets. 547 examples with all proposals passing checks, 257 without proposed corrections, 180 mixed, 193 only flagged. Neither flagged nor unflagged proposals are visually verified. An unmatched prediction can be an actual omitted annotation. Positive atomic annotations can also be incompletely observable.

| Insert reference label availability | All | Passed checks |
| --- | ---: | ---: |
| Present elsewhere locally | 131 | 114 |
| Absent locally, present globally | 187 | 142 |
| Absent both locally and globally | 45 | 43 |

The final category spans 44 distinct source occurrences. Of 43 unflagged proposals in that category, 41 receive partial or complete detailed inspection; 14 receive full coverage. ActionFormer/SOP may still contain clues. This is useful missing-operation supervision, not proof of visual discovery.

## Visual inputs and sampling

Approved direction: single shared adapter, always supply a native 4 FPS, 768×576 overview; optionally add detailed native clips at 12 FPS or 16 FPS for brief targets, same resolution. Count/duration adapt to the operation; no fixed two-clip rule. Mix error inspection, confirmation of correct candidates and overview-only examples. The user prioritized errors; target roughly 75% examples with details and 80:20 error-to-confirmation clips, flexible after audit. Do not reveal categories, priorities or evaluator labels in model prompts. Do not provide only error-targeted clips, because their presence can cue the answer.

Reported implemented plan: 705 detailed examples, 472 overview-only (60/40 rather than 75/25), 860 error clips and 215 confirmation clips (80/20). Preserve the 190 members of 95 shared-evidence pairs as overview-only to avoid annotation-guided selection revealing the answer; only 597 non-pair examples had eligible error targets. Of 705 detailed cases, 597 include error clips, 107 of those also confirmation, and 108 confirmation-only. 1,075 clips total: 851 at 12 FPS, 224 at 16 FPS; min/median/mean/max duration 1.10/4.08/4.00/12.29 s, total 71.6 min, max 3 clips per example. Prioritize insertion and label-changing modify, then split/merge, removal, timing-only. Actual error clip counts: insert 259, split 224, modify timing 199, modify label 80, remove 57, merge 41. Inspection may be partial because full overview and all clips must fit a single input; do not add sequential training revisions initially.

| Unflagged correction category | Total | Any inspection | Full inspection |
| --- | ---: | ---: | ---: |
| Insert | 299 | 231 | 141 |
| Modify label | 114 | 62 | 38 |
| Modify timing | 306 | 206 | 129 |
| Remove | 112 | 60 | 60 |
| Merge | 31 | 27 | 8 |
| Split | 168 | 126 | 11 |
| Total | 1,030 | 712 | 387 |

Reported 45,000 visual-token planning limit; median visual tokens 32,400, mean 31,079, max 44,928; estimated total mean 42,391 and max 61,384 under 65,536 context. Actual pinned-tokenizer counts and training memory not verified. 73,222 unique source frames imply ~90.5 GiB raw RGB training storage; avoid materializing the entire raw cache. Use compressed or bounded cache/streaming with exact source-frame checks. Original footage remains external. No GPU launch or frame decoding performed during correction target preparation.

## Visual adjudication of consequential flagged labels

User approved independent audit of missing-operation and label-changing corrections first. Of 570 flagged proposals, 64 insertions + 44 label-changing modifications are priority; 221 removals and 241 timing-only modifications deferred. Entire flagged set reportedly reduces from 570 to 405 distinct intervals, 241 merged clips (~30.9 min padded footage); priority subset 108 proposals / 86 distinct intervals / 45 recordings / ~10.7 min padded footage. Share verified observations across variants of the same footage, but derive the correction separately for each candidate set. Edited timelines require source mapping; do not incorrectly propagate across different actual edits.

Drive original videos located in videos_fpv_train. CPU Colab notebook LabCV_Priority_Visual_Audit_CPU.ipynb was prepared, plus LabCV_Priority_Review_Manifest.json and LabCV_Priority_Review_Evaluator_Only.json. Embedded manifest selects exact frame indices and outputs ten batches, 16 FPS, 960×720 MP4, 10,300 sampled frames (9,232 unique). Source read-only, process one recording at a time, verify frame count and CFR timestamps, map repeats/omissions exactly. Each blind ZIP includes chronological timestamped contact sheets, playable clip, frame_times.csv, receipts and observation template, without proposed labels. Synthetic extraction/packaging/resumption checks were reported passed; actual Colab authentication and footage extraction pending. No footage yet inspected. Human or AI-assisted visual review must not be presented as definitive ground truth; contact sheets cannot reproduce all continuous motion cues.

Review first independently describes visible actions/objects/times and uncertainty, then compares against existing annotation and candidates. Outcomes: supported (enable supervision), revise correction/evidence, candidate actually correct (remove wrong correction), reference incomplete (versioned amendment), visually indeterminate (retain uncertainty). Preserve original FineBio and raw targets; patch training only, not validation/test. Source annotations and proposals are not proof of what occurred.

## Proposed training and evaluation, not yet executed

- Retain P4 E2 warm start, decoder QLoRA rank16/alpha32/dropout .05, frozen vision, 4-bit NF4, fresh AdamW8bit, proposed 2e-5 peak LR, cosine/5% warmup, accumulation 8. One pass through all 1,177 eligible records (~148 updates; final partial accumulation needs correct weighting). Proposed order 556 previously unused variants first, then 621 previously seen, interleave by underlying window. All records before repetition. This is a design proposal, not measured next-run configuration.
- Correction supervision flags are metadata, not implemented loss masking. Decision still needed on handling ambiguous entries. Masking only loss for an entry leaves its teacher-forced text visible to later tokens; removing it can incorrectly teach an incomplete list as exhaustive. Decide after visual review, retain steps supervision and original references. Ordinary assistant-only next-token loss initially proposed; weighting corrections more heavily remains optional, not approved as a final change.
- Verify exact token counts and assistant target cap in pinned VM environment; previous generation cap 1,024 may be too short. Efficient native-video training processor, forward/backward smoke, optimizer/checkpoint resume and correction-aware evaluation still need implementation.
- Normal single launch should automatically validate, prepare, preflight and continue on success; preserve optional preflight-only for debugging. Stop on real incompatibility, retain successful inference preflight outputs when applicable, do not silently degrade sample geometry. Monitor actual committed progress, save and verify backups, keep historical results immutable.
- Use 136 ordinary overview validation records and optional separate 52-case evaluator-guided inspection screen. Periodic checks proposed near 400, 800 and 1,177 presentations; full evaluation at selected checkpoint. Compare matched sets; evaluate correction precision/recall, operation type, evidence annotation agreement, correction-log consistency, missing occurrence recovery, rejection, damage/retention and existing reconstruction metrics. Separate label discovery from boundary adjustments and distinguish annotation agreement from visual grounding. No additional control arms or compute authorized by this record.

Reported preparation verification: 11 CPU tests and identical hashes for 25 regenerated files; actual processor/GPU validation pending. No new correction-supervised model metrics exist. The current priority is the consequential training-only visual audit and completion of the training runner after supervision handling is agreed. Do not claim this phase has completed training or that the labels are verified. Preserve the existing pool and checkpoints; targeted expansion only if actual coverage or next empirical findings warrant it.
