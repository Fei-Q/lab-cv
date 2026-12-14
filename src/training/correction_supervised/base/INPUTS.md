# LabCV correction-supervised training inputs, audited v1

This is the finalized **data input package**, superseding `LabCV_Correction_Data.zip` for the next training run. It includes the 29 AI-assisted visual-audit mask promotions, updated inspection plans, a balanced full-pass schedule, and explicit character spans for masking uncertain correction targets. Original inputs, correction text, evidence text, reference execution logs, and all validation files are unchanged. No new examples, source annotations, GPU computation or training were performed.

## Distribution and sequence

- 1,177 training examples, 400 base windows, 143 recordings; 136 unchanged validation examples. The 52-case inspection validation subset is also unchanged.
- 547 examples with all proposed corrections enabled; 186 with mixed enabled/flagged corrections; 257 with no proposed corrections under the matching rules; 187 with only flagged corrections. 1,059 enabled / 541 flagged correction entries (of 1,600). Enabled means passed the existing heuristic or AI-assisted corroboration checks, not human-certified ground truth.
- 556 previously unseen variants and 621 previously encountered variants. Every example occurs exactly once, in a deterministic order that proportionally interleaves reliability classes, highest enabled correction priority, and prior exposure. Ties favor reliable and high-priority examples. No adjacent same-recording or same-base examples. With batch accumulation of eight examples, 148 optimizer updates, including a final group of one. The runner must correctly normalize the last group and use actual supervised tokens.
- `data/train/epoch_order.json` is the required full-pass order. Do not reshuffle or revert to one variant per base per epoch. `training_order.csv` documents every position. `optional_replay_priority.json` is an ordered list of 733 cases with at least one enabled correction, prioritizing all-supported cases, inserts/label modifications, splits/merges, removal and timing. It is an optional future sampling list, **not** part of this pass or an authorization to repeat examples. A one-pass schedule changes ordering and supervision, not relative sample frequency.

## Native-video input plan

- Overview: 4 FPS, 768x576. Detailed native clips: 12 or 16 FPS, 768x576; context padding and context-constrained selection follow the original data plan.
- 708 examples have detailed clips; 469 overview only. 865 error-focused and 216 confirmation clips (80.02:19.98). 856 clips at 12 FPS, 225 at 16 FPS. 717/1,059 enabled corrections receive at least partial detail, 390 fully covered.
- The 29 newly corroborated corrections become eligible for detail; the selector gives them extra priority. Five have additional targeted clips (three fully covered); 24 occur in the protected shared-evidence counterfactual pairs, which stay overview-only under the previously documented policy to avoid annotation-derived inspection location becoming an answer cue. All 29 receive direct correction supervision regardless of clip allocation. This limits the additional inspection benefit for the promoted examples. No policy change to the paired examples has been made.
- The updated plan changes the evaluator-only clip lists for 211 cases compared with the previous plan, including changes in confirmation selection caused by the revised eligibility pool. Frame mappings/hashes verified. Mean estimated total tokens 42,438, maximum 61,384; max visual tokens 44,928. No estimated over-context examples; exact processor checks pending. 73,603 distinct requested training source frames (90.97 GiB raw RGB). Use compressed or bounded caching rather than full raw cache. Original videos remain on VM/Drive; media not decoded here.

## Direct correction loss masks

`data/train/targets.jsonl` exactly matches `targets.visual_audit_v1.jsonl` from the visual audit. It contains the complete annotation-derived `target`, and `correction_supervision_mask` (Boolean per entry). `data/train/supervision.jsonl` contains the same canonical JSON as `answer_text`, its SHA-256, entry character spans and `masked_char_spans`. All offsets are half-open **Unicode character offsets in answer_text**, not token indices.

- All-supported or no-correction cases: supervise all answer tokens.
- Mixed: mask flagged correction objects and adjacent separators/list closure; retain enabled correction objects and all step entries.
- Flagged-only: mask the corrections key/list and following separator, retain step entries. Do NOT substitute an empty correction list as if there were no errors.
- The trainer must construct the actual assistant answer using `answer_text`, map its character offsets through the exact expanded chat template and fast tokenizer, mask tokens overlapping suppressed spans (`labels=-100`), and mask prompt/padding tokens. Verify actual token offsets, supervised counts, EOS, and step-entry coverage before training. `supervision.py` provides the deterministic serialization and overlap helper; CPU tests check all character spans. The old Phase IV trainer does not implement this policy.
- Masking suppresses direct next-token supervision, **not teacher-forced exposure**: unresolved correction text remains in the assistant prefix for later supervised tokens. The full step labels also remain annotation-derived. Do not interpret this as eliminating annotation uncertainty or all indirect effects. A future approach could use separate correction-only and steps-only tasks to avoid uncertain text in the prefix, but that would change the approved training setup and is not implemented.
- Never insert supervision masks, reference labels, correction audits, reliability flags, or clip selection reasons into model-visible inputs. The existing prompt already requests `corrections` before `steps`, with `insert`, `remove`, `modify`, `merge`, `split` and `evidence`. Native video clip inputs use only interval/FPS and actual media.

## Key files

- `data/train/prompts.jsonl`, `video_plans.jsonl`, `targets.jsonl`, `supervision.jsonl`: join by `example_id`; only clean prompt and decoded media enter user/system input, only answer_text enters assistant target.
- `data/train/epoch_order.json`, `training_order.csv`, `optional_replay_priority.json`.
- `data/training_input_summary.json`, `summary.json`, `additional_audit.json`, `data/train/case_audit.csv`, `promotion_inspection_audit.jsonl`, `insertion_audit.csv`.
- `data/train/*_evaluator_only.jsonl`, `provenance/visual_audit/`: offline diagnostic information, never model-facing. The original audit rationale is preserved even where a correction is promoted; `original_weak` and `visual_audit` document the overlay.
- `data/valid/`: byte-for-byte unchanged relative to original correction data. `data/edit_manifests.jsonl` and `recording_inventory.json`: source frame/timeline mappings.
- `finalize_inputs.py`, `supervision.py`, `test_final_inputs.py`: reproducible overlay, scheduling, serialization and checks. Original data-generation code retained. `provenance/original_data_README.md` documents the original plan; current README supersedes its counts and order. `CPU_TESTS.txt` contains 17 passing tests.

## VM usage (optional data-only check)

Upload the ZIP and extract in a new directory:

```bash
cd ~
unzip LabCV_Correction_Training_Inputs.zip
cd LabCV_Correction_Training_Inputs
bash verify_tokens.sh
```

This is a CPU token verifier, not a training launch. Exact token lengths and actual GPU forward/backward memory must be verified by the upcoming runner; use one normal launch with automatic preflight and immediate continuation. No requirement to execute the verifier separately now. It is retained for debugging. The verifier uses the historical run manifest, pinned Qwen processor and the prepared full targets. Report output directory is controlled by `verify_tokens.sh` (see script). The upcoming trainer must verify actual masks and context fit, not just token counts.

## Reproduction

From a fresh extracted copy of the original `LabCV_Correction_Data.zip`, copy `finalize_inputs.py`, `supervision.py` and `provenance/visual_audit/` from this package. Run `python finalize_inputs.py --snapshot <p4-v1/dataset_snapshot> --manifest <p4-v1/manifest.json>` from that copy. Run `python audit_extra.py --snapshot <p4-v1/dataset_snapshot> --data data`. The overlay requires exact original hashes and refuses to apply to an already patched target. The original dataset package remains untouched. `data_file_hashes.json` records the finalized data file hashes for the training runner.

## Remaining work

Build the training runner for multi-video input, bounded media storage, token-level masking, exact context checks, evaluation and checkpoint/backup monitoring. Starting checkpoint P4 E2, LoRA configuration unchanged, proposed LR 2e-5, one full dataset pass. The final mask and the clip plan are data-level preparation, not an executed training job. No further data generation is necessary for the first trial.
