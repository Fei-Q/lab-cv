# Qwen3-VL-4B-Instruct zero-shot A0/B0: findings, evaluation, and research decision

> **File location update:** The original 4B report was moved to centralized findings. Runnable source and selection remain in [qwen3vl_4b_20261127](../../qwen3vl_4b_20261127/README.md).

**Experiment date:** 2026-11-27  
**Decision status:** Closed for the immediate zero-shot screening. No additional 4B A0/B0 inference or training approved by this report.  
**Study type:** Targeted, paired, development-set diagnostic, NOT a blinded benchmark or population-level comparison.  
**Evidence status:** 4B results transcribed from user-shared Vast.ai terminal output and one displayed raw prediction; original 4B files must be retained privately for independent reanalysis. Archived 8B Instruct raw predictions from the provided instruct_ab_results.tar.gz were directly inspected for the ten paired cases.

## Executive finding

On ten deliberately selected three-second FineBio validation clips, frozen Qwen3-VL-4B-Instruct with the original A0 direct-extraction prompt returned schema-valid JSON for all ten but **zero valid atomic operations**. Nine responses had both output arrays empty; the tenth described an observed writing activity, outside the ten permitted atomic verbs. On a subsequent single-case B0 description-first smoke test (VC_003), 4B again returned empty observations, operations, and other visible actions. The B0 full ten-case experiment was **not** run.

Thus, 4B as configured here fails the practical zero-shot atomic-extraction requirement. The team **pauses further 4B screening and adopts Qwen3-VL-8B-Instruct as a provisional backbone for building an offline continuous-video execution-log baseline**. This is not evidence that all 4B checkpoints, prompts, quantizations or fine-tuned models lack useful visual understanding.

The substantially shorter 4B generation times cannot be interpreted as a fair speed/quality comparison, because the model usually emitted only 15–20 tokens and stopped. There is no measurement here of 4B fine-tuning throughput.

## 1. Scientific question and limitations

Question: Under the same frozen frame inputs, source manifest, output contract, prompts, generation ceiling, and NF4 quantization strategy as the completed 8B Instruct pilot, can Qwen3-VL-4B-Instruct supply useful atomic, hand-object, and visible-activity outputs at lower runtime/memory cost?

What the diagnostic can establish: observed output behavior and mechanical validity for a small, intentionally difficulty-enriched selection under those exact conditions; comparative nonempty-output coverage versus the archived 8B on paired case IDs.

What it cannot establish: intrinsic model-size rankings, objective hallucination rates, exhaustive scene understanding, trained 4B potential, frame-level evidence accuracy, full-video event discovery, complete procedural understanding, or the accuracy of source timestamps. The restricted A0/B0 atomic operations contain no start/end timestamps, so atomic temporal IoU is unavailable.

## 2. Frozen conditions and provenance

| Field | A0 ten-case run | B0 one-case smoke |
|---|---|---|
| Model | Qwen/Qwen3-VL-4B-Instruct | Same |
| Observed model SHA prefix in run directory | ebb281ec70b0 | ebb281ec70b0 |
| Full model revision SHA | See private run_config.json; not reproduced from terminal excerpt | Same |
| Input manifest SHA256 | a1d3bfad4a3aecff1bab8b0f7bf2299f6b4fe9afa956c856c0347b66110bded6 | Same frozen staged package |
| A0 composed prompt SHA256 | 2da58b39bd9700e9f8e9ac7e175a28c481c340e9ea237a63c435905f617560bb | Not applicable |
| B0 composed prompt SHA256 | Not applicable | 5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1 |
| Clips | 10 targeted FineBio validation windows from five participants | VC_003 only |
| Video input | Three seconds, 24 source-derived staged JPEG frames, 8 FPS, nominal 448-pixel staged video | Same |
| Video processor confirmation for VC_003 | 3,703 input tokens; video_grid_shape [[12,28,36]] | B0 complete processing inferred from no runtime error; exact B0 shape was not supplied |
| Decoding | Greedy (do_sample=False), max_new_tokens=4096, NF4 4-bit | Same |
| Output | operations and other_visible_actions | observations, operations, other_visible_actions |
| Frame inputs | Same hash-verified 45-case package previously used for 8B | Same selected input package |
| Hardware | New Vast.ai VM; exact GPU model, full driver and dependency versions reside in private metadata if exported | Same VM |

Selection, in manifest order: VC_003, VC_006, VC_013, VC_036, VC_053, VC_067, VC_070, VC_086, VC_097, VC_124. The subset enriches known 8B errors, a FineBio annotation-empty diagnostic, out-of-ontology writing/holding, simultaneous hands, and object-role ambiguity. It is not prevalence-representative, and participant/recording correlations persist.

**Important:** A0 and B0 are different prompts but **share the same conservative common contract**. A0/B0 failure is not independent evidence that the 4B model cannot describe an unconstrained video. Both are single-generation prompts, not independent trained modules. No true paired training-video demonstrations were supplied.

GitHub contains the code and frozen selection, not private source videos or run predictions. The original VM output directories remain separate and preserve their historical names, even though the GitHub source directories have now been grouped.

## 3. Observed 4B run results

### 3.1 A0: one-case smoke and complete ten-case run

The original A0 smoke on VC_003 completed with status ok, **15 generated tokens**, empty operations/other-activity arrays, 3.617 seconds measured inference, and 3.8 GiB peak reported GPU memory allocation.

The separate ten-case A0 run produced:

| Metric | Result |
|---|---:|
| Expected/saved cases | 10/10 |
| Status ok | 10 |
| Strict JSON + schema valid | 10/10 |
| Cases with valid atomic operations | 0/10 |
| Valid atomic operation records | 0 |
| Cases with any nonempty response content | 1/10 |
| Valid other-visible-action records | 1 |
| Completely empty operations and other-activity arrays | 9/10 |
| Generated tokens, total | 229 |
| Measured inference time, total | 15.018 s |
| Measured inference time, mean/median | 1.5018 / 1.0265 s |
| Max peak GPU memory allocation reported | 3.801 GiB |
| Independent visual review completed | No |
| Official FineBio labels scored for 4B | No |
| Atomic temporal IoU | Not measurable under this schema |

Per-case printed generation counts:

| Case | Status | Generated tokens | Final semantic-content summary |
|---|---|---:|---|
| VC_003 | ok | 15 | Empty arrays |
| VC_006 | ok | 15 | Empty arrays |
| VC_013 | ok | 15 | Empty arrays |
| VC_036 | ok | 15 | Empty arrays |
| VC_053 | ok | 15 | Empty arrays |
| VC_067 | ok | 15 | Empty arrays |
| VC_070 | ok | 15 | Empty arrays |
| VC_086 | ok | 94 | One natural-language writing description; zero atomic operations |
| VC_097 | ok | 15 | Empty arrays |
| VC_124 | ok | 15 | Empty arrays |

The inference code confirms that VC_003 used 24 frames, 3,703 input tokens, video_grid_shape [[12,28,36]], and the same source-manifest hash as the archived 8B run. The raw VC_003 output was a complete JSON object with two empty arrays followed by the normal end-of-message token. This rules against accidental text-only inference or source-package mismatch in that verified case, but does not establish internal attention to every frame.

### 3.2 VC_086: the only nonempty 4B A0 case

The user displayed the 4B response as one other_visible_actions item, describing a person in blue gloves and a white lab coat writing with a pen on paper, the right hand holding the pen and the left resting on paper. Its predicted interval was **0.0–0.3 seconds**; the operations list was empty.

The archived 8B A0 output also identified writing with a pen/document under other_visible_actions, with an interval of **0.0–2.8 seconds**, and no atomic operations. Both correctly chose a field allowing writing outside the ten restricted verbs, assuming the visible writing described in the prior qualitative review. However, the exact additional 4B clothing/hand details and the temporal interval **have not been independently source-rate adjudicated**. The large interval disagreement should not be scored as a 4B error simply by treating 8B as ground truth.

One successful recognition of writing establishes some visible semantic behavior, not comprehensive atomic/scene competence.

### 3.3 B0: one-case smoke only

| Metric | B0 VC_003 |
|---|---:|
| Saved/expected for smoke | 1/1 executed; 9 unattempted selected cases |
| Status and strict schema | ok; valid |
| Generated tokens | 20 |
| Observations | 0 |
| Final atomic operations | 0 |
| Other visible actions | 0 |
| Measured inference time | 2.363 s |
| Peak reported GPU memory allocation | 3.816 GiB |

B0 asks explicitly for chronological hand-object observations before extracting atomic operations. Empty observations weaken the hypothesis that **only** final vocabulary mapping explains the A0 omission. However, one B0 case does not establish that B0 would fail on all ten or that 4B cannot follow a more open-ended prompt.

The inference environment warned that generation flags temperature, top_p, top_k may be ignored. Since the scripts specify do_sample=False, these sampling flags are not the leading explanation for complete empty responses; this warning is not itself proof of a software malfunction.

## 4. Paired archived 8B reference diagnostic

The previously uploaded instruct_ab_results.tar.gz contains the 45-case Instruct A0 and B0 raw predictions. The same ten case IDs were selected from these files, and their prompt and source-manifest hashes match the frozen specifications. The 8B revision was **0c351dd01ed87e9c1b53cbc748cba10e6187ff3b**.

| Measure on the SAME ten selected IDs | 4B A0 | 8B A0 | 8B B0 |
|---|---:|---:|---:|
| Case outputs available | 10 | 10 | 10 |
| Strict-schema-valid cases | 10 | 9 | 7 |
| Valid final atomic operations | **0** | **44** | **15** |
| Valid other-visible-action records | **1** | **18** | **9** |
| Valid chronological observations | Not in contract | Not in contract | **18** |
| Cases with any parsed nonempty content, including invalid rows | **1** | **10** | **10** |
| Exact duplicate valid atomic tuples | 0 | 19 | 1 |
| Total generated tokens | 229 | 2,528 | 2,780 |
| Measured total inference seconds | 15.018 | 200.477 | 213.462 |

**Counting rule:** Valid final atomic and observation counts exclude rows marked invalid_output; the nonempty-content count includes parseable claims in invalid rows. For 8B A0, VC_124 was invalid; for 8B B0, VC_070, VC_086, and VC_124 were invalid, often because an observed activity was mapped into a disallowed final verb. Without this distinction, schema strictness can make meaningful outputs disappear from an apparently numeric comparison.

The 8B A0 results were not a clean success: VC_036 alone reported 24 atomic operations with 19 exact repeated tuples, indicating a substantial decoding/representation pathology. 8B B0 reduced duplication while also generating fewer valid atomic operations and having more invalid final records. These are **output-compliance and coverage diagnostics**, not externally verified accuracy scores.

The user-supplied 4B A0 runtime was measured on a new Vast.ai instance; the archived 8B measurements came from a prior VM environment. Even if hardware were identical, unequal output length makes total generation time an unfair estimate of speed at matched task quality. A 4B backbone is smaller and may train/serve more cheaply, but **training speed and multimodal-LoRA memory were not measured**.

## 5. Evaluation status and scientific interpretation

### What is supported by the available records

1. The frozen 4B A0 prompt and source manifest match the earlier 8B A0 contract; the 4B runner did not silently use a new simpler prompt.
2. On the ten development windows, 4B A0 generated no valid atomic operation and empty lists in nine cases.
3. On the VC_003 B0 smoke, 4B also generated no intermediate observations.
4. 4B produced one apparently meaningful out-of-ontology writing description, so categorical claims of no scene comprehension are unwarranted.
5. The archived 8B variants produced nonempty semantic outputs on every paired case but had substantive schema and repetition defects.

### What is not supported

- No definitive **4B versus 8B semantic precision/recall/F1**: the new 4B results were not independently video-reviewed or scored with private official references for this report.
- No measured improvement/decline in **full-video action discovery or temporal grounding**: the models were given selected three-second windows, and final atomic operations carried no timestamps.
- No conclusion about **BF16 4B, alternative checkpoints, less conservative open-ended scene captions, genuine demonstrations, different FPS or resolutions, or SFT/LoRA**.
- No inference that an unannotated reference event is visually absent, or that an annotated action was necessarily recoverable.
- No direct, controlled **fine-tuning speed or cost** comparison, and no reliable claim that 4B's brief outputs deliver production-quality throughput.

The plausible failure taxonomy includes poor visual discrimination; inadequate atomic extraction; conservative prompting and abstention; an NF4 or processor/decoding interaction; and insufficient visual evidence in selected inputs. A0/B0 share much of their contract, so the experiment does not isolate these causes.

## 6. Research decision and follow-up policy

**Decision adopted in discussion:** Stop the current 4B zero-shot A0/B0 pilot. Do not run the remaining B0 cases, expand to 45 clips, tune multiple near-identical prompts, or initiate 4B LoRA training now. Preserve the negative result and all raw outputs.

**Immediate backbone:** Use frozen **Qwen3-VL-8B-Instruct provisionally** for the next offline continuous-video-to-execution-log engineering baseline. This is a pragmatic choice based on nonempty laboratory activity extraction, not a final model-selection study or claim of overall 8B superiority.

**Primary next research task:** Agree on continuous-window sampling, source-time event/step/evidence representation and an evaluation contract that separates general scene semantics, atomic roles and intervals, procedural reconstruction, unsupported claims, and costs. Then implement a minimal 8B offline baseline that processes recordings without oracle event boundaries. No new GPU runs are authorized by this document.

**Reopen 4B only if a specific constraint warrants it:** e.g., 8B training/inference resource limits or evidence that a compact model could be an efficient specialized monitor. A tightly bounded diagnostic should then compare BF16 versus NF4 and a genuinely open-ended factual-scene prompt on the same reviewed source video, with pinned processor/model revisions, actual output content and equal evaluation inputs. This would test hypotheses about quantization and restrictive prompting before paying for training. Such a test is optional and requires new approval.

**Architecture perspective:** A smaller fast-path model remains conceptually possible for later streaming or teacher-student work. This failed zero-shot atomic pilot does not decide the long-term merits of independently trained task-specific LoRAs or conventional temporal/perception specialists.

## 7. Reproducibility and artifacts

### GitHub files after organization

- Parent experiment index: ../../qwen3vl_4b_20261127/README.md
- Frozen A0 selection: ../../qwen3vl_4b_20261127/a0/config/selected_cases_v1.json
- A0 runner/evaluator/tests: ../../qwen3vl_4b_20261127/a0/scripts/ and ../../qwen3vl_4b_20261127/a0/tests/
- B0 runner/evaluator/tests: ../../qwen3vl_4b_20261127/b0/scripts/ and ../../qwen3vl_4b_20261127/b0/tests/
- Frozen common/A0/B0 prompts and original video inference code: ../../qwen3vl_pilot_v2_20261126/prompt_versions/test_v2/ and ../../qwen3vl_pilot_v2_20261126/scripts/infer_ab_v2.py
- Archived 8B pilot analytical memo: ../../qwen3vl_pilot_v2_20261126/docs/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md

### Actual historical VM output folders, unchanged by GitHub relocation

- /workspace/pilot_v2/qwen3vl_4b_a0_20261127/smoke_A0_4B_ebb281ec70b0_585b7b656cc6_4096tok_nf4_4bit/
- /workspace/pilot_v2/qwen3vl_4b_a0_20261127/run_A0_4B_ebb281ec70b0_585b7b656cc6_4096tok_nf4_4bit/
- /workspace/pilot_v2/qwen3vl_4b_b0_20261127/smoke_B0_4B_ebb281ec70b0_585b7b656cc6_4096tok_nf4_4bit/

Expected private export name, if completed according to the archiving instructions: **qwen3vl_4b_results_20261127.tar.gz**, alongside its SHA256 sidecar. **Export existence, hash and the full 4B raw prediction rows were not independently verified in this report.** Preserve raw predictions, run_config.json, model_load_metrics.json, prompt snapshots, infer.log, summary.json, per-case CSV, selected-case snapshots, source-manifest SHA, Git revision, and environment freeze. Store privately. Never commit the video clips, selected frame package or private reference annotations to public GitHub.

### How to reproduce CPU checks after relocation

From the repository root, these commands require no GPU:

    python -m unittest discover -s experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/tests -v
    python -m unittest discover -s experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/tests -v

    python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/run_4b_a0.py --action plan
    python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/scripts/run_4b_b0.py --action plan

The plan commands require the staged frame package at /workspace/pilot_v2/frames (or --package) and check the frozen input. They do not infer. The exact past GPU outputs must not be overwritten or relabeled by this reorganization. **The migrated scripts have not yet been executed in this writing environment; unit tests should be run on the machine with the cloned repository.**

## 8. Related research scope

The next deliverable remains a working offline video-to-time-ordered, evidence-linked execution log. Long-term objectives include general scene comprehension, object-grounded actions, atomic temporal localization, procedural inference, explicit uncertainty and protocol comparison. FineBio's ten-verb ontology, incomplete annotations, and heavily selected development clips do not define the complete target.

For the active scientific principles, see [the November 27 architecture decision](../../../../docs/archive/historical_decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md) and [the November 22 VLM-first research plan](../../../../docs/archive/historical_decisions/2026-11-22_VLM_FIRST_RESEARCH_EXECUTION_AND_STEMY_INTEGRATION_PLAN.md).
