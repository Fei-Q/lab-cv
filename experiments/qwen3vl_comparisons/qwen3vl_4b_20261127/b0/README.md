# Qwen3-VL-4B-Instruct B0 preparation: description-first, then operations

**Prepared:** 2026-11-27.  
**Final status (2026-11-27):** One B0 GPU smoke on VC_003 was completed after the A0 failure and produced zero observations, operations, or other visible actions. The proposed ten-case B0 run was **never run**, and further 4B experimentation is paused. See the [consolidated findings and decision](../../findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md). Historical opt-in commands below are documentation, not authorization to rerun.

**Scientific question:** On exactly the same staged 3-second FineBio clips, does Qwen3-VL-4B-Instruct with frozen **B0 hand-state/chronological observation -> atomic operation extraction** retain more visually supported actions, better hand-object relationships or more useful intermediate evidence than its A0 direct extraction? Does it match existing archived 8B-Instruct B0 behavior at lower computational cost? The experiment measures *these output conditions*, not a model's intrinsic ceiling of scene understanding.

**Related:** [4B A0 diagnostic](../a0/README.md), [frozen 8B A0/B0 contract](../../qwen3vl_pilot_v2_20261126/prompt_versions/test_v2/README.md), [novelty/scope roadmap](../../../../docs/archive/historical_decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md). Current user priority is **offline first**; streaming/AR guidance is deferred.

## 1. Frozen conditions and input compatibility

| Item | Value |
|---|---|
| Model | Qwen/Qwen3-VL-4B-Instruct; Hugging Face revision resolved and pinned to immutable SHA before inference |
| Comparison 1 | Current 4B A0 raw outputs, if/when complete; compare after results are reviewed |
| Comparison 2 | Archived Qwen3-VL-8B-Instruct B0 (same original 45-case source pool), **do not rerun 8B** |
| Data | Ten cases from [frozen 4B A0 selection](../a0/config/selected_cases_v1.json), across five participants |
| Cases | VC_003, VC_006, VC_013, VC_036, VC_053, VC_067, VC_070, VC_086, VC_097, VC_124 |
| Video | **Exact same staged 24 JPEG frames** per 3-second clip, 8 FPS, nominal staged video height 448 px |
| Prompt | Original test_v2 common contract + **B0_description_first.txt**, identical to frozen 8B B0 |
| Composed B0 prompt SHA256 | **5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1** |
| B0 output | JSON with **observations**, **operations**, **other_visible_actions**, with keys in that order |
| Observation fields | clip-relative start_s, end_s, description, certainty (visible/uncertain); a generated interval is **not** a verified event boundary |
| Atomic operations | Same constrained ten verbs and hand/manipulated/affected fields as A0; atomic operations have **no event timestamps** |
| Decoding | greedy, fixed seed 20261126, 4096 max new tokens, no paired demonstration |
| Quantization | NF4 with bfloat16 compute by default; bf16 only if explicitly selected and recorded |
| GPU | User's new Vast.ai instance; avoid overlap with A0 to prevent contention |
| Source-frame manifest | Identical to A0/archived 8B for paired comparison, checked by frame SHA and run metadata |
| Safety | **Label-free inference VM.** Original FineBio references and human annotations remain private and CPU-only |

B0 may generate more text than A0 for some cases because its intermediate observations are included in the same generation, not a second call. It is **one VLM invocation per clip**, with the observational reasoning and operations inside that generation. Latency and token use remain empirical.

There is no new upstream learned action boundary detector, no new model checkpoint, no LoRA, and no B0-specific FineBio data reprocessing. Reuse staged frame package at /workspace/pilot_v2/frames, assuming it passes original verification.

## 2. New files

- [B0 runner](scripts/run_4b_b0.py), adapted from A0 without modifying the running A0 scripts. Actions: plan (CPU only), smoke (VC_003), run (ten cases).
- [B0 expanded evaluator](scripts/evaluate_4b_b0.py), CPU-only and private-label optional.
- [Synthetic tests](tests/test_evaluate_4b_b0.py), no model download, including B0 observation intervals, pairing, invalid-output review and coverage safeguard.
- **Selection reused from A0** to ensure paired cases, not duplicated as an independently editable manifest.

B0 outputs are stored under **/workspace/pilot_v2/qwen3vl_4b_b0_20261127/**, never inside A0's results tree.

## 3. Readiness and opt-in commands

**Preparation only, while A0 is running or being reviewed:**

~~~bash
cd /workspace/lab-cv
git pull --ff-only

# CPU-only unit tests; should all pass before GPU inference
python -m unittest discover \
  -s experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/tests -v

# CPU-only plan and input-frame validation; does not resolve/download model weights
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/scripts/run_4b_b0.py --action plan
~~~

**Historical GPU command examples. Further 4B B0 inference is not authorized:**

~~~bash
# One actual 4B B0 GPU generation, VC_003
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/scripts/run_4b_b0.py --action smoke

# Exactly ten B0 inference calls, with VC_003 repeated in separate smoke/run outputs
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/scripts/run_4b_b0.py --action run
~~~

The smoke and main run are separate by design, not automatically deduplicated across directories. Total = 11 GPU invocations if smoke + full ten are both run. A0 and B0 must **not** run concurrently on the same GPU unless separately justified and profiled.

**If a different frame package is used**, set --package /absolute/path and compare its manifest hash and exact JPEG hashes to the original staged 8B inputs. The baseline's source manifest SHA256 was:

    a1d3bfad4a3aecff1bab8b0f7bf2299f6b4fe9afa956c856c0347b66110bded6

The existing inference script verifies each staged JPEG content SHA against the package's own manifest. The new B0 wrapper checks case IDs, participant, video ID, protocol, start/end time and frame count before launching GPU inference. A mismatch makes strict pairing with the old 8B results invalid.

**If the prior A0 4B run is already on this VM**, the B0 run will reuse Hugging Face's cached base checkpoint where the cache persists; it will still create a separate model process and incur its own model-loading/generation time.

## 4. B0 results and assessment

B0 keeps its own run metadata:

~~~text
/workspace/pilot_v2/qwen3vl_4b_b0_20261127/
  smoke_B0_4B_<modelSHA12>_<selectionSHA12>_4096tok_nf4_4bit/
  run_B0_4B_<modelSHA12>_<selectionSHA12>_4096tok_nf4_4bit/
    selected_cases_v1.json
    prompts_snapshot/{common_contract.txt,B0_description_first.txt}
    run_config.json
    model_load_metrics.json
    infer.log
    predictions_raw.jsonl
    evaluation_cpu/
      summary.json
      per_case_operational.csv
      claim_review_template.csv
      case_review_template.csv
      reviewed_events_template.csv
~~~

### 4.1 Automatic metrics, no FineBio references required

- Saved, missing, invalid and truncated case counts; strict JSON+schema correctness.
- Valid final atomic operations; parseable atomic records in invalid/schema-failing responses; identical operation-duplicate diagnostics. Duplicate tuples are not automatically false repeated physical events.
- Valid observation count, visible/uncertain self-reported certainty, timestamp *union* coverage over the three-second clip, and observation start-order inversions. **These are structural features of generated explanations, not evidence-supported semantic accuracy or localization F1.**
- Other-visible-action counts, separate review rows for observations/operations/other activity.
- Inference seconds, generated tokens, input tokens and peak VRAM.
- **Atomic temporal IoU remains null:** B0 final operation records have no start/end fields, and B0 observation timestamps do not automatically ground the operations.

### 4.2 Pair with frozen 8B B0, without re-running it

The original 8B B0 output is in the already-preserved [Instruct A0/B0 results archive](../../findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md), under:

    Instruct_B0_0c351dd01ed8_4096tok/predictions_raw.jsonl

Run the following on a CPU machine that has 4B B0 outputs and that archived 8B file:

~~~bash
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/scripts/evaluate_4b_b0.py \
  --predictions /path/to/4B_B0/predictions_raw.jsonl \
  --baseline-8b /path/to/archived/Instruct_B0_0c351dd01ed8_4096tok/predictions_raw.jsonl \
  --baseline-4b-a0 /path/to/4B_A0/predictions_raw.jsonl \
  --output-dir /path/to/4b_b0_evaluation_paired
~~~

The evaluator checks model, condition, the corresponding frozen A0/B0 prompt hashes and input-manifest hashes before paired comparison. It filters the full 45-case 8B B0 output to the selected ten cases. Optional `--baseline-4b-a0` adds **within-4B A0 versus B0** case-matched operation counts, tokens and inference-time diagnostics, and, when private FineBio references and both complete conditions are present, a B0-minus-A0 strict hand+verb F1 difference. These ten selected cases are **not prevalence-representative**. B0's longer observation output must not be mistaken for greater factual understanding.

### 4.3 FineBio annotation agreement, on a private CPU machine only

The B0 evaluator optionally calls the frozen [source FineBio scorer](../../qwen3vl_pilot_v2_20261126/scripts/score.py). Install [CPU requirements](../../qwen3vl_pilot_v2_20261126/requirements_cpu.txt) there, and supply the original private reference file. Do **not** copy it to the GPU inference directory.

~~~bash
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/b0/scripts/evaluate_4b_b0.py \
  --predictions /path/to/4B_B0/predictions_raw.jsonl \
  --baseline-8b /path/to/8B_B0/predictions_raw.jsonl \
  --baseline-4b-a0 /path/to/4B_A0/predictions_raw.jsonl \
  --reference /private/path/official_reference_45.jsonl \
  --output-dir /private/path/b0_official_comparison
~~~

Reports exact full-tuple, hand+verb and verb-only one-to-one micro counts and F1 on original FineBio label annotations. Uses the original clean positive reference subset and an all-positive sensitivity, with annotation-empty clips left as diagnostics. Missing and invalid predictions are **not** silently removed. No automatically assigned "hallucination" based solely on an unannotated action.

### 4.4 Video-reviewed semantic and evidence evaluation

The evaluator also provides **blank** claim, case and independent event templates. Review the original video and sampled frames. The claim queue contains:
- B0 observation statements and their time intervals;
- final B0 atomic operations, including parseable out-of-vocabulary operations from schema-invalid cases;
- other-visible-action records.

For each claim, reviewers can mark visible support (supported / contradicted / insufficient evidence / unreviewed), semantic precision by action/hand/manipulated/affected roles, and corresponding independently reviewed event IDs. No automated semantic parent credits, unsupported-claim judgments, or reviewer-confirmed event omissions are fabricated. Visual support is reported by **record type**, so broad observations do not camouflage errors in atomic operations.

To score verified coverage, mark complete cases and independently annotate visible events. **Observation sentences alone cannot count as successful recovered atomic events.** Only matching supported final operation / other-action claims contribute to the event-proposal coverage metric.

After reviewer files are completed, use the --reviewed-claims, --reviewed-events and --reviewed-cases flags, together with a **new versioned --output-dir**. Never overwrite edited review templates.

### 4.5 Interpretation limitations

A good B0 observation list with missing atomic operations is evidence that at least some relevant visual interpretation was verbalized without successful target extraction. However, even apparently chronological observations may omit or misidentify scene events. Self-reported certainty is not calibrated reliability. A 4B-vs-8B comparison on a selectively chosen ten-case set cannot establish general model superiority.

B0 is a single-call **description-first** prompt, not a two-stage separately trained model. It provides a possible control for future true multistage pipelines, but cannot establish that LoRA specialization, action/event timestamp grounding, scene-wide recall or protocol guidance improves.

## 5. Historical A0 audit gate and final disposition

At initial preparation, A0 auditing was a prerequisite for B0 inference. After A0 produced zero atomic operations in ten cases, one VC_003 B0 smoke was executed. It too was empty, and no full B0 run was approved. Private result export and VM termination are separate operational decisions.

The CPU-only tests and plan remain available for source verification. They are not evidence of semantic performance or an authorization for new GPU runs.

For the A0 audit, inspect the existing 4B A0 per-case status table, raw output and operation content, compared with the archived 8B A0 on the same ten cases. Assess scene content, omission, repetition, out-of-ontology activity and resource cost separately. Do not archive or delete the instance as part of this process.

The next major project implementation, separately approved, remains the **offline video -> timestamped atomic/step events -> evidence-linked execution-log pipeline**, not further exhaustive A0/B0 parameter searching.
