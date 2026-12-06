# Qwen3-VL-4B-Instruct A0: ten-case paired diagnostic (2026-11-27)

**Final status (2026-11-27):** The A0 one-case smoke and ten-case full run completed on Vast.ai. All ten were schema-valid, but no atomic operations were generated; nine cases returned entirely empty arrays. Further 4B A0 experiments were stopped. See the [consolidated findings and decision](../../findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md). The commands and pre-run protocol below are preserved for reproducibility, not a new execution authorization.

**Scientific question:** Using exactly the existing Qwen3-VL-8B A0 frame inputs and frozen A0 prompt, does 4B-Instruct retain enough object, hand and atomic-action understanding to be a useful, lower-cost **offline** backbone? How do its quality, output reliability and resource costs compare with archived 8B A0?

**Not established by this test:** A general model-size ranking, full scene comprehension, natural-window event discovery, event-boundary accuracy, procedural reasoning, or a complete offline execution log. It is a deliberately small, nonrandom development diagnostic.

Related decisions: [November 27 architecture](../../../../docs/archive/historical_decisions/2026-11-27_ACTIVE_streaming_compatible_offline_labcv_architecture.md) and [frozen 8B pilot findings](../../findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md). The user subsequently prioritized **offline only** for the next implementation phase; online streaming and AR assistance are deferred.

## 1. Experimental design

Reused, unchanged:
- [Original Qwen3-VL pilot inference implementation](../../qwen3vl_pilot_v2_20261126/scripts/infer_ab_v2.py), including verified video tensors, raw generation logging, model-load and runtime metrics, and atomic JSON schema.
- [Frozen A0 prompt](../../qwen3vl_pilot_v2_20261126/prompt_versions/test_v2/README.md) composed from the common contract and A0 V3. Exact composed prompt SHA256: **2da58b39bd9700e9f8e9ac7e175a28c481c340e9ea237a63c435905f617560bb**.
- Original staged **3-second, 24-frame, 8-FPS, 448-pixel** validation video inputs, with frame SHA256 checks and unchanged original event references.
- Existing [strict FineBio scorer](../../qwen3vl_pilot_v2_20261126/scripts/score.py), preserved for comparison rather than silently modified. The existing 8B A0 predictions are reused, not rerun.

New:
- [Frozen diagnostic selection](config/selected_cases_v1.json).
- [Model runner](scripts/run_4b_a0.py): plan, smoke and full ten-case run.
- [Expanded CPU evaluator](scripts/evaluate_4b_a0.py) and [synthetic tests](tests/test_evaluate_4b_a0.py).

| Parameter | Frozen/default choice |
|---|---|
| Model | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), not Thinking |
| Checkpoint | HF revision **resolved to immutable SHA** before model load and stored in run config. Optional revision override for reproducibility |
| Baseline | Archived Qwen3-VL-8B-Instruct A0, revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |
| Dataset | FineBio **validation**, targeted ten clips from five participants, 8B known failures and positive controls |
| IDs | VC_003, VC_006, VC_013, VC_036, VC_053, VC_067, VC_070, VC_086, VC_097, VC_124 |
| Frames | 24 staged JPEGs/clip at 8 FPS, source 448-pixel clips, identical old input contract |
| Prompt | Original A0 V3 direct operations, no demonstration |
| Model output | Operations with verb/hand/manipulated/affected plus time-bounded other visible actions |
| Sampling | Greedy decoding, seed 20261126, 4096 max new tokens |
| Precision | NF4 4-bit with bfloat16 compute by default; bf16 alternative only if separately approved |
| GPU | Ideally same GPU class as prior 8B measurements, e.g. RTX 4090 |
| Scope | Single technical one-case smoke, then 10 A0 cases. No B0 or additional prompts |

**Selection rationale:** VC_003 is an early ordinary anchor; VC_006 has no FineBio annotation but is not confirmed action-free; VC_013 tests object identification; VC_036 tests repetitive output pathology; VC_053 tests simultaneous hand activity; VC_067 tests tube/well object relation; VC_070 tests plate/hand recognition; VC_086 visibly includes writing outside the restricted verbs; VC_097 adds participant diversity; VC_124 includes an out-of-vocabulary hold case. This set deliberately **overrepresents 8B-diagnostic failures** and must not be interpreted as prevalence-random.

**A0 limitation:** Final atomic operations have **no start/end time fields**. Atomic temporal IoU, event-boundary error and full temporal reconstruction cannot be computed from these outputs; the evaluator marks them **null**, rather than inventing timestamps. This study cannot validate the next full-video temporal-output contract.

## 2. Run on your existing VM

Prerequisite: the original 45-case **label-free staged frame package** exists at **/workspace/pilot_v2/frames** and GPU Python dependencies are installed as for the 8B run. Do not copy private FineBio reference labels to the GPU VM.

From your cloned repository:

~~~bash
cd /workspace/lab-cv
git pull --ff-only

# CPU-only synthetic tests (no GPU model download/inference).
python -m unittest discover -s experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/tests -v

# CPU-only staged-frame hash and experiment validation.
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/run_4b_a0.py --action plan

# Explicit GPU one-case test on VC_003.
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/run_4b_a0.py --action smoke

# If smoke is sound: explicit GPU 10-case A0 diagnostic (ONLY A0).
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/run_4b_a0.py --action run
~~~

The **plan** action validates input/frame hashes and the prompt, but never resolves/downloads the HF checkpoint or loads a GPU model. The **smoke** and **run** actions resolve the model reference to an immutable SHA before execution, and snapshot the prompt and case-selection file. The runner uses the original inference script's preflight flag solely to allow a selected subset smaller than 45; predictions are still real and can be evaluated.

The runner will write under:

~~~text
/workspace/pilot_v2/qwen3vl_4b_a0_20261127/
  smoke_A0_4B_<modelSha12>_<selectionSha12>_4096tok_nf4_4bit/
  run_A0_4B_<modelSha12>_<selectionSha12>_4096tok_nf4_4bit/
    selected_cases_v1.json
    prompts_snapshot/{common_contract.txt,A0_direct.txt}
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

The automatic evaluation following inference is **CPU-only and label-free**. All raw generated outputs, including failures, are retained.

Optional CLI flags: **--package /path/to/frames**, **--output-root /path/to/results**, **--revision <immutable-SHA>**, **--max-new-tokens 4096** and **--quantization nf4_4bit**. Keep the frozen defaults for comparability. If restarting an interrupted run, supply the originally printed SHA and keep the selection/configuration unchanged. Runtime-error records are saved and should be investigated rather than silently discarded.

To find and archive the output before terminating the VM:

~~~bash
find /workspace/pilot_v2/qwen3vl_4b_a0_20261127 -name predictions_raw.jsonl -print
tar -czf /workspace/qwen3vl_4b_a0_results.tar.gz -C /workspace/pilot_v2 qwen3vl_4b_a0_20261127
ls -lh /workspace/qwen3vl_4b_a0_results.tar.gz
~~~

## 3. Revised expanded evaluation: what is automated

There is **no single weighted semantic F1** imposed by this project. The evaluator reports independent axes and clearly identifies what was and was not adjudicated.

### 3.1 CPU operational evaluation with no reference labels

The inference runner automatically invokes the new CPU evaluator, producing:
- expected/saved/missing/error/truncated case counts, strict A0 JSON/schema validity, and valid operation counts;
- other visible activity coverage, exact repeated-operation tuple counts as a **diagnostic only**, total generated tokens, total/median/mean inference time and maximum reported GPU memory;
- per-case operational table and prediction-level visual review templates;
- explicit **atomic temporal IoU = null**, because original A0 operations do not have timestamps;
- no unsupported claim, hallucination or negative event labels manufactured from FineBio omissions.

The raw model output contains actual format mistakes, even if its claimed activity could be visually correct.

### 3.2 Paired existing 8B A0 outputs

On a CPU environment with both raw prediction files:

~~~bash
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/evaluate_4b_a0.py \
  --predictions /path/to/4b_run/predictions_raw.jsonl \
  --baseline-8b /path/to/8b_full_A0/predictions_raw.jsonl \
  --output-dir /path/to/evaluation_cpu_paired
~~~

The evaluator filters 8B's 45 rows to the ten frozen case IDs; checks both model IDs, A0 prompt and stage manifest SHA; and reports status, duplicate diagnostic, token/time/VRAM per model. An incomplete 4B run is marked incomplete. Timing comparisons from different GPU/precision/software setups are qualified.

### 3.3 Original FineBio label agreement (PRIVATE CPU only)

**Do not upload this reference to the GPU inference machine.** With the original **private_reference/official_reference_45.jsonl**:

~~~bash
python -m pip install -r experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/requirements_cpu.txt
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/evaluate_4b_a0.py \
  --predictions /path/to/4b_run/predictions_raw.jsonl \
  --baseline-8b /path/to/8b_full_A0/predictions_raw.jsonl \
  --reference /private/path/official_reference_45.jsonl \
  --output-dir /path/to/evaluation_official
~~~

We reuse the frozen original scorer for **exact verb+hand+object tuple**, **hand+verb**, and **verb** one-to-one micro P/R/F1. The primary eligible subset is **positive cases without any boundary-partial reference**; the all-positive sensitivity is reported separately. Missing or invalid outputs become zero valid operation predictions; annotation-empty clips are not automatically true negatives. A 4B-minus-8B strict hand+verb F1 delta is emitted only if both ten-case prediction sets are present.

The previous scorer's coarse object-family matching uses an **unreviewed heuristic**, not an approved semantic taxonomy or graded score. Its per-case diagnostic remains identifiable as such. Do not interpret unmatched predicted operations as visually false based on official labels alone.

### 3.4 Video-adjudicated semantic and evidence evaluation

The evaluator produces three template files:

**1. reviewed_events_template.csv:** Before looking at model outputs where possible, survey each source clip and record every independently established relevant event, including those unannotated in FineBio. Add case_id, unique event_id, event kind (atomic/other), observability (visible/uncertain/unrecoverable), source-relative start_s/end_s and description. A partial or occluded action may remain uncertain.

**2. case_review_template.csv:** Mark complete_video_review=yes *only* after the clip has been reviewed for event completeness; otherwise leave no. Sampled-frame and source-rate review status are recorded separately.

**3. claim_review_template.csv:** Inspect valid output claims from both 4B and 8B, preferably after independent video review and with model IDs blinded where practical. Record:
- **visual_support:** supported, contradicted, insufficient_evidence or unreviewed;
- **semantic tiers** separately for action, hand, manipulated object and affected object: exact, parent, related, incorrect, unknown, not_applicable, unreviewed;
- **matched_event_id:** reference to the independent video event inventory for supported corresponding events;
- reviewer, source-rate check and notes.

Here **parent** denotes a correct broader semantic family but missing or erroneous fine identity; **related** denotes relevant association without demonstrated equivalence; **incorrect** denotes wrong action/object/role; **unknown** is not necessarily wrong; **not_applicable** differs from a missing but relevant object. Hand roles generally use exact/incorrect/unknown rather than a fabricated hierarchy.

No arbitrary numeric partial-credit weights are assigned. Among visually supported claims, count the tier distribution for each component. Report support/contradiction/insufficient evidence separately, with the denominator of reviewed and visually resolvable claims. These measurements are not population error rates if review selection is nonrandom.

For clips marked completely reviewed, report **visible event proposal coverage** as the fraction of independent visibly confirmed event IDs linked to at least one supported prediction, deduplicated by event ID. This is not exact semantic F1. No visual review equals **unscored**, never perfect or failed.

When finished, copy reviewed templates to independently versioned files. Rerun in **another output directory**:

~~~bash
python experiments/qwen3vl_comparisons/qwen3vl_4b_20261127/a0/scripts/evaluate_4b_a0.py \
  --predictions /path/to/4b_run/predictions_raw.jsonl \
  --baseline-8b /path/to/8b_full_A0/predictions_raw.jsonl \
  --reference /private/path/official_reference_45.jsonl \
  --reviewed-claims /private/path/claims_review_v1.csv \
  --reviewed-events /private/path/events_review_v1.csv \
  --reviewed-cases /private/path/cases_review_v1.csv \
  --output-dir /path/to/evaluation_reviewed_v1
~~~

The script refuses to overwrite a changed review/evaluation CSV in an existing output directory, and checks that claim identifying fields are unmodified and matched event IDs exist in the independent reference.

**Not measurable by this A0 diagnostic:** exact atomic timestamps, complete scene narrative semantics, full procedural-step understanding, offline full-recording recall, real-time timeliness, reliability of scientific chemical/volume claims, or retrospective protocol-error detection.

## 4. Decision gate following the small run

Consider 4B for a later LoRA or offline baseline if it is materially cheaper and retains the visually supported actions, hand/object relationships and general interactions needed for event reconstruction. Keep 8B if 4B systematically misidentifies visible laboratory objects or omits key actions. Do not choose solely by the tiny selected-set FineBio F1, JSON compliance, or speed.

This test has **ten intentionally selected clips, not a blinded representative benchmark**. Stop here unless the outcome raises a specific issue consequential to an implementation decision. The next separate implementation task is a **working offline whole-video event/step/evidence-log pipeline**, with naturally sampled windows and a time-aware canonical event contract. Neither this run nor the original A0 schema implements that pipeline.

## 5. Reproducibility and approval

- Preserve exact 4B revision, 8B reference revision, frame hashes/source intervals, prompt SHA, run configs, raw/invalid/truncated generations, seed, software, GPU and elapsed cost.
- Keep original FineBio train/validation/test partitions and historical predictions unchanged; source reference annotation remains private.
- Do not treat annotation silence as proof of no visible action or valid but out-of-ontology motion as hallucination.
- This script package was explicitly requested. It **does not authorize the assistant to launch GPU inference or subsequent model-training experiments**.
