# Qwen3-VL expanded atomic-action pilot, contract v2 (2026-11-26)

> **Centralized findings:** [Expanded zero-shot pilot findings](../findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) and [cross-run decision](../findings/SUMMARY_AND_DECISION.md). The linked report describes actual runs, while the original plan below is retained for historical reproducibility.

> **Current pilot decision, 2026-11-27:** The initial vanilla-model comparison uses **A0 direct (V3)** and **B0 hand-state (V4)** only, across Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking. **C0 graph-first is dropped from this pilot** because its zero-shot task execution was unstable. Historical C0 prompts, scripts and outputs are preserved, but the current pilot runner cannot launch C0. See [test_v2 protocol](prompt_versions/test_v2/README.md), [smoke runner](scripts/run_prompt_test_v2.sh), and [explicit full-pilot launcher](scripts/run_pilot_ab_v2.sh).

> The material below describes the original 2026-11-26 three-condition plan and is kept for provenance. In particular, its C0 scope and statements about deferring Thinking are superseded by the current pilot decision.

> **One-shot A1/B1 preparation (2026-11-27):** A genuine training-video demonstration bundle is available separately as `finebio_one_shot_TR010_v1.zip`. [Setup, file layout and review status](prompt_versions/one_shot_v1/README.md), [one-shot inference script](scripts/infer_one_shot_v1.py), [opt-in runner](scripts/run_one_shot_v1.sh). This does not change or launch the frozen zero-shot A0/B0 pilot. C0 remains excluded.

**Status (historical):** Prepared and CPU-tested, **not GPU-preflight-validated and not authorized for scored inference**. This directory is independent of the superseded five-recording Qwen selection script. Source selection (45 cases) is approved; fine-grained action references are *original FineBio labels, not independently verified full visual truth*.

## Scientific question

For a fixed, frozen Qwen3-VL-8B-Instruct model on identical 3-second/8-FPS/448px clips, compare:

- `A0`: direct video-to-atomic operations;
- `B0`: visual observations in chronological order, followed by operations in one call;
- `C0`: sparse, timestamped entity-relation graph, followed by operations in one call.

All three produce the **same final** `operations` contract (verb, hand, manipulated, affected), plus `other_visible_actions` for visually established non-FineBio activity. The final atomic verb vocabulary is FineBio's ten verbs. Object names and intermediate graph relations are open-form. The graph is intended to represent **observed evidence** rather than a protocol-inferred narrative. This is a controlled prompt/system comparison, **not** a causal experiment isolating graph reasoning from text length or token budget.

`A1/B1/C1` genuine one-shot, `Thinking`, higher FPS, finetuning and multi-call pipelines are **deferred**. `TR_010` (P02_04_01) and `TR_003` (P01_01_02) are candidate training demonstrations, not certified final example annotations. No demos enter the zero-shot inference archive.

## Source data and audit

Approved validation set contains **45 cases** across **23 recordings / five participants**, **41 annotation-positive**, **four annotation-empty diagnostics**, 151 official event mentions (130 wholly contained and 21 boundary-partial across 18 cases). The candidate set is coverage-enriched, not a prevalence-random sample. Individual participants and recordings contribute multiple correlated cases. Seven validation MP4s could not be screened in the prior selection because of a 256 MiB provider limit. FineBio annotations for those 30 videos were inventoried.

The earlier assistant-generated v1 pilot ZIPs and 45-clip review ZIP **were not mounted in this current session**, and were not found in the connected Columbia Drive results folder. We reconstructed the same IDs, participant/protocol counts, verb totals and clip boundaries from FineBio source annotations and the documented selection algorithm. This is a **reconstructed v2 contract**, not a cryptographically identical v1 artifact. The user-approved 45 short-clip ZIP must be supplied (or regenerated from the exact original source MP4s) before staging and full-source checks. **Do not silently replace these 45 clips with different material.**

The reconstruction discovered 34 training candidates versus 32 previously reported. All four preferred demonstration IDs and timings matched, but the candidate pool discrepancy is retained as provenance and not treated as identical selection history.

## Layout

```text
experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126/
  prompts/                shared task and three condition-specific exact prompts
  schemas/                machine-checked output JSON schema
  config/                 intended runtime settings; record actual model revision
  manifests/              approved 45 case IDs, metadata, **no labels**
  scripts/stage_inputs.py CPU frame extraction and archive validation
  scripts/infer.py        frozen, resumable single-condition Qwen inference
  scripts/score.py        CPU annotation-agreement reports + review queues
  scripts/compare_conditions.py  paired comparisons across three reports
  tests/                  CPU unit tests
  docs/                   graph semantics, evaluation policy, exact transfer workflow
```

**Not in GitHub:** `private_reference/official_reference_45.jsonl`, reviewed labels and original videos; keep private. An independent private ZIP is created for scoring and provenance. Never put any reference answer on the GPU VM. The GitHub *public* file `manifests/selected_45_label_free.jsonl` intentionally has no expected action classes, per-case event counts, positives/negatives or annotations.

## CPU validation, packaging, and transfer

On a CPU computer or Colab, using the approved downloaded selection ZIP:

```bash
cd experiments/qwen3vl_comparisons/qwen3vl_pilot_v2_20261126
python -m pip install -r requirements_cpu.txt
python -m unittest discover -s tests -v
python scripts/stage_inputs.py \
  --source /path/to/labcv_pilot_45_case_screening_review_lite.zip \
  --manifest manifests/selected_45_label_free.jsonl \
  --output /path/to/pilot_inputs_45 \
  --archive /path/to/pilot_input_45.tar.gz --require-45
python scripts/stage_inputs.py --check-only --output /path/to/pilot_inputs_45 --require-45
```

Staging checks the 3-second/8-FPS/448px files and extracts **1,080 JPEG frames**. Archive contents contain only those frames, checksums, a manifest and freeze metadata. To complete a reproducible freeze, compare the approved source ZIP/MP4 hashes and annotate the reviewed reference status separately; source ZIP hashes for this session cannot be inferred from the missing earlier artifact.

For detailed VM paths, SSH upload steps, preflight templates and CPU scoring commands see [`docs/GCP_TRANSFER.md`](docs/GCP_TRANSFER.md).

## Evaluation protocol

Run only after distinct preflight authorization, first with Instruct. Report:
1. Strict source-label event-level F1 on **23 annotated-positive, boundary-complete clips**, plus verb+hand and verb-only metrics. These are **annotation agreement**, not real-world action correctness.
2. Sensitivity analysis on all 41 annotation-positive clips, with 21 partial events excluded from recall and separate partial-shield matching for additional predictions.
3. Four annotation-empty clips reported as diagnostics only, without assigning a true-negative accuracy. The writing clip is not empty of actual activity.
4. Parent-level object compatibility and unknown/abstention rates as separate diagnostics. **Do not claim numeric semantic partial credit is validated** until mapping is reviewed.
5. Human review queues for video-supported but unannotated actions, incorrect relation edges, missing events, uncertainty, ordering and hallucination adjudication. Do not fabricate gold graph labels from atomic verbs.
6. Per-case paired comparison across A0/B0/C0, output validity/truncation, resources (time, tokens, VRAM). Primary paired analysis includes failed/invalid outputs; all-condition-valid comparison is a sensitivity only.

No scores justify a claim that VLMs cannot understand laboratory scenes generally. Additional scene-captioning, grounding, and procedural studies remain broader research scope.

## Safety and provenance

- Keep originally annotated references immutable and version reviewed corrections separately.
- Do not infer an absent operation from an annotation gap, or a liquid transfer from pipette presence.
- Save **all** raw outputs including invalid/truncated, plus exact prompt, model SHA, resolved dependency versions, input frame hashes, and runtime configuration.
- Do not run old Condition B in `experiments/qwen3vl_comparisons/qwen3vl_selection_20261126`; it means something different from B0 here.
- No script or documentation in this directory is permission to incur GCP charges. Request explicit authorization after checking code, prompt and source package on CPU.