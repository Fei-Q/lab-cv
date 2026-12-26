# LabCV Stage 5: compact procedural representation and incremental progression
Prepared 2026-12-24. No GPU job was launched, no checkpoint was changed, and no repository branch was modified.

## Scientific questions
1. Can a VLM produce compact, machine-readable observations without losing procedural information relative to short natural-language descriptions?
2. Does supplying a bounded history of previous predictions improve cross-window procedural reconstruction, object identity continuity, and downstream queryability without introducing unsupported events or excessive latency?
3. How much of prior runtime came from generation length and cap hits?

This is a validation-stage comparison, not a final protocol verification benchmark, training run, or proof of real-time deployment. The intended output represents observed execution, not FineBio atomic labels or the expected protocol. Error detection requires reliable facts, identity and observability; it is not established by correct syntax or successful count queries.

## CPU latency audit (already executed locally)

The package includes both exact Stage 1 archives from GitHub phase-3, and all Stage 2 archived predictions. 6,065 Stage 1 and 2,880 Stage 2 records were processed. No model is loaded. Reproduce with:

```bash
./stage5.sh cpu-audit
# optional: use alternative Stage 1 exports without modifying bundled inputs
./stage5.sh cpu-audit --stage1 /mnt/disks/labcv/lsv-stage1-v2/runs/stage1/exports --out ./cpu_audit_vm
```

Output: `cpu_audit/` (local copy supplied under `local_cpu_audit/`).
- latency_summary.csv: n/valid/correct, caps, mean/median/p95, tokens, component timings, cap share of runtime and cap/noncap outcomes.
- paired_e5_minus_other.csv: differences on identical task/condition/case IDs; groups remain separate.
- boundary_distribution.csv: original and predicted onset-bin distribution, native/text; empirical majority baseline.
- slowest_cases.csv: raw-response excerpts and timing; case_metrics.jsonl preserves full response and per-case metrics.
- audit_receipt.json: input hashes and provenance. `inputs/PROVENANCE.md` identifies archives.

### Main findings from the completed audit

Native Stage 1:

| Task | E5 mean / median seconds | LabOS7 mean / median seconds | E5 cap hits | E5 time spent on capped cases |
|---|---:|---:|---:|---:|
| Step monitoring | 13.22 / 2.93 | 1.59 / 1.42 | 49/255 | 82.6% |
| Next-step/current-step | 10.51 / 2.57 | 2.27 / 1.94 | 62/512 | 63.9% |
| Mistake detection | 3.52 / 2.93 | 4.96 / 4.12 | 0/246 | 0% |

No capped E5 monitoring answer was correct under the existing official scoring (0/49 and 0/62). Mean noncapped time is 2.85 s and 4.32 s respectively; noncapped does not imply correct. E5's output-token count and measured generation time have Pearson r > 0.999 in the two monitoring tasks. This is descriptive, not proof that shortening answers preserves correctness. The measured generation span includes visual encoding, prefill and decoding; it does not isolate decode. Models used their archived native input processors; cross-family timing is not a hardware-controlled model architecture comparison.

Stage 2 E5 responds with 2 tokens on constrained multiple-choice tasks and hits no such caps; all 12 description trials hit the 128-token cap. Boundary questions contain 18/24 references in 4–8 s, six in 0–4 s, none in the later bins; always-predict-4–8 s yields 75%, compared with E5 17/24 (70.8%). Do not interpret that panel as evidence of precise temporal grounding. Stage 5 avoids target-centered sampling, but does not by itself demonstrate debiasing. A separately approved balanced temporal perturbation test, real aborted actions and negative controls are needed before targeted counterfactual training.

## Stage 5 experimental design

| Condition | Models | Windows | Formats | New calls |
|---|---|---|---|---:|
| 5A independent | M0, E5 | 8 × 3 consecutive 24 s | R0, R1, R2 | 144 |
| 5C incremental | M0, E5 | windows 2 and 3 of same recordings | R1, R2 | 64 |
| **Total full** | | | | **208** |

First-window independent predictions are reused as history seeds, rather than paying for identical calls. Preflight separately runs 8 jobs/model (16 extra calls). No R3, repeat of old 5B prompt experiments, training, oracle history, corrupted history, multiview inputs, LabOS inference, or test split access. Those are distinct follow-ups, not included silently. CPU audit does include LabOS7 as an existing baseline.

### Frozen sampling and inference assumptions
- Use the exact official 30 FPV validation assets from Stage 2 source receipts; SHA256-verify each selected source. No annotations, protocol text, predicted steps, expected operations, or specialist results supplied to the model. Existing videos are unchanged.
- CPU probing verifies source durations and eligibility (at least 73 s). Select eight recordings with coverage of seven protocol IDs, seed 42; prioritize underrepresented participants within protocol, seeded tie order, then a second recording in one protocol. Choose a uniform integer-second starting point across each eligible recording using seed 43, and cut three contiguous nonoverlapping 24 s windows. The final IDs/times are generated on the VM because actual video durations are unavailable locally. The plan freezes every ID, timestamp, file hash, exact configuration, media shape, and code hash; no outcome-based reselection.
- FPV only so Stage 5 can run without the TPV uploads or Stage 4. 4 FPS, 96 frames/window, letterboxed 448×448 H.264 CRF18; all comparisons reuse exactly the same prepared videos. Runtime verifies 9,408 visual tokens/window (Qwen3 patch=16, temporal patch=2, merge=2). This is a chosen controlled budget, not a proven optimum; 4 FPS may omit brief actions.
- Archived M0/E5 Qwen3-VL-4B-Instruct base, pinned revision and adapter checksums; same Qwen3 environment as Stages 3/4, BF16 SDPA batch 1, greedy max 768 new tokens. No server-constrained decoding. Format prompts differ in grammar instructions and token length. Measure input and output token counts; results compare complete representation/prompt designs, not an isolated causal effect of serialization syntax.
- Illustrative JSON in each prompt is invented FORMAT-ONLY text, not a genuine labeled training-video demonstration. Strict JSON parsing, plus a tiny explicit unambiguous alias map; no LLM cleanup or synonym guessing. Raw JSON syntax, strict schema adherence, and normalized usability reported separately. A parse failure is recorded without automatic semantic retry. Runtime failures stop and can resume.
- Do not tune on the held-out test split. Eight recordings are a pilot; three windows from a recording are correlated, as are outputs from the same clip. Present matched per-recording differences and descriptive statistics; do not treat 208 calls as independent observations.

## Representations

All describe the same observed content. Timestamps local to the current clip in seconds; status seen/uncertain. Use only scientifically meaningful detail, no implied liquid transfer from handling, no hidden substance, quantity, intent or success.

**R0: natural-language event list (control).**

```json
[[2,4,"opens a tube","seen"],[4,7,"brings pipette toward tube","seen"]]
```

**R1: parameterized operation.** Small set of procedural verbs and typed arguments, flexible open-vocabulary entity descriptions, explicit fallback `other` + note. Eg:

```json
{"new":{"e1":"tube","e2":"pipette"},"events":[[2,4,"open",{"target":"e1"},"seen"],[4,7,"move",{"target":"e2","destination":"e1"},"seen"]]}
```

**R2: temporal relation graph.** Compact subject/predicate/object edges, unary transitions use null object, unlisted predicates use `other: literal phrase`. Eg:

```json
{"new":{"e1":"tube","e2":"pipette"},"events":[[2,4,"e1","opened",null,"seen"],[4,7,"e2","moved_to","e1","seen"]]}
```

Examples are synthetic illustrations, not observations. Operation list and role requirements in schema.py. R1 supports explicit multiargument relations; R2 emphasizes compact binary edges and may require multiple facts to represent multiargument operations. This is an expressiveness tradeoff. Entity names remain open vocabulary. Unambiguous operation spelling aliases are normalized and counted; semantic synonyms, entity names and scientific distinctions are not collapsed by heuristics. No new event yields [] for R0 or {"new":{},"events":[]} for R1/R2. Null unresolved roles allowed only with uncertainty (unary graph objects are structurally null).

### Incremental history
- At each clip, current response emits new entities and only newly observed local events. Past identities are reused only when supported by continuity.
- Deterministic Python assigns sequence-relative absolute event times, window/event IDs, preserves raw output and full append-only ledger, and exposes only a bounded state to the next VLM call (up to 12 recent events, 48 entities, 4,000 serialized characters). Excluded entities cannot be referenced or reused, and omitted counts are explicit. Local clock resets per window; no timestamps predicted outside the clip. The source recording anchor is separately recorded.
- Invalid predecessor: explicit gap, continue with last usable ledger; do not pretend a successful empty observation.
- No automatic identity merging, event deduplication or state correction. History may propagate wrong identities or omit a continuing event; evaluate this. Past predictions are not ground truth. The full sequence ledger and exact history prompts are retained. Three windows assess local progression, not long-duration memory or cross-session identity.
- We do not count pickup plus putdown as aspirate/dispense. A no-transfer example is explicitly discussed in all prompts. This is an instruction, not a learned debiasing effect.

## VM commands

Transfer and unzip the package into home, then:

```bash
cd ~/stage5_package
./stage5.sh test                  # optional local CPU tests (synthetic video)
./stage5.sh cpu-audit             # optional, already completed locally
./stage5.sh prepare               # CPU only, uses existing FPV validation media
```

Prepare writes under /mnt/disks/labcv/lsv-stage5-v1. Check `source_manifest.json` and `plan.json`, which print selected recordings, anchor times, and plan SHA. Requires ffmpeg/ffprobe, system Python 3.9+, existing validation media and at least 10 GiB free reserve. Media preparation is idempotent with exact receipts; source or configuration changes require a separate run directory. Existing data and archived models are not overwritten.

**When GPU 0 is free** (do not overlap Stage 4 or other GPU evaluations):

```bash
R=/mnt/disks/labcv/lsv-stage5-v1
PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)
./stage5.sh preflight --gpu 0 --approve-plan "$PLAN"
./stage5.sh report --phase preflight
# Inspect $R/logs and $R/report-preflight/summary.csv before continuing.
./stage5.sh evaluate --gpu 0 --approve-plan "$PLAN"
```

Preflight checks pinned environment/model, exact visual budget and runtime, displays raw output and validity for each model/arm. If any arm has zero normalized-valid preflight responses, full run is blocked by default; inspect outputs and choose whether to measure failures as-is (`--accept-invalid-preflight` explicitly) or create a revised plan in a new directory. No auto prompt changes or retries of invalid output. Model loading and GPU inference not tested locally. Use the existing Qwen3 environment, no new installs/downloads.

In another terminal:

```bash
cd ~/stage5_package
./stage5.sh monitor
# optional: inspect active.json or tail the worker log identified there
```

Re-run evaluate using same plan hash to resume; completed job IDs including invalid-format successes are skipped. Runtime errors remain in DB until a retry succeeds. GPU launch locks include known Stage1–4 coordination locations, but they cannot detect unrelated processes; check nvidia-smi manually. Per-model runtime estimates exclude model loading and other models.

After completion:

```bash
./stage5.sh report
./stage5.sh export
```

Report includes raw predictions, summary, history paired contrasts (history minus independent on same windows), count queries ready for review, and accumulated ledgers. Export ZIP includes plan, receipts, code, logs, consistent SQLite backups, reports, reference templates (not video media). Do not treat partial run as full. Existing manual review CSVs are preserved; if partial report inventory changes, use a fresh --out directory.

## Evaluation beyond syntax

1. **Freeze independent reference facts first** (watch the original FPV sequence and 448px model input; assess recoverability). In run/reference_windows.csv mark complete_review=yes and visible reference_fact_count. In run/reference_facts.csv enter visible procedural facts with unique fact IDs per window, time, actor/object roles and observability=visible or indeterminate. Count semantically meaningful facts at consistent granularity, not exact FineBio action labels or JSON row counts. Use indeterminate for visually unrecoverable facts; do not score as missing visible facts. Fact definitions must be fixed before reviewing predictions. A zero-fact window is valid only after viewing.
2. **Review prediction claims** in report-full/blind_review.csv without opening review_key_PRIVATE.csv. Each row contains a response, clip path, and needed entity context. The output format and presence of history context cannot be fully blinded; model and arm labels are hidden in the key. Split assertions into common atomic *semantic facts* (different from FineBio labels); count supported, unsupported, and indeterminate claims. Use matched_fact_ids (semicolon-separated unique reference IDs), mark review_complete=yes, and record uncertainties. Review raw content even for invalid syntax; usable recall penalizes unusable records. Match only reference facts with correct relevant roles/time/semantics. Do not assign unsupported merely because reference annotation is absent: independently inspect video. Reference and prediction reviews should ideally use separate reviewers or separated sessions.
3. **History review** in history_identity_review.csv: compare with prior and current video for correct, incorrect, unresolved and missed entity reuse; repeated old events versus genuine continuation; unsupported carryover. Mark complete and integer counts. No automatic object identity propagation correctness claim.
4. **Deterministic queryability**: in count_query_reference.csv enter independently reviewed expected count of visibly confirmed operations for comparable predicates; leave unanswerable/unreviewed queries blank. Zero is a legitimate reviewed count, not a default. Code directly counts seen predicates from parsed R1/R2 without language model or parsing free text. R0 has no comparable deterministic operator; report as unsupported by this query interface. Query scores combine extraction and schema expressiveness, including losses from aggregation such as R1 transfer versus separate aspirate/dispense. Exclude uncertain events from certain counts; counts are observations, not proof that an event did not occur. This pilot does not implement SOP constraint matching or certify scientific error detection.
5. Score review and export again:

```bash
./stage5.sh score-review
./stage5.sh export
```

Outputs: raw and usable fact recall, judged precision, indeterminate rate, semantic matched history differences, count-query accuracy, history identity review. Report review coverage and per-recording paired results, and inspect unsupported claims alongside latency. Do not compute "accuracy" from syntax or annotation matching alone. If no manual review has been completed, semantics remain unevaluated.

### Decision criteria for subsequent training (not run)
Select the compact representation with comparable reviewed factual recall/precision to R0, low unsupported content, useful deterministic query coverage, acceptable p95 latency and fewer cap hits. Compare history specifically against independent predictions on windows 2/3. A history improvement does not establish resistance to corrupted history. Evaluate a controlled oracle/corrupted-history contrast later, plus temporally re-anchored clips and real pickup-without-use negatives. Only then design targeted adapter training with independently reviewed labels and varied timings; hold test videos untouched.

## Local verification
`LOCAL_TESTS.txt`: nine tests passed, using synthetic silent video and simulated model outputs, not real FineBio footage. CPU audit completed against real archived Stage 1/2 predictions. Source duration selection, FFmpeg on actual sources, observed semantic accuracy and model/schema adherence require VM execution and visual review. No GPU run was initiated.
