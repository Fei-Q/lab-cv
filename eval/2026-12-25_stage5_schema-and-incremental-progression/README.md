# Stage 5: inference efficiency, structured outputs and history

**Completed 2026-12-25 UTC:** CPU audit of 8,945 previous records; V1 exploratory preflight only; V2 completed 256/256 planned outputs (128 M0, 128 E5, inclusive of 60 preflight outputs). Official validation split only. No VLM or specialist training, no final test evaluation.

## 1. Motivation and CPU audit

E5 had comparable overall non-boundary LSV monitoring agreement to LabOS7 (121/268 vs 122/268 on the Stage 2 result scope discussed earlier), but much slower inference on some tasks. The CPU audit isolates generation-limit behavior rather than attributing latency to model size or video encoding alone.

Reproduce from exact private V1 VM package. Its frozen inputs include 6,065 Stage 1 and 2,880 Stage 2 records. No new inference.

| Stage 1 native task | E5 mean / median s | LabOS7 mean / median s | E5 cap hits | Share E5 time on capped outputs |
|---|---:|---:|---:|---:|
| Step monitoring | 13.22 / 2.93 | 1.59 / 1.42 | 49/255 | 82.6% |
| Next/current step | 10.51 / 2.57 | 2.27 / 1.94 | 62/512 | 63.9% |
| Mistake detection | 3.52 / 2.93 | 4.96 / 4.12 | 0/246 | 0% |

Capped E5 outputs scored 0/49 and 0/62 in the two monitoring tasks. Noncapped means 2.85 s and 4.32 s respectively; these outputs are not necessarily correct. Output-token count and measured generation span correlate >0.999 on those tasks; the measured span includes vision encoding, prefill and decoding. Timing across different input processors and model families is descriptive. Stage 2 constrained MCQ typically generated two tokens; all 12 E5 description trials hit the 128-token cap. Boundary reference distribution: 18/24 onsets 4–8s and 6/24 0–4s, majority baseline 75% vs E5 17/24 (70.8%); no convincing evidence of visually grounded localization. This motivates controlled action-speed, pause, and aborted operation tests, not a claim that the model has already unlearned timing priors.

## 2. V1: direct visual event experiments (superseded, not a full comparison)

Original V1 asked video-only models to produce natural-language event lists with time/status (R0), parameterized operations with entity IDs and named roles (R1), or a temporal subject-predicate-object relation graph with entity IDs (R2); R1/R2 also evaluated optional predicted history. These are not the same schemas as the identically named V2 arms. No protocol or specialists provided. 24 FPV windows across eight trials, three contiguous windows per trial; 4 FPS, 448x448, 9,408 visual tokens, 768-token output cap. Full plan 104 jobs/model (208 total) plus eight preflight/model. User terminal plan SHA c72cc8aed29e69409180d8c3695e1de0a7f264d4e306821dfdbf30c889b9dc9b.

Reported preflight normalized validity (terminal transcript, not recovered raw archive):
| Model | R0 independent | R1 independent | R2 independent | R1 history | R2 history |
|---|---:|---:|---:|---:|---:|
| M0 | 2/2 | 0/2 | 1/2 | 1/1 | 1/1 |
| E5 | 0/2 | 0/2 | 0/2 | 1/1 | 1/1 |

This is a task/serialization mismatch screen, not evidence of a semantic ceiling. Unknown direct perception performance; V1 full run not verified and not represented as completed. V2 redesign explicitly returns to the original working E5 semantics, avoids arbitrary new position/identity codes, retains specialist/context inputs, and changes visual preprocessing. V1 and V2 metrics therefore cannot isolate the effect of schema alone. V1 source and CPU audit are preserved in v1/. Complete V1 GPU archive not recovered.

## 3. V2 executed controlled comparison

- 8 validation trials, 5 participants, 7 protocols; same V1-selected 24 consecutive windows, 24s each. Frozen selection before model outcomes. Native 4 FPS 768x576, 96 frames/window, 20,736 visual tokens, same model-facing native SOP and fallible AF/MS hypotheses; no spatial evidence. BF16 instead of historical E5 NF4, SDPA, greedy, max 1,408 new tokens. M0 and E5.
- R0 native steps+corrections; R0_short same schema asks for shorter descriptions; R1 named step records without correction array; R2 same conceptual fields as R1 but positional arrays. R1/R2 use trained vocabulary. No model-generated administrative IDs. R1 and R2 are serialization comparison, and R0_short to R1 more directly contrasts removal of correction-generation instruction.
- R1/R2 history gets previous **predicted** observations from the same trial and representation, bounded 12 timed records/4,000 serialized characters; gaps for unusable earlier windows. No reference history. First window uses independent prediction. Subsequent model emits current-window steps, not incremental deltas; no automatic reconciliation, persistence across full recordings, or protocol validator in V2.
- 24 x four independent plus 16 x two history = 128 jobs/model. Preflight first three recordings, first two windows, 30/model, reused in full. Initial V2 prepare missed SciPy; dependency satisfied before successful preparation. Keep Python interpreter override if needed. Preflight invalid arms blocked full by default; operator explicitly accepted invalid preflight so format failures remain measured, not excluded. E5 completed first, then M0. No concurrent GPU workload.
- Evaluator: same-label one-to-one temporal IoU match at 0.3/0.5/0.7; recovered rows may score despite malformed full structure; strict invalid/unfinished response contributes no predicted steps. Object and description overlap are lexical/reference agreement, not validated visual truth. B0 deterministic assembly of local specialist hypotheses. Recovery/damage measured against baseline matched/unmatched references. Shorter descriptions may be penalized lexically even when semantically sufficient.

Example R1 (illustrative, not an actual response):
```json
{"steps":[{"step":"add_pbs","time":[24.0,30.5],"objects":["blue_pipette","cell_culture_plate"],"desc":"Dispense PBS into plate.","flag":null}]}
```
R2:
```json
{"steps":[["add_pbs",24.0,30.5,["blue_pipette","cell_culture_plate"],"Dispense PBS into plate.",null]]}
```
Slots: native label, recording-relative start, end, objects, description, qualification. Use null only according to original contract. Explicit correction array retained solely in R0 variants. Code computes baseline-to-final differences.

## 4. V2 full results

| Model | Arm | Completed valid | Recovered F1@.5 | Strict F1@.5 | Recovered F1@.7 | Mean tokens | Mean s |
|---|---|---:|---:|---:|---:|---:|---:|
| E5 | R0 | 22/24 | 80.67 | 76.11 | 75.63 | 467.4 | 25.05 |
| E5 | R0_short | 19/24 | 75.44 | 69.16 | 70.18 | 448.8 | 24.25 |
| E5 | R1 | 24/24 | 83.61 | 83.61 | 73.77 | 298.8 | 17.93 |
| E5 | R2 | 0/24 | 0 | 0 | 0 | 206.9 | 14.13 |
| E5 | R1 history | 16/16 | 85.37 | 85.37 | 70.73 | 300.7 | 18.23 |
| E5 | R2 history | 0/16 | 0 | 0 | 0 | 143.5 | 11.55 |
| M0 | R0 | 1/24 | 5.33 | 0 | 5.33 | 764.5 | 29.88 |
| M0 | R0_short | 2/24 | 2.20 | 0 | 0 | 815.3 | 31.69 |
| M0 | R1 | 9/24 | 1.40 | 1.83 | 1.40 | 234.3 | 11.96 |
| M0 | R2 | 0/24 | 0 | 0 | 0 | 1230.2 | 45.47 |
| M0 | R1 history | 6/16 | 18.46 | 10.71 | 18.46 | 117.2 | 8.01 |
| M0 | R2 history | 1/16 | 7.84 | 0 | 7.84 | 1129.3 | 42.31 |

All 256 records status OK at runtime; validity is a separate generation metric. Strict F1 may paradoxically exceed recovered because discarded malformed rows remove false positives as well as true positives. History arms use different sample coverage than all independent rows: use paired tables for comparison.

B0 F1@.5 83.61%, @.7 73.77%, object 69.12%, description lexical 60.09%. E5 R1 object 76.99%, description 78.17%. R1 mean latency improves 28.4%, tokens 36.1% relative R0; R1 p95 22.37s vs R0 35.75s, but 24s clip length is not a guaranteed real-time budget. Mean model wall time ~17.94s; excludes real capture/scheduling and specialist raw-video feature extraction. Recovery 0/8 R1, damage 0/51; R0 0/8 recovery, 3/51 damage. R1 exactly preserves B0 label sequences on 24/24, with small mean absolute shifts of corresponding endpoints (~0.044 s). Therefore gains reflect compact generation and retention of specialist performance, plus improved lexical details, not demonstrated independent discovery.

Matched later windows (E5 R1 independent vs R1 history): n=16, F1@.5 82.93→85.37%, @.7 73.17→70.73%, 17.78→18.23s, 296→301 tokens. History recovery 2/6 refers to boundary shifts, not discovery of two missing operations; damage 1/34. One false repetition flag observed. Bounded history is promising architecturally, but this is neither conclusive temporal reasoning nor a tested delta-update system.

R2 E5 produces only 5/40 syntactically valid and 0/40 fully valid outputs; M0 32/40 cap hits across independent/history. Short wrong outputs must not be credited as efficiency improvements. R2 is not ruled out after targeted fine-tuning. M0's weak agreement despite some valid outputs is a zero-shot instruction-transfer baseline, not evidence for an intrinsic visual ceiling.

## 5. Interpretation and decision

- R1 is the working efficiency baseline for **existing specialist-conditioned E5**, not necessarily the final TPV event schema. Keep R0 control. Shorter natural descriptions alone did not help. R2 failed in the frozen checkpoint setting, defer additional serialization experiments until trained if still useful.
- Persistent history is retained as a design goal. Code should manage identifiers, timestamps, deduplication, event state and history retrieval. Compare new-event/delta generation against full window regeneration after perception training.
- No independent human blind-review adjudication was completed. The private template and key are preserved separately. FineBio labels do not guarantee actual visual observability or completeness. Neither lexical F1 nor syntactic validity verifies scientific outcomes or quantities.
- Priority: mixed-view TPV-dominant independent event perception, not more untrained schema sweeps. Later evaluate how much complementary specialists help.

## 6. Reproduction

Public scripts are exact executed snapshots for V2, plus tests from original VM ZIP; all shared source files agree. Original V1 source retained for CPU audit and historical preflight. Code is not self-contained without the authorized private assets. No dataset, private predictions, evaluator labels, history prompts, review key or source videos are distributed.

1. Obtain archived ZIPs with exact names/hashes and members listed in [private archive manifest](provenance/private_archive_manifest.json). Keep them in authorized storage, separate from public checkout. Verify all 59 V2 export hashes in v2/provenance/export_SHA256SUMS.json.
2. V1: unpack and run `./stage5.sh test`, `./stage5.sh cpu-audit`, and preserve original frozen V1 plan for V2 prep. V1 selection was frozen before V2 evaluation. Original instructions in [v1/scripts/README.md](v1/scripts/README.md).
3. V2: unpack; follow [v2/scripts/README.md](v2/scripts/README.md). Ensure authorized original FPV sources, annotations, cached AF/MS predictions, V1 selection plan, registered Stage 1 base and checkpoint assets. CPU prepare requires NumPy/SciPy; use approved compatible Python via PYTHON. Example:
   ```bash
   ./stage5.sh test
   ./stage5.sh prepare
   R=/mnt/disks/labcv/lsv-stage5-v2
   PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)
   ./stage5.sh preflight --gpu 0 --approve-plan "$PLAN"
   ./stage5.sh evaluate --gpu 0 --models labcv_e5 labcv_m0 --approve-plan "$PLAN" --accept-invalid-preflight
   ./stage5.sh report --phase full
   ./stage5.sh export
   ```
   The explicit preflight override records the historical decision to evaluate invalid-generation arms. It is not a general recommendation to bypass a hardware/media failure. Plan SHA 147832bca72b515a65f05891e582f9b5d1cf46978149f847850916d969f2e6af. Do not silently change inputs or substitute new V1 selection.
4. CPU replay: extract the completed results; `python package/report.py --run /absolute/path/to/extracted/results --phase full --out /absolute/path/to/new/full` and similarly preflight. Stage 5 V2 preflight counts are a subset, not extra calls.
5. Archival validation: nine V1 plus nine V2 original tests pass; the CPU audit processed 8,945 cases, output files identical except audit receipt local paths; V2 SQLite integrity OK, 128/model and 30/model preflight subset; all 59 export hashes and nine plan code hashes match; eight report files per phase byte-identical, cases.json differs only in last-bit matched IoU floating sums (13 full, 7 preflight, tolerance 1e-12). No GPU rerun.

See [current research direction](../2026-12-25_next-system-direction/) for training/specialist hypotheses. No new training authorized by these results alone.
