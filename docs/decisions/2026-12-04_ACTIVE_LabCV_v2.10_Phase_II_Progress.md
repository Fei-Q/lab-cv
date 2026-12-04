# [ACTIVE v2.10 progress record] Lab-CV Phase II: task-specialized visual-only action fine-tuning

**Date:** 2026-12-04 (ET)  
**Status:** Phase II-A action-only pilot prepared; source package and archived data inspected, 13 CPU tests reported passed by the package author. VM preflight, GPU smoke, frozen M0 generation, adapter training, checkpoint selection and empirical Phase II results remain unverified/pending.  
**Parent records:** [Living v2 roadmap](../2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md), [consolidated v2.10 plan](2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md), [training attempt 1 results](2026-12-03_ACTIVE_LabCV_v2.10_Training_Attempt_1_Results.md). Research version remains v2.10. The package's v1 identifier is a local implementation/experiment identifier, not a research version change.

This is a living, standalone record to append actual Phase II execution progress, configurations, results, failures and subsequent decisions. Preserve the original M1 study and results. Do not interpret preparation or documentation as authorization to launch additional runs.

## 1. Scientific motivation and decision history

The original M1 shared full-evidence adapter improved focused atomic recognition (B H4 45.2→55.0%) and query-conditioned grounding (C F1@0.5 69.6→81.5%) across three epochs, while recovered E H4@0.5 declined 43.0→25.6% and A object box F1@0.5 declined 9.3→4.7%. D candidate-reference adherence went from 9/10 to 0/10. A/E accounted for 85.1% of supervised tokens; B/C only 2.1%. Nearly all F outputs matched existing MS-TCN++ segments. These are annotation agreement, generation and evidence-alignment findings, not visual adjudication or proof of task interference. See the linked M1 report for exact metrics and caveats.

The supplied Phase II design describes Phase I (frozen-checkpoint comprehension and evidence diagnostics) as completed. It reports that compact output alone did not establish superiority and that natural-language generation can repeat too. It attributes many complete-action errors to object identity and role assignments. The actual Phase I manifests, raw outputs, quantitative comparisons and resource measurements are not included here, so these statements are source-reported and must not be converted into new numerical claims or a definitive causal diagnosis. A separate Phase I empirical record remains desirable.

### 1.1 Revised research questions

| ID | Question | Initial investigation |
|---|---|---|
| RQ1 | Can domain-specific fine-tuning improve independent laboratory video understanding? | Visual-only task-specialized SFT versus matched frozen base |
| RQ2 | Can specialization improve learning and generation reliability? | Compare specialized adapter with matched M0 and historical M1 on comparable fields |
| RQ3 | Does independent specialist evidence improve reconstruction beyond visual-only capabilities? | Later selective/mixed evidence and candidate verification |
| RQ4 | Can these capabilities be integrated into an evidence-grounded execution history? | Later temporal action graph, procedural reasoning and end-to-end evaluation |

Immediate focus is RQ1/RQ2; RQ3/RQ4 and the broader SteMy objective remain in scope. Simultaneously changing evidence, task allocation, target representation and adapter specialization establishes the performance of a revised approach, not the isolated effect of specialization. A matched M0 under the new contract isolates the effect of the new SFT relative to the frozen model, subject to supervision and benchmark limitations. M1 is a historical comparison under different inputs, output contracts and training distributions.

### 1.2 Evolution of the proposal

| Stage | Design | Current standing |
|---|---|---|
| Broad Phase II design | Fresh independent P (objects), A (actions), T (temporal) adapters on shared frozen Qwen; 50/105/75 examples, total 230; later V and R | Preserved research proposal, not all launched |
| Refined first experiment | One visual-only action adapter A, 75 B + 30 E; three epochs; positional JSON proposed | Reduced initial scope to test independent action understanding before other adapters |
| Prepared implementation (latest supplied ZIP and README) | One fresh action adapter, same 105 examples, abbreviated **named** JSON, fixed validation screen, 1–5 epochs allowed with 3 default, CPU-tested preparation | Current executable package contract; no run results supplied |

The second discussion explicitly proposes testing one visual-only action adapter first instead of training three. The latest package adopts that scope. The proposed positional/tabular output was **not** adopted for v1; the executable uses abbreviated named keys to preserve field identity and recover intact fields safely. The supplied documents do not include the intervening explicit format-selection discussion, so record the implemented choice without inventing its approval rationale. No object-only adapter, evidence-assisted condition, or test evaluation is launched by this package.

Action understanding is the first priority because recognizing queried actions alone cannot reconstruct an execution history; it also tests fine-grained hand/verb/object roles and unprompted discovery. Dense object enumeration is cheaper in compute but previously unreliable, and query-conditioned temporal grounding cannot discover unqueried events. E action-only targets retain the discovery problem without requiring procedural serialization. Separate T remains conditional on A's temporal performance.

## 2. Broader architecture and deferred responsibilities

The original broad proposal retains frozen Qwen3-VL, DETR, ActionFormer, MS-TCN++, optional tracking, canonical evidence records and eventual execution-log integration. Independent adapters initialize from original pretrained weights, not M1 or each other, and share the same base weights. The diagram below is a proposed functional decomposition, not an implemented end-to-end architecture.

```mermaid
flowchart TD
    V[Laboratory video] --> Q[Shared frozen Qwen3-VL backbone]
    Q --> M0[Frozen general scene/activity understanding]
    Q --> P[Future P: object perception]
    Q --> A[Phase II-A: action recognition and timed discovery]
    Q --> T[Future T: temporal grounding]
    V --> S[Frozen specialist CV candidates]
    M0 --> O[Independent visual observations]
    P --> O
    A --> O
    T --> O
    O --> C[Future V: verification/reconciliation]
    S --> C
    C --> G[Temporal action graph / event representation]
    G --> R[Future R: procedural reasoning]
    SOP[Optional independent expected SOP] --> R
    R --> L[Evidence-grounded execution log]
```

| Original family | Revised responsibility | Intended scope |
|---|---|---|
| A | P, perception | Object discovery, category and instance grounding, region recognition, relations and states; verify exact image identity; do not conflate exhaustive boxes with scene understanding |
| B | A, action | Focused hand/time-conditioned atomic semantics |
| C | T, temporal | Query localization, repeated occurrences; later boundary refinement, ordering/concurrency and reviewed negatives |
| D | V, verification | Correct object/action/interval candidates, recover omissions, reconcile conflicts and express uncertainty; assessment supervision not yet trustworthy |
| E | A/T/V/R | Preserve independent dense action discovery, localization and procedural reconstruction through constituent tasks |
| F | R, procedure | Video/action sequence to executed steps, support links, optional SOP and deviation assessment |

General natural-language understanding remains a capability of the frozen model and an open training/evaluation objective. Proposed P compact box records would retain multiple instances of one class and assign IDs programmatically; relationship/state targets require verified supervision. T's 75 existing C examples all contain positive intervals, so absent/ambiguous queries need visual review before training; annotation absence alone is insufficient. V may later use defensibly derived discrepancies, verified real candidate errors or carefully selected synthetic errors (proposal only). R must handle imperfect upstream predictions rather than only oracle action inputs; expected SOP cannot establish actual execution.

Original training targets inspected in the broad proposal: A 50 images/1,828 objects; B 75 windows/136 action records; C 75 windows/97 intervals; D 75 staged unverified assessment examples; E 150 windows/2,519 actions; F 75 windows/950 step segments. Counts are target records, not necessarily distinct physical events. Provisional expanded Phase II-B ranges: P 500–1,000; A 1,000–2,000; T 500–1,000; V 300–750; R 500–1,000. Prioritize recording, event and role diversity over overlapping windows. These are not authorized quotas.

## 3. Phase II-A v1: actual prepared data and model-facing contract

**Objective:** Determine whether one domain-specific adapter can improve independent visual extraction of fine-grained operations, including timed discovery, without CV or SOP predictions. Annotations are unchanged, exploratory and not visually adjudicated. Official train/validation splits are retained; no test data or fabricated supervision.

| Split/task | Cases | Action records | Task |
|---|---:|---:|---|
| Train B | 75 | 136 | Query supplies acting hand and interval, return all matching semantic records without times |
| Train E | 30 | 480 | Discover all relevant FineBio-vocabulary operations, preserve repetition/concurrency and localize intervals |
| Train total | 105 | 616 | One fresh action adapter; no procedure/verification targets |
| Validation B | 10 | 21 | Focused recognition |
| Validation E | 24 | 336 | Independent timed discovery |
| Validation total | 34 | 357 | Reuse original validation cases, project actions only |

The counts above were checked against the supplied selected_targets.json. E train selection deterministically rotates by protocol, prioritizes new recordings then participants, balances count density and cross-hand temporal overlap, and breaks ties with seed 42. Seven protocol counts 01–07 = 5/5/4/4/4/4/4; 30 recordings, 22 participants; density bins <=10 / 11–20 / >20 actions = 9/12/9; cross-hand positive temporal overlap in 24/30. This is a deliberately stratified feasibility subset, not a representative population sample. The code does not explicitly stratify object diversity or repeated same-hand occurrences, although those were goals of the broader proposal. Exact chosen IDs and selection order are in selection.json. B training IDs TB0001–TB0075; E IDs:

TE0034, TE0134, TE0063, TE0032, TE0084, TE0019, TE0110, TE0111, TE0035, TE0012, TE0001, TE0058, TE0073, TE0033, TE0072, TE0117, TE0022, TE0004, TE0104, TE0015, TE0098, TE0052, TE0003, TE0056, TE0115, TE0025, TE0147, TE0141, TE0120, TE0138.

### 3.1 Inputs

Reuse original source media, native full frames, timestamp/sample plans and clip durations. Standard B settings 4 s/8 FPS and standard E 16 s/4 FPS are from prior design; actual per-example plans (including any nonstandard window) are unchanged, not silently resampled. Include original B hand/time query or fixed E discovery prompt, task contract, common fixed FineBio hand/verb/object vocabulary and exact decoded clip-relative timestamps. Explain native timestamp origin offset, patch pair-average rounding and any repeated last frame for padding. No reference action list, demonstration answers, CV predictions, candidate records, expected SOP, or ground-truth action interval in E prompts. Archived evidence is used to find media, timebase and evaluation references, not serialized as model-facing specialist evidence.

The absence of external predictions is deliberate; B still provides a hand and time query, so it is not unconstrained discovery. E is the primary independent discovery endpoint. Fixed vocabulary restricts scope; visual-only closed-vocabulary agreement is not exhaustive general scene comprehension.

### 3.2 Output representation: proposal versus implementation

Earlier discussion considered original verbose named JSON, simplified named JSON and positional/tabular JSON. Positional arrays reduce repeated field-name tokens but adjacent same-type fields become ambiguous if one is omitted. A standard JSON object with named fields permits partial recovery of explicit fields without positional guessing. Phase I did not establish that compact formatting eliminates repetition, and no controlled named-versus-positional training comparison has been performed.

**Actual v1 output (E):**

```json
{"actions":[{"h":"right_hand","v":"insert","m":"yellow_pipette","a":"micro_tube","t":[1.5,2.1],"c":[false,false]}]}
```

B omits t/c; h=hand, v=verb, m=manipulated_object, a=affected_object; t=[clip-relative start,end], c=[start_truncated,end_truncated]. No generated IDs or steps. Distinct repeated occurrences remain separate. "none" is explicit affected-object absence, not unknown; null represents unresolved semantic fields; t=null,c=null represent unresolved interval; an empty array means no visible matching operations. Existing labels do not supervise abstention or verified negatives. Valid null fields are structurally accepted but earn no semantic match for the absent field. Software maps explicit fields into canonical action records; final graph and execution-log integration remain future work.

The runtime calculates pinned-tokenizer lengths of original action-only JSON, abbreviated named and positional equivalents (including termination), per split/family, then writes token_comparison.json. It checks target lengths against family caps. This is planned computation, not a measured token reduction. The latency approximation T = prefill + output_tokens/decode_rate motivates compression; the earlier 50% output reduction / 40% latency reduction / 1.67x illustration was hypothetical. Input prefill, actual termination and throughput matter.

## 4. Prepared training configuration

| Parameter | v1 package setting |
|---|---|
| Backbone | Qwen/Qwen3-VL-4B-Instruct, immutable revision b5de4d4fe33c25175f7c795d8926a4915d264377 |
| Initialization | Fresh decoder-only LoRA from base, not any M1 adapter |
| Precision | NF4 double quantized decoder, BF16 compute/frozen vision; reuse audited run-local modeling implementation |
| LoRA | r16, alpha32, dropout .05 |
| Objective | Assistant-only causal CE including EOS, accumulated gradient normalization by supervised tokens; no new loss heads |
| Optimizer | Nonpaged AdamW8bit, LR 1e-4, betas .9/.999, weight decay .01, clip norm 1 |
| Schedule | Cosine, ceil(5% of total steps) warmup, seed 42 |
| Batch/context | Physical batch 1, accumulation 8, SDPA, max context 65,536; no silent truncation |
| Epochs/updates | Default 3 epochs, allowed 1–5 set before launch; 14 updates/epoch (13×8 + 1), 42 default, 70 at 5 |
| Generation | Greedy, one beam, B cap 512, E cap 4,096; no repetition penalty or grammar constraints |
| Budget | Default soft active-work budget 240 min per invocation, not automatic VM shutdown; separate 20 min smoke budget |

B/E loss and supervised token counts are logged separately. The long E responses still dominate some mixed-batch updates; specialization removes A/C/F cross-family effects but does not establish balanced learning within B/E. Per-example or family-balanced loss is a future intervention, not implemented in v1. Three epochs are a short learnability probe; few updates do not establish incapacity. No automatic metric-based early stopping is implemented despite earlier proposal to stop if reliability deteriorates. The package allows explicit pauses and fixed preplanned epochs; changing epoch count on resume invalidates the schedule/manifest.

Approximate forward/backward time based on historical M1 B and selected E throughput: 11.8+8.7 = 20.5 min per epoch, ~61.5 min for 3; actual runtime unmeasured and excludes baseline generation, validation, setup, preprocessing, checkpoint and backups. Earlier 3–6.5 GPU-hour estimate referred to all three proposed adapters, not this action-only run. Existing VM GPU hardware and available VRAM must be checked at execution time.

## 5. Evaluation and checkpoint selection

| Condition | Role |
|---|---|
| M0 | Frozen quantized original Qwen, adapter disabled, matched visual-only input/prompt/output/decoding for all 34 B/E validation cases |
| Phase II-A checkpoints | Same 22-case screen each epoch; chosen checkpoint extended to all 34 |
| M1-E1/E3 | Historical full-evidence multitask control (joint best versus focused best), compare common semantic fields cautiously |
| B0 | Specialist projections on supported common fields only (e.g. VMA without anatomical hand) |

Screen includes B01–B10 and E06,E08,E12,E11,E14,E13,E18,E03,E09,E16,E01,E07. E selection is deterministic recording round-robin and ID order, not target-count or performance based. Select highest recovered E H4@0.5 on screen; tie by B H4, then combined B/E EOS count, then earliest epoch. No shared composite. Reuse selected screen case files byte-for-byte, generate remaining 12 E only. Full M0 versus full selected uses all 34, but 22 participated in selection and remaining 12 are still validation; not an independent test. Default inference workload 34 + 3×22 + 12 = 112 generations, plus separate smoke B generation; 5 epochs 156 plus smoke.

### 5.1 Scoring contract

H1 verb; H2 hand+verb; H3 hand+verb+manipulated; H4 all four fields; VMA verb+manipulated+affected (hand-agnostic). B untimed, E untimed and tIoU .3/.5/.7; one-to-one maximum-cardinality eligible matching, tIoU tie break. Report micro P/R/F1 and matched nontruncated-reference endpoint mean absolute errors at H4@.5, with denominators and omitted/malformed cases. Count duplicate predicted records separately. Enforce finite and bounded intervals (1e-5 tolerance), vocabulary, correct keys and clipping-boundary consistency for strict validity. Distinguish strict full JSON/schema validity, recoverable records, EOS/cap counts, token and time costs. Recovery accepts complete explicit objects from top-level actions prefix or fenced JSON; duplicate keys/nonfinite values are rejected in strict parse; no inferred missing field values. Explicit nulls are format-valid but do not match missing labels. Unparseable outputs have no recoverable records and all reference misses, not a hallucination measurement. Strict score still assigns empty predictions to invalid responses (known denominator artifact from M1); selection uses recovered F1. Preserve raw responses and partial records. Recovered metrics may give credit for explicit valid semantic/temporal fields in otherwise schema-invalid rows; this is intentional separation of content and format, not full response usability.

Review recall, density/repetition, concurrency, role accuracy, output termination and per-case errors before interpreting checkpoint selection. The broad proposal's 5–10 percentage-point improvement heuristic was a practical exploratory threshold, not a statistical test or a coded success rule. No new Phase II F1, learning curves, token savings or timing results exist in supplied artifacts.

## 6. Implementation preparation, provenance and operational gates

The supplied archive is a standalone extension, not a replacement for original run-local code or GitHub pipeline source. It contains immutable labels, vocabulary, validation evidence and source manifest, selected IDs/targets, protocol/scorer, runner, monitor, launcher, README and CPU test log. It does not contain model weights, media, complete training evidence or a self-contained environment.

| File | Responsibility |
|---|---|
| protocol.py | Deterministic selection/schedule, target projection, visual-only prompts, strict/recovered parsing, matching, aggregate metrics and ranking |
| run_phase2.py | Hash-checked input preparation, actual tokenizer audit, smoke, matched frozen baseline, training, inference, checkpoint/backup/resume and final report |
| monitor_phase2.py | Progress/liveness, metrics, loss, VRAM, generation counts, ETA and failure monitoring |
| launch.sh | preflight/smoke/train/resume/monitor/tests dispatch |
| selection.json, selected_targets.json | Fixed 105/34/22 membership, projected supervision |
| reference/, valid/ | Immutable original labels, vocab, reference data/render code, original validation examples/evidence/manifest |
| test_phase2.py, CPU_TESTS.txt | 13 reported CPU checks including hashes, split, selection/schedule, projection, prompt isolation, roundtrip, malformed/null records, bounds and checkpoint tampering |

Runtime expects the existing persistent disk, original run-local Qwen code at /mnt/disks/labcv/runs/20261204T023347797237Z/qwen_code, existing cached base and exact train500 directory. Package checks original train/valid hashes, selected target equality, source recording identity, participant separation, source media availability, annotation-grounded status and package/library versions. Data/render code bytes must match the bundled reference; other required modeling/build/cache/schema code is fingerprinted, not assumed identical to repository source. Runtime pins transformers 4.57.3, PEFT 0.18.0, bitsandbytes 0.48.2, torch 2.8.0+cu128, torchvision 0.23.0+cu128, accelerate 1.11.0. Launcher uses existing environment and HF cache, unsets strict offline flags (model uses local_files_only; incidental metadata request permitted per README). Do not silently upgrade or substitute assets.

### 6.1 Staged execution policy (not a new authorization)

1. CPU preflight: hash/data/dependency/media/package checks, no model load. Full original train evidence is absent from supplied ZIP; actual host preflight remains mandatory.
2. Separate smoke: B and E forward/backward, finite CE, nonzero adapter gradient, no optimizer updates, one frozen B generation. Separate smoke output and no retained trained adapter. It is not a full P0/T0 repeat or backup/resume test.
3. Main run: actual tokenizer audit and complete frozen M0 (adapter disabled), then fresh training and fixed epoch screens. First nonzero-LR optimizer update checks actual parameter change. Preserve per-case raw response/token IDs, prompts, processor reports, prep/generation time, peak allocated/reserved memory, microbatch/update logs and family token/loss statistics.
4. Checkpoint/backup: local every five updates, epoch boundaries and graceful completed-update pause. Atomic publication, manifest and SHA checks; adapter, processor, optimizer, scheduler and RNG states saved, no full base duplication. Require >5 GiB free before periodic checkpoint. Epoch checkpoint copied and checked with rclone before validation attempt; failure logged and local run may continue (not a hard remote-success gate). Backup baseline, completed screens, selected full and final report. Immutable copy, not sync or delete; subprocess timeout 300 s. Mid-epoch checkpoints local only.
5. Resume/control: process lock, matching manifest/config/source/epochs/remote, verified local checkpoint, restore optimizer/scheduler/RNG, reuse complete validation files and separately preserve interrupted cases. Pause at optimizer boundary or during generation; stale monitor warns rather than killing job. Up to five updates may replay after unexpected interruption. Bitwise GPU reproducibility not guaranteed. Do not overwrite completed runs or resume corrupt/untrusted states.
6. Finish: choose on screen, generate remaining full cases, archive report without weights, check local and remote backup receipts before stopping VM (retain disk). No automatic cloud start/stop/delete.

Default output /mnt/disks/labcv/phase2/action-visual-v1; smoke /mnt/disks/labcv/phase2/action-visual-smoke-v1. Default rclone destination columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phaseII/action-visual-v1. REMOTE='' is local-only; same remote on resume. README contains exact CLI commands. Monitor refresh defaults to 5 s, stale at 300 s, ETA excludes backups and future model loading; soft budget can overrun during native GPU/checkpoint/backup calls. No VM status or actual remote output inferred from prepared launcher.

## 7. Next decisions and remaining work

After actual Phase II-A results: if visual-only improvement is clear, expand visual-only supervision and investigate other adapters; if partial, diagnose specific semantic roles, density, temporal boundaries, visual sampling and coverage, and whether more training is warranted; if limited, investigate learnability before changing evidence. Consider selective assistance (DETR for object identities; spatial/ActionFormer for roles; ActionFormer for missed operations or temporal boundaries; MS-TCN++/SOP later for procedure). A 50/50 visual-only/specialist-assisted condition is illustrative and unapproved. Do not automatically restore all evidence, train P/T/V/R, or abandon Qwen based on one small pilot.

Subsequent stages remain proposed: Phase II-B expanded supervision and verification/procedure adapters, Phase III integration of specialists and validated VLM observations through intermediate event representation, Phase IV end-to-end reconstruction and held-out assessment. Retain the original v2.10 canonical output, independent protocol, uncertainty distinctions, cross-lab and streaming objectives. No held-out test tuning. Do not call any model trained or dataset released until evidence exists.

## 8. Evidence inventory and documentation-pass verification

Source attachments supplied in this conversation:
- "Propose Phase I Design (1).pdf" (12 pp): broad Phase II specialized-adapter design, P/A/T first proposal, later V/R, evaluation and planning. Architecture diagram pp.1–2, supervision allocations pp.7–9, revised roadmap p.11. 
- "Propose Phase I Design.pdf" (6 pp): one visual-only A adapter, 105 examples, positional/tabular JSON proposal and recovery tradeoffs (pp.3–5), remaining selection/evaluation decisions.
- "README(6).md" and "LabCV_PhaseII_v1(1).zip": latest prepared package; README matches archived README.md byte-for-byte.

ZIP size 582,244 bytes; SHA256 ef62fcd3f304550b979ee3ea85bf9da90af6ba743f39c764d83d855f17a9a943. All ZIP members pass CRC. 16 non-directory files; archive contains no full training evidence or raw videos. The following hashes were computed from archived bytes in this documentation pass and compared to the hard-coded source hashes where applicable.

| Artifact | SHA256 |
|---|---|
| reference/train_examples.jsonl | dae24d25c058492f72ad5dc4e319184b83765044e2f4bc7fccf31381b8f80842 |
| valid/examples.jsonl | 70340c81065b02cc75e7652f157319c2caf2a06d7607d756e026e6141a145091 |
| valid/evidence_records.jsonl | 7836f7b8556fce7184cec67868431f1a6ff8cd75e69ec466175328ff53ff0973 |
| valid/source_manifest.json | 058bd67aa159bf3b930bda448f102ad3d5c7460066baa885bcc45df8a74d7419 |
| reference/finebio_vocabulary_v1.json | 3ecafb4167847ad2ca1cb6ac6edfa0526fa0adcac7dcb4e28845c02066ecf2db |
| reference/data.py | d5237e8b27f489e7ac7b61d39f4965cab6aa899ee93d144190649ac6f9cbfcd9 |
| reference/render_examples.py | 14d2490fbbb74989dffbfdaba0c0a38631deb5bbb3b97a22e192ed258caf475b |
| selection.json | c3888db9e228613d13a420340eaf13cbfa202e82c9a006115de85f604e096078 |
| selected_targets.json | 2dca9358ca8ffc7b8d836385278b2f87fc8c25812648b685c98cfbff02daf48d |
| protocol.py | 42e0a9c2c483defdb5603c93f5b4b9b711cf8fc1788fdd0fc25c00f55b46e275 |
| run_phase2.py | a8308a34126c91a8834ea38dd1b9e1192d430f617997810f4d4901f94a3f0f1b |
| monitor_phase2.py | c856f41e4c56d964fa176ef977416365b6f329bf7d8a97ea03068a58f3b13855 |
| CPU_TESTS.txt | b69794d9f339b48b27bf5092d51477eadba1c035efaf7c51d7753a09188dbb3c |

Host-only required original train evidence SHA256 5848a11e308f4801d43f28ef5c3527bc1ffb3271e5363d2a89ce6f4e7198df24; train manifest 659ed3543e6dcf5601cf8c8e105abbd3a8797730668b13b57377a9686797fb76 (recorded, not checked against missing full payload). Prior M1 datasets and code links remain in the training attempt 1 record.

Inspection in this documentation pass: read both supplied proposals and README, inspected ZIP structure, verified CRC, archived source hashes and target counts, read protocol and runner implementation. CPU_TESTS.txt records 13 tests passing in 0.498 s; tests were not rerun here. No VM access, actual model processing, GPU smoke, train/infer, cost, checkpoint resume or backup verification was performed. No new source code, dataset or cloud state modified. No durable Drive URL for the Phase II package or Phase I raw analysis was supplied; do not fabricate one. Preserve exact package separately for reproducibility, and append its durable link when available.

## 9. Execution progress log (append-only)

| Date | Milestone | Evidence / status |
|---|---|---|
| 2026-12-04 | Broad specialized adapter design and narrowed one-adapter proposal | Supplied discussions; no all-adapter training approval implied |
| 2026-12-04 | Phase II-A v1 implementation prepared | ZIP, matching README, selected 105 train / 34 validation / 22 screen, 13 CPU tests reported |
| Pending | Actual VM preflight and GPU smoke | Require logs, model audit, actual token lengths and memory |
| Pending | Frozen M0 matched baseline | 34 raw cases and metrics |
| Pending | Phase II-A training and fixed-screen validation | Actual epoch count, optimizer updates, loss, raw outputs, runtime, checkpoint/backup receipts |
| Pending | Selected full validation and failure analysis | Full 34 paired cases, selection rule, F1 hierarchy, structural reliability, visual review limitations |
| Pending | Next research decision | Based on measured results and explicit discussion; no automatic expansion |

