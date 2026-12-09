# Correction-supervised Phase IV: implementation, data audit and live-run handoff

> **Superseded live status (December 9):** Five correction-supervised epochs completed through checkpoint 644. [Completed epochs 1–5](completed_epochs_1_5.md) contains the actual training trajectory, metrics, continuation settings, archive hashes and backup evidence. This December 6 implementation/audit record remains valuable historical provenance; its launch and pending-status language is not current.

**2026-12-06 ET.** This record supersedes the pending-implementation statements and provisional sampling/order in [design and dataset](design_and_dataset.md). It preserves the agreed scientific objective, architecture and schema. This is not a separate Phase V. Source and aggregate metadata were reopened for this publication; live VM progress below is user-reported telemetry, not an independent live connection. No new learned validation metrics or held-out results are available at publication.

## 1. Dataset and supervision

Retain the original Phase IV training and validation split: 1,177 training variants / 400 base windows / 143 recordings; 136 validation variants / 45 windows / 23 recordings. No test use, no extra synthetic variants, original steps, IDs, edited timeline mappings and validation reference logs unchanged.

The original correction generator proposed 1,600 train corrections, 1,030 passing heuristic checks and 570 flagged. It compares actual model-visible candidates against reference occurrences, rather than simply undoing artificial corruptions. The five operations are insert, remove, modify (label/time/both), merge and split. Output uses corrections with op/from/to/evidence, followed by the existing steps. Evidence is annotation-derived, not necessarily visually established.

Training-only priority audit: 108 flagged insertion and label-changing modification proposals, 86 distinct clips, 45 recordings in the extraction manifest. All ten review batches were produced in CPU Colab and made available on [Columbia Drive](https://drive.google.com/drive/u/3/folders/1qPEKjqiQiYQ1kTX5evNucMz9NU6ao1VQ). 10,300 decoded frames were checked for integrity; initial visual assessment used 1,032 distributed frames, not continuous full-rate motion review or human adjudication.

| Outcome | Insert | Label-changing modify | Total |
| --- | ---: | ---: | ---: |
| Sufficient visual corroboration for promotion | 12 | 17 | 29 |
| Target operation supported, mapping uncertain | 3 | 16 | 19 |
| Partial/context-dependent evidence | 5 | 11 | 16 |
| Short fragment unresolved | 44 | 0 | 44 |
| Total | 64 | 44 | 108 |

39 of 44 short fragments touch a window edge. Long incorrect predictions can overlap several reference occurrences; a visually supported target does not automatically validate the proposed correction decomposition. Reagent identity is frequently context-dependent. The audit changes 29 masks only, not target text, original FineBio annotations or validation/test references. Precise boundaries and all evidence phrases were not independently verified. Of the other originally flagged proposals, removal and timing-only proposals were outside the priority review. Preserve uncertainty and the versioned audit records.

| Final train supervision | Count |
| --- | ---: |
| All corrections enabled | 547 examples |
| Mixed enabled/flagged | 186 examples |
| No correction proposals | 257 examples |
| Flagged only | 187 examples |
| Explicit positive correction supervision | 733 examples |
| Enabled / directly masked correction entries | 1,059 / 541 |
| Enabled insert / label-changing modify / timing-only modify | 311 / 131 / 306 |
| Enabled remove / split / merge | 112 / 168 / 31 |

Exact target strings and character spans are retained. Assistant-token cross-entropy masks flagged entries from direct loss; full steps remain supervised. Flagged teacher-forced text can condition subsequent tokens; this does not remove all supervision bias. All-proposal and enabled-only scores are different; no validation remove proposal passes the additional heuristic checks, so enabled-only removal recall is undefined. Keep historical false-positive rejection and all-proposal removal diagnostics, with annotation-agreement limitations.

## 2. Final input and training configuration

| Setting | Actual prepared configuration |
| --- | --- |
| Backbone | Qwen3-VL-4B-Instruct, revision b5de4d4fe33c25175f7c795d8926a4915d264377 |
| Warm start | P4 E2, p4-v1/checkpoints/step-00100/adapter; fresh optimizer |
| LoRA | Decoder only, rank 16, alpha 32, dropout .05; frozen vision/base, NF4 double quantization, BF16 |
| Optimizer | AdamW8bit, LR 2e-5, cosine, 8 warmup steps, betas .9/.999, WD .01, clip 1 |
| Order | Fixed, all 1,177 once; 556 unseen and 621 previously used interleaved; no adjacent same recording; no replay |
| Updates | 147 groups of 8, final group of 1; 148 total |
| Loss | Assistant supervised-token CE, normalized by actual supervised tokens per group |
| Visual input | Native 4 FPS overview, optional 12/16 FPS detail, 768×576, exact source-frame and virtual timeline mapping |
| Visual mix | 708 detailed / 469 overview only; 865 error-focused and 216 confirmation clips |
| Context | 65,536, reject overflow rather than truncate |
| Eval decoding | Greedy cap derived from largest train target, rounded to 128; floor 1,024, ceiling 4,096 |
| Validation | 52 annotation-guided inspection cases at updates 50, 100, 148; selected checkpoint full 136 overview records |

Detail clips average 3.99 seconds, at most three per example. The 190 matched-pair examples remain overview-only to avoid leaking edit status through annotation-guided clip placement. Five of the 29 promoted corrections receive direct detail clips, 24 are in these matched pairs. Original specialist hypotheses and SOP remain separate from references. All examples precede any optional repeat; reliable corrections are distributed throughout the run, superseding the earlier proposed unused-first order. The approximate 80:20 clip mixture is achieved; the earlier 75% detailed-example target was not forced.

Sources: [base input specification](../../../scripts/labcv_pipeline/phase4/correction_supervised/base/INPUTS.md), [aggregate training summary](../../../scripts/labcv_pipeline/phase4/correction_supervised/provenance/data__training_input_summary.json), [audit summary](../../../scripts/labcv_pipeline/phase4/correction_supervised/provenance/provenance__visual_audit__summary.json), [base run guide](../../../scripts/labcv_pipeline/phase4/correction_supervised/base/README.md). Original generated inputs and full audit decisions remain in the delivered ZIPs; no generated training records in Git.

## 3. Run execution and optimizations

The original runner verifies source/data hashes, all tokenizer/mask alignments and context lengths, exact CFR frame indices and representative real forward/backward preflight, then automatically continues. Lossless resized-RGB frame cache, lazy per recording, indexed zlib blocks. Full train + validation planned raw equivalent about 100.5 GiB; the original 48 GiB compressed cap and 8 GiB reserve were operational limits, not experimental parameters.

Measured by the user from the first 153 microbatches: mean CPU preparation 23.81 s, forward/backward 24.69 s (49.1% preparation); recent 32: 15.10 s and 25.30 s. Synchronous input preparation was a substantial avoidable stall. CPU prefetch patch preserves model, samples, masks, order and optimizer state; overlaps one upcoming CPU batch with GPU training, permits only cache-cap override and approved runner change. The user reclaimed older regenerable caches, expanded the existing Hyperdisk Balanced boot disk from 250 to 350 GB and online-resized ext4; reported usable root filesystem 340 GiB, 158 used, 182 available after cleanup. Resumed with cache cap 110 GiB. Post-CPU-patch latest update at step 28 took 237.8 s / 8 examples (~29.7 s/example); compare cautiously against the earlier overall 48.5 s/example.

GPU patch: batch four independent equal-size vision attention groups using the pinned SDPA implementation; test selective decoder checkpointing (36 baseline, 30/24/18 alternatives); identify actual backend operators; optionally cache main and all three DeepStack tensors of complete repeated clips in bounded 16 GiB CPU RAM with a 16 GiB reserve; carry CPU prefetch across update boundaries. No change to video sampling or training targets. Profile runs no optimizer updates and restores RNG/clears temporary gradients. Real device benchmark chooses only candidates passing numerical and memory checks; cached feature path additionally needs measured speedup. Numerical tolerances are provisional, not proof of bitwise equivalence. See exact [GPU patch README](../../../scripts/labcv_pipeline/phase4/correction_supervised/patches/gpu_speed/README.md). No new dependencies installed.

Reported local tests: 22 base runner/data tests passed; first patch mock prefetch/resume checks passed; second patch 6 new CPU tests plus 22 existing passed. Real GPU optimization result is pending, not inferred from these tests.

## 4. Latest known progress and next evaluation

Latest user-supplied snapshot after applying GPU patch: step 28/148, 224/1,177 committed presentations, stage gpu_speed_profile, baseline vision batch 0, checkpointing 36/36, latest saved checkpoint step-00028, last update loss .1446, peak allocated 25.14 GiB, disk free 174.5 GiB, latest remote backup none. Training losses are not correction-accuracy measurements. Actual selected profile configuration and speedup not yet received. No correction-supervised model validation results yet.

B0 is CPU-only recomputed from the historical snapshot (step F1@.5=.619487, object F1=.501133; valid 136/136). Scheduled screens use evaluator-provided detail locations, not autonomous selection. At step 50 the worker saves, evaluates, attempts verified backup, and automatically continues unless paused/budget ends. Export finished predictions/logs without stopping training and inspect recovery, false-positive rejection, correct-candidate retention, explicit correction scores, evidence annotation overlap and consistency. Do not use held-out test data or treat lexical evidence overlap as visual faithfulness. Consider stopping early if the observed validation does not justify more GPU time. The whole epoch is not itself the research objective. The original Phase IV and visual-experiment results remain unchanged.

## 5. Operations and reproducibility

[Current run and resume instructions](../../operations/training_and_inference.md), [monitoring/backup](../../operations/monitoring_and_backup.md), [source snapshots and checksums](../../../scripts/labcv_pipeline/phase4/README.md). Run directory: /mnt/disks/labcv/phase4/runs/p4-correction-v1. Use the installed package on the VM. Do not replace files while a worker is active. A graceful PAUSE marker stops at an optimizer boundary, saving state. Exact resume restores adapter/optimizer/scheduler/RNG and verified input order; source and runtime revisions are tracked separately. A hard interruption may replay work since the latest checkpoint. Profile/validation/backup time is excluded from training-only ETA. A 720-minute budget is cooperative, not a guaranteed billing cutoff. No new experiments or VM modifications authorized by this documentation update.
