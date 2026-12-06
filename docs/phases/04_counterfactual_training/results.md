# LabCV Phase IV: counterfactual training results and findings

> **Navigation note (2026-12-06):** Historical empirical or preparation record; original evaluation scope retained. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-06_LabCV_Phase_IV_Training_Results.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-06_LabCV_Phase_IV_Training_Results.md). Original status labels below are retained as historical context.

**Date:** 2026-12-06 ET. **Status:** completed exploratory training and development validation. Related: [dataset and implementation](dataset.md), [original Phase IV plan](design.md), [Phase III results](../03_execution_reconstruction/results.md), [visual-input experiments](visual_input_experiments.md).

## Executive findings

Two epochs of continued QLoRA training from Phase III E3 improved object and description agreement and reduced damage to initially correct candidates compared with E3. On all 136 Phase IV development validation records, P4 E2 step F1 at tIoU .5 was 60.04%, compared with E3 56.31% and deterministic B0 61.95%. E1 rejected more unmatched specialist predictions (41/180) than E2 (35/180), while E2 had better object/description F1, slightly greater recovery and fewer newly unmatched predictions. Missing-occurrence recovery remained weak (7/191 for E2). No correct exact shared-evidence contrast pair or repetition flag was established by the evaluator. E2 is retained as the preferred continuation adapter, not a definitive winner across every metric.

## Evidence and run identity

Reopened these user-exported archives:
- Phase_IV_Results.tar.gz, SHA-256 `a599371ba8cb89598919d62bec17f9d6d34ff294764e9ff91d4408fb4187de82`: p4-v1 manifest, source snapshot, code, model audit, microbatch/update logs, selection, smoke, token audit and backup receipts.
- Phase_IV_Full_Validation_Results.tar.gz, SHA-256 `3d103c2469e4296b00370fd61c953248899c20aa43126ae8518711b3813b93c8`: p4-full-validation manifest, raw per-case results, comparison.json and completed.json.

Local run roots: `/mnt/disks/labcv/phase4/runs/p4-v1` and `/mnt/disks/labcv/phase4/runs/p4-full-validation`. Warm start: `/mnt/disks/labcv/execution/run-v2/checkpoints/step-00057/adapter` (Phase III E3). New adapters: `p4-v1/checkpoints/step-00050/adapter` and `p4-v1/checkpoints/step-00100/adapter`. Recorded remote backup root `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4/p4-v1`. Receipts mark both epoch checkpoints and report-epoch-2 verified; checkpoint weights and remote storage were not independently reopened for this record. Preserve both checkpoints and all previous results.

## Actual training configuration

| Setting | Value |
| --- | --- |
| Model / revision | Qwen3-VL-4B-Instruct / b5de4d4fe33c25175f7c795d8926a4915d264377 |
| Adapter | Decoder QLoRA, 33,030,144 trainable parameters; rank 16, alpha 32, dropout .05; frozen vision |
| Learning rate / optimizer | 5e-5 peak, fresh AdamW8bit; betas .9/.999; weight decay .01; warmup .05; gradient clip 1 |
| Attention / context | SDPA / 65,536 tokens |
| Output generation cap | 1,024; audited maximum target tokens 750 train, 507 validation |
| Input | Timestamped images, not native video; specialist evidence and SOP |
| Epochs / presentations | 2 / 400 per epoch, 800 total |
| Accumulation / updates | 8 / 50 per epoch, 100 total |
| Seed | 42 |
| Screen | 8 base windows, 35 records; same screen for all models |
| Hardware | RTX Pro 6000 Blackwell DC-2-48Q MIG 2g.48gb; CUDA 12.8 |
| Software | torch 2.8.0+cu128, torchvision 0.23.0+cu128, transformers 4.57.3, peft .18.0, bitsandbytes .48.2, accelerate 1.11.0 |

Per epoch actual mix: 132 original, 173 prediction corruption, 67 edited, 28 combined. Soft allocation differed from provisional .25/.35/.25/.15 because of available variants and one-per-base selection. 621 distinct records presented; 556 not presented. 179 repeat presentations; 400 distinct underlying windows per epoch. Do not equate 800 presentations with 800 unique examples.

The initial launch failed before training due to Hugging Face offline mode and the tokenizer's model-info call. After fixing loading, the smoke test passed with 64 frames, 528 supervised tokens and 21,160,152,064 peak allocated bytes (~19.71 GiB). This was one actual forward/backward, not a guarantee of worst-case memory. Actual training completed and checkpointed at 100 updates.

| Epoch | Updates | Token-weighted mean update loss | Logged update duration |
| --- | ---: | ---: | ---: |
| 1 | 50 | .200978 | 134.59 min |
| 2 | 50 | .137163 | 134.39 min |

Total measured optimizer-update work ~269 min (4.48 h), excluding validation, loading, saves and backups. Declining teacher-forced training loss is not independent evidence of improved reconstruction. Monitor reported ~5 h elapsed near the final validation. MIG utilization can be unavailable; do not replace N/A with zero. The separate status dashboard must verify live process identity, show actual committed updates, heartbeat age, stage-specific ETA and distinguish local checkpoint from verified backup.

## Evaluation definitions

B0 is deterministic assembly from actual local specialist candidates, not a Qwen checkpoint. E3 is Phase III's selected adapter evaluated on Phase IV inputs, not the original Phase III 15-window score. One-to-one equal-label temporal matching at tIoU .3/.5/.7. Object agreement, description lexical overlap and sequence edit similarity are distinct measures. Description lexical overlap is not factual or visual correctness. Recovery = newly matched initially unmatched references; damage = lost initially matched references; rejection = initially unmatched candidate not reproduced among unmatched predictions at the same-label .5 rule. A retimed occurrence can count as recovery, and a moved/mislabelled false candidate may appear rejected; report new unmatched predictions alongside rejection. Retention = 1 − damage rate. Malformed or unfinished generations receive no correction credit. Repeat flag recall is distinct from recognizing repeated occurrences. Exact pair success requires correct sequences for both paired views with valid completed outputs. All are annotation-derived development measures, not visually adjudicated truth.

## 35-record training screen

| Model | Step F1@.5 | Object F1 | Recovery | Rejection | Damage | Strict valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 54.28% | 44.03% | 0/60 | 0/63 | 0/73 | 35/35 |
| E3 | 51.88% | 41.92% | 3/60 | 4/63 | 16/73 | 20/35 |
| P4 E1 | 50.98% | 45.69% | 0/60 | 16/63 | 8/73 | 35/35 |
| P4 E2 | 50.98% | 46.60% | 0/60 | 13/63 | 8/73 | 33/35 |

The archived rule ranks step F1@.5, object F1, strict validity, normal termination, then earlier epoch. It selected E2 among P4 epochs and explicitly recorded that the selected P4 checkpoint did not beat E3 under that screen rule. Do not retrospectively change this selection record. The larger evaluation below provides a more informative comparison.

## Full validation: 136 records / 45 underlying windows / 23 recordings

For each of E3, E1 and E2, reuse 35 historical screen generations and generate 101 additional cases (303 new generations, zero optimizer updates). B0 is deterministic. All four conditions included (45 original, 58 prediction corruption, 12 edited, 21 combined); 12 exact pairs. This is the entire prepared Phase IV validation pool, not every official FineBio validation recording and not held-out test data.

| Model | Step F1 .3 | .5 | .7 | Object F1 | Desc. F1 | Sequence similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 75.08% | 61.95% | 47.59% | 50.11% | 47.99% | 79.02% |
| E3 | 64.95% | 56.31% | 43.22% | 39.58% | 32.52% | 62.75% |
| P4 E1 | 72.51% | 59.68% | 46.63% | 54.26% | 59.21% | 75.29% |
| P4 E2 | 73.50% | 60.04% | 46.79% | 56.14% | 61.07% | 76.71% |

| Model | Recover /191 | Reject /180 | Damage /302 | Retention | New unmatched | Strict valid | EOS /136 | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0 | 0 | 0 | 100% | 0 | 136/136 | N/A | N/A |
| E3 | 11 | 16 | 74 | 75.50% | 18 | 90/136 | 136 | 0 |
| P4 E1 | 6 | 41 | 29 | 90.40% | 35 | 122/136 | 135 | 1 |
| P4 E2 | 7 | 35 | 28 | 90.73% | 29 | 122/136 | 134 | 2 |

Correction rate (recovered references + rejected false candidates divided by 191+180 eligible errors): E3 27/371=7.28%; E1 47/371=12.67%; E2 42/371=11.32%. E2 false-candidate rejection 19.44%, versus E3 8.89%; E2 recovery 3.66%, versus E3 5.76%. Better correction/rejection does not imply better missing-operation discovery. All models had 0/18 repeat-flag recall and 0/12 exact-pair success (0/6 omission, 0/6 repeat). B0 is not a generator; its EOS is not applicable.

### Previously unevaluated 101 records (exclude training screen)

| Model | Step F1 .5 | Object F1 | Desc. F1 | Recover /131 | Reject /117 | Damage /229 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 64.87% | 52.62% | 50.67% | 0 | 0 | 0 |
| E3 | 58.02% | 38.47% | 31.98% | 8 | 12 | 58 |
| E1 | 62.94% | 57.86% | 62.31% | 6 | 25 | 21 |
| E2 | 63.44% | 60.06% | 64.04% | 7 | 22 | 20 |

The direction is consistent with the full-pool findings. This subset was not used for the epoch-screen selection, but still belongs to development validation.

### Performance by condition (P4 E1/E2)

| Condition | Step F1 .5 E1 / E2 | Recovery E1 / E2 | Rejection E1 / E2 | Damage E1 / E2 |
| --- | --- | --- | --- | --- |
| Original | 71.08 / 71.48% | 2/46 / 3/46 | 6/37 / 6/37 | 5/105 / 4/105 |
| Prediction corruption | 57.45 / 57.98% | 4/85 / 4/85 | 20/71 / 16/71 | 15/119 / 14/119 |
| Edited | 50.00 / 50.00% | 0/16 / 0/16 | 8/31 / 6/31 | 8/34 / 8/34 |
| Combined | 51.19 / 50.91% | 0/44 / 0/44 | 7/41 / 7/41 | 1/44 / 2/44 |

## Interpretation and decision

The model learned improved execution documentation and some correction of specialist errors, especially rejection. It did not reliably discover missing steps, distinguish synthetic repeated/omitted executions or outperform B0 on overall step F1. E2 improvements relative to E1 are modest and metric-dependent, not a demonstrated monotonic gain from more epochs. The loss trend, unused pool and results justify investigating continued training, but do not establish that more unchanged training will solve missingness. The relative contribution of visual evidence, atomic specialist predictions and SOP remains unidentified by these comparisons; no causal attribution to one modality is justified.

The user prioritized practical improvements within time/compute limits and approved investigation of native video coverage and targeted high-FPS clips rather than more frozen or text-only control arms. Those results are recorded separately. The next training design explicitly supervises correction decisions and supporting atomic evidence while preserving the complete execution log.

Limitations: shared base windows and variants are statistically dependent; no confidence intervals or independent lab evaluation; annotation-derived scoring; changes of label/timing can mimic rejection; strict schema affects semantic comparisons; no direct original-footage review in this report. Preserve raw predictions and exact comparison scopes. No new training or experiments were initiated by writing this record.
