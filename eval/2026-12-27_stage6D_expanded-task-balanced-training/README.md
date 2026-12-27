# Stage 6D: expanded task-balanced training (completed)

Goal: improve integrated and focused independent perception using near-comprehensive existing FineBio training coverage with one continuation run, avoiding redundant branch training. Initialize from 6BC, same LoRA, input settings, peak LR 2e-5/1e-5, fresh optimizer. Per-example assistant-token mean loss averaged across eight examples replaces the prior token-weighted contribution, so shorter focused answers contribute proportionately to example count. One epoch, 450 updates, 957,397 supervised tokens, approximately 10.31 hours. 437/450 gradient norms exceed clipping threshold; this alone does not establish instability.

| Training coverage | 6A/6B | 6D |
|---|---:|---:|
| Training examples | 800 | 3,600 |
| Distinct camera clips | 800 | 2,400 |
| Underlying windows | 600 | 1,800 |
| Unique recorded seconds | 10,722 | 35,904.652 |
| Fraction of training recording time | 28.91% | 96.81% |
| Distinct source tuples | 185/228 | 228/228 |
| Source annotation instances covered | 12,108 | 36,048/36,941 |

All 161 official training trials and all seven protocols (each >95% timeline coverage). 2,400 integrated + 300 each object/action/interaction/temporal; 900 examples each FPV/T1/T2/T5. 3,585 weakly labeled examples and 15 coarse-reviewed examples (10 original clips plus five focused reuse); no unverified negatives (21 candidate windows deferred). Original validation remains unchanged (120 integrated and 60 focused), no test access. Coverage measures source annotations/training time, not observability.

## Results

| Checkpoint | Valid | Untimed F1 | F1 tIoU .5 | F1 tIoU .7 | Seconds/case | Focus exact (45) |
|---|---:|---:|---:|---:|---:|---:|
| 6BC | 90.8% | 51.45% | 17.79% | 6.64% | 17.77 | 15 |
| 6D-113 | 72.5% | 38.29% | 10.33% | 4.66% | 20.50 | 24 |
| 6D-225 | 90.8% | 50.55% | 15.80% | 6.32% | 17.14 | 25 |
| 6D-338 | 92.5% | 51.52% | 18.04% | 8.05% | 17.05 | 22 |
| 6D-450 | 95.0% | 55.23% | 19.43% | 7.99% | 16.35 | 28 |

- D450 versus C: TPV pooled .5 F1 19.55% versus 16.42%; T1 22.70 vs 18.55, T2 16.78 vs 11.97, T5 19.21 vs 18.36, FPV 19.15 vs 20.91. Paired trial bootstrap (3,000 resamples, seed 42): overall +1.68 percentage points, 95% interval [-1.42,5.03]; TPV +3.13 [-0.58,6.91]. Exploratory uncertainty intervals do not establish superiority.
- Early regression coincides with 33 strict invalid outputs; 6D450 has six invalid outputs. On common 104 valid clips, .5 F1 rises 18.93 to 20.28. Both schema adherence and agreement contribute. Reviewed subset .5 F1 roughly 1.7% vs weak reference subset ~20.7%; differences in annotation wording/granularity and observability prevent treating this as a pure perception measure.
- Focused text improves from 15/45 to 28/45 (object 13/15, action 8/15, interaction 7/15 vs 10/15, 3/15, 2/15); 14 gains, one loss. TPV text 10/33 to 18/33. Temporal mean IoU .028 to .2064, boundary MAE 7.21 to 3.56 seconds, 2/15 with IoU >= .5. Timing remains weak. Focus latency 3.79 s vs 3.87 s.
- Integrated generation decreases from ~447 to ~403 tokens; real-time factor 1.001 to .921 (6s 1.066, 12s .920, 24s .914). This is offline per-clip latency, not a demonstration of streaming execution.
- Best overall working checkpoint D450, not best for every metric. Expanded coverage, loss normalization and more optimization change simultaneously; no separate control for their effects. Reused validation panel, weak labels, no held-out test or independent semantic gold standard.

## Reproduction and execution incident

Original [source](source/) matches frozen plan code hash 18a9bbcdf5c5839bbce87050a9dde1b0c9cb66efc7b13b3009e6ee2942272cab. Actual exported [runtime source](runtime_source/) is separately retained. Dashboard initially lacked a run key / correct default, then a time import. The monitor was included in the scientific code hash; changing it after training caused the first evaluation to reject the plan. All 450 updates had completed and checkpoint receipts retained the original approved plan SHA. User approved disabling only the code hash guard, retaining plan and input validation; evaluation then completed all four checkpoints x (120+60) = 720 cases. Runtime package hash b02f59dfab85e29a5b6adc346ab30f878ffc7619bd795b8b9644d7a2830c7008 differs from training hash; original code remains available and this is not a claim of byte-identical execution. Exported queue status was still running at report/export snapshot, but case counts and summaries are complete. Prefer original source for clean reruns; Stage 6E fixes monitor hash independence and queue recovery rather than requiring a bypass.

Raw results and frozen inputs remain private, verified by archive/member fingerprints. Public source README describes preparation, queue and export. Results split aggregate JSON by checkpoint/panel, with original summary table and normalized training curves.
