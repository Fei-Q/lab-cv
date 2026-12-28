# Stage 6E: lower-LR continuation (completed December 28, 2026 UTC)

## Design and execution

Continue 6D-450 for one epoch on exactly the same 3,600 training examples (2,400 integrated; 300 each object/action/interaction/temporal) and the same 120 integrated + 60 focused validation cases. Fresh AdamW, decoder peak LR 1e-5, visual 5e-6, shuffle seed 45 instead of 44. No new data, relabeling, negatives or test access. LoRA rank 16, BF16, 4 FPS, 640px long edge, per-example assistant-token loss; 39,321,600 trainable parameters. See [frozen plan](results/plan.json), [training metadata](results/training_info.json), and [source instructions](source/README.md).

Completed all 450 optimizer updates, 957,397 supervised tokens, 10.30 hours training, peak PyTorch reserved 22.40 GiB. All 360 new inference cases completed (two checkpoints x 180); baselines are cached, not rerun. Queue exit code 0. All 17 exported runtime source files match the originally archived source byte for byte, including the read-only monitor. Scientific code hash `94eff15dcae1feb4503e4ebf2178c5cb6e82541b8485c78cdf2e29aed97c88cf`; approved plan SHA `6361b6ab84e1b6117061f409ba5f35b31549012d83f621736b8b77b2f976432d`. No integrity bypass documented in this run. The original package README and CPU test receipt remain unchanged as historical records; this completed-run README supersedes their planned-only status.

## Matched validation results

| Checkpoint | Integrated valid | Untimed F1 | tIoU .5 F1 | tIoU .7 F1 | Integrated s/case | Focus exact (45) | Focus mean temporal IoU | Temporal IoU >= .5 (15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6D-450 | 95.0% | 55.23% | 19.43% | 7.99% | 16.35 | 28 | .206 | 2 |
| 6E-225 | 89.2% | 51.36% | 16.80% | 8.23% | 17.11 | 23 | .269 | 5 |
| 6E-450 | 90.8% | 54.78% | 19.94% | 9.78% | 16.90 | 23 | .356 | 6 |

- Timing improves: focused boundary MAE 3.56 to 2.20 s; integrated matched-event boundary MAE 1.91 to 1.66 s. Focused generation latency remains approximately 3.79 s/case.
- Focus exact object/action/interaction agreement changes from 13/15, 8/15, 7/15 to 11/15, 7/15, 5/15. Integrated schema validity decreases by five clips and generation cap hits increase from 6 to 11. Untimed F1 falls 0.45 percentage points, while timed F1 at .5 increases 0.51 points.
- Retain D450 for semantic recognition and E450 as a temporal comparator. Results do not establish a causal LR effect: additional training, optimizer reset and shuffle differ. They are consistent with a tradeoff across tasks, not proof joint adaptation is inherently inadequate. Exact weak-reference agreement and repeated validation limit conclusions; no independent semantic ground truth or new test access.

## Reproducibility and archive scope

- [Original source](source/) is the exact source recovered from the actual completed export; the prior prepared snapshot requires no replacement. Follow its commands using authorized private data, original 6D run/checkpoint and frozen manifests.
- [Results](results/) include original aggregate report, all 12 model/panel aggregate breakdowns, frozen plan, original parent plan, selection and continuation summaries, training parameter metadata, 450-step training curve, per-task loss trajectory and completion receipt. Baseline panels are retained for matched comparison.
- [Private archive receipts](private_archive_receipts.json) fingerprint the original runnable package and actual completed result ZIP (every member). Actual ZIP `LabCV_Stage6E_Results.zip` remains in authorized private storage. It contains raw predictions, frozen annotations, logs, preflight receipts, review keys and report. Raw per-case outputs, labels, media, adapter weights and review keys are not redistributed in Git, consistent with earlier Stage 6 archival policy.
- CPU archive verification confirmed ZIP integrity, all 17 source files, all frozen input hashes, science hash, plan SHA, 450 consecutive training updates, exact 120/60 validation case IDs at each checkpoint, and complete queue. Run `python3 eval/verify_stage6.py` at repository root; optional `--private-dir PATH` verifies full original ZIPs. This is archival verification, not a new GPU rerun.
