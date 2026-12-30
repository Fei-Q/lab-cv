# Phase 4 D1: atomic temporal detection (completed)

## Design

Use the paper-inspired DualDETR temporal detector on existing 2048-dimensional FPV I3D features, with an unmodified 244-class joint action vocabulary. Random detector initialization; no original DualDETR checkpoint. Instance-level center/duration and boundary-level start/end branches use jointly initialized proposals and aligned refinement. Read the exact [runtime source](source/README.md), [config](source/dualdetr/config.json) and [frozen plan](results/plan.json).

Official FineBio 161 train / 30 validation trials only; 256-feature windows, 150 queries, batch 2, 30 epochs, 739 updates/epoch, validation every 5 epochs. No test or TPV data. Evaluation uses per-class macro AP over classes present in the reference, averaged over tIoU 0.3–0.7. Projected role scores split each joint prediction, rather than independently predicting roles. The common scorer is implemented in source/dualdetr/metrics.py; no completed native ActionFormer validation run is available in this export.

## Validation results

| Epoch | Joint mAP % | Manipulated % | Verb % | Affected % |
|---:|---:|---:|---:|---:|
| 005 | 18.89 | 24.13 | 38.94 | 27.59 |
| 010 | 30.35 | 35.47 | 49.35 | 39.77 |
| 015 | 34.87 | 39.15 | 53.33 | 45.29 |
| 020 | 36.64 | 41.78 | 55.82 | 47.57 |
| 025 | 36.82 | 41.92 | 56.22 | 48.31 |
| 030 | 37.18 | 42.15 | 56.13 | 48.68 |

Epoch 30 selected by validation joint mAP. Joint AP at tIoU 0.3/0.4/0.5/0.6/0.7: 48.70/45.17/38.71/31.81/21.50%. At tIoU .5, 4,163 matched among 6,285 annotation-derived events, mean absolute start/end errors 0.164/0.154 s among matched events only. Window inference 6.56 s for 849 windows, excludes feature extraction, initialization and scoring. 127,350 raw predictions above floor; 33,339 retained.

All 22,170 optimizer updates completed in about 30 min 36 s. Peak PyTorch allocated 263.3 MiB, reserved 282.0 MiB; hardware RTX Pro 6000 Blackwell MIG 48 GB. These are detector-only measurements, not complete video processing latency/memory. OS shutdown monitor marked completion but user reported the cloud VM remained running; do not treat OS shutdown as confirmed instance termination.

## Interpretation and next experiments

The detector trains successfully and learns temporal/class predictions. The result does not establish superiority over ActionFormer: no matched ActionFormer validation comparison or D1 official test result is available. For a published test comparison, freeze the checkpoint and evaluation protocol before test evaluation, verify official test features and score on the official split; avoid test-driven architecture selection. D2A tests whether shared event-query role factorization improves recognition relative to D1.

## Reproducibility

The actual result archive is fingerprinted in [private_archive_receipt.json](private_archive_receipt.json); all six scientific runtime source hashes match the executed plan. This branch retains runtime scripts, aggregate per-class metrics, epoch summaries, checkpoints’ SHA-256 sidecars, run/status receipts and full archive/member checksums. Raw predictions, data, feature arrays and checkpoint weights remain private; access original authorized archive to replay. D1 source includes the historical auto-stop script; do not enable it by default. Source README pre-execution statements are superseded by this completed-run record.
