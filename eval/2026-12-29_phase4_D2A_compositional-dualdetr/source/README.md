# LabCV Phase 4: D2A compositional DualDETR

Stage 2A is an isolated atomic-action detector experiment, not the procedural step-reconstruction stage. It builds on the completed D1 run. No Qwen, new feature extraction, TPV training, D2B, or test-set evaluation is included.

## Scientific question
Does factorizing action identity into manipulated object, verb and affected object improve complete-event and component detection, without changing the temporal proposal architecture? D1 classifies 244 complete actions. D2A replaces only the decoder semantic prediction heads and their supervision. Its encoder still proposes candidates using the original 244-class classifier, so this is a controlled incremental adaptation rather than a fully open-vocabulary detector.

Each aligned query has one shared event representation and one refined start/end interval, with three parallel categorical heads (35 manipulated objects, 10 verbs, 36 affected classes including none) and one binary eventness head. The role heads coexist within the same event query. One Hungarian assignment jointly considers all roles, eventness and interval costs. Matched queries receive constituent cross-entropy, unmatched queries receive only eventness supervision. Temporal L1, IoU, branch alignment losses and auxiliary supervision remain. Eventness uses focal loss; semantic matching uses mean negative log-probability (weight 6), eventness cost weight 2; constituent loss mean weight 2 and eventness weight 2. The new decoder has 7,056,452 trainable parameters. This is a LabCV adaptation, not a reproduction of an original paper experiment.

Primary complete-event decoding ranks the official 244 tuples by eventness × P(object) × P(verb) × P(target). This constrained decoding permits direct comparison to D1 and does not establish unseen-tuple generalization. Separately preserve unconstrained role argmaxes, whether the free tuple lies outside the official vocabulary, native per-role predictions, and full role-probability matrices. The primary joint prediction uses one label per query, D1 temporal window ownership, and D1 per-recording prediction cap. D2A uses no probability floor because multiplying three probabilities changes score scale; report a sensitivity analysis with D1's numerical threshold of 0.001. Scores at equal numerical thresholds are not necessarily equally calibrated.

## Controlled conditions
- Reuse existing 2048-dimensional FPV I3D arrays, official 161 train/30 validation recording manifests, exact D1 window geometry and seed 42. No test input.
- 30 epochs, batch size 2, 150 queries, 739 updates/epoch (22,170 per run), same AdamW schedule, EMA and validation every five epochs.
- **Scratch** is the primary architecture comparison against D1.
- **Warm** initializes all compatible weights from the verified D1 epoch-30 best EMA checkpoint, replaces the decoder semantic heads with randomly initialized heads, and resets optimizer and scheduler. All parameters train. This isolates whether transfer accelerates/improves D2A, but adds prior D1 training compute and is not a compute-matched comparison against scratch D1.
- Validation selection uses the same primary average joint temporal mAP (tIoU 0.3, 0.4, 0.5, 0.6, 0.7); compare D1, D2A scratch, D2A warm on validation. Native per-role vs projected-from-joint scores must not be conflated. Do not select architecture or tune using test data.

## Launch on existing VM
Download the ZIP locally and upload it using the same gcloud compute scp workflow as D1. Unzip in home, then:

```bash
cd ~/LabCV_Phase4_D2A
chmod +x start.sh monitor.sh
nohup ./start.sh --scratch > ~/phase4_d2a_launch.log 2>&1 &
tail -f ~/phase4_d2a_launch.log
```

Use `--warm` for the warm variant alone or `--both` instead of `--scratch` to execute scratch then warm sequentially. Do not run separate launcher commands concurrently. No automatic shutdown. Default paths:

- Stage 1A and D1: `/mnt/disks/labcv/phase4-atomic/ready-v2`
- D2A separate output: `/mnt/disks/labcv/phase4-atomic/d2a-v1/{scratch,warm}`
- Python: `/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python`

Override ROOT, OUT, PYTHON as environment variables if necessary. The official prepared data and original D1 plan must exist; the warm run also requires the exact original best.pt and sidecar. Preparation verifies hashes, split sizes, class mapping, and identical window manifests. CUDA preflight performs a disposable dense-batch forward/backward and optimizer update. Actual training uses a fresh instance and starts only after preflight passes. Existing runs are protected from overwrite. If interrupted, see runner train --help for explicit checkpoint resumption into a new run ID; prior best checkpoint may remain in original run directory. Keep the original outputs.

## Monitor
```bash
watch -n 10 ~/LabCV_Phase4_D2A/monitor.sh
```
Shows both variants, optimizer update count, epoch, phase, ETA excluding validation/scoring, last actual progress age, PID/liveness, stale warning and error log. Pending warm run has no status until scratch completes. D1 took about 31 minutes; D2A runtime is unmeasured and additional validation diagnostics increase scoring time. For both variants budget more than one hour, plus initial checks.

## Results
Each variant writes checkpoints and identities, epoch summaries, status, loss and gradient logs, initialization receipt, validation joint and native role results, candidate rows, compressed role probabilities (aligned to raw row order), score-floor sensitivity and class-agnostic temporal AP. Best checkpoint selected by joint validation mAP. Export after completion with:

```bash
cd ~/LabCV_Phase4_D2A
./export.sh
```

Export includes current package source, original D1 plan, prepared Stage1A manifests and all requested D2A run results and weights (no feature arrays). The archive can be downloaded via the existing gcloud scp workflow. No original D1 outputs are overwritten.

## Verification and limitations
CPU full-sized model forward/backward; synthetic two-epoch pipeline with real optimizer updates, validation and checkpoint roundtrip; semantic score and transfer tests passed. Actual exported D1 checkpoint SHA256 verified; 618 compatible tensors transferred from EMA with exactly identical temporal predictions before updates on synthetic input. GPU execution and real I3D training have not been tested here; the VM preflight must pass. Cached feature files are size-checked as in D1, rather than fully rehashed on every training launch. No claim of improved performance before real validation.

References: [DualDETR](https://arxiv.org/abs/2404.00653), [FineBio](https://github.com/aistairc/FineBio), [Rendezvous](https://arxiv.org/abs/2109.03223) (motivation for multi-component action recognition, not an implementation of its attention associations).
