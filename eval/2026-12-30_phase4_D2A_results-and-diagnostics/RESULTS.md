# D2A GPU results and research decisions (2026-12-30)

## Result at a glance

Official FineBio FPV train/validation split (161/30 recordings), frozen I3D, 1,477 train windows and 849 validation windows. Both D2A variants completed 30 epochs / 22,170 AdamW updates (seed 42; batch 2; 2e-4 LR, 2e-5 for final three epochs). D1 is the previous reference. No official test or TPV outcomes.

| Best joint checkpoint | Joint mAP | Manipulated | Verb | Affected |
|---|---:|---:|---:|---:|
| D1 epoch 30 | 37.1777% | 42.15% | 56.13% | 48.68% |
| D2A scratch epoch 20 | 0.00461% | 0.09248% | 0.27676% | 0.17374% |
| D2A warm epoch 30 | 40.5193% | 47.18% | 57.74% | 50.38% |

All scores average AP over tIoU .3/.4/.5/.6/.7; constituents are joint-projected, not independently decoded. Warm +3.34 percentage points joint, additional 30 epochs beyond D1, so architectural superiority is not established. D2A scratch is a failed optimization, not a negative verdict on compositional detection.

| Epoch | D1 | Scratch | Warm |
|---|---:|---:|---:|
| 5 | 18.89 | 0.00035 | 35.52 |
| 10 | 30.35 | 0 | 37.52 |
| 15 | 34.87 | 0 | 38.93 |
| 20 | 36.64 | 0.00461 | 39.24 |
| 25 | 36.82 | 0 | 39.85 |
| 30 | 37.18 | 0.00077 | 40.52 |

Values are percentage mAP. D1 vs warm at tIoU .3/.4/.5/.6/.7: 48.70/45.17/38.71/31.81/21.50 vs 52.61/48.72/42.72/34.78/23.77%. At .5, D1 matched 4,163/6,285 events; warm matched 4,371/6,285. Mean absolute start/end error among matched events: .164/.154 s vs .165/.151 s. The matched subsets differ; this does not prove improved boundary precision. Warm native manipulated/verb/affected mAP 47.29/58.12/50.13%, close to projected metrics. 1,395/33,551 retained unconstrained tuples (4.16%) absent from official vocabulary; vocabulary membership does not prove correct role association.

Both runs peak allocated ~251 MiB, reserved ~272 MiB. Measured training including validation ~34.8/34.9 min (scratch/warm). Cached-feature validation forward/decode epoch 30: 8.34/8.53 s vs D1 6.56 s; excludes feature extraction, model initialization and scoring. These are not end-to-end raw-video latencies.

## Scratch-collapse investigation

All losses finite, run/source/plan receipts consistent, matching math and role mapping inspected. The original private diagnostic archive contained last checkpoint plus raw predictions at epochs 5 and 30; its checkpoint byte SHA matched sidecar on prior inspection. The 8 runtime source files on this branch also match the GPU plan SHA-256 values. The scalar losses demonstrate the model traded temporal performance for semantic classification early in optimization:

| Update interval | Mean verb CE | Mean IoU loss |
|---|---:|---:|
| 101–200 | 2.048 | .500 |
| 201–400 | 1.943 | .558 |
| 401–739 | .930 | .792 |
| Epoch 30 | .126 | .909 |

At epoch 5, 123,065/127,350 raw candidates predicted take-blue_pipette (96.63%); at epoch 30, 120,510/127,350 predicted put-micro_tube-vortex_mixer (94.63%); 30,386/30,674 retained predictions (99.06%) were the latter. Neither is the dominant training joint class. Epoch-30 class-agnostic final AP 8.60% vs warm 60.23%; scratch only 3/150 reference-present classes had predictions, 1/150 nonzero AP (warm 144/150, 130/150). No score-floor effect explains collapse.

Leading hypothesis: replacing D1 focal classification matching cost with mean negative log role probabilities while retaining weight 6 substantially changes the cost scale. Incorrect semantic assignments may overwhelm temporal correspondence; loss decreases without meaningful event localization. EMA averaging and dropout-dependent predictions are competing hypotheses. No confirmed root cause or identified direct implementation bug. Inspect ordinary and EMA checkpoint weights on identical fixed windows in eval/train modes; then, if warranted, test reduced or scheduled semantic-matching weight, with class-agnostic proposal recall and early validation epochs 1/2/5. Do not blindly rerun 30 epochs. A matched D1 continuation would control additional training budget. No corrective training or further GPU execution has been performed or authorized by this record.

## Reproduction and privacy

Run `python3 summarize_d2a.py /path/to/D2A_Analysis.zip --output aggregate_results.json` with the compact private export. It verifies plan linkage, available config/audit hashes, optimizer counts, best metric and exports aggregate metrics, native roles, sensitivity, training means and receipts. Fractions are stored as fractions (multiply by 100 for percentages). Raw predictions/feature arrays/weights and label-derived manifests are retained privately, not committed. The compact export omits weights and runtime code; source identity was cross-checked against archived repo files. The larger private `D2A_Scratch_Diagnostics.zip` supports additional raw-prediction diagnostics but is not needed to reproduce compact aggregates. No checkpoint re-inference was performed in the analysis environment (no PyTorch or I3D feature arrays).

See [aggregate results](aggregate_results.json), [replay script](summarize_d2a.py), and [prior exact training source](../2026-12-29_phase4_D2A_compositional-dualdetr/source/).

## Prospective direction (not approved experiments)

D2A remains closed-set: decoder object/verb/target heads are fixed, the joint tuple decode is restricted to 244 official combinations, and the encoder selects proposals with the 244-class head. Keep D1 and warm D2A as supervised baselines. Separate object identity/attributes from output terminology (registry); preserve unknown versus absent/occluded target. A class-agnostic or verb-based proposal encoder could avoid explicit dependence on known tuples, but must be evaluated for recall on unfamiliar objects. Closed-set benchmarking and unconstrained deployment decoding are distinct.

Revised research options:
- **D3:** Compare existing joint-class, eventness-only and verb-based proposal selection. Measure candidate recall at matched budget, known and held-out categories, before modifying role heads.
- **F1:** Small TPV feature pilot before full extraction; compare available I3D baseline, DINOv3 / SigLIP 2 image features, V-JEPA 2/2.1 or VideoMAE video features and potentially Qwen vision tokens. Match splits and temporal clocks, separate extraction vs head inference cost, measure spatial/detail recognition and temporal detection. Do not assume new feature dimensions are directly interchangeable or cache dense features everywhere.
- **O1:** Pilot text and image-reference-conditioned object discovery (YOLOE/OWL-ViT/Grounding DINO, exemplar retrieval with DINO features), using FineBio spatial labels and disjoint reference/query recordings. FineBio paper reports 1,346 FPV and 589 TPV annotated frames, 71,548 object boxes, including manipulation states. Sparse TPV and occlusion limit supervision. Compare held-out object categories, familiar/new combinations, 1/3/5 examples and unknown rejection.
- **O2/D4:** Learn event-conditioned selection of actual detected object instances/tracks for manipulated and affected roles rather than fixed category outputs. Train spatial association only where supported by box/role annotations; category-only labels provide ambiguous weak supervision. Modular detectors first, shared feature/attention integration later only if supported by results. Physical object discovery, identity, role association, timing, verb and joint event accuracy must be distinguished. Use ground-truth boxes and intervals as diagnostic oracles, never deployment inputs.
- **D2B:** Defer original conditional fixed-role decoder; incorporate its relation-modeling motivation in O2/D4 if justified. Retain selective VLM verification and later procedural reconstruction. No new implementation, TPV extraction or evaluation is implied by this discussion.

Relevant literature: [Opening the Vocabulary of Egocentric Actions](https://arxiv.org/abs/2308.11488), [DeTAL](https://doi.org/10.1109/TPAMI.2024.3395778), [YOLOE](https://arxiv.org/abs/2503.07465), [OWL-ViT](https://arxiv.org/abs/2205.06230), [Grounding DINO](https://arxiv.org/abs/2303.05499), [Rendezvous](https://arxiv.org/abs/2109.03223), [V-JEPA 2.1](https://arxiv.org/abs/2603.14482), [DINOv3](https://arxiv.org/abs/2508.10104), [SigLIP 2](https://arxiv.org/abs/2502.14786), [FineBio expanded paper](https://doi.org/10.1007/s11263-025-02523-2). These establish candidate mechanisms, not verified LabCV transfer.

Preserve official participant splits and untouched official test. Use a separate category-held-out development protocol; unseen-to-LabCV is not necessarily unseen to pretrained foundation models.
