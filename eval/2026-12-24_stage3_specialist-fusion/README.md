# Stage 3: matched specialist complementarity and fusion

**Completed:** 2026-12-24. CPU matched specialist analysis and 692 full VLM inference jobs (346 each for M0 and E5), plus 16 preflight jobs. Official FineBio validation split, 30 recordings from five participants. No training, no test-split evaluation, no new I3D extraction or specialist inference. Cached native specialist predictions were reused.

## Research question

Can cached ActionFormer (atomic operations) and MS-TCN++ (steps) complement standalone VLM perception, and can a VLM use visual evidence to resolve incorrect specialist hypotheses? Reuse the frozen Stage 2 panel and model weights to isolate evidence conditions.

### Methods

- CPU: matched native ActionFormer and MS-TCN++ caches from all 30 validation recordings, preserving native timestamps and label crosswalks. Compare unrestricted and option-restricted retrieval, independent and fused heads, score floors 0 and 0.2, top-k coverage, midpoint accuracy and temporal localization. Compare archived Stage 2 field predictions on the same cases. Top-k coverage is an availability bound, not achieved correction.
- Atomic: 60 3-second midpoint cases. Three matched conditions (video, evidence, fusion) and 46 unique crossed video/evidence jobs per model from 24 donor pairs, both directions with duplicates deduplicated. One JSON record with verb, manipulated object, affected object and anatomical hand. Global vocabulary, 128 generation-token cap, unknown allowed. Affected-object scoring has 28 positive annotated cases, not absence claims. Crossed report uses paired directions (48 verb comparisons; two directions repeat already evaluated jobs) and is not an independent sample.
- Procedural: 30 16-second midpoint windows, original Stage 2 MC options, 32-token cap. AF text, video+AF, AF+MS text, video+AF+MS. Up to 24 overlapping fused AF candidates, chosen by confidence floor 0.2 and temporal round robin. MS hypotheses explicitly include predicted step labels: these conditions do not establish independent action-to-step reasoning.
- Model: Qwen3-VL-4B-Instruct (M0 frozen, E5 historical adapter at step 644), pinned weights and working Qwen3 environment. 4 FPS, 4–64 frames, 50,176–200,704 pixels, BF16, SDPA, greedy decoding, batch size 1. Runtime and exact fingerprints in provenance/.

## Results and interpretation

### Specialist availability

At score floor 0.2 with unrestricted fused-head ActionFormer:

| Reference field | Top-1 | Top-5 |
|---|---:|---:|
| Verb | 49/60 | 56/60 |
| Manipulated object | 41/60 | 51/60 |
| Affected object | 19/28 | 26/28 |
| Verb + manipulated object | 36/60 | 48/60 |
| Verb + manipulated + affected | 17/28 | 25/28 |

MS-TCN++ step midpoint agreement: 27/30. ActionFormer does not assign anatomical hand. On matched Stage 2 E5 independent verb+manipulated predictions, both E5 and AF top-1 correct 7/60; AF only 29/60; E5 only 0/60; neither 24/60. Independent MC answers are not a binding evaluation of a single generated record.

### Joint generation

| Model | Condition | Verb | Verb + manipulated | Verb + manipulated + hand | All 4 (positive affected) | Structurally valid |
|---|---|---:|---:|---:|---:|---:|
| M0 | Video | 11/60 | 3/60 | 3/60 | 0/28 | 56/60 |
| M0 | Evidence | 46/60 | 32/60 | 0/60 | 0/28 | 59/60 |
| M0 | Fusion | 37/60 | 27/60 | 23/60 | 11/28 | 60/60 |
| E5 | Video | 14/60 | 4/60 | 3/60 | 2/28 | 47/60 |
| E5 | Evidence | 39/60 | 27/60 | 13/60 | 7/28 | 28/60 |
| E5 | Fusion | 37/60 | 25/60 | 20/60 | 10/28 | 26/60 |

Fusion improves joint role/hand agreement over video alone, but degrades verb + manipulated agreement versus evidence alone (M0 32→27; E5 27→25). E5 evidence-to-fusion joint verb+manipulated+hand gains 9 and loses 2 cases; M0 gains 23, loses none. E5 structural validity is lower in specialist-conditioned prompts, so parse behavior and semantic error remain separate concerns.

### Crossed verification and step recognition

Wrong donor evidence strongly biases prediction. Crossed verb agreement is 2/48 M0 and 5/48 E5, compared with matched fusion 29/48 and 31/48. Both follow the wrong top-candidate label in 34/48 comparisons overall (46/48 top-candidate conflicts). These paired comparisons measure dependence under conflicting inputs, not calibrated visual verification.

| Model | AF text | Video+AF | AF+MS text | Video+AF+MS |
|---|---:|---:|---:|---:|
| M0 | 12/30 | 11/30 | 27/30 | 25/30 |
| E5 | 10/30 | 11/30 | 27/30 | 27/30 |

Neither model exceeds the 27/30 deterministic MS midpoint baseline in aggregate. With video+AF+MS, M0 recovers 3 MS errors but damages 5 correct answers; E5 recovers 2 and damages 2. Action descriptions alone remain insufficient to recover reliable step labels. Adding step hypotheses largely transfers specialist accuracy rather than demonstrating reasoning. Do not interpret fusion as autonomous verification.

**Limitations:** Annotation agreement is not human-verified visual correctness; selected midpoint cases do not measure continuous detection. Five correlated participants and repeated donor windows are insufficient for independent-case significance claims. No raw-footage visual audit was conducted in this archival step. The results motivate cross-view perception, compact schemas and targeted verification before further integrated training.

## Public artifacts

- scripts/: exact VM inference, CPU analysis, preparation, scoring, monitoring, export and tests, with original private-package README retained for operational provenance.
- results/cpu/: aggregate specialist and paired diagnostic tables; results/gpu/: aggregate model, paired recovery/damage and crossed-control tables.
- provenance/: original runtime records, input/plan/export manifests, database completion counts, archive hashes and reproducibility audit. No private recording-level rows or data files are included in this public archive.

The original private VM package and result ZIP remain available to the authorized project owner. They contain recording-level specialist caches, frozen references and prompts, per-case results, raw responses, databases and logs. The source/export README explicitly restricts these files to private use; a public Git branch is not an access-control boundary. Do not redistribute until applicable data terms permit. The published scripts do not run end-to-end without the original authorized inputs and media. Exact archive names and SHA256s are in provenance/verification.json.

## Reproduce (authorized local environment)

1. Obtain the two exact private ZIPs through authorized project storage; verify hashes against provenance/verification.json.
2. Extract the VM ZIP to stage3_package/. Its inputs/ directory and vendored backend are frozen. Do not replace older scripts or adjust model registrations silently.
3. Follow scripts/PRIVATE_PACKAGE_README.md for CPU checks, preparation, previous Stage 1 model/environment and Stage 2 clip requirements, gated GPU inference, monitoring and export. Commands: chmod +x stage3.sh; ./stage3.sh test; ./stage3.sh prepare; ./stage3.sh evaluate --gpu 0 --models labcv_m0 labcv_e5.
4. Extract the private completed results ZIP into a separate run directory. Recompute reports using python stage3_package/report.py --run /absolute/path/to/extracted/results --out /absolute/path/to/recomputed. Requires only authorized inputs, no GPU. All nine report CSV/JSON files reproduced byte-for-byte during archival validation. Eight archived CPU tests reran successfully. Both SQLite databases and all exported file hashes verified. No GPU rerun.

See [Stage 2](../2026-12-24_stage2_finebio-capability-diagnostics/) for the frozen panel and preceding diagnostic context. The main submission branch is unchanged.
