# Stage 2: FineBio capability diagnostics

**Run date:** 2026-12-24 (UTC). Test atomic recognition, temporal reasoning, and action-to-step mapping with video, text-only, matched swapped-video and annotated-action controls. No specialist evidence or training.

## Frozen dataset and results

30 official validation recordings from 5 participants across 7 protocols, 60 isolated 3 s event clips and 30 16 s sequence clips. Seed 42; target action at midpoint; selection by annotation eligibility and coverage, not model performance. 576 jobs/model, all 2,880 completed without runtime errors: 292 scored native questions, 12 unscored descriptions, 163 text controls, 79 swaps, 30 oracle-action questions per model. E3, COCO image panel, and synchronized multiview panel were not run. Native 2–4 choices, U explicitly abstains; invalid answers and abstentions count as incorrect, but report separately. The panel covers selected positive annotations and is not a full reconstruction or detection benchmark. Validation recordings were used during earlier model development.

| Native task (N) | M0 | E5 | Qwen7 | LabOS7 | Cambrian7 |
|---|---:|---:|---:|---:|---:|
| Verb (60) | 26.7% | 35.0% | 16.7% | 23.3% | 21.7% |
| Manipulated object (60) | 48.3% | 45.0% | 50.0% | 53.3% | 43.3% |
| Affected object (28) | 35.7% | 42.9% | 32.1% | 60.7% | 21.4% |
| Hand (60) | 46.7% | 48.3% | 70.0% | 48.3% | 60.0% |
| Order (30) | 66.7% | 66.7% | 66.7% | 66.7% | 73.3% |
| Boundary (24) | 62.5% | 70.8% | 33.3% | 16.7% | 12.5% |
| Procedural step (30) | 40.0% | 40.0% | 40.0% | 33.3% | 40.0% |

Interpretation (including corrections from full reference export):
- E5 corrects seven M0 verb errors and introduces two (net +5/60); balanced accuracy rises 25.0% to 33.3%. Four of five participants improve; sample too small and clustered for definitive generalization. Neither other recognition fields nor step/order consistently improve.
- Boundary clip centering creates a biased target distribution: 18/24 in 4–8 s and 6/24 in 0–4 s. Always predict 4–8 s = 75%, above E5 70.8%. E5 balanced accuracy 63.9% covers only two represented bins. Randomize event positions in future temporal tests; do not conclude reliable localization from raw accuracy.
- E5 matched native vs text: verb 8/24 vs 4/24; manipulated object 14/24 vs 5/24; affected 3/7 vs 0/7; hand 15/24 vs 17/24. Correct native-to-correct donor switches: 1/8, 6/14, 2/3, 2/15, respectively. A changed output alone is insufficient evidence of correct video use. Qwen7 abstains 162/163 text prompts; M0 56/163; E5 15/163. Text accuracy depends on willingness to answer. E5 predicts left hand 51/60; Cambrian right 60/60; actual right 36/60.
- Joint per-event accuracy from independently prompted fields (not generated full event records): M0/E5 7/60 verb+manipulated object, 4/60 also correct hand, 0/28 all four on affected-object positive events. LabOS7 11/60, 6/60, 4/28. E5 isolated gains do not yet compose into complete event recognition.
- Step (same 30): M0 text 5/30, oracle 12/30, native 12/30; E5 7/30, 13/30, 12/30. E5 oracle corrects 7 text errors, introduces 1. Annotated actions improve on text-only, not much on video-only. Missing material identities, context and reasoning remain possible bottlenecks. This is not a causal upper bound on achievable procedural performance.
- All 12 descriptions per Qwen-family model hit their 128-token limit. Five E5 descriptions mention annotation language despite no annotations supplied. No semantic scoring without human visual review. Do not label unannotated events as hallucinations or assume labels are visible.

## Reproducibility

[Complete export](results/stage2-complete.zip): frozen panel (jobs, references, clip specifications, source/hash inventory, coverage, media receipts, review template), full/preflight SQLite snapshots, all logs, runtime JSONs, report including raw predictions, matched controls, per-class/recording/protocol results and review responses. Browse [summary](results/summary.csv), [matched controls](results/matched_controls.csv) and [coverage](results/coverage.json). No media or checkpoints included.

The exact Stage 2 source files and expected Stage 1 config are in [scripts](scripts/). See [original design](scripts/ORIGINAL_PLAN.md) for full method, optional panels and constraints. Its pre-execution status is historical, superseded by the verified completed run. The final manifest confirms the source hashes match; Stage 2 SQLite configuration binds the **corrected** Stage 1 scripts. Device: same Blackwell, Qwen native BF16 at nominal 4 FPS, 4–64 frames, 50,176–200,704 pixels; Cambrian FP16 at 1 FPS, max 128 frames. Greedy 32 tokens for multiple choice, 128 for descriptions, batch 1, SDPA. Sample counts and grid/resolution differ across native processors. Qwen2.5/LabOS and Qwen3/M0-E5 share respective backbone/processing settings.

### CPU report replay (no dataset, weights or GPU)

```bash
# From this directory
python3 -m zipfile -e results/stage2-complete.zip /tmp/labcv-stage2-replay
cd scripts
python3 report.py --panel /tmp/labcv-stage2-replay/panel \
  --run /tmp/labcv-stage2-replay/run --export /tmp/labcv-stage2-replay/recomputed
python3 -m unittest -v test_stage2
```

The report command uses only frozen references and committed raw responses; synthetic test additionally requires FFmpeg. The top-level verify_results.py cross-checks all saved reference hashes, code/invocation fingerprints, and full report counts without GPU. The archive is the original complete exporter output, not the earlier truncated export which lacked references.

### Regenerate panel and rerun (authorized FineBio access required)

Use original source data only from authorized copies; retrieve exact P05/P09/P15/P24/P32 validation recordings. Inventory requires all 30; missing seven MP4s in first attempt were restored before creating the frozen panel. All 90 final clips decoded successfully. Default original paths in prepare.py are VM-specific. Use identical original data paths and ffmpeg version for byte-identical manifest and encoded receipts; alternate machine paths/encodes can change the hashes, so prepare a **new** run. Match source checksums and compare the logical jobs, labels and timestamps to archived panel; never silently overwrite or modify frozen fingerprints. FineBio data access terms and training-source provenance are in the project main documentation at the pinned source commit.

```bash
# From scripts, with repaired Stage 1 environments prepared as in Stage 1 README.
ROOT=/absolute/persistent/lsv-stage1-v2
CPU="$ROOT/envs/cpu/bin/python"
STAGE1="$(realpath ../../2026-12-24_stage1_lsv-procedural-monitoring/scripts)"
PANEL=/absolute/persistent/lsv-stage2-v1/panel
RUN=/absolute/persistent/lsv-stage2-v1/run
"$CPU" prepare.py inventory --metadata /path/to/annotations_verb.json \
  --train-split /path/to/train.split1.bundle.bin --annotations /path/to/action_annotations --videos /path/to/valid
"$CPU" prepare.py all --out "$PANEL" --metadata /path/to/annotations_verb.json \
  --train-split /path/to/train.split1.bundle.bin --annotations /path/to/action_annotations --videos /path/to/valid
"$CPU" prepare.py validate --out "$PANEL"
# Do not compete for the GPU with Stage 1. Run in tmux, after Stage 1 finishes.
"$CPU" run.py evaluate --root "$ROOT" --stage1-code "$STAGE1" --panel "$PANEL" --run "$RUN" \
  --models labcv_m0 qwen7 labos7 cambrian7 labcv_e5 --gpu 0
"$CPU" report.py --panel "$PANEL" --run "$RUN" --export /absolute/persistent/stage2-report
"$CPU" export.py --panel "$PANEL" --run "$RUN"
```

This automatically executes preflight before full inference for each selected model, preserves successful rows across interruption, verifies versions and takes run locks. Do not skip preflight or launch multiple resident models on the same GPU. A previous manual queue preflight was run first on M0, E3 Stage 1 resumed until complete, then full Stage 2 launched sequentially. The automated runner implements the same gate without needing that queue script.

## Design decisions informed by these results

Keep 4B M0 and E5 as candidate initializations. First assess specialist-only versus VLM-only versus fused complete event recognition on matched cached I3D-derived specialist predictions. Include clean/noisy/oracle evidence and true video swaps. Use participant/recording-level matched analysis, human visibility review, balanced temporal target positions, and joint event correctness. Develop richer temporal action representations (object identities, roles, states, history, provenance). Then train local evidence verification and correction separately from record assembly. Defer larger-model and multiview expansion until they address a specific bottleneck. Evaluate final design on untouched held-out recordings. Stage 2 does not establish causal benefits or independent generalization.
