# LabCV Phase IV: automated CPU data preparation

This independent package implements the agreed Phase IV data preparation against the existing FineBio VM assets. It does not start training, change checkpoints, download datasets or start/stop a VM. Read PLAN.md for the saved research decisions.

## Run on the existing source machine

Requirements: Python 3.10+ (existing pinned VM Python environment is suitable), ffmpeg and ffprobe. No PyTorch, model, or GPU imports for preparation. Python's standard library is sufficient. Run the following only where source media and annotations already exist. Do not start a paid VM solely because this README gives a command.

```bash
cd ~/LabCV_Phase_IV
bash prepare.sh all
```

By default the new output is `/mnt/disks/labcv/phase4/datasets/phase4-v1`. The command performs inventory, selection, augmentation, reference/target generation, frame extraction and structural validation. All stages are CPU. The previous `execution/inputs-v1`, `execution/run-v2` and source files are read-only. Explicit paths can be supplied if the current source layout differs.

```bash
# Inventory-only, if desired (not required before all).
bash prepare.sh inventory
# Build manifests without decoding; resume with frames.
bash prepare.sh build
bash prepare.sh frames
# Verify existing dataset.
bash prepare.sh validate
# Different experimental config requires a new output path.
OUT=/mnt/disks/labcv/phase4/datasets/phase4-v2 bash prepare.sh all --train-count 350 --valid-count 40 --workers 4
```

Re-running `all` with the identical build configuration reuses completed manifests and per-record frame receipts. A partially interrupted build without a completion marker rebuilds metadata deterministically. A failed/interrupted frame stage can be resumed via `frames`, which reuses valid receipts. Do not run two writers against the same output simultaneously. Logs report inventory, selection, variant progress and cached recordings. `status.json` records stage, PID and last stage update; during frame extraction use live terminal output to track individual recordings. A stale status alone does not establish liveness.

### Expected source layout

```
/mnt/disks/labcv/
  source/annotations_verb.json
  source/train.split1.bundle.bin
  source/action_annotations/<video_id>.txt
  source/specialists_train_v3_archives_actionformer.tar
  source/specialists_train_v3_archives_mstcn.tar
  source/cache/valid/actionformer/<video_id>/candidates_all.json
  source/cache/valid/mstcn/<video_id>/segments_steps_only.json
  media/{train,valid}/<video_id>.mp4
  execution/inputs-v1/{train,valid}/inputs.jsonl  # optional old selection
```

The builder supports extracted caches or the archived tar layout and does not access test recordings. `--source`, `--annotations-dir`, `--cache-dir`, `--af`, `--ms`, `--video-root`, and `--previous` override these paths. Missing video/annotation/cache records are reported and excluded rather than silently substituted. Metadata and split files must match the official split sizes and membership. The source code assumes the previously verified FineBio 30000/1001 CFR 4:3 geometry; actual decoded PTS, native frame counts and geometry are checked before materialized status. If the source is different, a timebase adapter is required rather than pretending its timing is valid.

## Implementation

- `prepare.py`: inventory, proposal selection, paired variant generation, manifests and checks; stages `inventory`, `build`, `frames`, `all`, `validate`.
- `core.py`: annotation parsing, diversity scoring, interval transformations, corruption, multiscale frame planning, target generation and exact shared evidence contrasts.
- `build_evidence.py`: archived Phase III source adapters, changed to permit reporting partial coverage.
- `sample_frames.py`: archived Phase III exact CPU decoding, amended to verify source frame count and record source hash once per recording. One shared decode per recording, source frames reused across original and virtual edited variants.
- `prompts.py`: explicit model-visible allowlist and five-field schema.
- `execution_data.py`: Phase IV data loader; preserves archived timestamped-image encoder, no fixed record count, checks edited vs source timestamp mapping. It is not a new trainer. Processor/model integration is not exercised in these CPU tests.
- `audit_snapshot.py`: standalone read-only audit of archived Phase III JSONL plus illustrative candidate corruption metadata. Does not build a new real dataset from incomplete archive annotations.
- `test_cpu.py`: reproducible synthetic end-to-end CPU test and unit tests; requires ffmpeg/ffprobe. `CPU_TESTS.txt` records actual local execution.
- `reference/`: archived vocabulary and independent SOP mapping from executed Phase III package.

## Data design and implementation choices

Base selection targets 400 train and 45 validation windows. Greedy selection strongly rewards uncovered recordings and uses inverse-frequency/diversity features (protocol, labels, participants, step durations, transition, repetitions, concurrent operations proxy, atomic density/verbs, annotation disagreement, proposal type). The 65% maximum overlap relative to the smaller window is a working redundancy limit. Uniform, event-centered and suitable old windows are eligible. Natural ambiguity and execution style are approximated using annotations/recording IDs, not visually assessed. Explicitly annotated background without steps or atomic annotations is eligible as weak negative supervision. Unverified annotation-negative windows remain in the audit pool, excluded from supervised selection.

A base window receives original and feasible corrupted evidence. For edit-eligible windows, alternate omission/repetition to balance count. Generate remapped evidence, combined variants, and when possible a shared exact specialist-payload contrast. There can be more than four variants per base window. The builder does not set training sampling weights, enforce the provisional mixture, or determine optimizer updates. Report actual counts by condition/base/recording and sample from the pool later. No forced edits when eligibility is poor. Each candidate-only variant uses identical images and target to its associated video. Generic corruption picks a native operation on existing candidates and tries alternatives if the visible payload does not change. Label substitutions are constrained by SOP/valid fused-operation tuples; inserted scores inherit native scores but are simulated. Annotation agreement is recorded before and after generic corruption (a perturbation may sometimes improve existing errors). Do not assume every corruption is strictly destructive. The nine operator families are deletion, insertion, substitution, boundary shift, split, merge, atomic omission, atomic shift and object substitution. Omission-targeted removal and stale or shared candidate contrasts supplement these. The source identities and all perturbation provenance stay external to the prompt.

Virtual cuts are snapped outward to source frame boundaries. Require complete target occurrence, >=2 s context on both sides, >=1.5 s edit length, no overlap with other annotated steps, no cut through annotated atomic operations, and at least one atomic operation in the interval. Omission windows remain >=10 s; repeat windows <=40 s. These conservative provisional limits may reject most edits in dense recordings. Use only genuine source frames with piecewise source/output frame mapping. Every interval is intersected with retained chunks and shifted; repetitions receive new occurrence IDs. Remapped specialist candidates are simulated, not measured on edited footage. Exact shared candidate payloads control the specialist text, but durations/frame timestamps may differ and cut artifacts remain possible. No sham-cut controls or independent visual review are included in this first package. No reordering or physical edited MP4/native video processor implementation; use exact virtual timeline plus explicit timestamped multiscale image fallback. No DETR input in this version; Phase III had none, and optional spatial support can be added when its timestamp mapping is verified.

Five-field targets preserve separate procedural occurrences. Descriptions summarize all unique atomic tuples with multiplicities rather than arbitrarily limiting to six, while full ordered operations, hand sides, clipping, and source references remain in provenance. A repeated synthetic occurrence is flagged `repeat`; ordinary correctness is null. Omitted occurrence is absent from the edited step list and recorded in edit metadata. No local `missing` records because full recording-level SOP occurrence reconciliation is outside this preparation task. Reference supervision remains annotation-derived. The 96 local atomic cap and 0.2 score floor are working defaults. No additional learned modules.

Overview frames cover the entire window at about 1 FPS; up to two evidence-guided dense regions use nominal 4 FPS for up to 6 s. If the 64-frame cap is reached, dense regions are evenly downsampled; actual frame indices and times are retained. All images are 768x576, with estimated 432 visual tokens per image based on the Phase III processor. Exact input/target token counts and memory must be measured with the pinned Qwen processor before training. The previous trainer/evaluator have old output schema and fixed-size assumptions; do not invoke them on this dataset unmodified.

## Outputs

```
phase4-v1/
  config.json
  source_inventory.json
  {train,valid}_candidate_windows.jsonl
  base_windows.jsonl
  diversity_report.json
  edit_manifests.jsonl
  provenance.jsonl
  {train,valid}/{inputs,targets,prompts}.jsonl
  {train,valid}/preview.json
  frames/{train,valid}/<video_id>/{source_frame}.png
  frames/{train,valid}/<video_id>/receipt.json
  summary.json
  build_complete.json
  status.json
```

`summary.json` is `planned_frames` until source media are decoded and checked, then `frames_materialized`. The loader refuses metadata-only data. Source media stays immutable, frame receipts include hash and actual source PTS/timebase. Reference fields and model inputs are separated; generated prompts contain no source/edit identity, edit markers, reference timestamps, or corruption descriptions. Essential validation checks split/participant separation, target schema, timeline and occurrence count, frame-time mappings, exact paired evidence, identical paired visual inputs/targets, candidate regeneration and file presence. All output dataset files/media should remain private. Do not commit the source recordings, annotations, outputs or weights to GitHub.

## Verified locally vs outstanding

The attached Phase III ZIP and results tar SHA-256 match the handoff. The package was tested on synthetic test-pattern videos and simulated native source/cache records, including actual frame decoding, omission/repetition, all four conditions, shared candidate contrasts and resume behavior. The supplied archived real Phase III records were audited separately. Native FineBio media, native annotation CSV files and full specialist caches were not mounted in the local execution environment, so full-source selection and final media materialization on real FineBio have not been run. Exact eligibility, full dataset counts, edit plausibility and final resource requirements are unknown. No live VM or GPU execution, no repository commits, and no changes to prior datasets/checkpoints/results were made. Run the above CPU preparation on existing assets, then inspect summary/diversity reports before separately authorizing training.
