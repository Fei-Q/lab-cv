# Lab-CV v2.10: data staging, interfaces and execution gates

**Current implementation update:** Dataset-readiness pass (2026-11-29): split-aware materializer, explicit review/release receipts and paired cluster comparison implemented; 63/74 validation reference drafts and 27/27 training diagnostic slots materialized, 500-slot training plan generated. All 23 CPU regressions passed. None of these drafts is released; dense inputs, remaining candidate caches, actual processor/P0, full M1 materialization, verified corrections and recording-level aggregation remain pending. See the [readiness guide](../qwen/READINESS.md) and [generated artifact backup](https://drive.google.com/file/d/1uhARkLI8Vc_iC7FL0PczakzB1riQX9x8/view?usp=drivesdk).


This guide describes the published snapshot, not a command to execute new GPU work. The module READMEs are the source of the exact command line interfaces. Keep raw data, generated outputs and secrets outside Git.

## Generated artifact backup (v2.10)

Columbia Drive: `lab-cv/FineBio_data/prepared/labcv_v2.10_generated_artifacts_20261129` ([folder](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm)). Both archives include a README and SHA-256 manifest of the original nested files. No source data, predictions or review results were regenerated or relabeled.

| Archive | Content | Status |
|---|---|---|
| [labcv_v2.10_preparation_artifacts_20261129.zip](https://drive.google.com/file/d/1ygjHoZMNxog3Tpwwu3aNoWJ7wB5PFlDI/view) | Original inspection dataset, multimodal/evaluation and training-runner snapshots, diagnostic audit | 49 unreleased examples; no trained checkpoint |
| [labcv_v2.10_spatial_smoke_artifacts_20261129.zip](https://drive.google.com/file/d/174OPOvvxYsGCqx5DFmEoJqjvrXVKsVla/view) | Original one-clip detections/tracks and five review overlays | Historical smoke run, separate from full seven-clip pilot |

Unpack the outer preparation archive, then `original/labcv_dataset_v3_pilot_rev1.zip`; its unchanged inner directory contains `labcv_dataset_v3_pilot/pilot_final`. Point `LABCV_PILOT` / `DATASET` at that directory. The old v3 name is historical, not an active version. The active project and implementation version is v2.10. Newly built records use `labcv.dataset.v2.10-pilot.1`; existing records retain their original schema identifier and are accepted by the unchanged structural schema and loader. Source hashes on the historical dataset refer to the original source snapshot. Do not relabel archived records to change their provenance.

Existing backups: [specialist train predictions](https://drive.google.com/drive/folders/1RvCRr_9ymos_BohV7MjnpEbpVjPwLyOE), [full spatial pilot](https://drive.google.com/drive/folders/1aicN72YJBQX9wweCmJ2UekIB6UTYYni4), [interim dense audit](https://drive.google.com/drive/folders/1AiMpRm0Kx1hNlM5FD1fBap5MdFBGp7Tr), [validation outputs](https://drive.google.com/drive/folders/12BZeGCVbC6q0BuoRAyXpjsiFO2_Mzku7). These existing backups are not duplicated in the new archive.

## External data layout

The original FineBio sources and prior archives are maintained in the project storage (`lab-cv/FineBio_data` on Columbia Drive and previously verified GCS backups). Do not replace or relabel originals. The scripts use explicit local paths, not a hard-coded mount. Stage only the intended split; leave test targets untouched until final evaluation.

| Asset | Local location used by builder / runner |
|---|---|
| Official training split | `SOURCE/train.split1.bundle.bin` |
| Temporal metadata | `SOURCE/annotations_verb.json` |
| Source alignment audit | `SOURCE/finebio_timebase_audit_v1.json` |
| Training COCO annotations | `SOURCE/v1_train_fpv.json` |
| Native action/step annotations | `ANNOTATIONS_DIR/VIDEO_ID.txt` |
| MP4 source | `VIDEO_DIR/VIDEO_ID.mp4` (Drive folder `videos_fpv/videos_fpv_train`) |
| Original FPV annotated images | `IMAGE_DIR/IMAGE_STEM.jpg` |
| Frozen ActionFormer training outputs | `SOURCE/specialists_train_v3_archives_actionformer.tar` |
| Frozen MS-TCN++ training outputs | `SOURCE/specialists_train_v3_archives_mstcn.tar` |
| Frozen exact-image DETR outputs | `SOURCE/specialists_train_v3_archives_deformable_detr.tar` |
| Vocabulary and expected protocol crosswalk | `SOURCE/finebio_vocabulary_v1.json`, `SOURCE/protocol_step_mapping.json` (exact published reference copies in `../reference/`) |
| Dense spatial outputs | `DENSE/train/{detections,tracks}/VIDEO_ID/{data.npz,receipt.json}` |

`SOURCE`, `ANNOTATIONS_DIR`, `VIDEO_DIR`, `IMAGE_DIR` and `DENSE` are placeholders for absolute paths. The vocabulary and crosswalk are also staged from the project's reference files; verify their hashes against the included copies. `finebio_protocols_v1.json` is the expected-protocol master, not an execution record. The timebase audit and original labels remain in the data store. Read [sparse runner](../cv/sparse_v1_1/README.md) and [dense runner](../cv/dense_v1/README.md) for checkpoint staging, manifest classes and independent environment setup. Never switch source videos or overwrite receipts in the same cache root. The dense runner may include held-out *input* metadata; it does not contain test targets or grant permission to inspect them.

## CPU dataset generation

From `scripts/labcv_pipeline/qwen`, use an isolated Python environment, install `requirements-cpu.txt` and a compatible CPU Torch/torchvision pair if running loader/scorer tests. FFmpeg and ffprobe are needed for media checks. The following illustrates actual builder arguments (not an instruction to start training):

```bash
python build.py --source "$SOURCE" --annotations-dir "$ANNOTATIONS_DIR" \
  --video-dir "$VIDEO_DIR" --image-dir "$IMAGE_DIR" --dense-root "$DENSE" \
  --out "$DATASET"
python render_examples.py --dataset "$DATASET" --vocab "$SOURCE/finebio_vocabulary_v1.json"
python materialize_preview.py --dataset "$DATASET" --video-dir "$VIDEO_DIR" \
  --image-dir "$IMAGE_DIR" --out "$DATASET/previews" \
  --examples P02_01_02_A_image P02_01_02_B_focused P02_01_02_E_joint
```

The historical `build.py` implementation is train-only and pilot-scale. For current split-aware construction, use `materialize_dataset.py` as documented in the [readiness guide](../qwen/READINESS.md). It creates `evidence_records.jsonl` and `examples.jsonl` with separate targets, plus review queue, source manifest and report. `render_examples.py` produces draft model-facing text, not processed tensors. Use `--recordings` only with official training IDs. A missing dense receipt remains pending, not an empty detection result; mismatched digest or linkage is an error. Do not reuse a smoke tracker identity across full recordings. The validation sampler `plan_validation.py` reads metadata only; the 74 planned slots need their actual inputs and targets constructed before scoring.

## Tests

Original regression logs are included. To reproduce Qwen CPU tests, use actual prior inspection data and staged source media (not included in Git):

```bash
export LABCV_PILOT=/absolute/path/to/pilot_final
export LABCV_SOURCE=/absolute/path/to/source
python test_next.py
python test_runner.py
```

The builder-specific `test_local.py` and exact preview verification are described in `../qwen/pilot_README.md`; inspect its fixture paths before running. Prior reports reflect 9+7 CPU regression tests and the earlier builder's six tests. The GPU stack and exact Qwen processor are unverified, not tested by these logs. Processor probe and P0 commands are documented in `../qwen/README.md`. `--allow-unreleased-probe` is permitted only for explicitly authorized disposable P0, never T0/M1. Do not run P0 simultaneously with ongoing specialist inference without checking GPU/host resources. Store all new dataset and run artifacts externally with checksums and code revision. Re-evaluate the full fixed validation set using matching IDs and the same prompt/sampling configuration for B1/B2/M1; D's queried candidate is an explicit B1 exception.

## Outstanding gates (current snapshot)

- Verify completed real dense DETR/BoT-SORT receipts and integration; reconcile train/valid coverage.
- Independently review observability and target validity; implement the review/release process and scalable 500-example allocation. Build actual validation examples with no test-label access.
- Run real processor probe and authorized P0 GPU tests; only then T0 and fresh M1.
- Finish raw specialist baseline comparison, recording-level aggregation, verified correction/recovery and introduced-error analysis, human claim rubric and paired participant/recording statistics.
