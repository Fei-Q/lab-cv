# Lab-CV v2.10 dataset design pilot (revision 1)

2026-11-29. CPU-only implementation pass for the approved v2.10 roadmap. **Inspection dataset, not a training release.** The original pilot archive is preserved under its historical filename in the [Generated artifacts backup (Columbia Drive)](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm). New records use the v2.10 schema label; no archived records are relabeled. No new model inference or GPU training was performed. This directory is independent of the existing specialist runners and repository. Source data are read only.

## Contents

- `schemas/evidence_record.schema.json`: canonical visual-window and input evidence record, with explicit evidence availability and provenance.
- `schemas/output.schema.json`: graph-compatible JSON with scene, objects, actions, intervals (focused grounding), events, steps, verification. Scene is an object with optional description and relationships. An interval has start/end and boundary truncation flags. Coordinates normalized XYXY; instance references optional. Includes extended fields without requiring unsupported labels.
- `schemas/example.schema.json`: example question, requested components, target, supervision provenance, eligibility. Inputs and reference targets are separate files joined by record ID.
- `build.py`: train-only pilot builder; deterministic seed, original FineBio TXT/COCO targets, sparse JPEG/dense DETR adapter, cached ActionFormer/MS-TCN++, independent protocol. Selection of input candidates uses only model scores, time, and predicted object classes, not target labels. Candidate query inclusion in D is intentional. Raw archives remain authoritative; selected records are a projection.
- `render_examples.py`: draft prompt projection. Does not read target contents during rendering. Includes source availability and only native scores, not target annotation references. Text is not a processed Qwen sequence.
- `materialize_preview.py`: extract selected source frames, verify original frame indices/PTS, resize and compress preview JPEGs. These are inspection images, NOT a substitute for final native video processing.
- `config.json`: provisional pilot settings.
- `test_local.py`: six local tests including output schemas and references, checksum/candidate-to-track rejection, timestamp status, source-vs-target prompt isolation, and preview hash checks.
- `pilot_final/`: generated records, targets, prompts, source manifest, review queue, report, test output, and real inspection images for three examples.

## Actual pilot

49 examples, 56 unique evidence records (includes 7 additional candidate-review windows), 7 train recordings, one per protocol. A/B/C/D/F each 7 examples, E 14 (7 atomic-only, 7 joint). This intentionally covers tasks evenly, not the agreed M1 proportions. Original hand/verb/role and step rows came from seven original TXT files. Original spatial labels came from the training COCO JSON. All seven raw atomic verb/time multisets agreed with the corresponding prepared verb annotations at 5-decimal precision. An exact duplicate atomic annotation at 83.79–84.87 s in P02_01_02 was identified and recorded, not silently deduplicated. Raw annotation rows are preserved in source data; clip targets preserve overlaps. Step targets use original TXT steps, not predictions or expected protocol order.

- 11 examples have available selected spatial evidence: 7 exact annotated-JPEG detections from the existing sparse cache and 4 video examples from the real P02_01_02 first-30-second smoke cache. 2 have partial spatial evidence; 36 have pending dense evidence. This is not dense coverage of the selected recordings.
- Only 7 examples reference media currently local to this runtime, all P02_01_02. Remaining video/image references are real source filenames, not fabricated media. Six other image anchors are not verified against the source video, so those image examples use the original JPEG and exact-JPEG detector outputs; time-linked specialist inputs are marked unavailable. Do not transfer COCO labels to approximate video frames.
- 3 examples include actual media previews: original annotated image, 31 frames for focused atomic recognition, 64 frames for joint reconstruction. PTS were verified against original H.264 packet presentation times AND decoded FFmpeg showinfo; the odd 31-frame count arises from nearest-source-frame selection at a clip boundary. Qwen processor padding/resampling remains to be tested. Preview JPEGs are separately identified as resized/compressed inspection assets.
- 7 D targets are proposed `retain` assessments based on unique same-role reference match at tIoU >= 0.7; all are REVIEW REQUIRED (not visually adjudicated). 7 additional highest-score unmatched/low-overlap candidate windows have no target label and await visual review. No automatically generated rejection/uncertainty labels. This deliberately does not yet implement a balanced verification training dataset. Revise/reject/unresolved must be manually or otherwise defensibly supervised.
- A targets use annotated boxes and hand relationships where linked. No invented natural-language descriptions, dense trajectories, true persistent identities, or semantic event groups. Joint E targets include actions and steps and deterministic `temporal_action_links`; these are temporal overlaps, not semantic/causal contribution. Actual step occurrence IDs are output-local; no forced expected-step alignment. F global returns only coarse step targets, not atomic actions.
- All 49 are deliberately marked `sft_ready: false`, pending actual model processing/observability checks, dense cache completion and review as applicable. Do not use the draft file as an M1 dataset.

## Reproduce

Python 3.10+ recommended; `numpy`, `jsonschema` (tested locally with numpy 2.3.5, jsonschema 4.26.0). FFmpeg/ffprobe needed only for preview script. No PyTorch/CUDA/Transformers required. Run normal Python (not `python -O`, which disables assertions). Separate output roots are enforced for dataset records.

Source metadata files expected under `--source`:

```
train.split1.bundle.bin
annotations_verb.json
finebio_vocabulary_v1.json
protocol_step_mapping.json
finebio_timebase_audit_v1.json
v1_train_fpv.json
specialists_train_v3_archives_actionformer.tar
specialists_train_v3_archives_mstcn.tar
specialists_train_v3_archives_deformable_detr.tar
```

The archives are the previously backed-up specialist train archives (gzip or plain tar accepted). Original CSV-format `VIDEO_ID.txt` files are read from `--annotations-dir`; source MP4s from `--video-dir`; original COCO JPEGs from `--image-dir`. Defaults for all three directories are `--source`, matching the local analysis runtime. On the VM, point each argument at the actual staged folder; the media files can be absent for metadata-only generation. Missing labels or temporal prediction archives fail rather than fabricating records. Full source videos and archives are not duplicated in this package. Metadata file and selected member hashes are in `source_manifest.json`.

```bash
python build.py --source /path/to/staged_metadata \
  --annotations-dir /path/to/original_train_txt \
  --video-dir /path/to/videos_fpv_train \
  --image-dir /path/to/train_fpv_jpegs \
  --dense-root "$HOME/labcv-results/dense_spatial_v1" \
  --out /path/to/pilot_with_dense
python render_examples.py --dataset /path/to/pilot_with_dense \
  --vocab /path/to/staged_metadata/finebio_vocabulary_v1.json
```

`--dense-root` is optional; uses completed per-recording receipts only, with checked NPZ digests, timebase, class IDs, track-to-detection indices and (when available) root provenance. The exact `labcv_full_cv_v1.zip` runner from Columbia Drive was inspected, including its class order, arrays, receipt and verifier. The adapter's unit test uses synthetic arrays matching that format, not a real completed full-recording cache. It supports the expected `$DENSE/train/{detections,tracks}/VIDEO_ID/{data.npz,receipt.json}` layout. The dense runner's own full coverage verifier should run before production use; this adapter does not replace it. Missing receipts are pending. A bad receipt, digest or mismatched track association fails. For inspection, `--smoke-spatial /path/to/spatial_tracking_pilot_v1_spatial_pilot_results.tar` optionally uses real P02 smoke outputs if full dense receipts are absent; full dense takes precedence. Do not mix smoke track IDs and full-recording track IDs as if they were the same identities. Verify dense root metadata and source hashes before using the pilot for training.

The pilot is train-only. `--recordings` can override the seven recording IDs but validates official training membership. Current builder generates at most one focused example per task and two reconstruction windows per selected recording; it is a first task-generation implementation, not the final 500-example allocator. E currently uses 16-second windows. The M1 sampler must add explicit counts, diversity, moderated balancing and bounded reuse. The builder uses archived training temporal predictions only; validation-specific readers and fixed 74-example manifest remain separate work. No held-out test rows were used for targets.

Local reconstruction of this exact pilot (using original mounted files):

```bash
python build.py --source /mnt/data --out /tmp/pilot_rebuild \
  --smoke-spatial /mnt/data/spatial_tracking_pilot_v1_spatial_pilot_results.tar
python render_examples.py --dataset /tmp/pilot_rebuild \
  --vocab /mnt/data/finebio_vocabulary_v1.json
python materialize_preview.py --dataset /tmp/pilot_rebuild \
  --video-dir /mnt/data --image-dir /mnt/data --out /tmp/pilot_rebuild/previews \
  --examples P02_01_02_A_image P02_01_02_B_focused P02_01_02_E_joint
python test_local.py
```

The shipped tests verify the packaged `pilot_final/`. To validate rebuilt data use the same checks with its path.

## Consequential provisional choices

- Pilot input formatting: JSON candidate sections with explicit availability, vocabulary and protocol. DETR minimum 0.3; max 8 uniformly selected snapshots, 16 boxes per snapshot; prioritize hands and AF-predicted classes while reserving general context. AF fused head minimum 0.2, max 48 local/96 global candidates. MS overlapping segments, no extra adjacent context. Scores uncalibrated. These thresholds/limits are working defaults for token-budget inspection, not empirically optimal. Raw native archives are untouched.
- Qwen visual configs follow v2.10: A 1280x960 single image; B 4s/8fps; C 8s/4fps; D 6s/4fps; E 16s/4fps, B–E 768x576; F global at most 96 frames 640x480; F local provisional 60s/2fps 640x480 (higher than previously discussed 1fps; no claim of memory feasibility). Global frame plan uniformly selects from 8fps lattice; exact frame timestamps must be passed to the native processor, not invented regular timestamps. When dense or verified smoke data are unavailable, nominal CFR frame plans are explicitly pending decode. No video + CV + protocol dropout training introduced.
- Pilot E windows are selected on a regular grid. P02_01_02 starts at 0 intentionally to exercise its smoke cache. B/C focus on sampled events, moderately inverse-frequency within a recording; B intentionally supplies a reference query interval, C a reference semantic query. These are focused tasks, not discovery. E/F target projection limits predictions to the annotated vocabulary; absence of annotations is not absence of actual activity. Review tasks do not silently mark predictions wrong.
- Source JPEG bounding boxes quantized to integer 0–1000; collapsed boxes are omitted. Raw reference boxes retained in original COCO source. No human verification of the new targets is claimed. Scene relationship fields are sparse annotations, not complete scene graphs.

## Next gates (not completed)

1. Obtain completed dense DETR and BoT-SORT receipts/cache and run actual dense ingestion; verify source video/hash consistency, complete train/validation coverage, and regenerate the evidence projections. Stage the selected six nonlocal source videos/JPEGs as needed. Expand JPEG/frame alignment only if joint spatial targets require it; A can remain exact-JPEG supervision.
2. Independently review the 49 examples/14 D review entries, focusing on complete vs partial supervision, visual observability, and false negatives/contradictions. Add revised/rejected/unresolved targets only after review. Review source duplicate and ambiguous step instances. Record review version and provenance. Add additional genuine semantic descriptions/groups where justified.
3. Implement final Qwen3-VL native video processor, actual PTS mapping, assistant-only target collation and measured token/memory feasibility. Do not convert nominal frame metadata to observed facts or use draft prompts with missing evidence as full-input M1.
4. Add controlled M1 allocation and fixed validation manifest, evaluation code, frozen baselines, and P0/T0/M1 training runner as agreed. No new GPU work authorized or launched by this package.
