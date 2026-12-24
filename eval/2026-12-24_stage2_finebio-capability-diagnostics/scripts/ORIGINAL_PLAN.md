# LabCV Stage 2: capability diagnostics

## 1. Purpose and scope

**Question:** which bottlenecks in standalone visual recognition, temporal understanding and procedure mapping warrant architectural support in LabCV?

Stage 1 tested complete LSV tasks. This development experiment isolates component capabilities; it is not an official new FineBio leaderboard, a reconstruction benchmark, object detection AP, training, or evidence that a generated claim is visually true. Preserve Stage 1 and the completed original FineBio tests. This package is separate; no specialist integration, no new weights, no paid runtime launched in preparation.

**Reference sources:** FineBio repository / dataset (Yagi et al., IJCV 2025, https://github.com/aistairc/FineBio/tree/cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3; https://doi.org/10.1007/s11263-025-02523-2), LabCV archived source at https://github.com/Fei-Q/lab-cv/tree/b704fe23e69d3d8713b68f20dac3a7215d030089, particularly `src/training/initial_model/phase4/prepare.py`, `src/evaluation/specialists/analyze.py`, `docs/DATA_ACCESS.md`, and pinned vocabulary/SOP. Stage 1 environments and assets from the existing working VM. The user has licensed FineBio access; use only already-authorized local files/remote. Do not publish derived clips, annotations, prompts or results without authorization.

### Frozen panel

All **30 official validation recordings** are required in inventory. Verify native metadata and train split (161 training, 30 validation, 35 test), participant disjointness, video length and annotation namespaces. No test or training recordings are used as evaluation cases. This validation data was used for prior model development, so comparisons are diagnostic, not independent generalization estimates. Selection uses annotation eligibility, never model successes or failures; deterministic seed 42.

| Unit | Target maximum | Tasks and rationale |
|---|---:|---|
| Event-centered clip | 60 (2 per recording, 3 s, non-overlapping within recording) | Four independent questions: verb, directly manipulated object, other affected object, acting hand. The central 1 s must have exactly one annotated operation, duration at least 1 s. Prefer coverage of verbs/objects, not random population estimation. Unknown hand or affected object omitted for that field only. |
| Sequence clip | 30 (1 per recording, 16 s) | Two distinct, temporally disjoint and uniquely occurring annotated actions: order; start-time localization in four 4-s bins when onset is at least 0.5 s from a bin edge; procedural step at midpoint with exactly one non-background step annotation. |
| Description audit | 12 (6 short + 6 sequence, reuse clips) | Open-ended chronological descriptions, saved for human-supported/unsupported claim review. Not automatically scored for semantics. |
| Optional COCO images | up to 30 | One eligible FPV non-hand bbox per validation recording. Marked rectangle object classification using original image; not detection/localization performance. |
| Optional synchronized views | up to 30 | One selected short clip per verified aligned recording; verb and manipulated-object tasks on FPV, TPV and composite view, same question/options. |

Core: maximum 90 underlying clips and 654 inference jobs/model (actual counts depend on annotation eligibility, missing affected roles and donor coverage). Full cohort inventory is mandatory; eligible slots may be fewer. `coverage.json` records these counts, all eligible pools, selected label and protocol counts. No replacements from other splits, no use of annotation silence as ground-truth absence. Short cases favor isolated actions; simultaneous/occluded events not assessed comprehensively. Annotation semantics may be unobservable (e.g. reagent identity). These labels are agreement references. Clip selection can differ from natural occurrence rates.

### Conditions and metrics

- **Native**: video + independent question, 2–4 answer choices, U for uncertainty. Choice order randomized reproducibly per case. Event distractors prefer same-protocol label candidates, similar object suffixes, then remaining vocabulary. This is recognition with options, not free-form event detection.
- **Text**: identical prompt without video. 24 short clips from distinct recordings when available, all sequence questions, and optional object questions. Measures question/candidate priors, not visual ability.
- **Swap**: same prompt/options as native, whole different 3-s clip from same protocol with different annotation target, nonoverlapping if same recording. Donor label deliberately in options. Score donor target, retained original target and correct-original-to-correct-donor switch. No donor available means no swap, not a fabricated negative. Donor and source annotations not visually adjudicated. Each field may have a different donor.
- **Oracle actions**: exact same step question/options, no video, supplied ordered native atomic annotations with clipped relative intervals and roles, never procedural labels or step boundaries. Compare native/text/oracle on matched cases. Provides reference-evidence diagnostic (not an operational system). A gain suggests perception/representation may be limiting; a failure may reflect task knowledge, language reasoning, ambiguous annotations or insufficient atomic labels. Cannot establish causal architecture effects.
- **Views**: if calibrated files available, matched FPV, TPV and composite same 1024x576 canvas, 8 FPS intermediate encode. Each view in composite gets less area and model processor may downsample all views; report this confound, don't interpret as unconstrained multiview upper bound. Composite FPV left, TPV right. No use of filename alone to establish offset, synchronization or visibility.
- **Object**: red annotated box, static image repeated as a 2-s video so all existing native video encoders work without adding an image-only backend. Checks classification of a supplied location. Full-scene object inventory, bounding-box localization and tracking remain separate tests.

Uniform letter-choice accuracy, class-balanced accuracy (mean recall over represented target classes), all expected/recorded/parsed denominators, abstentions, malformed outputs, runtime errors, counts, cap hits, cost, per-label/recording/protocol breakdowns. For binary order/hand chance is 50%, four-choice chance 25%, step options can differ; report average uniform-choice baseline. For swap, correct native and correct donor is the more stringent visual responsiveness diagnostic. Matched controls report only pairs with successful runtime and explicitly show denominators and valid-answer subset. No independence assumptions or significance claims; cases share recordings/participants. Raw responses retained, strict parser accepts only single answer letter with harmless wrappers or U. Explanation text is not scored as parsed. Human review is required to assess semantic quality of open-ended descriptions, ambiguous/counterfactual references and visibility.

### Model and compute design

Default: Qwen2.5-VL-7B, LabOS7, Cambrian-S-7B-LFP, frozen Qwen3-VL-4B M0, E5; E3 optional. Same pinned Stage 1 model/adapter assets and working native loaders, GPU environments and native processors. M0 vs E5 controls backbone; LabOS7 vs Qwen7 same-backbone comparison. No 32B or new model downloads. Stage 1 configs untouched; internal adapter passes a Stage 2 prompt and short locally trimmed clip through the existing whole-video ('pmd') backend path, without the LSV parser. Stage 2 parameters overridden only inside the worker process:

- Qwen2.5/Qwen3: BF16, SDPA, nominal 4 FPS, 4–64 frames, 50,176–200,704 pixels, native processor and chat template.
- Cambrian: native FP16, 1 FPS, up to 128 frames, existing native image processing/token settings. Differences in sampled frames/image grids prevent intrinsic model-capacity comparison. 3-s clips are particularly challenging at 1 FPS.
- Both: greedy generation, batch 1, 32 new tokens for multiple choice, 128 for qualitative descriptions. This intentionally differs from LSV 2048-token monitoring cap to avoid unnecessary repetitive generation. Cap hits and output validity remain measurable. Actual decoded frames/grids and model/environment metadata recorded as available from backend.
- Native FPV clips retain input resolution and native frame rate (H.264 CRF18 re-encode, no audio). Clip boundaries annotation-relative, ffmpeg accurate trim by re-encoding, checked duration. This introduces compression/trim differences from the historical FineBio pipeline. The goal is reliable short-clip evidence across native video encoders, not exact replication of Stage 1 or original 4 FPS 768×576 reconstruction.

## 2. Run on the existing Blackstone VM

Upload this ZIP to the VM home directory via browser SSH. No sudo or zip/unzip executable required. In any fresh SSH shell:

```bash
cd ~
python3 -m zipfile -e LabCV_Stage2.zip "$HOME"
cd ~/labcv_stage2
CPU=/mnt/disks/labcv/lsv-stage1-v2/envs/cpu/bin/python
"$CPU" -m unittest -v test_stage2
df -h /mnt/disks/labcv
"$CPU" prepare.py inventory
```

Inventory assumes historically verified paths:

- metadata: `/mnt/disks/labcv/source/annotations_verb.json`
- train split: `/mnt/disks/labcv/source/train.split1.bundle.bin`
- action annotation directory: `/mnt/disks/labcv/source/action_annotations`
- videos: `/mnt/disks/labcv/media/valid`
- output: `/mnt/disks/labcv/lsv-stage2-v1/panel`

The earlier repository docs establish these paths as prior pipeline defaults, not a live VM inspection. If inventory identifies a missing asset, locate the existing authorized copy and pass `--metadata`, `--train-split`, `--annotations`, `--videos` explicitly to preparation. No silent skipping or downloads. For missing recordings the existing authorized FineBio Drive layout is `videos_fpv/videos_fpv_valid`, `annotations/action_annotations`; inspect your rclone remote paths first. Do not redownload the full dataset.

**CPU-only preparation**, can run while Stage 1 uses GPU, subject to CPU/disk contention:

```bash
cd ~/labcv_stage2
CPU=/mnt/disks/labcv/lsv-stage1-v2/envs/cpu/bin/python
"$CPU" prepare.py all
```

This creates a new immutable panel, snapshots hashes of selected source media and all annotations, then extracts clips. Rerun `prepare.py media` if interrupted after a successful plan (do not rerun `all` or delete the old panel). `prepare.py validate` verifies the manifest and clip checksums. If a clip receipt fails, inspect the discrepancy rather than bypassing it. Read `coverage.json` for actual selection numbers. No user-set arbitrary case limit changes the frozen panel.

When Stage 1 jobs, including E3/M0, finish, check `nvidia-smi`. Do not launch on a GPU occupied by another process. The launcher also takes existing Stage 1 run locks and holds them through Stage 2. Use a tmux shell (or a durable SSH session):

```bash
cd ~/labcv_stage2
CPU=/mnt/disks/labcv/lsv-stage1-v2/envs/cpu/bin/python
"$CPU" run.py evaluate --models qwen7 labos7 cambrian7 labcv_m0 labcv_e5 --gpu 0
```

To include E3 append `labcv_e3`. This executes **preflight then full evaluation automatically for each selected model**. Full evaluation will not run unless the same selection's preflight jobs succeed. It stops on the first runtime error (preserves prior results); `--continue-on-model-error` proceeds to the following models, still exits nonzero if any failed. Zero valid multiple-choice preflight responses block full inference unless explicitly overridden after reviewing the log. Individual wrong or malformed answers are empirical failures and not runtime errors. `preflight` alone is available for an inspect-first workflow; `run` requires earlier successful preflight. Use exactly the same command to resume; each success is committed, failed case retried. Fingerprints include code, actual Stage 1 VM backend/config, frozen panel and media; environment changes for a previously loaded model require a distinct run path. No old databases modified. Output logs and status in `/mnt/disks/labcv/lsv-stage2-v1/run`.

Optional lower-cost first wave: `--models qwen7 labos7 labcv_m0 labcv_e5`. Cambrian and E3 can be appended later in the same run (same frozen settings). No reliable ETA before GPU measurements. 654 maximum core jobs/model, short outputs; 1–4 s/case would imply 11–44 minutes/model of inference, excluding loads, time for open descriptions, and hardware/model variation. Estimate from preflight and live groups, not as a guarantee.

Monitoring, CPU:

```bash
cd ~/labcv_stage2
CPU=/mnt/disks/labcv/lsv-stage1-v2/envs/cpu/bin/python
"$CPU" report.py --watch 15
# Preflight progress:
"$CPU" report.py --preflight
```

## 3. Optional additional panels

The project Drive inventory showed FPV and action annotation folders, but not confirmed TPV assets/sync offsets. No actual synchronized pairing or COCO files were available locally during preparation. Do not treat these modules as completed evaluation.

**Multiview**: fill `views_template.csv` locally. One row per validation recording with its exact ID, absolute TPV file path (`<recording>_T1.mp4` through T5), `offset_s` defined as TPV time corresponding to FPV time zero, `sync_verified=yes`, and a nonempty synchronization evidence description (official synchronization metadata or manually checked common events). Use only offsets verified across the clip with negligible drift; correct drift before supplying assets if necessary. TPV times are checked against known file duration. A paired panel can be prepared later without repeating core inference:

```bash
cd ~/labcv_stage2
CPU=/mnt/disks/labcv/lsv-stage1-v2/envs/cpu/bin/python
"$CPU" prepare.py all --out /mnt/disks/labcv/lsv-stage2-v1/views-panel \
  --views /absolute/path/verified_views.csv --supplement-only
"$CPU" run.py evaluate --panel /mnt/disks/labcv/lsv-stage2-v1/views-panel \
  --run /mnt/disks/labcv/lsv-stage2-v1/views-run --models qwen7 labos7 labcv_m0 labcv_e5 --gpu 0
```

**Spatial object recognition**: supply a released FineBio COCO-format annotation JSON (with `images`, `annotations`, `categories`, `bbox` and `file_name` fields), and actual official FPV annotation image root. Uses recording IDs to restrict to official validation images. Names must match official `<recording>_<frame_num>.jpg` convention. Actual image dimensions checked. Measured class recognition only given a location.

```bash
"$CPU" prepare.py all --out /mnt/disks/labcv/lsv-stage2-v1/object-panel \
  --coco-json /absolute/path/validation_coco.json --image-root /absolute/path/images \
  --supplement-only
"$CPU" run.py evaluate --panel /mnt/disks/labcv/lsv-stage2-v1/object-panel \
  --run /mnt/disks/labcv/lsv-stage2-v1/object-run --models qwen7 labos7 labcv_m0 labcv_e5 --gpu 0
```

Optional panels may also be included on the first fresh `all` invocation without `--supplement-only`. Never change a frozen panel in place.

## 4. Export

Report can run while inference progresses, but final export should be after completion for consistent full results.
```bash
cd ~/labcv_stage2
CPU=/mnt/disks/labcv/lsv-stage1-v2/envs/cpu/bin/python
"$CPU" report.py --export /mnt/disks/labcv/lsv-stage2-v1/export
"$CPU" export.py
```

`export.py` writes a timestamped ZIP to home with consistent SQLite snapshots, logs, frozen jobs and references, media hash receipts and report. Does not copy clips, checkpoints, source videos, or datasets. Private research derivative, upload only to authorized destination. Use `--panel` and `--run` with optional supplements; separate exports.

## 5. Architecture decision gates

- Low marked-object and manipulated-object accuracy despite usable responses: investigate visual resolution, object detector/localization or targeted crop; confirm on visually audited cases.
- Accurate object labels, weak verbs/role assignment: evaluate motion sampling, interaction representations, or action specialist.
- Accurate isolated events, weak order/boundaries: evaluate temporal representation, event segmentation and memory.
- Native step accuracy much lower than annotation-action oracle: test observation quality and event representations before procedural reasoning training.
- Native/oracle both weak: investigate protocol mapping, task semantics and context rather than perception alone.
- Native/text similar, poor correct-donor switch: prioritize evidence dependency and contrastive controls. A switch to any wrong output is not sufficient.
- Matched paired views improve across cases: investigate view fusion; if no gain, examine visibility, per-view pixel budgets and synchronization before dismissing multiview.

Use Stage 2 to select architecture tests, not tune a final evaluation on validation repeatedly. Reassess using independent held-out footage after design freeze. No further training, integration or changes to evaluation scope without agreement.

## 6. Verification status

CPU synthetic tests exercise deterministic option creation, source annotation window eligibility, missing/ambiguous events, strict answer parsing, synthetic clip encoding, real ffmpeg paired-view and bbox input composition, manifest change detection, reporting and donor-switch metrics. Stage 1 asset model specifications/hashes compared against actual E5 export config. No actual VM, FineBio media, COCO, synchronized TPV or GPU inference tested here. Run actual-data inventory, preparation, validation and GPU preflight on Blackstone. Package intentionally uses the VM's already repaired/backed-up backend rather than copying stale original loader code.
