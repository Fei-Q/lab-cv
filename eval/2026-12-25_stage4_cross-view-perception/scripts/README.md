# LabCV Stage 4: synchronized cross-view perception

Date: 2026-12-24. Separate experiment; no changes to prior data, runs, environments, or Git branches.

## Scientific question and frozen design

Can fixed external cameras match or exceed FPV for routine atomic-operation and step perception? Reuse Stage 2/3 validation panel: 60 atomic 3-second midpoint cases, 30 procedural 16-second midpoint cases, 30 validation recordings. M0 and E5 only. No specialists, oracle candidates, new training, test-split inference, or redundant correction tests.

The previous roadmap named four singles (FPV, overhead, front-left, front-right) and overhead + selected oblique but counted 720 jobs. Four singles + one dual = 90 × 5 × 2 = **900** full jobs. Three singles + one dual = 720. Explicitly select arms and oblique based on camera placement/visibility before model outcomes, not post-hoc benchmark performance.

Atomic prompts and references: Stage 3 video-only joint tuples (verb, manipulated object, affected object, anatomical hand). Step MCQ and answer key: Stage 2 native step-only. Core prompt identical across views, with one identical extra instruction that multiple videos are alternative synchronized views. Caps 128/32. Maintain previous field scoring masks (affected object omitted where prior reference did not support scoring). Invalid and abstained answers count as incorrect on applicable fields; report validity and abstention separately. Joint all-scored accuracy uses the applicable field mask; verb+manipulated+hand and all-four separately reported.

### Visual-budget implementation choices for review

All windows converted to 448 × 448 letterboxed 4 FPS H.264 clips, preserving aspect ratio, fixed frame counts (12/64). Frozen Stage 2 FPV clips verified before processing; TPV extracted at mapped source times. Unlike the older adaptive resize policy, common canvas controls vision grids at cost of padding and different effective visible areas. Do not compare Stage 4 FPV scores to historical scores as if preprocessing were identical.

- Single: 12/64 frames, 1,176/6,272 visual tokens (Qwen3 temporal patch 2, patch 16, merge 2).
- Matched dual: 6/32 frames per camera, same total frames and visual tokens; lower temporal density per view.
- Optional full-budget dual: 12/64 frames per camera, doubles visual tokens. Compare on identical subset. Suggested 20 atomic + 10 procedural (60 extra jobs across two models), seeded participant/protocol round robin, frozen before inference. Default zero unless explicitly requested.
- Separate two-video blocks rather than concatenated timelines. Processor grids and total vision tokens asserted exactly; actual total input tokens may differ due to video markers and timestamps. Record measured latency, tokens and peak memory.
- TPV time = offset_s + rate × FPV time. Do not infer synchronization from filenames or equal duration. Require metadata or verified motion landmarks at multiple recording positions; audit stills help but do not prove frame-precise sync. Missing or ambiguous selected camera/time mapping stops preparation. No silent exclusions.

## VM workflow

### 0. Package

Extract this package to ~/stage4_package. No original footage or weights are bundled. Existing Stage 1 Qwen3 environment and registered assets are reused offline. Default run path /mnt/disks/labcv/lsv-stage4-v1. Override via STAGE4_RUN, STAGE4_TPV, STAGE4_FPV, STAGE1_ROOT, STAGE4_CPU; keep overrides consistent across invocations.

    cd ~/stage4_package
    ./stage4.sh verify
    ./stage4.sh test
    df -h /

### 1. Extract archives one at a time

Place archives at /mnt/disks/labcv/finebio-tpv/videos_tpv_{train,valid,test}.zip. Start with valid: Stage 4 does not need train/test. The 180 GiB available may be insufficient for all archives plus their extracted copies.

    ./stage4.sh extract --split valid

This creates valid/ preserving nested archive paths; checks uncompressed size plus 10 GiB reserve, path traversal, duplicates, symlinks, extracted byte sizes and CRC; atomically renames completed split and writes valid.extraction.json. Never overwrites existing split or deletes archives by default. After confirming receipt and retaining the external original, delete only the matching VM ZIP if needed:

    rm -- /mnt/disks/labcv/finebio-tpv/videos_tpv_valid.zip

Or explicitly pass --remove-archive to the extractor, which removes just that archive after verified extraction. Repeat train/test separately if needed. If interrupted, inspect .<split>.extracting before retry. If ZIP and extracted data cannot coexist with reserve, transfer already-extracted footage instead. No historical files are deleted.

### 2. Inventory and align

    ./stage4.sh inventory
    head -30 /mnt/disks/labcv/lsv-stage4-v1/inventory.csv
    head -20 /mnt/disks/labcv/lsv-stage4-v1/mapping.csv

Inventory scans valid/ and proposes unique trial/camera matches. Actual TPV filename convention was not available during package construction. Supply repeated --camera-regex 'overhead=YOUR_REGEX' etc if aliases differ. Existing mapping.csv never overwritten (rename old template first to regenerate).

Edit mapping.csv: relative path under TPV root, offset_s, rate, sync_verified, sync_note per validation recording/camera. Initial proposed offset=0 and rate=1 require evidence. For a three-single plan omit unused cameras via --views in audit/prepare. Unused mapping rows may be blank.

    ./stage4.sh audit
    ./stage4.sh export --audit

Download audit ZIP, extract locally, open audit/index.html. Compare early/mid/late FPV anchors with TPV; inspect motion around anchors if needed. Set sync_verified=yes with evidence for each selected recording/view; adjust offsets/rates and re-audit if necessary. If sync cannot be established, inspect dataset metadata before proceeding. Audit export contains private research footage stills; keep within authorized storage.

### 3. Prepare and freeze

Example four-single plan, front-left illustrative only: choose actual oblique from physical visibility/installation feasibility before evaluation.

    ./stage4.sh prepare --views overhead front_left front_right
    ./stage4.sh build --singles fpv overhead front_left front_right --dual front_left --full-budget 20 10

For 720 core jobs choose e.g. --views overhead front_left and --singles fpv overhead front_left --dual front_left (no extra subset unless requested). Four singles + matched dual plus 30 full-budget cases = 960 full jobs. Preflight additional, up to 2 examples per task/arm/model. No inference started by extract/inventory/audit/prepare/build. Preparation hashes sources and media, resumes verified clips; changed mapping/media requires new run. Plan fingerprints prompts, refs, code, input and media manifests, camera arms, subset and budget. References are not passed to model.

### 4. Preflight and run after review

Verify no prior experiment owns GPU. Reuse archived Qwen3 environment; no install/download. Pinned Qwen3 revision b5de4d4fe33c25175f7c795d8926a4915d264377 and E5 adapter hashes checked.

    nvidia-smi
    PLAN=$(sha256sum /mnt/disks/labcv/lsv-stage4-v1/plan.json | awk '{print $1}')
    ./stage4.sh preflight --gpu 0 --approve-plan "$PLAN"
    # Review logs, then:
    ./stage4.sh run --gpu 0 --approve-plan "$PLAN"

Or explicitly run evaluate for gated preflight/full per model. Launch in tmux or persistent shell. The runner uses Stage 3 GPU lock and observed Stage 1/2/3 controller locks, not unrelated manual jobs. Preflight verifies every arm/task, budget, runtime and parsing; requires at least one usable response per task. Low validity is a result, not reason to secretly change prompts. If grids mismatch or runtime fails, stop and inspect logs. Identical invocation resumes per-job SQLite commits; failed jobs retried, successful skipped. Do not bypass preflight.

    ./stage4.sh monitor --watch 15
    ./stage4.sh report
    ./stage4.sh export

Preparation also writes case_visibility_review.csv for per-case review of alignment, hand, verb, objects and step context. Do not automatically exclude occluded cases. Report includes pending/error status, field and joint accuracy, step accuracy, validity, abstention, participant/protocol tables, paired gains/losses, visual and input/output tokens, latency and memory. Paired comparisons use identical completed cases; full-budget comparisons use its subset. Five participants and 90 windows cannot establish broad generalization. Inspect visibility/reference quality before interpreting lower camera scores. Export contains source, plan, alignment, media receipts, raw outputs using SQLite backup, logs and reports, no footage/weights (audit export exception). Keep restricted annotations/results private.

## Test scope

CPU tests cover frozen inputs, ZIP traversal and CRC-checked extraction, real synthetic MP4 alignment/crop/letterbox/FPS, plan counts, specified visual-token accounting, report generation. Real TPV filenames, sync, VM runtime and GPU dual-video inference are not verified. Actual preflight mandatory. No GPU jobs launched or cloud cost incurred during package construction.
