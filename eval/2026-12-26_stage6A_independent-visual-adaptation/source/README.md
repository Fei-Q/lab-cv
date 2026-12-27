# Stage 6A v2: post-review update (2026-12-26)

**Existing VM run:** keep the original /mnt/disks/labcv/lsv-stage6a-v1 audit, candidates and selected cases. This update transforms labels at finalize, so do NOT rerun audit, select, or review for the existing run. If a frozen plan already exists, stop; use a different run instead of overwriting. Unzip this package over ~/stage6a_package. No model architecture, hyperparameters, video settings, selected splits/windows, or initial training objective changed.

    cd ~/stage6a_package
    ./stage6a.sh test
    ./stage6a.sh finalize --reviews reviews/review_train_coarse.json reviews/review_valid_coarse.json --accept-weak-labels --accept-coarse-review
    R=/mnt/disks/labcv/lsv-stage6a-v1
    PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)
    ./stage6a.sh preflight --gpu 0 --approve-plan "$PLAN"
    # ONLY after successful preflight
    ./stage6a.sh train --gpu 0 --approve-plan "$PLAN"

Coarse review is an explicit pilot compromise, NOT gold annotation or independently verified subsecond timing. The 20 TPV reviewed records reflect AI-assisted chronological contact-sheet inspection, then candidate-assisted timing. The 19 FPV clips are viewed but not overwritten by coarse reviews. Some side views resolve only coarse interactions; absence of a fine event in the reference does not prove it did not occur. No test examples used. Coarse references count toward the review gate ONLY with explicit --accept-coarse-review. They retain a separate label status and separate reporting strata. A full review without this opt-in still requires ten fully reviewed TPV windows per split.

See POST_REVIEW.md for the exact conversion rules and projected counts. The sections below describe the original preparation workflow; the commands above supersede the older finalization example for this existing run.

# LabCV Stage 6A: independent visual reconstruction
Date: 2026-12-26. New run, no changes to historical checkpoints or main branch.

## Purpose
Learn visually supported, temporally localized laboratory events from native video (predominantly TPV). No specialist predictions, expected SOP, history, protocol label, or synthetic counterfactuals are supplied to the model. M0 is the starting backbone; E5 is an evaluation baseline.

Output is a JSON array, e.g.:
    [[[0.8,1.6],"Pick up pipette"],[[2.1,3.4],"Attach tip to pipette"]]

Each record has two elements, a clip-relative time interval in seconds and a concise description. Overlaps and repeats are legal. The task is not predicting FineBio's procedural step labels. Unknown details are omitted. Empty is allowed only when no event can be identified, not a declaration that nothing occurred.

## 1. Upload package and run CPU audit
Unzip the package in the VM home directory. Run:

    cd ~/stage6a_package
    ./stage6a.sh test
    ./stage6a.sh audit
    ./stage6a.sh select
    ./stage6a.sh review --batch-windows 10 --first-only

No GPU is loaded by these commands. Python stdlib and ffmpeg/ffprobe are needed.
Defaults:
- /mnt/disks/labcv/media/{train,valid} FPV; /mnt/disks/labcv/finebio-tpv/{train,valid} TPV.
- /mnt/disks/labcv/source/action_annotations, existing native CSV-in-TXT annotations.
- Auto-locate annotations_verb.json and train.split1.bundle.bin by known historical SHA256; strict official train/valid/test counts 161/30/35, train list agreement, no test participant leakage.
- T1, T2, T5 use the Stage 4 mapping (front left, front right, overhead), not geometry assumed for new recordings. T3/T4 excluded for initial pilot. Mac resource-fork files excluded; duplicate candidates excluded. TPV start/duration checks are only coarse checks, not verified alignment. The stage4 CSV is included solely as historical reference.
- Metadata/annotation paths may be overridden: audit --metadata PATH --train-split PATH --annotations PATH --root PATH. All commands accept --run PATH for a new immutable run.
- Missing or ambiguous assets appear in audit.json. Selection refuses to proceed if all seven protocols are not represented in BOTH train and valid. Complete uploads first if necessary. No test assets selected.
- Candidate windows: 6, 12, 24 s; variable position, full recording coverage candidates, rare verb opportunities with randomized offsets. Greedy balanced sampling by trial, participant, protocol, length, verb and window overlap. No synthetic footage. Positive weak targets only; annotation-empty windows reserved for review, not automatic negatives.
- Initial target: 600 distinct train windows and 90 validation windows (configurable --train-count / --valid-count). Add FPV to ~1/3 of selected windows, yielding ~75% TPV examples if FPV is available. Review additions may change realized proportions; printed stats are authoritative.
- Conversion preserves original annotation row/role/timing/hand provenance. Common operations rendered in concise language, e.g. insert pipette into tip -> attach tip, press/release pipette -> press/release plunger, detach pipette from tube -> withdraw. No aspiration/dispense inference from press/release. Uncertain relations omitted/flagged. No speculative merge of nearby atomic records; exact temporal overlap/repeated actions preserved. This is a scalable **weak** annotation conversion, not ground truth for every view.
- Prior training docs source: Fei-Q/lab-cv commit b704fe23e69d3d8713b68f20dac3a7215d030089, src/training/initial_model/phase3/build_dataset.py, src/training/correction_supervised/base/{modeling,native_train}.py; stage4/5 archived package and runtime settings informed paths/processor.

## 2. Send review batches back for inspection
Run directory R=/mnt/disks/labcv/lsv-stage6a-v1.
Review exports are in $R/review_exports. First send:
- stage6a_cpu_audit.zip
- stage6a_review_train_01.zip
- stage6a_review_valid_01.zip

Each review archive normally has 10 underlying windows with TPV + FPV when available; upload more batches for difficult cases and to reach review coverage (rerun review without --first-only to extract all batches). Total prepared review cohort is up to 48 train and 36 validation underlying windows. First-pass inspection should use blind_manifest.json and clips/ without consulting candidate_targets.json; then compare candidate reference labels and synchronized other view. Do not copy unseen FPV details into TPV targets. Reviewer can mark a case reject if ambiguous or not fully assessed; reviewed targets must be complete for the observable events in that clip. Notes document uncertainties, occlusion, temporal alignment, missing or incorrect annotation-derived events. Review is AI-assisted unless independently human checked, not automatically human gold. Clips use training FPS/size to assess recoverability. Only selected footage is transcoded.

At least 10 reviewed TPV windows in each split are required by the finalize gate. More diverse review is recommended. Validation review is evaluation only, never training. The review template files contain exact IDs. To finalize, supply JSON list(s) with records:

    [{"id":"ACTUAL_ID_FROM_REVIEW_TEMPLATE","decision":"reviewed","events":[[[0.8,1.6],"Pick up pipette"]],"notes":"Observed directly"}]

Use decision "reject" and notes for unassessable cases. "pending" is ignored. Reviewed [] is allowed if no meaningful event is identifiable. Original annotation data stays untouched. Accepted reviews override only that exact view/window. Rejected rows removed. The remaining rows retain weak/unverified status. Reviewed empty windows or paired FPV views may be added. Re-check summary before approving the plan. Explicit weak-label acceptance:

    ./stage6a.sh finalize --reviews ~/review_train.json ~/review_valid.json --accept-weak-labels
    R=/mnt/disks/labcv/lsv-stage6a-v1
    PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)

Plan hashes audit, source manifests, selected rows, reviews, final train/valid JSONL and package code/config; source media path/size/mtime checked before decoding, annotation SHA checked at finalize. Media not full-content hashed to avoid rereading >100 GB. Frozen run cannot be re-finalized; use a new --run directory for changed data/config. Label correction after review should happen before finalization. Source trials may have been used for prior validation; no new independent test claim.

## 3. GPU preflight then train
Existing GPU env default /mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python. Set PYTHON to a different verified Qwen environment if needed. Does not install packages or download model weights. Pinned transformers 4.57.3, PEFT 0.18.0, qwen-vl-utils 0.0.14; BF16 GPU. Same local Qwen3-VL-4B-Instruct snapshot as Stage 5. No previous adapter loaded.

    ./stage6a.sh preflight --gpu 0 --approve-plan "$PLAN"
    # after success, optional first 5 updates:
    ./stage6a.sh train --gpu 0 --approve-plan "$PLAN" --max-updates 5
    # continue from last checkpoint:
    ./stage6a.sh train --gpu 0 --approve-plan "$PLAN" --resume

Or train without --max-updates on the first call. Commands run in foreground and tee logs. Use tmux or nohup for long runs. For example:

    nohup ./stage6a.sh train --gpu 0 --approve-plan "$PLAN" --resume > ~/stage6a-console.log 2>&1 &
    ./stage6a.sh monitor

Only use --resume if a checkpoint exists. A file lock prevents simultaneous GPU commands within the same run. Stop other historical GPU runs first.
- Base weights BF16 frozen (unlike older 4-bit decoder training; simplifies visual adaptation). Native video, 4 FPS, max 640px long edge (pad to multiples of 32, preserve aspect ratio), ffmpeg seek/resample, approximate frame timestamp quantization at 0.25s. No full dataset transcoding.
- Decoder LoRA all attention Q/K/V/O and MLP gate/up/down linear projections (252). Vision LoRA attention qkv/proj and MLP linear_fc1/2 in all visual transformer blocks; no patch embedding, merger, deepstack merger, or output head adaptation. Runtime exact module inventory required. Rank 16, alpha 32, dropout 0.05; decoder LR 1e-4, visual LR 5e-5. AdamW, frozen BF16, gradient checkpointing, selective assistant logits; batch size 1, accumulation 8, token-weighted CE, clip gradients at 1.0, 5% warmup and linear decay to 10% floor. Two pilot epochs; save every 25 optimizer updates and at epoch/stop boundary. These are explicit initial settings, not optimized hyperparameters.
- Preflight tests longest available FPV/TPV cases with actual forward, backward, gradient checks in both adapter groups and one discarded optimizer step. Logs device, module names, peak memory, loss, token counts. No training permitted without matching successful preflight. If OOM or mask mismatch, report log; don't silently shrink the model or change target representation. GPU code has not been run here. Exact resume from last complete checkpoint (adapter, optimizer, Python/NumPy/Torch/CUDA RNG, step, plan identity); deterministic epoch order, may replay incomplete unsaved updates after interruption. Hardware nondeterminism possible.
- No validation-based selection during training, to avoid repeatedly optimizing panel. Evaluate pilot checkpoint/epochs after training, compare independent recognition and decide next training phase. Max context 32,768, generation cap 768; no truncation.

## 4. Matched evaluation

    ./stage6a.sh evaluate --gpu 0 --approve-plan "$PLAN" --model m0
    ./stage6a.sh evaluate --gpu 0 --approve-plan "$PLAN" --model e5
    ls "$R/checkpoints"
    # replace step folder with actual checkpoint
    ./stage6a.sh evaluate --gpu 0 --approve-plan "$PLAN" --model checkpoint --adapter "$R/checkpoints/step-000005/adapter"
    ./stage6a.sh report
    ./stage6a.sh export

E5 uses registered stage1 adapter, checks exact historical adapter hashes; override --adapter if stored elsewhere. Optional --condition text (no video) or --condition static (repeat middle frame while retaining duration/visual budget) for controls. Both use same prompt except media availability, not training conditions. Raw generations/resumable per-model results and latency receipts kept. Report separates strict schema validity from exact/explicit alias matching, view, reviewed vs weak reference subset (including intersection), event counts, untimed and joint temporal F1 at tIoU 0.3/0.5/0.7, boundary MAE on matched events, order accuracy, valid empty windows, count error, tokens, real-time factor and timing. Exact event string matching is a lower-bound diagnostic; optional --aliases JSON maps full normalized event descriptions to canonical terms. No aggressive synonym matching. For manual semantic review, blind_semantic_review.json lists raw and parsed outputs, case IDs, reviewed references only; model key separate. Review footage first, label each predicted event correct/partial/contradicted/indeterminate and note missed supported events, action vs object/role errors, timing; compare against reference after visual review. A missing FineBio label is not proof of hallucination. Invalid JSON can be manually reviewed for underlying visual content, but cannot count as parsed end-to-end success. No general semantic score claimed until reviewers assess these outputs; no actual protocol-error detection claims at this stage.

## Recovery and resources
- No GPU or data access from this preparation workspace. CPU unit tests include synthetic video extraction, conversion, matching, split-path filtering, schema, hashing, and end-to-end synthetic select/finalize. Actual VM audit and GPU preflight pending.
- No full video copy or changes to Stage 3–5. No GitHub write by this package. Keep old configurations.
- Review ZIP sizes printed. Export excludes checkpoint weights/optimizer states and review videos. Keep checkpoints on VM or back up separately. The first small audit/review handoff is the immediate next task.
