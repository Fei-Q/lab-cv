# LabCV Stage 3: matched specialist complementarity and fusion
Date: 2026-12-24. Research development on the **official validation split**, separate from the main submission and the historical held-out test. No new training. Keep these authorized dataset-derived files private. Do not upload this package or its results to a public repository.

## Quick start on the existing Blackstone VM

Upload and extract this ZIP. From the extracted `stage3_package` folder:

```bash
chmod +x stage3.sh
./stage3.sh test
./stage3.sh prepare
```

The CPU analysis and plan run locally using bundled inputs. They need no GPU, internet, external Python packages, raw video, or new specialist inference. The package also contains the completed CPU output and plan under `local_validation/` from the authoring workspace. The default fresh VM run is `run/`, independent of those outputs. Inspect `run/cpu/summary.json`, `paired_summary.csv` and `run/plan/jobs.json`.

For the GPU experiment, the previous Stage 1 root and Stage 2 clips must still exist. Defaults:
- Stage 1 root: `/mnt/disks/labcv/lsv-stage1-v2`
- Qwen3 Python: `$ROOT/envs/qwen3/bin/python`
- Registered models: `$ROOT/models/qwen3_4`, `$ROOT/models/labcv_e5`
- Frozen clips: `/mnt/disks/labcv/lsv-stage2-v1/panel/media/{E001,...,S030}.mp4`
- Previous Qwen3 environment: torch 2.8.0+cu128, CUDA 12.8, transformers 4.57.3, peft 0.18.0, accelerate 1.11.0, qwen-vl-utils 0.0.14.

No models, feature arrays, source videos, or encoded video clips are redistributed here. They are not needed for CPU preparation. Fusion checks encoded clip bytes against the original receipts; E5 is checked by the original backend's adapter hash verifier. No new weights or environments are downloaded. The vendored common.py, backends.py, and config.json are byte-identical to the Stage 2 recorded source fingerprint, with Stage 3 sampling and generation limits applied in memory.

Check prior processes and disk capacity before GPU work. Run one GPU worker at a time. Start from a persistent shell:

```bash
tmux new -s stage3
# inside tmux, cd to extracted folder
./stage3.sh evaluate --gpu 0 --models labcv_m0 labcv_e5
```

This automatically performs per-model preflight, gates full inference on successful preflight, and runs both models sequentially. Each successful/error record is committed immediately in SQLite. To stop, interrupt the tmux runner (Ctrl-C). Resume with the identical command; successful rows are skipped, runtime failures retried. Structural/semantic output failures are experimental observations, not retried as runtime errors. Do not edit configs or DB metadata to resume a changed run.

In another terminal, from the same package:
```bash
./stage3.sh monitor --watch 10
./stage3.sh report
```
Monitor shows verified process existence, active model and phase, per-condition counts, error counts and measured-only ETA; unmeasured groups are identified. Logs in `run/logs/`. Report can run after inference starts, but partial summaries have incomplete denominators; wait for full completion before interpretation.

Alternatively run `./stage3.sh preflight` then `./stage3.sh run` explicitly. Running full inference without successful preflight is rejected. Preflight has 8 jobs per model (one per condition); it must include at least one structurally valid non-abstaining atomic record and one valid step answer. If this fails, inspect logs; do not bypass the gate. Preflight uses the same frozen input/media/config, policies and model environment.

If the original Stage 2 clips were removed, `./stage3.sh restore-media` attempts exact regeneration from locally available original MP4s and rejects any mismatching hashes (FFmpeg version/settings can affect encoding). For another local source directory append `--source-dir /absolute/path`. Reuse the original clips if regeneration is not byte-identical. Do not relax the checks.

Custom paths (export in every fresh shell or use absolute CLI arguments):
```bash
export STAGE1_ROOT=/absolute/path/to/lsv-stage1-v2
export STAGE2_MEDIA=/absolute/path/to/panel/media
export STAGE3_RUN=/absolute/path/to/fresh-stage3-run
# optional CPU interpreter
export STAGE3_CPU=/absolute/path/to/python3
```
The wrapper defaults to the previous CPU environment, or system python3 if unavailable. Python 3.10+ standard library only for CPU commands. GPU runner requires the verified environment and already registered weights. A different environment/weight, clip identity, or design requires a new version and explicit review.

## Selective visual audit
After CPU preparation and before or alongside GPU work:
```bash
./stage3.sh audit
```
Exports `run/stage3_visual_audit_private.zip` with 6 random short events, 6 diagnostic short events (E5/fused-head agreement patterns), 2 random 16s sequences and 2 diagnostic sequences, exact clip bytes, review CSV and separate private selection metadata. Upload that private archive to the assistant for AI-assisted visual review. No human label correction is assumed. If video/temporal roles cannot be identified, mark ambiguous. Keep all original labels immutable. This audit is a qualitative diagnostic, not an unbiased estimate from the disagreement strata. No visual review was performed in the authoring workspace.

## Experimental design

### CPU comparison
Native 30-recording MS-TCN++ and ActionFormer validation caches from 2026-11-28. All file bytes, completion receipts, manifests, 240,000 original AF rows, native label ID crosswalk, stage/feature timebases and Stage 2 references verified. AF temporal-degenerate rows excluded from retrieval. Native scores not calibrated. Compare top-1, top-3/5/10 and all eligibility both without a score cutoff and with the historical 0.2 floor. Eligibility: half-open interval covering exact midpoint. Rank by confidence, tie-break by candidate ID; no ground truth or MC target information used for unrestricted selection. Option-restricted retrieval is a secondary task-specific comparison, not an open detection result. Compare independent heads and coherent fused-head tuple. For timing report tIoU, onset/offset errors, label+localization success at 0.3/0.5/0.7. MS-TCN++ uses all segments including background with exact frame timebase; midpoint label vs Stage 2 step reference. Affected-object positive-only references (28); no scoring of annotated absence. AF does not predict anatomical hand. All scores are annotation agreement, not visually verified accuracy.

Stage 2 VLM independent field predictions are joined only for diagnostic tuple agreement; this is not a joint structured generation. Report pairs across all five archived VLMs with both correct, specialist only, VLM only, neither, and candidate availability, per participant/protocol. The five participants are correlated clusters; no naive independent-case significance claims.

### Joint recognition
60 frozen 3-second events; two Qwen3 4B checkpoints M0/E5, 3 primary conditions: video only, specialist evidence only, video + evidence. All use fixed global FineBio vocab (not case-specific options); exact same baseline task, output one JSON record: verb, manipulated_object, affected_object, hand_side. Use unknown explicitly. Output cap 128, strict JSON with harmless Markdown fence allowance and case/space normalization only. Score per field with partial structure recorded; joint verb+manip (60), also affected (28), and hand variants; abstention/invalid count incorrect. No video-derived negative claim on affected absence. Same frozen Stage 2 sampling 4 FPS, 4–64 frames, 50,176–200,704 pixels, BF16, SDPA, greedy, batch1. Up to five fused-head midpoint candidates at confidence >=0.2, confidence and clip-relative clipped intervals; no true labels supplied. Explicit no-retained-candidate text. Hand has no specialist prediction. No new temporal boundary generation in this atomic pilot. CPU localization is a separate metric.

### Crossed verification
24 frozen verb donor pairs, both directions of mismatched video/evidence. Two duplicate directional combinations deduplicated to 46 unique crossed jobs per model. Matched video and evidence conditions from joint extraction reused. Fixed global vocabulary, unchanged evidence text when video changes; score against actual shown video's reference. Exclude non-changing fields from target-switch scoring; affected comparison requires both positive annotations. Report per actual top candidate conflict, evidence-only prediction conflict (proxy for copying), wrong evidence following, correct switches and gains. Correlated donor pairs; do not count as independent examples. Candidate swaps can coincide semantically despite clip changes.

### Steps
30 frozen 16-second windows. Preserve original MC options, prompt and 32-token output cap; add only evidence before reply instruction. Four new conditions: AF text, video+AF, AF+MS text, video+AF+MS. Select up to 24 overlapping fused AF proposals at score >=0.2 via eight-bin round-robin then chronological ordering (an explicit proposed budget for this pilot, not an optimized threshold); include overlapping MS predicted segments, including background, only in designated conditions. Ground truth step is not inserted. Predicted step labels are allowed hypotheses in MS conditions; this is candidate verification, not independent compositional reasoning. Compare existing exact native/text/annotated-action-oracle Step 2 rows, and MS-only deterministic baseline. Same processor and sampling settings. Candidate text time relative to clip start.

Total per model: 180 primary atomic + 46 crossed + 120 step = 346; **692 full jobs**, 16 separate preflight jobs. No guaranteed latency; old rapid short-answer runs do not establish current runtime for richer outputs. Monitor actual wall time, tokens and memory.

## CPU results completed locally (real cached data)
`local_validation/cpu/` contains all tables; `local_validation/plan/` frozen jobs and scoring references. At 0.2 score floor, unrestricted fused-head AF top-1 vs top-5: verb 49/60 vs 56/60; manipulated 41/60 vs 51/60; affected 19/28 vs 26/28; verb+manip 36/60 vs 48/60; verb+manip+affected 17/28 vs 25/28. MS midpoint step 27/30. Joint verb+manip E5 and AF both correct 7/60, specialist only 29/60, VLM only 0/60, neither 24/60. The prior independent field comparison is not a generated-record metric. These selected midpoint-visible annotation-positive clips favor recognition compared with a continuous detection evaluation; do not compare directly to historical detection F1. Top-5 availability is an upper bound under this selector, not achieved fusion accuracy. These data support the agreed five-candidate pilot; verify local replay. No GPU inference or actual visual review was executed locally.

## Outputs and export
- CPU: fields.csv, joint.csv, steps.csv, paired.csv, summary.csv, paired_summary.csv, participant/protocol tables, summary.json.
- Plan: jobs.json (model-visible prompts), references.json (scoring only), evidence.json (candidate IDs, tuples and formatted evidence), pairs.json, manifest.json.
- Inference: full/preflight/results.sqlite, runtime JSON, logs, active.json; model-specific atomic commits.
- Report: parsed fields, structural state, joint accuracy, counts/denominators, participant/protocol results, conditional recovery/preservation/damage, crossed verification.

After both models finish:
```bash
./stage3.sh report
./stage3.sh export
```
Creates `LabCV_Stage3_Results_<timestamp>.zip` next to run (or use `--out /absolute/path.zip`). Final export requires complete requested models and no active worker; for a deliberately single-model study use `--models labcv_m0` or `labcv_e5`. Uses SQLite backup, includes CPU tables, exact plan, runtime logs and raw DB responses, JSON checksums, report. Does not include source media or checkpoints. Return the results ZIP and, separately, the visual audit ZIP privately.

## Local verification scope
Eight unit/integration tests (real-data validation, ranking, joint binding, parsing, frozen plan, DB resume/fingerprint, synthetic report replay, deterministic audit selection), actual complete CPU analysis and plan construction. A synthetic report explicitly generates mock correct responses only in a temporary test directory, never in bundled results. No fresh GPU execution, actual visual audit, or fresh environment setup tested. Tests use Python standard library. Use preflight on the target VM rather than treating CPU checks as GPU validation.

Source provenance: Stage 2 archive commit 9a7d93a10cab95e476183814f306b3999dc5e52b; original submission b704fe23e69d3d8713b68f20dac3a7215d030089; CV code cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3. Native validation manifests and completion receipts retrieved from authorized Drive `v2_outputs/actionformer_valid_batch` and `v2_outputs/mstcn_valid_batch`. Bundled private raw caches retained unmodified. Exact Stage2 prediction records are from the published pinned complete export. INPUT_SHA256.json freezes all supplied input and backend files. No changes to GitHub or the existing VM.
