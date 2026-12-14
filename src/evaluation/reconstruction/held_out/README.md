# LabCV final held-out test setup (frozen proposal)

Purpose: evaluate the existing models once on the official 35-recording test partition, with no training, checkpoint selection or changes to development sets. Reuses the actual correction-supervised source modules in `~/LabCV_Correction_Training_Run`; checks their hashes against the archived E5 run manifest before use. Requires the existing VM, original pinned environment, model cache and preserved adapters. No fresh standalone environment claimed.

## Fixed evaluation design

- Official 35 test recordings; require all 35 video/annotation pairs and both temporal predictions. The source staging and integrity checks are for the final test only, not the retrospective training/validation audit.
- Natural primary evaluation: exactly three windows per recording, one centered in each chronological third, up to 24 s each (105 windows, no overlaps). Selection uses only frame counts and times, never labels, predicted errors, or model results. Keep windows without reference steps, flag count; these may be annotation-incomplete, not proof of absence. Report sampled duration / recording duration from coverage.json, not full-recording accuracy.
- Secondary challenge evaluation: middle natural window per recording only. Attempt one existing Phase IV corruption; if eligible, one edit (alternate preferred omission/repetition by sorted recording index, fall back to other type if ineligible), and shared-hypothesis paired views when feasible. Fixed seed 42. No replacement for failed eligibility; report failures, actual counts, and condition-specific results separately. Challenge conditions use annotation information for selecting edits/perturbations and reference generation, not as direct model input. Synthetic edits/cached remaps are not observed new specialist inference or authentic deviations. Same hypotheses across exact pairs does not mean entire prompts identical (duration differs). Corruption is not guaranteed to degrade the original evidence.
- Same model-facing prompt, 4 FPS overview, 768×576 native video, exact recording-relative frame timestamps, SOP and global/local specialist hypotheses; 96 local atomic candidate cap and score floor .2 from original pipeline. No annotation-guided details. Input and evaluator-only reference files separated. Reference correction masks use original deterministic reliability heuristics, not fresh human adjudication. Do not derive generation caps or tune prompts using test labels.
- Same pinned base revision, quantization, attention, greedy decoding, 65,536 context ceiling and actual E5 validation generation cap 1,408. Preserve all generations including malformed/limit-hit responses. Original scorer remains unchanged. B0 is deterministic; full correction-schema validity and correction F1 not applicable to B0. M0 = frozen quantized Qwen; E0 = Phase IV E2 adapter before correction supervision; E3 and E5 = correction steps 396/644. Same correction prompt even for models not trained on that schema; interpret format mismatch separately and do not label zero accepted outputs as zero semantic understanding. Compare E0 vs E5 to isolate the continuation as a whole, not just training duration. E3 selected on development for correction comparison; all model roles fixed before test.
- All outputs in `/mnt/disks/labcv/phase4/final-test-v1/`, separate from previous runs. Freeze manifest checksums before inference, never overwrite historical results or tune on held-out scores. No automatic deletion except bounded new frame cache. Separate directories for natural vs all; all reuses exact natural results.

## Run on VM

Upload/extract this ZIP. From inside the package:

```
bash stage_test_assets.sh
bash launch.sh prepare
```

The stage script uses the existing rclone `columbia:` remote, native source metadata already staged under `/mnt/disks/labcv/source`, and documented Drive folder hierarchy. It copies the exact 35 test IDs only; no training or inference. Verify disk space before copying. The script checks the known test specialist archive SHA-256. If the remote layout or local paths differ, specify REMOTE for staging or pass explicit `--videos`, `--annotations`, `--specialists`, `--metadata`, `--train-split`, `--trainer` to prepare. A missing asset must be resolved rather than dropping a recording. No actual remote download has been tested here.

After prepare succeeds, inspect only the frozen manifest counts and coverage (not model outputs) and approve actual inference. Run from a GPU shell/tmux after confirming no training worker is live:

```
# Primary natural test: all comparisons on the same 105 windows.
for model in B0 E0 E5 M0 E3; do
    bash launch.sh evaluate --scope natural --model "$model" || break
done
# Secondary challenge: same frozen manifest, reuses natural per-case files.
for model in B0 E0 E5 M0 E3; do
    bash launch.sh evaluate --scope all --model "$model" || break
done
```

The runner is restartable per completed case, with manifest equality checks. Primary results remain separate if time runs short; do not cherry-pick models or interpret a partial set as the full test. The `all` aggregate combines correlated conditions and is diagnostic only; report `metrics_by_condition.json` or the per-condition entries in B0 `metrics.json` instead. The cache is separate from prior runs (24 GiB default, `--cache-gib` may change storage only). Stop if any integrity, version, context or GPU check fails. Do not suppress errors or silently change sampling/cap.

## Export

```
RUN=/mnt/disks/labcv/phase4/final-test-v1
tar --exclude=frame_cache -czf ~/LabCV_Final_Test_Results.tar.gz -C "$RUN" .
```

Preserve frozen manifest, evaluator-only references, model-facing inputs, original video hashes, all raw predictions, score records, and model audits. Do not publish private videos/annotations without permission. No remote backup or VM shutdown is automated by this package. Compute actual resource usage from logs; do not equate elapsed time with billed GPU hours. This package was syntax-checked and its sampling invariants checked locally, but has not been run against real test data or GPU. Inspect results before writing the report.
