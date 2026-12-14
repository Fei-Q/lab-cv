# LabCV A3 | Evaluator-guided native-video inspection

Inference only. Frozen Phase IV epoch-2 adapter (`p4-v1/checkpoints/step-00100/adapter`). Original 50 Experiment 1 cases plus approved `P4_VALID_0003_02` and `P4_VALID_0010_03`. The added examples have procedural labels absent from local and recording-wide MS-TCN++ candidates. ActionFormer and SOP may contain clues. No training, no dataset regeneration, no edits to prior runs. Source MP4s and adapter must remain on the VM.

## Run

Upload and unzip `LabCV_A3.zip` in home. Then:

```bash
cd ~/LabCV_A3
bash launch.sh --preflight-only --budget-minutes 30
```

The command verifies source files, historical data, adapter hashes, software versions, exact context counts, prepares RGB cache (estimated 8.22 GiB), loads model, tests the largest planned input and the largest multi-pass case (if distinct), and retains all completed outputs for the full run. The GPU time budget starts after CPU decoding. CPU-only verification uses `bash launch.sh`; `bash launch.sh --prepare` additionally decodes media without model inference. A preflight that reports failed schema outputs is not necessarily a processor failure; inspect `preflight.json` and raw results. GPU OOM/context errors stop rather than silently degrade or drop clips. Preflight on the actual Qwen VM is mandatory.

After preflight:

```bash
bash launch.sh --execute --budget-minutes 120
```

Resume the exact same command if paused. Only missing passes are generated. Run output: `/mnt/disks/labcv/phase4/runs/p4-a3`. Optional `--out` must point to a new sibling run directory. Optional `--workers 1` lowers CPU decoding concurrency. To monitor separately:

```bash
cd ~/LabCV_A3
bash launch.sh monitor
```

`--once` gives one snapshot; `--follow` prints without clearing. Monitor tracks saved passes, finalized cases, progress heartbeat, measured inference ETA, actual device memory, and final metrics. No remote backup is performed automatically. Export after `completed.json` is present and monitor reports completed:

```bash
cd /mnt/disks/labcv/phase4/runs
tar --exclude='p4-a3/media_cache' -czf ~/Phase_IV_A3_Results.tar.gz p4-a3
ls -lh ~/Phase_IV_A3_Results.tar.gz
```

Download `/home/yq2469/Phase_IV_A3_Results.tar.gz` through browser SSH. The archive includes source and input snapshots, pass-level raw outputs, final outputs, target-specific scoring, comparative metrics, source/cache receipts, run status, and preflight results. Retain VM cache for potential future work.

## Configuration and workload

- 52 cases, 27 underlying windows, 23 recordings. 51 cases get additional inspection; one no-discrepancy case reuses V1 without new inference.
- 4 FPS native overview, 768x576. 12 FPS native detailed clips, 16 FPS for isolated brief atomic-action targets; 768x576 everywhere. Reduced from the previous 1024x768 plan to preserve temporal coverage at lower cost. No fixed number of clips; merge padded discrepancy intervals; split only as necessary for context, with 0.5 s overlap. All target intervals covered in the plan.
- 116 clips, 186 target records; 73 unmatched reference occurrences and 71 unmatched specialist predictions. 118 initially correct occurrences. Total 78 planned passes; 18 multi-pass cases (up to 4 passes). 6,653 unique source frames across 22 recordings with active inspection; 8.22 GiB raw RGB including overview frames. All 23 recordings checked against original receipts. The remaining recording has no active inspection. The new cache is independent of Experiment 1's cache.
- Fixed 65,536 token context and 1,024 generation cap. Conservative planning reserve 4,096; exact pinned-tokenizer precheck reserves 1,536 additional tokens in later passes for a previous draft. Actual encoded context, video grids, frame counts and embedded absolute timestamps verified before GPU generation. If the actual draft exceeds remaining context, stop/report rather than truncate. No source resolution upscaling, no automatic frame sampling/resizing.
- First pass: full overview, batch of inspection clips, unchanged textual evidence and neutral scrutiny instructions. Later passes: full overview, new clips, last strictly valid complete model-generated draft. Model revises whole execution log, not a patch; preserve previously supported occurrences outside newly inspected intervals. No annotation labels, error reasons, reference indices, target IDs or edit provenance included in prompt. All pass outputs preserved. If a later pass is invalid/truncated, retain last valid complete draft (if none, score the last raw response under the historical parser); explicitly report failed passes and fallback cases. This policy is not a ground-truth merge and does not guarantee earlier observations survive later revisions. The final output of each case is scored once. Target scoring reports whether clips were supplied in valid passes, not whether the model actually used them.
- No control arm or additional baseline generation. Compare A3/B0/V0 on all 52 and A3/B0/V0/V1/V2 on original 50. The two added cases lack historical V1/V2 outputs and are assessed separately relative to B0/V0. Baseline scores recomputed and checked. Target-specific recovery/rejection/boundary improvement scores follow the historical one-to-one temporal matching rule; atomic targets and edit junctions do not have directly scoreable structured atomic outputs. Recovery categories distinguish global/local label absence from temporal adjustments. Results are exploratory and evaluator-guided, not autonomous error discovery; no pixel-level visual adjudication.

## Files

`inputs/` contains frozen 52-case plan, case audit, clip CSV, target and reference manifests (evaluator only), original prompts, edit maps and historical baseline results. `build_a3_plan.py` reproduces inputs from the exact archived workspace described in the previous A3 preparation README, with both approved additions and lower inspection resolution. `a3_media.py` encodes multiple native clips using the pinned Transformers 4.57.3 processor API, verified against upstream source. `a3_run.py` handles plan validation, media, inference, resume, final reports. `a3_score.py` scores specific targeted discrepancies. `a3_monitor.py` is read-only. Historical helpers are unchanged. `CPU_TESTS.txt` records 6 passing CPU tests, including synthetic edited-video decoding and mocked multi-video processor checks, exact archive matching, target coverage and scoring. The actual Transformers runtime, tokenizer and GPU have not been executed locally; VM preflight checks these.
