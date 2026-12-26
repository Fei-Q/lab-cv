# Stage 4: FPV-to-TPV transfer and synchronized cross-view perception

**Completed 2026-12-25 UTC.** 900 full inference jobs (450 each M0/E5); 40 preflight jobs. Official FineBio validation only. No training, no test access, no specialists, no camera selection based on benchmark scores.

## Question and deployment context

Original experiment: assess cross-view perception under a fixed visual token budget on the existing Stage 2/3 panel. Updated deployment decision: fixed hood-mounted third-person cameras (TPV) are the default because the wearable FPV glasses overheat and have short battery life. Stage 4 is therefore a **compatibility and adaptation diagnostic**, not a competition to decide whether to deploy FPV or TPV. Optional FPV remains useful for supplementary observations and training.

## Executed design

- 30 validation recordings, five participants, 60 three-second atomic midpoint queries and 30 sixteen-second procedural midpoint MCQs. No separate human reference adjudication.
- Five arms: FPV, T5 (overhead), T1 (historical alias front_left), T2 (historical alias front_right), and T5+T1 matched-budget dual. The FineBio extended paper describes cameras 1/2 as back-left/back-right relative to participant; verify geometric conventions against actual camera placement before claiming these are front views. We retain original internal labels for exact reproduction.
- 448x448 letterbox, four FPS; 12/64 frames single, 6/32 frames per view in the dual condition. All arms use 1,176/6,272 visual tokens for atomic/step respectively. Dual trades temporal sampling for second viewpoint; full-budget dual was not run. Resolution and effective content may differ from earlier experiments.
- Identical core prompts and caps (128 atomic, 32 step); native label vocabulary; scored anatomical hand and manipulated object/verb on all 60; affected object on 28 positive-reference cases. Atomic joint means all applicable fields correct, not all four on every case. Invalid/unparseable answers are incorrect; report validity separately.
- Qwen3-VL-4B-Instruct pinned revision b5de4d4fe33c25175f7c795d8926a4915d264377, M0 frozen and E5 correction-supervised step 644; BF16 SDPA greedy decoding, CUDA 12.8, RTX Pro 6000 Blackwell MIG 48 GB. Runtime records in provenance/.
- TPV mapping was accepted after sampled early/middle/late audit; zero offset and unit rate, duration/start timestamp match, no obvious sampled gross misalignment. Not frame-precise synchronization. All selected mapping entries recorded as reviewed; visibility review sheet was unfilled. No exclusion of occluded events.

## Results

| Camera arm | M0 atomic joint /60 | E5 joint /60 | E5 verb /60 | E5 manipulated /60 | E5 hand /60 | M0 step /30 | E5 step /30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FPV | 3 | 2 | 12 | 16 | 42 | 12 | 12 |
| T5 overhead | 2 | 2 | 7 | 12 | 36 | 9 | 9 |
| T1 historical front_left | 0 | 3 | 7 | 13 | 36 | 10 | 10 |
| T2 historical front_right | 0 | 2 | 10 | 9 | 36 | 9 | 7 |
| T5+T1 matched dual | 1 | 3 | 9 | 14 | 36 | 10 | 11 |

E5 atomic validity 48–54/60 across arms, M0 54–60/60; step validity 30/30 across arms. E5 atomic measured seconds ~0.98–1.01; step ~1.27–1.29. M0 atomic ~0.81–0.87, step ~0.90–0.91. These are short-query benchmark times, not continuous video throughput or comparable to Stage 5 longer-generation tasks.

Paired E5 step results relative to FPV: overhead gains 0/loses 3; T1 gains 3/loses 5; T2 gains 1/loses 6; dual gains 1/loses 2. Different view evidence can recover some FPV errors, but none exceeds FPV on this panel. E5 recognized 15/30 correctly in at least one view; an oracle union is an upper bound, not a deployable fusion policy.

E5 predicts press 34/60 FPV, 27/60 overhead, 41/60 T1, 42/60 T2, 39/60 dual; reference press 6/60. This distributional bias persists across perspectives. It is not a reliable measurement of when the action was actually visible. Exact predictions and references are privately retained.

### Interpretation and limits

- No robust evidence that the current adapter independently recognizes the full atomic interaction under any view. TPV transfer is weak but the FPV baseline is also weak. This is not evidence of a TPV-specific intrinsic ceiling.
- E5 trained primarily on FPV specialist-conditioned reconstruction, not independent TPV event discovery. Both model-task mismatch and missing view-specific visual information are plausible. Equal token budget, letterboxing, approximate sync, and reference visibility confound viewpoint attribution. No claim that matched-budget dual is intrinsically inferior.
- The extended FineBio paper ([IJCV, 2025](https://link.springer.com/article/10.1007/s11263-025-02523-2), Table 8) provides evidence that view-specific trained specialist performance can be much stronger: step F1@50 93.5 FPV, 89.6–91.3 single TPV, 93.6 all TPV; atomic mAP@50 36.5 FPV, 24.0–33.1 single TPV, 37.9 all TPV, 39.1 FPV+TPV. Different task metrics, training and test panel, not a head-to-head comparison.
- Five correlated participants and one exploratory panel do not establish statistical noninferiority, cross-lab transfer, or superiority of one camera geometry. Use mixed-view training emphasizing deployment TPV and view-aware supervision, then measure actual downstream reconstruction.

## Reproduce

1. Obtain the exact private VM package, audit ZIP and completed result ZIP from authorized project storage. Their ZIP hashes and per-member hashes are in [private archive manifest](provenance/private_archive_manifest.json). The audit includes actual footage stills and must stay private. No footage, weights, restricted recording-level inputs or raw outputs are in the public branch.
2. Extract VM package and follow [original instructions](scripts/README.md). Run tests with FFmpeg/ffprobe and appropriate CPU environment; stage only valid TPV for this experiment. Do not delete source archives until verified backed up. Use saved mapping and review evidence, not a fresh outcome-selected alignment.
3. Actual build used four singles plus --dual front_left; no --full-budget option. Use the exact saved plan and matching media hashes. Plan SHA: 8d261cea1afcc10476b99ee425d7bb8f6f0867079999c2576d3a2771aa90ded4. Launch only after approval:
   ```bash
   ./stage4.sh test
   ./stage4.sh prepare --views overhead front_left front_right
   ./stage4.sh build --singles fpv overhead front_left front_right --dual front_left
   PLAN=$(sha256sum /mnt/disks/labcv/lsv-stage4-v1/plan.json | awk '{print $1}')
   ./stage4.sh evaluate --gpu 0 --approve-plan "$PLAN"
   ./stage4.sh report
   ./stage4.sh export
   ```
4. CPU replay without GPU: extract results archive to a fresh directory; run `python source/report.py --run /absolute/path/to/extracted/results`. Original frozen inputs are inside that export. Do not run from the public source snapshot without restoring private inputs.
5. Archival checks: complete SQLite counts (450/model full, 20/model preflight), integrity OK; all ten plan code hashes match exported source; all seven report files reproduced byte-for-byte; five original CPU tests pass. See [verification](provenance/verification.json). No GPU rerun.

The public results contain original aggregate summaries and protocol-level table. Complete paired cases, participant-level rows, raw responses, reference labels, source/media mapping manifests and logs remain in the exact private ZIP. See [next research direction](../2026-12-25_next-system-direction/) for implications.
