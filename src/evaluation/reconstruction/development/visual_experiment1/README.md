# LabCV Phase IV visual input experiment 1

## Question and fixed design

Can more uniformly observed native video, higher frame rate, or higher spatial resolution improve specialist-conditioned execution reconstruction, especially recovery/rejection of erroneous procedural predictions? This is inference only. The exact Phase IV epoch-02 adapter, base Qwen3-VL-4B-Instruct revision, quantization, SDPA, inference settings, vocabulary, SOP, specialist hypotheses, validation references, and archived evaluator are unchanged. The adapter was trained on images, not this native video interface.

| ID | Input | FPS | Resolution | Notes |
|---|---|---:|---|---|
| B0 | deterministic specialists | none | none | historical baseline, rescored |
| V0 | old timestamped images | variable | 768x576 | archived P4 E2 generations, rescored |
| V1 | native video | 4 | 768x576 | uniform coverage |
| V2 | native video | 6 | 768x576 | higher temporal sampling |
| V3 | native video | 4 | 1024x768 | higher spatial sampling |

50 cases, 26 base windows, 23 recordings, 38 distinct media views, all 12 matched counterfactual pairs. The fixed subset is included; no need to install a second ZIP. V1 vs V2 tests FPS at constant resolution. V1 vs V3 tests resolution at constant frame indices. V0 vs V1 jointly changes sampling and representation (and the image-specific timestamp text), so cannot separate those factors. Neither the official test set nor training records are used. No adaptive clips in this experiment.

## VM steps (run in browser SSH)

Upload `LabCV_Visual_Experiment1.zip`. The VM should retain the original videos, phase4-v1 dataset with receipts, p4-v1 run/dataset_snapshot, step-00100 adapter, and pinned environment. No installation of a new Python library or new weights required. FFmpeg and FFprobe must be available.

```bash
cd ~
unzip LabCV_Visual_Experiment1.zip
cd LabCV_Visual_Experiment1
bash launch.sh
```

Default command is a CPU-only plan/check: verifies the historical run and adapter hashes, reproduces archived scores, verifies all source MP4 hashes and exact constant-frame-rate packet timebase, checks source dimensions, and uses the locally cached pinned processor/tokenizer to compute each planned context length. Does not decode pixel tensors or initialize CUDA. It prints the per-config eligible cases, exclusions, max input tokens, source resolutions and cache space. If all V3 cases are ineligible, it intentionally stops; use `--configs V1 V2` on every subsequent command (before creating an output manifest), or use a new `--out` if changing configurations after preparation. Never upscale and claim a V3 resolution gain. V1/V2 use the same requested output resolution as old images, even if a source is lower resolution; source geometry is reported.

```bash
# CPU preparation; 2 decode workers by default. Cached raw frames, no model inference.
bash launch.sh --prepare
# One FULL generation at the largest planned input context per config.
# These are actual validation cases, saved and reused, not shortened output smoke tests.
bash launch.sh --preflight-only --budget-minutes 30
```

The preflight checks actual frame count, video grid, visual token count, full input length, timestamp text, EOS/cap and peak CUDA allocated/reserved bytes. A schema-invalid result is a valid scored observation, not a GPU integration failure. If a GPU OOM or other exception occurs, do not silently reduce FPS/resolution. Inspect `error.json`, and decide on a revised configuration separately. No budget is imposed on the CPU preparation command. The GPU deadline includes media verification and model load after the plan stage; a long CPU decode may finish before the pause is acted on. Generation stops at the next stopping-criteria check (after prefill); interrupted responses are not scored.

```bash
# Optional tmux for the full run; budget is a ceiling, not a runtime prediction.
tmux new -s visual-exp1
cd ~/LabCV_Visual_Experiment1
bash launch.sh --execute --budget-minutes 180
```

Maximum 150 new generations including the preflight cases (fewer if explicit exclusions). The same command resumes without repeating completed cases. If changing `--configs`, `--remote`, code, or input hashes, use a fresh output directory; keep settings identical across preparation/preflight/execution. The execute path always ensures the worst-context preflight cases have succeeded before other cases. No training or optimizer steps. To enable Drive backup, add the same `--remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4` to every mutating command (prepare/preflight/execute); only immutable result files are copied and checked, not raw media. Local run and remote status remain separate.

In another SSH session:

```bash
cd ~/LabCV_Visual_Experiment1
bash launch.sh monitor --follow
```

Monitor is read-only. Shows preprocessing progress, real generation progress, per-config case totals, throughput/ETA, actual GPU memory and aggregate metrics when available. It starts reporting after the verified plan is written; source checks print to the running terminal. `--follow` keeps it open between CPU prep/preflight/full run. Optional `--once`. Pause the runner via `touch /mnt/disks/labcv/phase4/runs/p4-visual-exp1/PAUSE` or Ctrl-C; remove the PAUSE file before resuming. Long media decodes or prefill operations are not immediately interruptible.

## Media implementation and timestamp policy

Uniform requested timestamps anchored at each window start; nearest source-frame-grid timestamp inside the half-open interval, with quantization at native 30000/1001 FPS. Boundary rounding may vary actual adjacent spacing by up to two native frame periods. Edited videos use their exact original virtual timeline, including omitted/repeated source segments. FFmpeg selects exact source frame indices, verifies decoded packet PTS and counts, and resizes with bicubic interpolation directly from the original source. V1/V2 reuse one cache per recording/resolution; V3 uses its own cache. All RGB bytes are stored losslessly in raw files and hash-verified on resume. The theoretical upper cache size for all planned cases is 15.13 GB, with up to 46 recording/resolution jobs. No new media files are written into the original dataset.

Qwen receives a contiguous ordered RGB video tensor via `videos=...`, not independent `images=...` messages. `do_sample_frames=False` and `do_resize=False` override the pretrained processor defaults. Actual grid and token count must equal the planned values. Qwen3-VL groups two sampled frames per temporal patch, padding the last frame when the count is odd; each pair's timestamp is computed from the actual virtual recording frame indices at the source FPS (rounded to 0.1 s by the pinned processor). For an edited clip, time means the edited recording timeline, not the original unedited timeline. Source frame indices and PTS are preserved in separate provenance, never inserted in the model prompt. Old frame-list text is removed; all nonvisual evidence and output instructions remain unchanged, with a short clarification of native timestamps. Actual nonvisual decoded timestamp tags are compared with expected tags at every inference.

Sources: Transformers v4.57.3 `processing_qwen3_vl.py`, `video_processing_qwen3_vl.py`, `video_processing_utils.py`, `video_utils.py` on Hugging Face's upstream repository. Input calculations follow this version, not latest APIs.

## Evaluation and artifacts

No silent truncation or resizing. Any V3 source-resolution or context-limit exclusion is recorded in the plan, with a reason and case ID. All available results, all-config common-case metrics, V0-matched comparisons for each configuration, and native pairwise comparisons on the common cases are stored in `comparison.json`. Never compare unequal subsets as if matched. Historical V0 is reused, not regenerated; prior media was separately hash-verified by the original run. Baseline and native result files retain raw response, token IDs, strict validity, score, timing, and (native only) memory data. Correction scores use existing tIoU 0.5 matching; diagnostic recovery distinguishes labels absent locally and globally, absent locally but present globally, same-label overlapping candidates, and same-label candidates elsewhere. The diagnostic is annotation-based, not proof of independent visual recognition. Correct-candidate retention is 1 minus damage. The existing scorer rejects malformed outputs for correction credit. Descriptions measured by token overlap are not direct atomic-action F1 or factual verification. The 50 cases are deliberately error-enriched; they are not a representative estimate of deployment prevalence. Multiple variants share windows/recordings; no independent-case statistical claims.

Output: `/mnt/disks/labcv/phase4/runs/p4-visual-exp1/`. All configuration results and media plans, hashes, receipts, code, and exact subset metadata are saved. Cache is large and regenerable; exclude it from archive and Drive backup. The old training run is untouched. `completed.json` indicates successful scoring (and reports backup verification if requested).

```bash
cd /mnt/disks/labcv/phase4/runs
tar --exclude='p4-visual-exp1/media_cache' -czf ~/Phase_IV_Visual_Experiment1_Results.tar.gz p4-visual-exp1
ls -lh ~/Phase_IV_Visual_Experiment1_Results.tar.gz
```
Download `/home/yq2469/Phase_IV_Visual_Experiment1_Results.tar.gz` through browser SSH and upload for analysis.

## Verification and limitations

CPU regression tests checked real archived subset alignment and scores, all actual edit-map frame plans, synthetic CFR decode PTS and repeated RGB order, and exact omission/repetition mapping. See `CPU_TESTS.txt`. VM source dimensions, local model/processor availability, GPU execution, real memory and rclone verification remain untested here. Run CPU plan and GPU preflight before committing to the remaining workload. Neither higher FPS nor native-video accuracy is presumed to improve results. Native video must be trained/evaluated separately if the image-trained adapter transfers poorly.
