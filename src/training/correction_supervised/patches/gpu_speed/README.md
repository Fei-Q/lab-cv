# LabCV correction GPU speed patch

Resume-only extension of `LabCV_Correction_Speed_Patch`. No new training data, model weights, optimizer hyperparameters, training order, masks, visual sampling, validation sets or library installations. Does not modify the original run manifest, prior checkpoints or prior caches. GPU calculations can differ slightly in BF16, so this is not guaranteed bitwise equivalent to the previous runner.

## Install only after graceful pause

From the VM SSH shell (not Cloud Shell):

```bash
touch /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE
cd ~/LabCV_Correction_Training_Run
bash launch.sh monitor --once
```

Wait until the worker is stopped and phase is `paused`. Upload the ZIP through browser SSH, then:

```bash
cd ~
unzip LabCV_Correction_GPU_Patch.zip
bash ~/LabCV_Correction_GPU_Patch/apply.sh
```

The installer acquires both GPU and run locks, verifies the previous runner hash, original manifest/snapshot and latest checkpoint hashes, preserves `run_training.py.prefetch-v1`, and installs only `run_training.py` and `gpu_speed.py`. It retains the PAUSE marker. No cleanup is performed. If an installer check fails, inspect the error before proceeding; do not bypass the checks.

## Profile and automatically resume

In a new tmux session (or reuse a stopped one):

```bash
tmux new -s labcv-correction-gpu
cd ~/LabCV_Correction_Training_Run
rm -f /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE
bash launch.sh --execute --resume --cache-gib 110 --feature-cache-gib 16 \
  --budget-minutes 720 \
  --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
```

The existing checkpoint/optimizer/scheduler/RNG state is restored. A one-time real GPU profile runs BEFORE any new optimizer step, then the selected configuration proceeds automatically. The profile consumes part of the explicit session budget. The previous token audit is reused. Use `--gpu-profile-only` in addition to the launch arguments to profile without resuming training; a later ordinary resume reuses a completed compatible report. `--reprofile` forces fresh profiling. `--feature-cache-gib 0` disables the visual feature cache benchmark and use. `--disable-gpu-optimizations` skips GPU profiling and uses the original GPU path plus continuous CPU prefetch, in case an unexpected optimization issue prevents resumption. Keep other launch settings unchanged.

## What changes

* **Batched vision SDPA:** groups four independent equal-length spatial attention blocks per call. Uses the same pinned Transformers SDPA interface and rotary embedding function. Unexpected group shape, training-mode vision or extra attention kwargs fall back to the original code. No cross-frame-pair attention is introduced.
* **Selective decoder checkpointing:** tests 30, 24 and 18 of 36 layers checkpointed, disabling layers evenly across the decoder. Stops exploring reduced checkpointing if a candidate fails the memory/numerical check. The original 36-layer setting is the fallback.
* **Kernel diagnostics:** CPU dispatcher profiling counts actual scaled-dot-product-attention backend operator calls on a real forward/backward. Does not force a different backend or install FlashAttention. Instrumented timings are not used for selecting the speed configuration.
* **Optional feature cache:** stores complete clips' main and all three DeepStack feature tensors in CPU RAM at their original dtype. A key identifies the original recording and exact ordered source-frame sequence, with image dimensions. The processor and source verification remain unchanged. Missing clips are computed jointly, hit/miss outputs are reconstructed in original clip order. Only repeated clips with future scheduled uses are retained, and the most distant next use is evicted first. Default cap 16 GiB, reserve 16 GiB of available host RAM. No persistent feature files; the cache resets on resume. This is whole-clip caching, not frame-pair caching, and still performs frame loading/tokenization. It is enabled only after a real partial-hit benchmark passes. On an unexpected runtime error, resume from the last complete checkpoint with `--disable-gpu-optimizations` or `--feature-cache-gib 0 --reprofile` as appropriate; uncommitted examples may be replayed.
* **Continuous prefetch:** carries one CPU-prepared batch across ordinary optimizer update boundaries. The worker drains pending preparation before checkpointing, validation or pause. Retains one CPU worker and exact example order.

## Automatic benchmark and selection

Uses remaining training examples with largest exact total token count, largest visual token count, largest supervised token count and a median-length multi-clip case (deduplicated). It compares same checkpoint, same input, same supervised tokens and same RNG state. Computes full forward/backward without calling optimizer.step or scheduler.step. Original RNG is restored and temporary gradients cleared before training. Candidate gates: finite gradients and loss, gradient relative L2 <=0.05, cosine >=0.999, per-token CE absolute difference <=0.02, same supervised-token count, >=3 GiB reserved-memory headroom, >=2 GiB free memory at end. These are provisional numerical tolerances, not mathematical guarantees. Selection searches on the longest input and crosschecks the candidate on remaining extremes and medium case; fallback uses original GPU path if checks fail. The feature cache separately requires at least 5% measured speedup on a partial-hit example and the same equivalence/memory gates. Actual whole-run performance depends on workload and reuse. An original-path benchmark failure stops safely; unsupported architecture guard retains the original GPU path.

No benchmark training updates are performed. The automatic screen evaluations retain the original inference path and exact schedules. Checkpoint selection is unchanged. The report is saved in `gpu_optimization_profile.json`, and the selected configuration and helper hash are recorded in runtime revisions and subsequent checkpoints. Profile reuse requires same helper hash, Torch version, GPU name and requested cache capacity.

## Inspect on VM

```bash
cd ~/LabCV_Correction_Training_Run
bash launch.sh monitor
```

After profile finishes:

```bash
python3 - <<'PY'
import json
from pathlib import Path
p=Path('/mnt/disks/labcv/phase4/runs/p4-correction-v1/gpu_optimization_profile.json')
r=json.loads(p.read_text());print('Selected:',r.get('selected','incomplete'))
for t in r.get('tests',[]):
    print(t['label'],t['example_id'], 'batch=',t['vision_batch'], 'checkpoint=',t['checkpoint_layers'], 's=',round(t.get('seconds',0),2),'vision_s=',round(t.get('vision_seconds',0),2),'peak_GiB=',round(t.get('peak_reserved_gib',0),2),'equiv=',t.get('equivalent'),'error=',t.get('error'))
PY
```

Use `gpu_speed_patch` in microbatch logs to isolate the revised runner's throughput. Cache hits and hit tokens are cumulative per worker. For a statistically useful throughput comparison, collect completed microbatches after the patch, including both cache hits and misses.

## Verification and limitations

28 CPU tests passed (22 existing dataset/runner tests and six new tests). The installer was tested on a mock paused checkpoint and idempotent reinstall. Real Qwen3-VL and GPU kernels are not available in the local test environment. Numerical agreement, actual GPU memory and acceleration must therefore be established on the VM. The selection profile is not a formal equivalence proof; changing attention batching/checkpointing can alter BF16 rounding and hence future optimization trajectories. No GPU work, VM changes, training or storage purchases were initiated by creating this patch.

Source inspected: Transformers v4.57.3 `modeling_qwen3_vl.py` and `integrations/sdpa_attention.py` at https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers .
