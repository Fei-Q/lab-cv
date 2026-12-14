# LabCV correction training continuation v1

User-approved extension of `p4-correction-v1`. Finish epoch 1 unchanged, then run two epochs of 990 examples. No model, prompt, video plan, loss, correction mask, or validation change. Source trainer remains untouched. The existing run directory is reused deliberately so its frame cache, preflight, logs and checkpoints remain available; `continuation-v1.json` and `continuation-v1-source/` version and hash the extension, leaving the original `manifest.json` intact. Checkpoints up to 148 retain the original manifest; later checkpoints store the continuation manifest and its hash in optimizer state. Do not launch the old trainer after enabling the continuation.

## Launch

Upload ZIP via browser SSH to home, extract it, and if necessary request a graceful pause of the old worker:

```bash
RUN=/mnt/disks/labcv/phase4/runs/p4-correction-v1
touch "$RUN/PAUSE"
cd ~
unzip -o LabCV_Correction_Continuation.zip
cd ~/LabCV_Correction_Continuation
bash resume.sh
```

If the old worker is still live, `resume.sh` refuses to clear PAUSE. Retry after it exits. It verifies the package SHA256 list and acquires both old worker locks before clearing the marker. The runner verifies source manifests, original GPU patch hashes, finalized data hashes, exact plan, checkpoint hashes, committed log order, original tokenizer audit and saved speed profile. It resumes the latest saved checkpoint rather than starting from E2. Default session budget 1500 minutes (25 h); cooperative budget, not hard billing limit. Use the same resume command after a graceful pause. No automated VM shutdown. Do not modify original trainer or data. If the first-epoch run already fully completed before installation, this patch intentionally refuses rather than overwrite its final report.

Monitor in a second SSH tab:

```bash
cd ~/LabCV_Correction_Continuation
bash launch.sh monitor
```

Pause: `touch /mnt/disks/labcv/phase4/runs/p4-correction-v1/PAUSE`. Wait for worker NOT LIVE before resuming or stopping the VM. If a hard interruption occurs, logs after the last complete saved checkpoint are rolled back as in the original runner. Do not start the old launch script concurrently.

## Schedule

| Epoch | Presentations | Cumulative updates | Validation |
|---|---:|---:|---|
| 1 (existing) | 1177 | 148 | existing 52-case screen |
| 2 | 990 | 272 | same 52 cases |
| 3 | 990 | 396 | same 52 cases |

Total presentations 3157. Epoch 1 order preserved; epochs 2/3 deterministically reshuffled using seeds 43/44. Exclude only examples with nonempty correction masks containing no true value (187, confirmed `steps_direct_loss_only`). Retain 547 all-enabled, 186 mixed, 257 no-correction cases. No targets or original source files rewritten. The filter is an index into the already finalized dataset. All original frame jobs retained for byte-identical cache compatibility. Both new epochs include each retained record once. Each ends with an accumulation group of 6; first epoch ends with one, as before.

Preserve existing AdamW8bit optimizer state and original cosine schedule through step 148. At step 149 renew cosine schedule with peak LR 1e-5, 13 warmup updates and 248 total additional updates. Resume restores scheduler phase and optimizer state, including after the boundary. First update of warmup uses LR 0, consistent with the existing Hugging Face cosine scheduler. Checkpoint at every fifth update and all screen boundaries, plus graceful pause. Same 52 annotation-guided screens, same scoring, same 1408 generation cap as original audit. Existing steps 50/100 reused. Select best across all five screens by original ranking rule; automatically evaluate selected checkpoint on all 136 overview cases at end and back up report. No ground truth used to select autonomous inspection locations in this work; screen uses existing oracle-guided clips. Full overview and screen are distinct evaluation scopes.

Existing GPU configuration: 36 decoder layers checkpointed, no vision batching, no feature cache, one CPU batch ahead. Reuse the existing measured profile rather than rerun profiling. Keep cache cap 110 GiB and remote root as before. If device/library or profile differs, fail safely. With roughly 2269 presentations remaining from step 111 and 27 s/example, expect ~17 h training plus roughly 4–5 h screening, full validation and operational overhead. Actual throughput may differ; budget is not a guaranteed duration. Presentation can be prepared while training proceeds. If time becomes limiting, pause at epoch 2 and use its screen results; no forced epoch 3 requirement for reporting.

## Validation performed locally

5 CPU tests passed: exact filtering/index, epoch boundaries, no duplicates, actual archived committed order through 111, optimizer/schedule renewal and resumed trajectory with CPU AdamW and equivalent cosine lambda. Full CPU dry run of original data and media-plan checks passed (see `PREFLIGHT_PREVIEW.json`), shell syntax and Python compilation passed. Actual Blackwell GPU execution, 8-bit optimizer restoration and VM-specific checkpoint/Drive verification have not been run here; the real runner checks them on launch. No remote training was started by preparing the package.
