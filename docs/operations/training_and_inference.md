# Training and inference execution guide

**2026-12-06 ET.** This guide separates actual historical commands from the pending correction runner. Run only after explicit authorization. Repository scripts for the older v2.10 pipeline are not drop-in replacements for run-local Phase IV sources.

## Workflow

1. Identify run, immutable dataset, package source, starting adapter and planned config. Verify source manifest, IDs/splits, video hashes, exact timeline mapping, adapter hash, pinned environment and storage.
2. Prepare/reuse exact media; keep reference-only fields out of model inputs. Count actual processor and supervised target tokens. For native videos verify frame indices, geometry, temporal grouping and timestamp order; no silent frame dropping or context truncation.
3. Normal future launch automatically performs worst-case representative preflight, including actual training forward/backward when training, then immediately continues if checks pass. Optional preflight-only flag is for debugging. This is an approved workflow requirement, not a claim that the new runner is complete.
4. Run in separate terminal/tmux, monitor real progress, preserve checkpoint/optimizer/scheduler/RNG state for reproducible continuation, validate at agreed boundaries, distinguish local and verified remote saves.
5. Export raw logs, source/config snapshots, predictions and scores. Preserve invalid/truncated outputs and any fallback policy; no unapproved change to hyperparameters or dataset to force completion.

## Historical P4 training (completed)

The downloadable LabCV_Phase_IV_Training.zip was extracted on the VM. Its launch, preflight and monitor commands belong to the historical package. The executed run p4-v1 used 2 epochs, 400 presentations/epoch, accumulation 8, 100 optimizer updates, LR 5e-5, 65,536 context, 1,024 output cap. The source snapshot in Phase_IV_Results.tar.gz is authoritative; see [training record](../decisions/2026-12-06_LabCV_Phase_IV_Training_Results.md). Do not launch historical training again merely because it appears in this guide. P4 E2 is a starting adapter for the next experiment, not a resumed optimizer state.

## Historical A3 inference (completed)

Recorded package commands, from the extracted LabCV_A3 directory:

```bash
cd ~/LabCV_A3
bash launch.sh --preflight-only --budget-minutes 30
bash launch.sh --execute --budget-minutes 120
# separate SSH session:
bash launch.sh monitor
```

The historical two-command workflow paused after preflight. The execute path reused completed passes; the user explicitly requested one automatic preflight-and-continue workflow in future. The recorded A3 run completed, so these commands are reference only. Budget is a run ceiling, not VM shutdown. See [A3 results](../decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md). Its sequential revision is inference-only; later training will initially fit the full log in a single call.

## Current correction-data review (CPU only; pending)

Recover LabCV_Correction_Data.zip and LabCV_Priority_Visual_Audit_CPU.ipynb from the delivered artifacts. Run the notebook in CPU Colab with Drive account access. Default BATCHES=[] processes all priority clips; BATCHES=[1] processes first batch. Download blind review archives; review visible evidence before evaluator-only proposals, map supported observations back to each variant, keep unresolved uncertainty. No validation/test changes.

The delivered correction package included a CPU-only exact token verification command:

```bash
cd ~/LabCV_Correction_Data
bash verify_tokens.sh
```

This checks the pinned processor/context, does not train or decode footage. Actual VM verification remains pending. Incorporate the check into the normal future launcher instead of a separate manual gate. Recheck package availability and contents; it is not a training launcher.

## Proposed next training (pending implementation and approval of remaining details)

- Warm start P4 E2 adapter; one shared decoder QLoRA, rank 16/alpha 32/dropout .05, frozen vision, NF4, fresh AdamW8bit, proposed peak LR 2e-5 and cosine with 5% warmup, accumulation 8.
- All 1,177 eligible examples once, approximately 148 updates including correctly weighted final partial group; previously unused 556 first, then 621 previously seen. This order and numerical settings were proposed, not an executed config.
- Always native 4 FPS overview at 768×576; optional 12/16 FPS clips; approved five-op corrections/evidence plus existing steps. Exact target cap, loss masking for flagged entries and media cache implementation pending. Do not train on uncertain labels indiscriminately; do not treat a partial correction list as exhaustive. Preserve full steps supervision when justified.
- Proposed evaluations near 400, 800 and 1,177 presentations, with full 136 overview records at selected checkpoint and optional separate 52 detail screen. No new control runs authorized. [Design record](../decisions/2026-12-06_LabCV_Correction_Supervised_Training.md).

No new training command is supplied until the implementation exists. Avoid inventing launch flags or paths. Check the exact run-local code and manifest first.
