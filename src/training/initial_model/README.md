# Initial execution reconstruction and E0

The initial adapter lineage is M0 (frozen Qwen3-VL-4B-Instruct) → Phase III run-v2 step 00057 → Phase IV p4-v1 step 00100 (E0) → correction-supervised E1–E5. Both directories contain recovered executed source, not reconstructed code or the later Phase IV monitoring package.

| Path | Original run | Purpose |
| --- | --- | --- |
| phase3/ | execution/run-v2 | Initial dataset builder, prompt, timestamped-image encoder, training and scoring (historical s/t/c/objects/execution/result schema) |
| phase4/ | phase4/runs/p4-v1 | Counterfactual preparation, evidence alignment, virtual edits, sampling, timestamped-image training and five-field step scoring |
| SOURCE_MANIFEST.json | Both original backups | Executed code hashes, Git blob identity, configuration, source manifest identity, checkpoint lineage and authorized backup links |

Original PLAN.md and TRAINING.md are preserved because the trainers copy them into the run-local code archives. Their preparation-time status and commands are historical. Both runs are complete. Five supplemental files in phase4/ (test_cpu.py, test_training_cpu.py, TRAINING_CPU_TESTS.txt, audit_snapshot.py, inspect_pool.py) are byte-identical to the original training package; they are not represented as part of the executed snapshot. The executed Phase IV launcher unsets strict HF offline flags, unlike the earlier preparation-package launcher.

## External assets and lineage

See [Data access](../../../docs/DATA_ACCESS.md) and [Reproducibility](../../../docs/REPRODUCIBILITY.md).

- [Phase III report](https://drive.google.com/drive/folders/1aLzSXe3bvTgOtpZLEGjkQqCOsn0lEqRa); [dataset snapshot](https://drive.google.com/drive/folders/1eCF90GTMnd17hfkVftTWzpcUfDZVMmrT).
- [Phase IV report](https://drive.google.com/drive/folders/1804sF5F5Ud33jRMsVjJiy3pGvhljzuWn); [dataset snapshot](https://drive.google.com/drive/folders/1Idm92-wN6YUGwvZN3FnEvG0_L9J5j-oX).
- [Phase III checkpoints](https://drive.google.com/drive/folders/1oq4A990LOZJX3rsl4lF1PK5WqK5CQ0b5); [Phase IV checkpoints](https://drive.google.com/drive/folders/1ysiqm_VizZO5Y9dXGfoCCuoEaamKJ8DE).

Phase III step 57 initializes Phase IV; E0 step 100 initializes [correction-supervised training](../correction_supervised/README.md). The recovered E0 manifest matches the exact digest required by the E1–E5 trainer. Adapter hashes are recorded in SOURCE_MANIFEST.json; weights were not retrieved in Stage 2B.

Original run reports include immutable manifests, inputs/targets/prompts and logs, but not the full decoded image cache. Keep data-bearing records external. Rebuild/stage only in an isolated environment using authorized sources and verified media receipts. Original CLIs assume the historical /mnt/disks/labcv filesystem and may write there. Do not run training or backup commands as smoke tests. Phase III's historical monitor subcommand references monitor.py, absent from the recovered run-local snapshot; monitoring is outside the retained essential training path.

## CPU verification

The retained Phase IV package tests can be run with Python, NumPy, SciPy and FFmpeg:

```bash
cd src/training/initial_model/phase4
python -m unittest -v test_cpu test_training_cpu
```

Stage 2B checks:
- 8/8 Phase III and 10/10 E0 manifest-pinned code hashes match.
- All 28 recovered files have exact Git blob IDs and SHA-256 in SOURCE_MANIFEST.json; all recovered Python files parse and both original launchers pass bash -n.
- Phase III: hash-verified 150-record train input order, exact regenerated schedule (450 presentations), 57 sequential updates match original logs.
- E0: all 800 presentations (621 distinct records) match the original run manifest and 100 sequential updates. This is a manifest/log comparison, not regeneration of the entire E0 data pool.
- Both scorers pass synthetic parsing and occurrence-multiplicity checks; E0 deterministic group sampling smoke test passes.
- The full historical Phase IV unit suite is retained but not rerun. No model loading, GPU execution, data modification or remote writes.

The recovered [full validation and inspection source](../../evaluation/README.md) is retained with the evaluation implementation. Earlier research remains in [archive/research-history](https://github.com/Fei-Q/lab-cv/tree/archive/research-history).
