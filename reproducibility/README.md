# Final experiment reproducibility archive

Preserved on the archival branch beginning at commit `d4f704ad19e0e0695c59ef6abe7ed89bc992fbca`. Original historical tree and earlier experiment documentation are unchanged. No rerun or GPU allocation was performed.

## Source packages

- `packages/LabCV_Final_Test_Setup.zip`: original held-out runner, pinned configuration, asset staging and launch scripts. Runner and config hashes match the frozen completed test manifest.
- `packages/LabCV_Specialist_Analysis.zip`: original CPU analysis script, notebook, README and tests. Six synthetic unit tests passed; the full specialist data analysis was not rerun.
- `packages/LabCV_Correction_Continuation.zip`: exact E2–E3 continuation, including original filtered schedule. All five execution-pinned source hashes and ten internal checksums match.
- `packages/LabCV_Correction_Epoch4.zip` and `packages/LabCV_Correction_Epoch5.zip`: exact supplied continuation packages. All source files pinned in their executed continuation manifests match the archived source snapshots. Do not edit original package contents or flatten the continuation chain.
- `packages/LabCV_Evaluate_Epoch3.py`: exact evaluation-only script for checkpoint 396, matches the archived full validation manifest.

Existing [Phase IV source inventory](../scripts/labcv_pipeline/phase4/SOURCE_INVENTORY.json) and [correction-supervised base and patches](../scripts/labcv_pipeline/phase4/correction_supervised/README.md) remain part of this archival tree. E0 is Phase IV E2 (step 100), E1 starts the correction-supervised run, E3/E4/E5 are steps 396/520/644. Source snapshots do not include training data or model weights. The subsequently supplied complete `LabCV_Correction_Training_Run.zip` matches the original package checksum and all 30 data-file, 24 code-file and two reference hashes in the executed manifest. Keep its complete data-bearing ZIP externally under authorized access. Both supplied speed patches match the exact package hashes already recorded in the Phase IV inventory; no duplicate source is needed.

## Results and external artifacts

`results/LabCV_Final_Results_Summaries.zip` preserves exact selected aggregate metrics, frozen manifests, training update logs and run metadata from the original final held-out and E5 exports. The ZIP contains its own per-member SHA-256 inventory. It omits raw model generations, example-level input/reference records, videos, model weights, and other data-bearing records. The two complete original archives remain external/private; retain them intact for case-level reproduction. The archive hashes and unresolved dependencies are in [manifest.json](manifest.json).

- [Final held-out evaluation record](../docs/evaluation/held_out_test_2026-12-12.md) (105 natural windows, 152 total per M0/E0/E3/E5, all 35 test recordings; natural windows reused byte-for-byte).
- [Completed E1–E5 training](../docs/phases/correction_supervised/completed_epochs_1_5.md) (644 updates, 5,137 presentations).
- [External artifact inventory](../docs/operations/infrastructure.md).

## Remaining reproduction boundary

The original E2–E3 continuation runner has now been recovered and verified. The finalized training-input archive has also been recovered and hash-checked, but remains external because it contains dataset-derived records. Checkpoint weights, original Phase IV dataset snapshot, recordings and features, and independent specialist input and result exports remain external dependencies. These checks establish artifact identity, not a clean-install or GPU reproduction. Original FineBio restrictions continue to apply. The report is submitted separately and is not added here. No additional preliminary experiment recovery is required for the planned submission cleanup unless its reported claims cannot be traced to an existing record.
