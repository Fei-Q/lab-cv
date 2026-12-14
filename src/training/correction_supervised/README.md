# Correction-supervised training (E1–E5)

This directory consolidates the exact original source snapshots, not a redesigned trainer. E0 is the Phase IV p4-v1 step-00100 adapter, the initialization for E1; this run ends at step 00644. The complete original training package contains authorized dataset-derived inputs and must be staged separately. The Git tree is source-only, not a self-contained GPU environment.

| Path | Role |
| --- | --- |
| base/ | Finalized dataset construction, masks, native-video trainer, original evaluation, media cache and CPU tests |
| patches/cpu_prefetch/ | Original first resume-only patch |
| patches/gpu_speed/ | Original second resume-only optimization patch; requires the first |
| continuation/ | Exact original E2–E3 runner and filtered schedule (finish E1 unchanged, then continue to 396) |
| epoch4/ | Continue from verified 396 to 520 |
| epoch5/ | Continue from verified 520 to 644 |
| evaluate_epoch3.py | Original separate inference-only full overview validation of 396 |
| provenance/ | Original aggregate input/source hashes and audit summary; not the full input payload |
| SOURCE_MANIFEST.json | SHA-256, Git blob identity and original package mapping for all 77 retained source/provenance files |

All original source files, including original package-specific README and historical test logs, retain their exact bytes. Some old README status statements describe the time of package preparation; the run subsequently completed. Repeated files in continuation directories are intentional: each original package has its own hash-checked entry point, working-directory assumptions and predecessor manifest. Git stores identical blobs once. Do not flatten these directories, rewrite imports or bypass the checks.

## Stage the exact original inputs

Obtain the authorized complete LabCV_Correction_Training_Run.zip (SHA-256 62fd59e8699c663cf252f176fa9a460f860aa487053ae53fc5f6d51384b1b). Extract it in an external working directory, not into the source tree, and preserve its data/ and provenance/ directories and reference hashes. The original runner requires its original Phase IV source snapshot, warm-start checkpoint, verified original video/receipts, pinned backbone and CUDA environment. See [reproducibility](../../../docs/REPRODUCIBILITY.md) and [data access](../../../docs/DATA_ACCESS.md). The complete data-bearing archive remains external; no raw targets, prompts, videos, optimizer states or weights are added to Git here.

The original E1 launcher is base/launch.sh (run from the complete external package). Apply the original CPU-prefetch patch and then GPU-speed patch only to a paused, compatible working run, not to this immutable source snapshot. Use the original continuation/resume.sh, epoch4/resume.sh, and epoch5/resume.sh in order, with matching predecessor state and original package checksums. The original resume scripts target the historical run and can train, write checkpoints and attempt remote backup; they are **not** smoke tests. Do not invoke them on the completed authoritative run. Full GPU reproduction requires authorized compute and original external inputs. No training was performed in this cleanup.

## CPU verification

The tests in the original base package require its full data and provenance folders. Run the following in an isolated extracted copy of that full package; the commands do not load the Qwen weights or train the VLM.

```bash
cd /path/to/extracted/LabCV_Correction_Training_Run
python -m unittest -v test_corrections test_final_inputs test_runner
```

From the repository root, with the full trainer at an absolute path:

```bash
export TRAINER=/path/to/extracted/LabCV_Correction_Training_Run
(cd src/training/correction_supervised/patches/gpu_speed && PYTHONPATH="$TRAINER" python -m unittest -v test_gpu_speed)
(cd src/training/correction_supervised/continuation && python -m unittest -v test_continuation)
```

Dependencies used for Stage 2A: CPU torch, NumPy, SciPy and FFmpeg, plus the base package's standard Python dependencies. The original pinned CUDA runtime is documented separately. The historical continuation prefix test expects an earlier STEP100_ARCHIVE export; it was skipped in Stage 2A. Instead, we independently rebuilt the exact E1–E5 groups with epoch5_plan.extend_groups and checked all 644 step counters and 5,137 ordered (step, example ID) microbatch records against the completed E5 archive.

| Verification (2026-12-14) | Result |
| --- | --- |
| Base correction/data/runner unit tests with full authorized inputs | 22/22 passed |
| GPU patch CPU tests | 6/6 passed |
| Continuation CPU tests | 4 passed, 1 historical export-specific test skipped |
| Original manifest | 30/30 data, 24/24 code, 2/2 reference hashes matched |
| Execution-pinned E2–E3 / E4 / E5 continuation files | 5/5, 6/6, 8/8 matched |
| Training schedule | All 644 updates and 5,137 presentations exactly match archive |
| E3 independent evaluation script | SHA-256 matches executed evaluation manifest |

No GPU model loading, GPU training, fresh inference, or remote writes were tested. Original archive packages remain in [research history](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility). Historical source paths are preserved in the archive; the source snapshots in this directory retain their original file identities and package internals.
