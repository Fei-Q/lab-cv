# Reproducibility

Operational and provenance guide for the completed project. Use [Methods](METHODS.md) for task/data/scoring definitions and [Data access](DATA_ACCESS.md) for external inputs. The exact executed run archives and manifests take precedence over earlier design documents and source-only snapshots. This is not a command to rerun training or allocate GPU resources.

## 1. Source of truth and repository transition

The final submission retains the exact E1–E5 implementation in [src/training/correction_supervised/](../src/training/correction_supervised/README.md), recovered Phase III and E0 source in [src/training/initial_model/](../src/training/initial_model/README.md), and the [evaluation](../src/evaluation/README.md) and [temporal specialist](../src/specialists/README.md) implementations. The original research tree and recovered source packages remain available at [archive commit 5be65f8](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5). Historical source paths in provenance manifests identify their original archive locations, not active local dependencies.

| Workflow | Current source / authoritative package |
| --- | --- |
| Phase III initialization | [Executed Phase III source](../src/training/initial_model/phase3); [original report](https://drive.google.com/drive/folders/1aLzSXe3bvTgOtpZLEGjkQqCOsn0lEqRa) |
| Phase IV E0 preparation/training | [Executed E0 source](../src/training/initial_model/phase4); [original report](https://drive.google.com/drive/folders/1804sF5F5Ud33jRMsVjJiy3pGvhljzuWn); original executed launcher recovered |
| E1 base trainer and input construction | [Original base source](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/phase4/correction_supervised/base); supplied complete LabCV_Correction_Training_Run.zip with finalized data, preserved externally. |
| E1 ordered optimization patches | [CPU prefetch](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/phase4/correction_supervised/patches/cpu_prefetch), then [GPU optimization](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/phase4/correction_supervised/patches/gpu_speed); exact original packages. |
| E2–E3 continuation | [LabCV_Correction_Continuation.zip](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/packages/LabCV_Correction_Continuation.zip) |
| E3 full overview evaluation | [LabCV_Evaluate_Epoch3.py](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/packages/LabCV_Evaluate_Epoch3.py) |
| E4 and E5 continuation | [E4 package](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/packages/LabCV_Correction_Epoch4.zip), [E5 package](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/packages/LabCV_Correction_Epoch5.zip) |
| Final held-out evaluation | [Original final-test package](../src/evaluation/reconstruction/held_out/README.md), frozen config and read-only archive regression |
| Independent specialist analysis | [Original independent CPU analysis](../src/evaluation/specialists/README.md), notebook and tests |
| Selected-window demo | [demo/README.md](../demo/README.md), [GPU_SETUP.md](../demo/GPU_SETUP.md) |

Keep byte-exact package names and internal source layout. The hash-checked runner/patch chain is not a unified importable Python package; moving files into the new directory tree must not change their contents, working-directory assumptions, checked predecessors or manifests. Original staged training data and weights remain external. All recovered packages, source-file and data hashes, and verification status are in the [archive manifest](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/manifest.json) and [Phase IV source inventory](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/phase4/SOURCE_INVENTORY.json).

Stage 2A source identity and CPU test results: [source manifest](../src/training/correction_supervised/SOURCE_MANIFEST.json) and [training guide](../src/training/correction_supervised/README.md). All 22 original base CPU tests, six GPU-patch CPU tests and four applicable continuation tests passed. One historical prefix test was skipped; the full 644-update, 5,137-presentation schedule independently matches the completed E5 archive. GPU reproduction was not rerun.

Stage 2B: [initial model manifest](../src/training/initial_model/SOURCE_MANIFEST.json). All 18 executed code hashes match. The E0 manifest matches the completed correction-supervised run's source-manifest digest. Phase III's 450 presentations/57 updates and E0's 800 presentations/100 updates agree with archived logs; Phase III order was independently regenerated from hash-verified input order. Syntax and focused CPU checks passed; full GPU reproduction was not rerun.

Stage 2D consolidates [native temporal specialists](../src/specialists/README.md) and documents the existing external-manifest adaptation. Original runner ZIP and all 13 original file Git identities matched, both original and adapted versions passed six CPU tests, four new evidence tests passed, and three available I3D feature arrays passed native validation. The original final evidence builder is referenced in the trainer, not duplicated. The test cache is external; its separate original generation driver/receipts have not been independently recovered. No fresh native inference or GPU environment install was performed.

Stage 4 established the [asset manifest and staging guide](../assets/README.md). Exact E0/E3/E5 weight and MS-TCN++ bytes were verified; other adapter and native/cache identity checks are explicitly labeled as provider checksum comparisons. Complete trainer, E5 results, held-out results and replay ZIP now have persistent private Drive access. Run the read-only verifier before staging; original hash-dependent workflows still require their own paths and checks. No GPU reproduction, reviewer permission changes or full data audit.

## 2. Environment

| Component | Executed configuration |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell DC-2-48Q, MIG 2g.48gb (48 GB nominal) |
| CUDA / torch | CUDA 12.8 / 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| transformers / peft | 4.57.3 / 0.18.0 |
| bitsandbytes / accelerate | 0.48.2 / 1.11.0 |
| Backbone | Qwen/Qwen3-VL-4B-Instruct, revision b5de4d4fe33c25175f7c795d8926a4915d264377 |
| VLM Python | /mnt/disks/labcv/env_qwen_v210_blackwell_cu128/bin/python |
| Hugging Face cache | /mnt/disks/labcv/hf_cache |
| Native specialist environment | Separate Torch 2.1.0+cu121, compiled ActionFormer Soft-NMS; FineBio code pinned cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3 |
| Demo CPU | Python 3.10+, demo/requirements-demo.txt, launcher-managed local venv |

Original launchers use BASE (default /mnt/disks/labcv), PY and HF_HOME; continuation scripts also accept TRAINER pointing to the extracted original base package. Use original compatible environments where possible. Check CUDA/device availability and disk before execution; MIG physical reports and process peak allocation are different measures. The VLM loader uses local_files_only=True in the original run despite unsetting HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE. No automatic backbone download or cloud provisioning is performed by replay. Colab GPU clean-install reproduction remains unverified.

## 3. Checkpoint lineage and recorded schedule

Phase III run-v2: fresh reconstruction adapter, seed 42, LR 1e-4 cosine, three warmup updates, 150 examples per epoch, accumulation 8, three epochs / 57 updates; selected step 57. The exact manifest-pinned source is now recovered; original input/media and checkpoint assets remain external for reproduction from pretrained M0.

E0 = p4-v1 step 100, initialized from Phase III step 57 with fresh AdamW8bit (LR 5e-5, warmup fraction .05, seed 42, accumulation 8). Two epochs x 400 presentations, 50 updates each; 621 unique records across 800 presentations; 556 unused records. Input was timestamped images, not the final native-video format. The original P4 checkpoint selection ranked step F1@.5, object F1, strict validity, normal termination, then earlier epoch. P4 E2 selected among P4 epochs, not a universal improvement over B0 or Phase III.

Correction-supervised run p4-correction-v1 starts from E0 with fresh optimizer. Finalized 1177-record pool used in full for E1. Later epochs filter only the 187 flagged-only examples, retaining 547 all-enabled + 186 mixed + 257 no-correction = 990. Input data/targets unchanged across E1–E5; exact order and schedule are retained rather than reconstructed from summary counts.

| Epoch | End update | Presentations | Cumulative presentations | Peak LR / seed | Training hours | Token-weighted loss |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| E1 | 148 | 1177 | 1177 | 2e-5 / 42 | 9.9392 | .126948 |
| E2 | 272 | 990 | 2167 | 1e-5 / 43 | 7.7199 | .108011 |
| E3 | 396 | 990 | 3157 | same E2–E3 schedule / 44 | 7.7242 | .097376 |
| E4 | 520 | 990 | 4147 | 5e-6 / 45 | 7.7177 | .094258 |
| E5 | 644 | 990 | 5137 | 5e-6 / 46 | 7.7199 | .090731 |

E1 cosine with warmup fraction .05; E2–E3 renew cosine at step 149, 13 warmup updates over 248 additional updates while preserving AdamW8bit state. E4/E5 each renew cosine with seven warmup updates, parent checkpoints 396/520. All later epochs end with accumulation group of six; E1 ends with one. The runner restores adapter, optimizer, scheduler and RNG states and checks log order. Original context cap 65,536; original cap policy 1024–4096 yielded actual 1408 generation cap from finalized token audit (max training target 1297). Original screen steps 50/100/148, subsequent 272/396/520/644; full 136-case overview eval at 396/520/644. Detail screen is 52 cases. E3 separate evaluation does not alter the earlier ranking/selection record. E5 remains final reconstruction checkpoint, E3 correction comparison. No selection on held-out test performance.

Recorded summed update duration 40.8208 GPU hours (not total billed time; excludes setup, validation and backups). Profile selected 36 checkpointed decoder layers, no vision batching or feature caching; 110 GiB CPU frame cache, 8 GiB reserve in continuation. Optional optimization code is retained but not all profiled optimizations were enabled. Original source, runtime revision receipts and original manifest remain immutable.

## 4. Original training execution procedure (historical, GPU)

These commands document the executed package interfaces. They assume the complete original package, pinned source run/data/media/weights, compatible runtime and separate authorized compute budget. Never run against a live or completed authoritative run merely to test documentation. The historical defaults name the original run; to reproduce, use an isolated compatible filesystem/run root and respect hardcoded lineage checks. Clean-install full GPU reproduction has not been established.

1. Use the recovered [initial model source](../src/training/initial_model/README.md), original Phase III data and E0 Phase IV immutable source snapshot, using the [source inventory](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/phase4/SOURCE_INVENTORY.json) and [Phase IV record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/phases/04_counterfactual_training/results.md). The executed launchers have been recovered; do not infer validated end-to-end E0 reproduction without staging the original data and GPU verification.
2. Extract LabCV_Correction_Training_Run.zip at ~/LabCV_Correction_Training_Run. The launcher default (without --execute) performs CPU manifest checks. Original first-epoch entry point:

```bash
cd ~/LabCV_Correction_Training_Run
bash launch.sh                       # CPU-only manifest check
# Historical GPU launch, only in an isolated authorized environment:
bash launch.sh --execute --budget-minutes 720
```

The original run also supplied --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4 for immutable backups; do not change its remote on resume. The normal GPU entry point performs exact token checks and up to four distinct forward/backward preflight cases before training; a preflight pass is not a guarantee all samples fit GPU memory.

3. Preserve the ordered CPU speed patch followed by GPU optimization patch; each apply.sh verifies predecessor hashes and requires a paused existing run. Do not apply to the archived package itself or flatten the chain. Original runner monitor command: bash launch.sh monitor --once. PAUSE is a cooperative request at a safe boundary; wait for worker exit before resume. Backups and budgets are cooperative, not hard billing limits.
4. Extract continuation packages to their original independent directories. Original E2–E3 entry point: cd ~/LabCV_Correction_Continuation && bash resume.sh. The runner acquires both locks, verifies original run lineage and exact input order, finishes E1 unchanged, and continues to 396. Original E3 full evaluation uses LabCV_Evaluate_Epoch3.py, verifies 396 checkpoint and continuation manifest, writes validation/full-overview-step-00396 without training.
5. E4: cd ~/LabCV_Correction_Epoch4 && bash resume.sh. E5: cd ~/LabCV_Correction_Epoch5 && bash resume.sh. Each requires its exact predecessor checkpoint/run lineage. Do not invoke the prior continuation runner concurrently or after installing a later one.

The precise command flags, remote, data hashes, source hashes, checkpoint hashes, profile and runtime choices remain in original READMEs, manifests and archived run-local source. Checkpoints every five updates and at screen boundaries, with pause/resume receipts. See [completed run record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/phases/correction_supervised/completed_epochs_1_5.md).

## 5. Final evaluation

Stage 2C consolidates [evaluation source](../src/evaluation/README.md). The frozen held-out runner and specialist package are extracted as exact files; development validation, native visual comparisons and A3 inspection preserve their original source-package identities. The canonical scorers remain in their hash-dependent training directories. New read-only CPU regression verified 608 unique archived model-case outputs, 1,028 stored case records (420 byte-identically reused natural cases), eight aggregate and 20 condition tables using tolerance 1e-12. All six specialist synthetic tests pass. [Verification and reproduction commands](../src/evaluation/README.md). No fresh model inference or real-data specialist rerun was conducted.

The original setup package has stage_test_assets.sh, launch.sh, final_test.py and frozen_config.json. Extract at a separate location with required original trainer and exact test assets. Use the existing rclone account only if authorized. stage_test_assets.sh copies only official test IDs and checks the specialist archive; remote availability is not asserted. Prepare with original metadata, train split, annotations, specialist cache, videos and trainer. Example interface (historical):

```bash
cd ~/LabCV_Final_Test_Setup
bash stage_test_assets.sh
bash launch.sh prepare
bash launch.sh evaluate --scope natural --model E5
bash launch.sh evaluate --scope all --model E5
```

Repeat for E0, M0 and E3 using their exact checkpoint paths as defined by frozen_config.json. The completed natural cases are reused byte-for-byte in expanded evaluation, not regenerated. No B0 model run on test; recovery/rejection relative to deterministic candidate assembly are internal scorer diagnostics. Frozen manifest hash 8d5414602b75bf0e6657de7f4c319a53ad0fdef32c0c166a6bab8a194736807e; runner and config hashes 904373d2b4bb9a5874b73fb2157bf6d40d00dfa9537519f0f68c3ce62bc7e5fb and 0e39145f550ecb640734601f460a97b2de4c9e0026a6d6cad567c591b8222ade. Retain separate natural and challenge results, original malformed outputs and the frozen inputs/references. Test data must not drive development or checkpoint selection.

Independent specialist CPU analysis, from its extracted original package:

```bash
python -m unittest -v test_analysis.py
python analyze.py \
  --metadata /path/annotations_verb.json \
  --train-split /path/train.split1.bundle.bin \
  --vocab /path/finebio_vocabulary_v1.json \
  --annotations /path/action_annotations_test \
  --specialists /path/specialists_test_v1.tar \
  --test-run /path/to/frozen/test/run \
  --out /path/new-specialist-analysis
```

The original notebook executed December 12; six synthetic tests passed when the source package was recovered. The original independent result export was recovered in Stage 3; its per-step complementarity counts were reconciled, but the separate input archive has not been recovered and real-data alignment was not rerun. Source and recorded aggregate results are available. See [held-out record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/evaluation/held_out_test_2026-12-12.md) and [specialist source](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/packages/LabCV_Specialist_Analysis.zip).

## 6. Demo and verification

Current working commands (from repository root, authorized private v5 archive required):

```bash
python3 demo/launch.py --view
python3 demo/launch.py --example P4_VALID_0010_02
python3 demo/launch.py --check
python3 demo/launch.py --test
```

The launcher prefers assets/archives/LabCV_demo_assets_private_v5_complete.zip; older v5 and v4 archives remain supported. Use --assets /absolute/path/to/LabCV_demo_assets_private_v5_complete.zip if the archive is elsewhere. Stage 5 passed all four local CPU notebook runs, all four HTML exports, 272 paired case checks and 12 aggregate values, v4 upgrade preservation and malformed archive rejection. Browser playback, Colab and GPU remain unverified; see [demo verification](../demo/TEST_STATUS.md). The launcher creates a local venv and stages assets; --current-env uses an existing compatible environment. The demo recomputes selected-case metrics and aggregate paired B0/E5 validation results (272 records), not all original correction scoring or held-out evaluation. The fourth example is E3 replay-only; GPU modes use E5. Fresh VLM mode requires exact finalized trainer and source video; fresh specialists + VLM additionally requires I3D features and the native specialist environment. See [demo instructions](../demo/README.md) and [GPU setup](../demo/GPU_SETUP.md). Colab bootstrapping and fresh GPU inference are implemented but not execution-verified on a clean runtime; selecting a GPU alone is insufficient.

Recovered artifact verification (December 14, archive manifest):
- E1 full package: 30/30 finalized data hashes, 24/24 original code hashes, 2/2 reference hashes; both speed patch hashes match original packages.
- E2–E3: 5/5 execution-pinned and 10/10 internal checksums; four applicable continuation CPU tests passed, exact first 3157 presentation schedule checked.
- E3 evaluator matches executed manifest; E4/E5 6/6 and 8/8 execution-pinned source files match snapshots.
- Final test runner/config and six frozen dataset hashes match; all 608 unique model-case records present; 420 natural cases byte-identically reused.
- Specialist source synthetic tests 6/6. Source Python compilation passed in prior archive verification. No new GPU training/inference or full specialist rerun.

For numerical provenance use [archived aggregate result summaries](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/results/LabCV_Final_Results_Summaries.zip), the exact full raw-result archives and [cross-phase record](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs/evaluation/results_summary.md). Stage 3 consolidated [machine-readable results](../results/README.md) and [source/hash manifest](../results/MANIFEST.json), preserving original metric objects and update logs, and labeled report-table transcriptions for earlier unrecovered outputs. The original specialist result ZIP was recovered from Drive and its source/manifest/cache hashes match; all three complementarity scopes reconcile against the original per-step CSVs. 159 displayed report-table cells match available original aggregates. No native inference or full real-data alignment was rerun. Use original metric objects rather than rounded table values where available. Archive manifests distinguish measured run results from retrospective diagnostics and missing dependencies.

## Final submission tree audit (December 14, 2026)

The superseded scripts, experiments and historical documentation are removed from the submission tree; the 420 removed historical files match their immutable archive copies by Git blob identity. Temporary migration guidance remains in Git history. All 188 manifest-indexed source entries across the training, evaluation and specialist manifests retain their expected blob identities and modes. No numerical result, model, scoring rule or training source was changed. The standalone specialist wrapper and configuration now use the retained `src/specialists/native` path as their default.

CPU checks rerun using the exact original local source packages: 22 base trainer, six optimization, four continuation and six specialist-analysis unit tests passed; one historical prefix test skipped because the step-100 archive was not supplied. The exact held-out verification utility independently rescored 1,028 stored records (608 unique, 420 byte-identical reused natural cases), matching eight aggregate and 20 condition tables within 1e-12. The downloaded private v5 demo archive (14,403,653 bytes) passed all 328 member checksum checks. All four example directories are present. Stage 5 previously passed four HTML exports and four full CPU notebook runs. The full demo and notebook were not re-executed after final deletion in this audit; direct authenticated Git checkout was unavailable in the test environment. No new GPU execution, browser playback, Colab execution or external sharing changes were performed.

## Optional additional fine-tuning

The portable [training notebook and CLI](../src/training/README.md) are a separate new-run workflow with configurable paths, verified original prepared inputs, checkpoint selection (E0/E3/E5/custom), a fresh optimizer and configurable update limit. They do not replace the original hash-pinned continuation chain or reproduce its optimizer trajectory. The CPU notebook path and original-data integration tests passed; GPU training and full original media identity remain unverified.

The inference notebook and CLI now use the same configurable data-root convention as the portable training notebook. E3/E5 or compatible custom adapters may be selected for fresh inference; historical outputs and results are kept separate. See [shared GPU setup](../demo/GPU_SETUP.md). The portable trainer supports warm-starting new runs, not exact optimizer-state resumption; the historical runners retain that capability with their complete checkpoint states. GPU execution has not been independently verified.
