# Lab-CV Phase 4 | Stage 1A: input preparation and frozen baseline

**Scope:** CPU-side preparation and matched validation baseline scripts, not a completed DualDETR model. Date: 2026-12-29.

## 1. Why this package stops here

The agreed Phase 4 research progression is:

| Step | Deliverable | Status |
|---|---|---|
| 1A | Verify I3D input and official partitions, freeze manifests, rerun released ActionFormer on all 30 validation recordings (D0). | Scripts prepared; synthetic CPU tests passed. Actual VM inputs and CUDA run not verified. |
| 1B | Standard DualDETR temporal detector with 244 complete action classes (D1). | Blocked: authors' repository returned HTTP 404 through GitHub connector and was inaccessible through web retrieval. No verified official code/checkpoint. |
| 2 | Shared-query manipulated object / verb / optional affected target (D2a); association-aware variant if justified (D2b). | Deferred until D1 implementation and baseline are established. |

No architecture substitution, training, new feature extraction, GitHub edits, or GPU allocation occurred. No actual restricted FineBio data are packaged. The next model decision is whether to use an obtainable official implementation, perform an explicitly labelled paper-based DualDETR reimplementation, or temporarily use TadTR as a reference/fallback. Ask Fei before choosing a replacement architecture. The source unavailability may be temporary or account-specific; a privately available author release could resolve it.

Research plan: [2026-12-28_LabCV_Phase4_Research_Plan.md](https://chatgpt.com/library?file_id=libfile_c4bcce11c5108191921a0d46cf2c1766&account_id=personal).

## 2. VM quick start (CPU audit only)

Unzip the package and enter its directory:

```bash
unzip LabCV_Phase4_Stage1_Prep.zip
cd LabCV_Phase4_Stage1_Prep
./stage1.sh discover --root /mnt/disks/labcv --root "$HOME"
```

This finds known input names without modifying files or contacting the network. Set these four absolute paths using the printed results (the values below are placeholders, not guesses about the VM):

```bash
REPO=/absolute/path/to/FineBio
FEATURES=/absolute/path/to/i3d_features_atomic_operation_detection_fpv
ANNOTATIONS=/absolute/path/to/annotation_all.json
CHECKPOINT=/absolute/path/to/actionformer.pth.tar
OUT=/mnt/disks/labcv/phase4-atomic/stage1a-v1

./stage1.sh prepare \
  --repo "$REPO" \
  --annotations "$ANNOTATIONS" \
  --features "$FEATURES" \
  --checkpoint "$CHECKPOINT" \
  --out "$OUT"
```

**Only run these commands first.** They use CPU and disk reads, not GPU. Check the final audit summary and share `$OUT/audit.json` in chat before launching a baseline. If any input path is missing, use the existing authorized files in Section 3. This stage fails closed on an incomplete train or validation split, malformed feature or mapping, inconsistent timebase, or mismatching checkpoint. It deliberately does not silently train on a subset. If the checkpoint is not available, omit `--checkpoint` to prepare inputs only; a run will remain blocked until a new plan includes the verified checkpoint.

The development scope is the 161 official training and 30 official validation trials, FPV only. The annotation JSON contains all partitions, but the code only counts test trial membership (35) and hashes the source file for provenance; it does not inspect test label values, load test features, export test records or evaluate the test set. Existing test results are historical context only. No new split or view is invented.

CPU environment: Python 3.9+ (tested locally with 3.12), NumPy; PyYAML is needed for the optional baseline. Use the VM's existing environment if compatible. For fresh setup follow the pinned FineBio installation instructions; avoid installing a new CUDA stack into the working environment without checking it.

## 3. Inputs and original sources

Reuse the same data as the previous project:

| Required | Identified location |
|---|---|
| Pinned FineBio source checkout | [aistairc/FineBio at cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3](https://github.com/aistairc/FineBio/tree/cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3) |
| Atomic FPV I3D arrays | [Existing authorized Drive folder](https://drive.google.com/drive/folders/1AtolcxANmL-ZEtxUnJoeV5V9YrH6W0Dt); original release archive name `finebio_i3d_features_atomic_operation_detection_fpv.zip`; folder commonly named `i3d_features_atomic_operation_detection_fpv` or `finebio_rgbflow_features`. |
| Atomic detection annotation | `atomic_operation_detection/actionformer2/data/annotations/annotation_all.json` in the authorized/pinned dataset layout; [existing action annotation folder](https://drive.google.com/drive/folders/1rJf5MrtL0EhW4arySWTql3kznO1BIV_z) for reference. Frame-level raw action annotations are not a substitute for this benchmark JSON. |
| Label maps and fusion matrix | Native checkout under `atomic_operation_detection/actionformer2/data/annotations/`: `atomic_operation_to_int.json`, `verb_to_int.json`, `object_to_int.json`, `fuse_matrix.npy`. |
| Released ActionFormer EMA checkpoint | [Previously recorded Drive file](https://drive.google.com/file/d/19Tzfb9EVP7MXZja-jcZlHs6dFtNzHQ0u/view), 540,945,256 bytes, SHA-256 `20498a7a50ca028439c8320af73d60525097e38d5ea1e3555b4df3a1ed397fb4`. |

The Drive locations are recorded project references, not a newly verified download. No network download is built in. Keep original assets and generated input/outputs in private VM storage; FineBio access requires authorization.

If the pinned source is absent and you choose to stage it, clone to a **new** checkout (do not reset the existing working tree):

```bash
git clone https://github.com/aistairc/FineBio.git /your/new/path/FineBio
git -C /your/new/path/FineBio checkout --detach cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3
```

Native ActionFormer environment came from the earlier LabCV temporal specialist setup, with PyTorch 1.12.1/CUDA 11.3 as upstream's tested environment and compiled `nms_1d_cpu`. Use the working native environment and verify `nvidia-smi` before any approved inference. Upstream installation is documented in [INSTALL.md](https://github.com/aistairc/FineBio/blob/cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3/atomic_operation_detection/actionformer2/INSTALL.md). No installation performed in this package.

## 4. What preparation actually produces

```
stage1a-v1/
  audit.json           # split coverage, issues, density and feature statistics
  plan.json            # exact inputs, upstream commit, science hashes, D0 definition
  train.json           # 161 recordings: feature pointers/hashes, per-recording FPS/duration, original event labels/hand
  validation.json      # 30 recordings; same schema
  vocabulary.json      # official IDs, 244 joint classes, 10 verbs, 35 manipulated, 36 affected
  runs/                # created only when user explicitly executes D0
```

No new feature files are copied and no raw video is used. The manifests contain both original class IDs and semantic components. Label meanings are native FineBio labels, not natural-language synonyms. The output representation for later stages can omit acting hand but retain hand in references. The affected role `none` (ID 35) is a real null-target label, not an unknown target or background. Annotations are preserved as distinct event rows with hand; benchmark evaluation removes exact duplicate class/start/end rows per head as in the native evaluator. No non-exact deduplication or annotation correction.

Per-recording tensors must be T × 2048, floating-point, finite. Time convention follows the pinned loader: feature index j corresponds to center frame 4j+8; segment feature-grid coordinates are seconds × FPS / 4 minus 2. Training manifests preserve **seconds**, not clipped or normalized grid targets. The preparation expects approximately ceil(round(duration×FPS)/4) entries, tolerating up to two positions for metadata rounding. This is an explicit audit heuristic; larger differences block the plan for investigation. The source and features are hashed; model code remains unchanged. Full file scans can take several minutes depending on disk I/O.

The density diagnostic uses training events only, measuring max concurrent exact-deduplicated events and approximate max events intersecting 16/32/64/128-second windows. It informs future query counts and token/window capacity. It does not choose a window, query count, or model hyperparameters.

## 5. Optional D0 baseline: execute ONLY after reviewing the plan

The baseline is the prior native ActionFormer EMA checkpoint (no training). The learned operation head, not probability-product fusion, is retained. Compare D1 and D2 on the same validation recordings using the same benchmark policy. The official published ActionFormer table is on the test set; do not compare test mAP numerically with validation mAP as if matched.

The pretrained checkpoint is expected to have been trained according to FineBio's original setup, but its train-only provenance is inherited from the release, not independently reconstructable from its weights. Validation is a development comparison, not a new held-out result.

After Fei approves execution separately, activate the previously working temporal environment:

```bash
nvidia-smi
./stage1.sh verify --out "$OUT"
PLAN=$(sha256sum "$OUT/plan.json" | awk '{print $1}')
./stage1.sh baseline --out "$OUT" --run d0 --approve-plan "$PLAN"
```

The baseline is an explicit GPU command. Do not execute it in the CPU audit step. It checks the checkpoint checksum again, uses strict EMA weight loading, validates the NMS extension and verifies each recording's feature checksum before inference. It feeds features and metadata only; reference labels are not supplied to the model. It saves all native predictions with score, class and interval, including degenerate intervals, to enable exact rescoring. The frozen native config uses soft-NMS, no pivot, cap 2,000 and score floor 0.001 as in the prior configuration; downstream learning must have its own documented confidence policy.

This runner uses the native model and inference functions directly, not a new ActionFormer implementation. Existing project source [temporal.py](https://github.com/Fei-Q/lab-cv/blob/phase-3/src/specialists/native/temporal.py) was consulted for the learned-operation EMA loading contract. No changes to checkout files or existing checkpoint. For additional full integrity checking (CPU, reads all prepared features again):

```bash
./stage1.sh verify --out "$OUT" --all-features
```

Monitor from another session:

```bash
watch -n 5 "./stage1.sh monitor --out '$OUT' --run d0"
```

Monitor includes phase, completed count, ETA during inference, worker PID, real last progress timestamp/age, refresh timestamp, stale/dead warnings and log path. Display-only monitor code is separate from immutable scientific code hashes. GPU lock prevents concurrent workers **from this package under the same VM user**; it does not detect unrelated training jobs. Check GPU availability before running. The runner deliberately refuses an existing run directory; if it fails, preserve the logs and use a new run ID after diagnosing the issue. It does not silently resume partial results.

## 6. Evaluation artifacts and comparability

The baseline produces per-recording raw files, complete predictions, native and common-score metrics, runtime/config receipts, GPU peak allocated/reserved memory, feature-load-plus-inference wall times and failure logs. Runtime excludes raw video extraction, startup and scoring. It includes hashing/loading the feature file, so it is not model-only latency. No training GPU hours or end-to-end latency benchmark is implied.

- Native mAP at 0.3/0.4/0.5/0.6/0.7 and average mAP, native recall@kx (pinned FineBio ANETdetection).
- Common scorer: per-class AP using one-to-one temporal instance matching, class-macro averaging over classes with ground truth, absent-category prediction counts, absolute matched start/end error at 0.5, and matched counts.
- Two metric panels: native marginal heads versus **components projected from the exact joint operation predictions**. A flat D1 joint classifier will use the latter projection for fair comparison. Keep marginal heads separate rather than presenting their easier metrics as a complete tuple.
- Exact-reference deduplication follows the pinned evaluator. Native reference coordinates use float32. Confidence ties, native sorting and numeric precision can cause small differences; compare `metric_crosscheck.json`. Only label native output as official when the actual upstream evaluator completed successfully. Common AP is not yet empirically cross-checked on real data.

Results are not present until inference/scoring runs. If the scorer fails after successful inference, preserve the raw data and see the log; the worker reports FAILED rather than claiming a successful experiment.

To export private outputs after completion or failure:

```bash
./stage1.sh export --out "$OUT" --run d0 \
  --archive "$HOME/LabCV_Phase4_Stage1A_D0_Results.zip"
```

This exports raw predictions, logs, plan and audit. It does not package the original features, checkpoint, or annotations. Optional `--include-reference` includes the private validation manifest if specifically needed for analysis. Do not publish either archive to a public repo.

## 7. Stage 1B / 2 gating and next decision

The inaccessible authors' repository prevents a verified standard DualDETR implementation. We intentionally do not generate a fake official config or assume a compatible checkpoint. Before proceeding:
- First review the real audit, naming, vocabulary, feature counts and maximum event density.
- Obtain official code/checkpoint from the authors, if possible. GitHub advertised in paper: [MCG-NJU/DualDETR](https://github.com/MCG-NJU/DualDETR).
- Otherwise choose explicitly: **paper-based DualDETR reimplementation** (recommended to preserve the model hypothesis, but label it as our implementation and validate on synthetic data plus a controlled FineBio pilot), or **TadTR** as the simpler available query-based reference (changes the original D1 hypothesis; do not label it DualDETR).
- D1 uses the same cached feature tensors; the first semantic head remains the complete action class. Learn candidate-window/count settings from the training audit, not validation or test coverage.
- Stage 2 adds factorized role heads attached to the same event query and retains aligned time regression. Model matching/loss design depends on the D1 implementation. Do not implement factorization before the baseline interfaces and matching are settled.

Paper: [Dual DETRs for Multi-Label Temporal Action Detection (CVPR 2024)](https://arxiv.org/abs/2404.00653). Related fallback: [TadTR](https://github.com/xlliu7/TadTR). Original input and evaluator sources: [FineBio Atomic Operation Detection](https://github.com/aistairc/FineBio/tree/cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3/atomic_operation_detection/actionformer2), [FineBio article](https://doi.org/10.1007/s11263-025-02523-2).

## 8. Local verification

```bash
python -m unittest discover -s tests -v
python -m py_compile *.py
bash -n stage1.sh
```

Five synthetic CPU tests passed during preparation, covering input orientation/finite/timebase checks, action role/null consistency, exact deduplication, split isolation, manifest hash guards, AP assignment and overlap density. The synthetic fixture uses no FineBio assets. No PyTorch runtime was available in the preparation environment; model imports, CUDA and native evaluator execution remain untested. Actual dataset schema assumptions were checked against the pinned data loader/config and historical specialist implementation, not against the user's VM files. No automatic GPU, repo or Drive operations.
