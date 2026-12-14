# LabCV: final test specialist analysis (CPU)

Purpose: evaluate **MS-TCN++ and ActionFormer directly against their native annotation types**, without generating B0 execution logs, and quantify complementary evidence. This analysis does not run models, edit the frozen test manifest, change checkpoint selection, or touch training files. It needs no videos, GPU, model weights or VLM results. Run after `LabCV_Final_Test_Setup` preparation has completed successfully. It is a separate final-test diagnostic, not a means of tuning the test pipeline.

## 1. Stage the inputs

On the existing VM, export the small inputs bundle after test preparation. This is read-only with respect to the completed experiment. Run:

```bash
BASE=/mnt/disks/labcv
RUN=$BASE/phase4/final-test-v1
tar -czf ~/LabCV_Specialist_Inputs.tar.gz \
  -C "$BASE/source" annotations_verb.json train.split1.bundle.bin action_annotations_test \
  -C "$HOME/LabCV_Correction_Training_Run/reference" finebio_vocabulary_v1.json \
  -C "$RUN" frozen_manifest.json inputs.json references_evaluator_only.json inventory.json coverage.json
ls -lh ~/LabCV_Specialist_Inputs.tar.gz
```

Download through browser SSH, or use your existing rclone remote to copy it to a private Drive folder. The separate existing `specialists_test_v1.tar` is approximately 297 MB and is already stored under `lab-cv/FineBio_data/results/full_cv_v1/` on Columbia Drive ([file](https://drive.google.com/file/d/15SRWcgJdQoCIvEBo7VL6qMsg5iGXbYaA/view)). Do not download all video recordings. If the archive was moved, use its actual location or copy it from the VM at `$BASE/source/specialists_test_v1.tar`. SHA-256 must be `50424cfcd84b45e1b8a87954550017235ec67b92627a52e000dba460604c2b88`.

## 2. Colab

Upload `specialist_analysis.ipynb` to Colab. Put this ZIP and the inputs archive in My Drive (default `lab-cv/`), then adjust the three paths in the notebook's configuration cell to your actual Drive layout. Use a CPU runtime. The notebook extracts the script and small input bundle locally, runs the analysis, displays tables/plots and archives results to Drive. Nothing is uploaded to GitHub automatically. If Colab mounts a different Drive account, copy the assets to that account or change the paths.

Alternatively, run `analyze.py` directly in any Python environment with NumPy and SciPy installed:

```bash
python analyze.py \
  --metadata /path/annotations_verb.json \
  --train-split /path/train.split1.bundle.bin \
  --vocab /path/finebio_vocabulary_v1.json \
  --annotations /path/action_annotations_test \
  --specialists /path/specialists_test_v1.tar \
  --test-run /path/to/extracted/inputs \
  --out /path/new-specialist-analysis
```

`--test-run` requires the five frozen files in the small input bundle; it does not require the VLM results. On the VM you can point it directly to `$RUN`, and use source paths above. Output must be new and outside the frozen evaluation directory. If a check fails, resolve the actual missing/mismatched file; never bypass the checksum or silently drop recordings.

## 3. Analysis design

| Scope | Reference units | Prediction source |
|---|---|---|
| `full_recordings` | All native intervals in the official 35 held-out recordings | Original MS segments and all valid archived fused ActionFormer candidates |
| `raw_windows` | Clipped annotations in the exact 105 frozen natural windows | Same native predictions clipped to the windows |
| `visible_windows` | Same 105 natural windows | Exact local candidate lists from the immutable VLM inputs (including the 0.2 AF floor and 96 cap) |

The first two scopes use unmodified source recordings and no synthesized corruption. The third isolates the information actually supplied to Qwen. Challenge conditions are excluded because their evidence is intentionally altered; they are not native specialist accuracy. No reference is injected into model inputs.

**MS-TCN++:** one-to-one same-label occurrence matching, maximum cardinality then maximum total IoU. Report micro precision/recall/F1 at .10/.25/.30/.50/.70/.75, excluding background; intervals clipped to each case, as in the window scorer. Sequence edit similarity uses chronologically sorted non-background occurrences without collapsing adjacent same-class annotation instances. Time-weighted agreement assesses explicitly labeled, unambiguous time only, including annotated background; missing/ambiguous predictions count as incorrect and unannotated/ambiguous reference time is reported separately. This continuous-time diagnostic is not official frame accuracy, and omitted from visible scope because its model-facing candidates omit background. These occurrence scores are not necessarily the official segmentation benchmark's frame-grid/run-collapsing convention.

**ActionFormer:** use the native `atomic_operation` fused head with the pinned FineBio vocabulary crosswalk and raw confidence. Confidence-ranked interpolated AP for fused verb + manipulated + affected tuple, per class with references, averaged across tIoU .3/.4/.5/.6/.7, on full recordings only. Predictions of classes with zero reference support are counted separately; AP averages classes with references. AP uses continuous precision-envelope integration, NOT claimed to reproduce the official FineBio evaluator (which may use another integration/grid policy). AP uses all valid archived scores, no new filtering; native archive itself may already reflect upstream NMS/score limits. Fixed-operating-point occurrence P/R/F1 at .3/.5/.7 uses score >=.2 for raw scopes and exactly the model-visible candidates in visible scope. Separately project fused predictions onto verb, manipulated object, and affected object (with and without `none`). These are component-level diagnostics of the fused head, not separately trained native heads. Hand laterality is unavailable in ActionFormer and ignored; overlapping reference actions are retained. Partial projected matches may correspond to different events than full tuple matches. Object roles are temporal event labels, not bounding-box detection. All invalid/other-head/out-of-bounds records are counted, with malformed/unknown schema failing explicitly.

**Complementarity:** match each specialist separately against its own references at tIoU .5 (AF fixed point .2, or exact visible set). Associate a reference atomic occurrence to the reference step with unique maximal positive temporal overlap; ties and no-overlap cases are reported separately, no predicted step boundaries enter this association. For MS-matched and MS-missed reference steps report number with atomic annotations, any/all atomic matches, and fraction of constituent atoms matched. This measures complementary *annotated evidence availability*, not procedural recovery by AF, causal contribution to Qwen or proof of semantic truth. This is a declared reference association heuristic, not necessarily functional membership. The outputs include individual alignments and a per-step complementarity table; no automatic visual verification. Unmatched does not mean false or hallucinated, and annotated does not mean visually observable.

Primary comparison to VLM step scores uses `raw_windows` or `visible_windows` at tIoU .5 on the exact matched test windows; the full-recording native results answer a different question. Never compare ActionFormer AP directly to VLM description token F1. No claims of official benchmark reproduction or full-recording VLM inference. The historical B0 assembly can remain in the validation analysis, but is not generated here.

## 4. Outputs

- `metrics.json`: all three scopes, thresholds, component F1, coverage and complementarity, native AP diagnostic.
- `atomic_ap_by_class.csv`: confidence-ranked AP and counts per fused class and threshold.
- `*_cases.csv`: per-recording/window counts.
- `*_alignments.csv`: matched and unmatched specialist/reference occurrences, labels, times, confidence and tIoU at .5 (atomic at fixed operating point).
- `*_complementarity.csv`: per-reference-step specialist coverage.
- `provenance.json`: exact metadata/vocab/annotation/archive/test-manifest hashes, raw archive member hashes and excluded-row counts.

Six synthetic unit tests cover matching, AP, temporal clipping, background/unknown time, archive loading and complementary evidence. Run `python -m unittest -v test_analysis.py`. Real archive bytes and frozen test inputs were not available during script development, so real-data parsing and evaluation remain to be verified. Do not report results before execution. Preserve raw archives and test artifacts unchanged.
