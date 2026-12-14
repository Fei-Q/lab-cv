# Evaluation

Original evaluation source and a read-only regression utility for the final course submission. Scoring algorithms, prompt schemas and original frozen configuration are unchanged. For methods, see [Methods](../../docs/METHODS.md); for assets and exact lineage, see [Data access](../../docs/DATA_ACCESS.md) and [Reproducibility](../../docs/REPRODUCIBILITY.md).

| Path | Purpose |
| --- | --- |
| [reconstruction/held_out](reconstruction/held_out/README.md) | Exact December 12 final-test runner, config, staging and launch scripts; added read-only archive regression |
| [reconstruction/development/full_validation](reconstruction/development/full_validation/README.md) | Matched Phase IV development validation, 136 records |
| [reconstruction/development/visual_experiment1](reconstruction/development/visual_experiment1/README.md) | Native-video FPS/resolution comparisons, 50-case panel (49 for matched V3) |
| [reconstruction/development/a3_inspection](reconstruction/development/a3_inspection/README.md) | 52-case evaluator-guided inspection and target-specific diagnostic |
| [specialists](specialists/README.md) | Independent MS-TCN++ and ActionFormer occurrence, AP and evidence-complementarity analysis |

The original correction-supervised scorer remains in [training/correction_supervised/base/correction_eval.py](../training/correction_supervised/base/correction_eval.py) and uses [evaluate.py](../training/correction_supervised/base/evaluate.py) for steps. The Phase III and E0 scorers remain with their own training packages ([Phase III](../training/initial_model/phase3/evaluate.py), [Phase IV](../training/initial_model/phase4/evaluate.py)). The E3 full overview runner and later checkpoint evaluation remain with their hash-dependent training packages. Do not replace any with the lightweight demo scorer or merge incompatible schema versions.

The three historical development directories preserve byte-identical standalone package layouts and historical documentation, because their local imports, launchers and archived source checks depend on those layouts. Shared files reuse Git blobs. Frozen per-case input plans, archived responses, reference annotations, media and weights remain external. The original developer test logs describe package-time verification, not a new GPU execution. All 68 development package file identities match the existing archived inventory; exact execution-source verification of every development package and its original inputs has not been repeated in this cleanup.

## Verify completed final test without a GPU

The exact original final test package has six files, including its SHA256SUMS. The original runner and config match the completed test manifest. The two new files verify_archive.py and VERIFICATION.json are explicitly separate from the frozen runner. Extract the authorized LabCV_Final_Test_Results.tar.gz locally; no download or sharing of restricted test records is implied. With NumPy and SciPy, run from the repository root:

```bash
python src/evaluation/reconstruction/held_out/verify_archive.py \
  --trainer src/training/correction_supervised/base \
  --archive /path/to/extracted/final-test-results
```

The regression verifies the exact frozen manifest, six dataset hashes, 15 pinned trainer source/reference hashes, case coverage and model/adapter metadata. It invokes the original CPU scorer on archived raw responses and reference records, not Qwen generation. Checks include all reconstruction and explicit correction fields, aggregate and by-condition metrics, with numerical tolerance 1e-12 and normalization of serialized list/tuple representations. It checks that reused natural outputs are byte-identical.

Results on December 14: all 608 unique model-case outputs (4 x 152), all 1,028 stored case records including 420 reused natural cases, eight aggregate tables and 20 condition-specific tables matched. All 15 pinned trainer files match the recovered complete trainer. The same base source has already been migrated with byte-exact identities. See [verification](reconstruction/held_out/VERIFICATION.json) and [package manifest](PACKAGE_MANIFEST.json).

## Independent specialist CPU tests

```bash
(cd src/evaluation/specialists && python -m unittest -v test_analysis)
```

All six synthetic unit tests passed in Stage 2C. They exercise temporal matching, clipping, AP, archive reading, background/unannotated regions and complementarity. The original notebook is retained unchanged, including its expectation of the original source ZIP; that ZIP remains in the archive branch. The full real-data specialist analysis was not rerun because it requires the external native specialist archive and annotations. The existing published results remain unchanged.

## Scope and provenance

Primary held-out results use 105 natural windows, all 35 official test recordings; the 47 additional challenge records are secondary correlated diagnostics. No test model selection, altered annotation, new GPU inference or training was conducted. Do not infer causal use of atomic evidence from complementarity. See [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) and [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json). Stage 3 consolidated [existing numerical results](../../results/README.md). The recovered independent specialist export's per-step complementarity counts match the aggregate metrics; no fresh native inference or alignment was conducted. Legacy source paths temporarily remain until the final dependency audit.
