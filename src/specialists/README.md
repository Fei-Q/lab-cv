# Temporal specialists and evidence construction

This directory contains the two frozen temporal models used as upstream hypothesis generators in the final system. The native inference code is from the verified original LabCV specialist package; the released FineBio model architectures, compiled extension, pretrained weights and I3D features are external. No spatial detection/tracking model is required by the final reconstruction pipeline.

| Component | Purpose |
| --- | --- |
| native/temporal.py | Exact original MS-TCN++ and ActionFormer model loading, inference and native prediction export |
| native/common.py | Original receipt, feature and checkpoint validation, with the existing demo-only external-manifest packaging change |
| native/test_local.py | Original six CPU contract tests |
| requirements-temporal.txt | Original temporal-environment non-Torch top-level dependency pins |
| test_evidence.py | Four new synthetic CPU integration tests against the original final evidence builder |
| SOURCE_MANIFEST.json | Original archive identity, retained source hashes, external resources and verification |

The exact original training-split package (including original unmodified common.py, full run fingerprint and all asset inventories) remains available in the [authorized ZIP](https://drive.google.com/file/d/1kdg8NiXAaEXNJOldOjexixYtu9GUyE36/view) and [archive branch](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/cv/sparse_v1_1). SHA-256: 7fe3dcd0b14789269fc048ae17923ff264e900b865c1f9ffc32d051124b59d7e. All 13 original file Git identities agree with the archived inventory. The canonical common.py uses LABCV_SPECIALIST_MANIFEST to locate the external manifest; only that line differs from the original. Its altered source fingerprint must not be used to resume original batch outputs. Historical spatial setup, full inventories and monitoring are not duplicated here.

## Model input and output

MS-TCN++ uses per-native-frame 2048-dimensional float32 I3D features, 33 step classes (32 procedures plus background), native 30000/1001 FPS, final refinement-stage predictions and consecutive equal-label runs to produce segments. Exports retain framewise scores, labels, background-inclusive and step-only segments. ActionFormer uses 2048-dimensional float32 I3D features with width 16 and stride 4, shape (ceil(native frames/4), 2048), released EMA checkpoint, learned fused operation head, native 10/35/36/244 verb/manipulated/affected/operation class dimensions, Soft-NMS and original test configuration. It emits all four heads, confidence, intervals and boundary-validity flags. The internal annotation-free metadata subset is named train by the native loader, not the actual recording split; the demo wrapper verifies the true validation split separately. Native scores are not calibrated probabilities. Precomputed I3D extraction is not implemented here.

The canonical final evidence transformation remains alongside the hash-pinned trainer:
- [build_evidence.py](../training/correction_supervised/base/build_evidence.py): normalize native step exports and select valid fused ActionFormer operation rows with confidence >= .2; use the exact 244-class verb/manipulated/affected crosswalk.
- [core.py](../training/correction_supervised/base/core.py): candidate-only temporal grouping, eight-bin round-robin cap of 96 local atomic candidates, recording-wide procedural hypotheses, local overlaps and unassigned actions; preserve temporal occurrences and exclude audit/source fields from model-facing evidence.
- [vocabulary](../training/correction_supervised/base/reference/finebio_vocabulary_v1.json) and [protocols](../training/correction_supervised/base/reference/protocols.json): exact original reference files.

Do not duplicate or rewrite these functions under specialists/. They are hash-pinned by the original trainer and final held-out evaluator. Earlier Phase III, E0 and development versions remain with their own original packages. Evaluation-only [independent specialist analysis](../evaluation/specialists/README.md) is separate from inference and evidence integration.

## Native environment (historical compatibility, not newly installed)

FineBio checkout must be at cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3. Original environment: Linux x86_64, Python 3.10, torch 2.1.0+cu121, torchvision 0.16.0+cu121. The following are explicit setup commands for an isolated authorized environment, extracted from the original temporal branch of setup_env.sh. Do not execute on the original run environment or assume older CUDA wheels support a newer Blackwell GPU. No new setup or GPU execution was performed in Stage 2D.

```bash
git clone https://github.com/aistairc/FineBio.git /path/to/FineBio
git -C /path/to/FineBio checkout --detach cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3
python3.10 -m venv /path/to/env_temporal
PY=/path/to/env_temporal/bin/python
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.1.0 torchvision==0.16.0
"$PY" -m pip install -r src/specialists/requirements-temporal.txt
(cd /path/to/FineBio/atomic_operation_detection/actionformer2/libs/utils && MAX_JOBS=1 "$PY" setup.py build_ext --inplace)
(cd /path/to/FineBio/atomic_operation_detection/actionformer2 && PYTHONPATH="$PWD:$PWD/libs/utils" "$PY" - <<'PYCODE'
import torch
import torch_geometric
from libs.core import load_config
from libs.datasets import make_dataset
from libs.modeling import make_meta_arch
from libs.utils.inference import inference_multi_prediction_each
from nms_1d_cpu import softnms
segments = torch.tensor([[0., 1.], [.1, 1.1], [2., 3.]])
scores = torch.tensor([.9, .8, .7])
indices = softnms(segments, scores, torch.empty((3, 3)), .1, .4, .001, 2)
assert indices.ndim == 1 and len(indices) > 0
PYCODE
)
```

The original source inventory, feature layout, checkpoint sizes/digests and authorized locations are in [Data access](../../docs/DATA_ACCESS.md) and SOURCE_MANIFEST.json. The source and model weights are not bundled with the code. Use original compatible environment where possible.

## Inference entry points

For a fresh validation recording use the existing [demo/run_specialists.py](../../demo/run_specialists.py) adapter with an explicit path to the consolidated native runner. The historical batch CLI assumes the training split and writes training-split receipts; it is not a general test/validation CLI. The following example is a GPU invocation requiring authorization, the original inventory, compatible runtime and weights. It is not a smoke test.

```bash
/path/to/env_temporal/bin/python demo/run_specialists.py \
  --runner src/specialists/native \
  --manifest /path/to/original/input_manifest.json \
  --finebio-repo /path/to/FineBio \
  --data /path/to/FineBio_data \
  --inventory /path/to/trainer/data/recording_inventory.json \
  --recording P05_04_02 --out /path/to/new-output-directory
```

The integrated demo now defaults to this canonical native source; the byte-identical bundled copies have been removed. For reproducing the historical training-split batch run, use the complete original ZIP and original environment/run provenance rather than the manifest-location adaptation, which changes the run fingerprint. For the final held-out experiment, use the frozen specialists_test_v1.tar cache ([authorized Drive](https://drive.google.com/file/d/15SRWcgJdQoCIvEBo7VL6qMsg5iGXbYaA/view)), verified by the original final-test runner. The distinct driver/receipts for generating that complete test cache have not been independently recovered; this source consolidation does not claim to regenerate it byte-for-byte. No new specialist training or raw-video I3D extraction.

## CPU verification

All six original tests passed both with the original package and the demo-compatible common.py using an external manifest. To repeat the original tests, extract the verified external ZIP into an isolated temporary directory, copy native/common.py, native/temporal.py and native/test_local.py over the corresponding files, preserve original asset-list files and set LABCV_SPECIALIST_MANIFEST to the absolute original manifest path. Run python -m unittest -v test_local there. This checks the official training manifest, feature shape, checkout changes, receipt integrity and mocked native exports, not actual model inference.

```bash
python src/specialists/test_evidence.py
```

All four new evidence tests passed against the original final trainer. Available partial demo feature arrays were verified by the native feature loader: P32_06_01 atomic (2355,2048), P05_04_02 atomic (2083,2048), P05_04_02 step (8331,2048), all float32 and finite, matching recorded frame counts. These are feature integrity checks, not evidence of correct recognition. No CUDA, released model weights, native extension install or fresh inference was tested during cleanup. Results and data remain external; old source paths remain temporarily until the final dependency audit.
