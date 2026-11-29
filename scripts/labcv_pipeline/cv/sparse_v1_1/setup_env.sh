#!/usr/bin/env bash
set -euo pipefail
# No GPU work, cloud resource creation or credential changes. Run on Linux x86_64.
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="$(realpath -m "${1:?Usage: bash setup_env.sh /absolute/workdir}")"
mkdir -p "$WORK"
command -v uv >/dev/null || { echo 'Install uv first (see README).'; exit 1; }
command -v g++ >/dev/null || { echo 'Install build-essential first.'; exit 1; }
export UV_CACHE_DIR="$WORK/uv-cache" MAX_JOBS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
FB=cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3
MM=44ebd17b145c2372c4b700bfb9cb20dbd28ab64a
checkout(){
  local url="$1" dst="$2" rev="$3"
  if [[ ! -d "$dst/.git" ]]; then
    git init -q "$dst"; git -C "$dst" remote add origin "$url"; git -C "$dst" fetch --depth=1 origin "$rev"; git -C "$dst" checkout --detach FETCH_HEAD
  fi
  [[ "$(git -C "$dst" rev-parse HEAD)" == "$rev" ]] || { echo "Incorrect commit: $dst"; exit 1; }
}
checkout https://github.com/aistairc/FineBio.git "$WORK/FineBio" "$FB"
checkout https://github.com/open-mmlab/mmdetection.git "$WORK/mmdetection" "$MM"
cp "$WORK/FineBio/object_detection/dino-4scale_r50_8xb2-12e_finebio.py" "$WORK/mmdetection/configs/dino/"
cp "$WORK/FineBio/object_detection/deformable-detr-refine-twostage_r50_16xb2-50e_finebio.py" "$WORK/mmdetection/configs/deformable_detr/"
uv python install 3.10
for e in temporal mmdet hand; do
  env="$WORK/env_$e"; py="$env/bin/python"
  if [[ ! -x "$py" ]]; then uv venv --python 3.10 "$env"; fi
  # Recheck pins and imports on every invocation; old ready markers are not sufficient.
  rm -f "$env/.labcv_ready"
  uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cu121 torch==2.1.0 torchvision==0.16.0
  uv pip install --python "$py" 'numpy==1.26.4' 'scipy==1.11.4' 'pillow==10.4.0' 'setuptools==69.5.1' 'packaging==24.1'
  if [[ "$e" == temporal ]]; then
    uv pip install --python "$py" 'pandas==2.1.4' 'PyYAML==6.0.2' 'torch-geometric==2.5.3' 'tensorboard==2.17.1' 'ninja==1.11.1.1' 'loguru==0.7.2' 'tqdm==4.66.5' 'matplotlib==3.8.4' 'seaborn==0.13.2' 'scikit-learn==1.5.2' 'joblib==1.4.2'
    (cd "$WORK/FineBio/atomic_operation_detection/actionformer2/libs/utils"; "$py" setup.py build_ext --inplace)
    (
      cd "$WORK/FineBio/atomic_operation_detection/actionformer2"
      PYTHONPATH="$PWD:$PWD/libs/utils" "$py" - <<'PY_IMPORTS'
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
print('ActionFormer imports and native CPU Soft-NMS passed.')
PY_IMPORTS
    )
  elif [[ "$e" == mmdet ]]; then
    uv pip install --python "$py" --no-deps https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/mmcv-2.1.0-cp310-cp310-manylinux1_x86_64.whl
    uv pip install --python "$py" 'mmengine==0.10.7' 'mmdet==3.3.0' 'pycocotools==2.0.8' 'opencv-python-headless==4.8.1.78' 'addict==2.4.0' 'yapf==0.40.2' 'termcolor==2.4.0' 'matplotlib==3.8.4'
    "$py" -c 'import torch,mmcv.ops,mmdet,mmengine; print(torch.__version__,mmcv.__version__)'
  else
    uv pip install --python "$py" 'pandas==2.1.4' 'pycocotools==2.0.8' 'opencv-python-headless==4.8.1.78' 'timm==0.9.16' 'submitit==1.5.1' 'cython==3.0.11' 'termcolor==2.4.0' 'addict==2.4.0' 'yapf==0.40.2' 'matplotlib==3.8.4' 'tqdm==4.66.5' 'requests==2.32.3'
    "$py" -c 'import torch,torchvision,timm,cv2,scipy,pycocotools'
  fi
  uv pip freeze --python "$py" > "$env/packages.txt"
  touch "$env/.labcv_ready"
done
printf 'Environment setup complete; no model inference executed.\n'
