#!/usr/bin/env bash
# Post-run reproduction installer; see README.md one directory above.
# On Blackwell, do not reinstall into a live environment.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:?Usage: bash setup_env.sh /absolute/root [cpu|qwen|qwen3|cambrian|all]}"
MODE="${2:-all}"
PYTHON="${PYTHON:-python3.10}"
[[ "$MODE" =~ ^(cpu|qwen|qwen3|cambrian|all)$ ]] || { echo "Unknown mode: $MODE" >&2; exit 2; }
mkdir -p "$ROOT"; ROOT="$(cd "$ROOT" && pwd)"
export PIP_CACHE_DIR="$ROOT/pip-cache"
makeenv() {
  local e="$1"
  [[ ! -e "$ROOT/envs/$e" ]] || { echo "Environment exists: $ROOT/envs/$e. Reuse verified env or choose fresh ROOT." >&2; exit 1; }
  "$PYTHON" -m venv "$ROOT/envs/$e"
  "$ROOT/envs/$e/bin/python" -m pip install --upgrade pip setuptools wheel
}
freeze_install() {
  local e="$1" lock="$HERE/envs/$1.freeze.txt" py="$ROOT/envs/$1/bin/python" tmp
  tmp="$(mktemp)"
  # Install actual Blackwell wheel builds and the observed package versions.
  # The optional editable Cambrian source is installed separately at its pinned commit.
  grep -vE '^(-e |torch==|torchvision==)' "$lock" > "$tmp"
  if [[ "$e" != cpu ]]; then
    "$py" -m pip install --no-deps torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
  fi
  "$py" -m pip install --no-deps -r "$tmp"
  rm "$tmp"
}
if [[ "$MODE" == cpu || "$MODE" == all ]]; then
  makeenv cpu
  freeze_install cpu
fi
if [[ "$MODE" == qwen || "$MODE" == all ]]; then
  makeenv qwen
  freeze_install qwen
fi
if [[ "$MODE" == qwen3 || "$MODE" == all ]]; then
  makeenv qwen3
  "$ROOT/envs/qwen3/bin/python" -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
  "$ROOT/envs/qwen3/bin/python" -m pip install -r "$HERE/envs/qwen3.observed.txt"
fi
if [[ "$MODE" == cambrian || "$MODE" == all ]]; then
  makeenv cambrian
  freeze_install cambrian
  PIN="$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["cambrian_code"])' "$HERE/config.json")"
  mkdir -p "$ROOT/vendor"
  REPO="$ROOT/vendor/Cambrian-S"
  if [[ ! -d "$REPO/.git" ]]; then git clone https://github.com/cambrian-mllm/cambrian-s.git "$REPO"; fi
  git -C "$REPO" fetch origin "$PIN"
  git -C "$REPO" checkout --detach "$PIN"
  [[ "$(git -C "$REPO" rev-parse HEAD)" == "$PIN" ]]
  # Upstream metadata pins old PEFT and torchtext; these conflict with working Diffusers/Blackwell.
  "$ROOT/envs/cambrian/bin/python" -m pip install --no-deps -e "$REPO"
  "$ROOT/envs/cambrian/bin/python" - <<'PY'
import torch,transformers,peft,diffusers,accelerate
from cambrian.model.builder import load_pretrained_model
from peft.tuners.tuners_utils import BaseTunerLayer
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
assert torch.__version__=='2.8.0+cu128'
assert transformers.__version__=='4.37.0'
assert peft.__version__=='0.12.0' and diffusers.__version__=='0.30.3'
assert accelerate.__version__=='0.23.0'
print('Cambrian dependencies imported successfully')
PY
fi
for e in cpu qwen qwen3 cambrian; do
  if [[ -x "$ROOT/envs/$e/bin/python" ]]; then "$ROOT/envs/$e/bin/python" -m pip freeze > "$ROOT/envs/$e.freeze.txt"; fi
done
