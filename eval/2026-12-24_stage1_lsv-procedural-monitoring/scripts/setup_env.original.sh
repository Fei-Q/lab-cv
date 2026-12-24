#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:?Usage: bash setup_env.sh /absolute/persistent/root [cpu|qwen|qwen3|cambrian|all]}"
MODE="${2:-all}"
PYTHON="${PYTHON:-python3.10}"
mkdir -p "$ROOT"; ROOT="$(cd "$ROOT" && pwd)"
export PIP_CACHE_DIR="$ROOT/pip-cache"
makeenv() { "$PYTHON" -m venv "$ROOT/envs/$1"; "$ROOT/envs/$1/bin/python" -m pip install --upgrade pip setuptools wheel; }
if [[ "$MODE" == cpu || "$MODE" == all ]]; then
 makeenv cpu
 "$ROOT/envs/cpu/bin/pip" install "huggingface_hub==0.34.4" "pyarrow==19.0.1" "matplotlib==3.10.3" "numpy==1.26.4"
fi
if [[ "$MODE" == qwen || "$MODE" == all ]]; then
 makeenv qwen
 if [[ "${GPU_ARCH:-ampere}" == blackwell ]]; then
  "$ROOT/envs/qwen/bin/pip" install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
 else
  "$ROOT/envs/qwen/bin/pip" install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
 fi
 "$ROOT/envs/qwen/bin/pip" install "transformers==4.51.3" "peft==0.15.2" "accelerate==1.6.0" "qwen-vl-utils[decord]==0.0.11" "pyarrow==19.0.1" "numpy==1.26.4" "huggingface_hub==0.34.4"
 # Default SDPA avoids external kernel compilation. Optional flash-attn install after preflight.
fi
if [[ "$MODE" == qwen3 || "$MODE" == all ]]; then
 makeenv qwen3
 "$ROOT/envs/qwen3/bin/pip" install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
 "$ROOT/envs/qwen3/bin/pip" install "transformers==4.57.3" "peft==0.18.0" "accelerate==1.11.0" "qwen-vl-utils[decord]==0.0.14" "pyarrow==19.0.1" "numpy==1.26.4" "huggingface_hub==0.34.4"
fi
if [[ "$MODE" == cambrian || "$MODE" == all ]]; then
 makeenv cambrian
 PIN="$( "$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["cambrian_code"])' "$HERE/config.json" )"
 mkdir -p "$ROOT/vendor"
 if [[ ! -d "$ROOT/vendor/Cambrian-S/.git" ]]; then git clone https://github.com/cambrian-mllm/cambrian-s.git "$ROOT/vendor/Cambrian-S"; fi
 git -C "$ROOT/vendor/Cambrian-S" fetch origin "$PIN"
 git -C "$ROOT/vendor/Cambrian-S" checkout --detach "$PIN"
 "$ROOT/envs/cambrian/bin/pip" install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
 "$ROOT/envs/cambrian/bin/pip" install "diffusers==0.30.3" "open_clip_torch==2.24.0" "opencv-python==4.10.0.84" -e "$ROOT/vendor/Cambrian-S"
 "$ROOT/envs/cambrian/bin/pip" install "pyarrow==19.0.1"
 # Fail visibly on incompatible dependency choices; no unrecorded fallback.
fi
for e in cpu qwen qwen3 cambrian; do
 if [[ -x "$ROOT/envs/$e/bin/python" ]]; then "$ROOT/envs/$e/bin/python" -m pip freeze > "$ROOT/envs/$e.freeze.txt"; fi
done
