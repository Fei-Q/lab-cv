#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
export BASE HF_HOME=${HF_HOME:-$BASE/hf_cache}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
# Lock protects this package's evaluation from concurrent invocation. Do not run during training.
exec 9>"$BASE/phase4/.final-test-eval.lock"
flock -n 9 || { echo 'Another final-test process holds the lock' >&2; exit 1; }
exec "$PY" -u final_test.py "$@"
