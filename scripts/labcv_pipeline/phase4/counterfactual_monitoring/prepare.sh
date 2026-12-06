#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
OUT=${OUT:-$BASE/phase4/datasets/phase4-v1}
if [[ ! -x "$PY" ]]; then PY=python3; fi
stage=${1:-all}
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$stage" == monitor ]]; then exec "${MONITOR_PY:-python3}" monitor.py --out "$OUT" "$@"; fi
args=("$@"); out=$OUT
for ((i=0;i<${#args[@]};i++)); do
  case "${args[i]}" in --out) out=${args[i+1]};; --out=*) out=${args[i]#--out=};; esac
done
exec "$PY" -u launch_worker.py "$out" "$PY" -u prepare.py "$stage" --base "$BASE" --out "$OUT" "${args[@]}"
