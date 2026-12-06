#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
RUN=${RUN:-$BASE/phase4/runs/p4-v1}
export HF_HOME=${HF_HOME:-$BASE/hf_cache}
export TOKENIZERS_PARALLELISM=false
# Preserve the known successful Phase III tokenizer behavior: local_files_only=True in modeling.py.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
if [[ ${1:-} == monitor ]]; then
  shift
  exec "${MONITOR_PY:-python3}" monitor.py --out "$RUN" "$@"
fi
args=("$@")
out=$RUN; execute=0
for ((i=0;i<${#args[@]};i++)); do
  case "${args[i]}" in
    --out) out=${args[i+1]};;
    --out=*) out=${args[i]#--out=};;
    --execute) execute=1;;
  esac
done
# Keep dry run side-effect free. CLI --out overrides RUN.
if [[ $execute == 1 ]]; then
  exec "$PY" -u launch_worker.py "$out" "$PY" -u train.py --out "$RUN" "${args[@]}"
fi
exec "$PY" -u train.py --out "$RUN" "${args[@]}"
