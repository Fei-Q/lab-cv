#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
DATASET=${DATASET:-$BASE/execution/inputs-v1}
RUN=${RUN:-$BASE/execution/run-v1}
REMOTE=${REMOTE-columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/execution}
export HF_HOME=${HF_HOME:-$BASE/hf_cache}
export TOKENIZERS_PARALLELISM=false
# Prior successful Qwen loading requires local_files_only, without strict HF offline flags.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
cmd=${1:-preflight}; shift || true
args=(--dataset "$DATASET" --out "$RUN" --remote "$REMOTE")
case "$cmd" in
  preflight) "$PY" train.py "${args[@]}" "$@";;
  train) "$PY" -u train.py "${args[@]}" --execute "$@";;
  resume) "$PY" -u train.py "${args[@]}" --execute --resume "$@";;
  second-epoch) "$PY" -u train.py "${args[@]}" --execute --resume --second-epoch "$@";;
  eval) "$PY" -u train.py --dataset "$DATASET" --out "${EVAL_RUN:-$BASE/execution/eval-v1}" --execute --eval-only "$@";;
  monitor) "$PY" monitor.py --out "$RUN" "$@";;
  pause) mkdir -p "$RUN"; touch "$RUN/PAUSE"; echo "Pause requested; stops at an update boundary or during validation.";;
  *) echo 'Usage: launch.sh preflight|train|resume|second-epoch|eval|monitor|pause'; exit 2;;
esac
