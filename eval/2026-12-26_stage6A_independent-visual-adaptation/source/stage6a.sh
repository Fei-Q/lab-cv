#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmd="${1:-help}"; if [[ $# -gt 0 ]]; then shift; fi
CPU="${CPU_PYTHON:-python3}"
GPU_PY="${PYTHON:-/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python}"
RUN=/mnt/disks/labcv/lsv-stage6a-v1
args=()
gpu=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) RUN="$2"; shift 2;;
    --gpu) gpu="$2"; shift 2;;
    *) args+=("$1"); shift;;
  esac
done
case "$cmd" in
  audit) exec "$CPU" audit.py --run "$RUN" "${args[@]}";;
  select|review|finalize) exec "$CPU" prepare.py "$cmd" --run "$RUN" "${args[@]}";;
  preflight|train|evaluate)
    [[ -x "$GPU_PY" ]] || { echo "Missing GPU Python $GPU_PY; set PYTHON to working Qwen env."; exit 1; }
    mkdir -p "$RUN/logs"
    log="$RUN/logs/$(date +%Y%m%d-%H%M%S)-$cmd.log"
    echo "Live log: $log"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$GPU_PY" gpu.py "$cmd" --run "$RUN" "${args[@]}" 2>&1 | tee "$log";;
  monitor)
    exec "$CPU" monitor.py --run "$RUN" "${args[@]}";;
  report) exec "$CPU" report.py --run "$RUN" "${args[@]}";;
  export) exec "$CPU" export.py --run "$RUN" "${args[@]}";;
  test) exec "$CPU" -m unittest discover -s tests -v;;
  *) echo "Commands: audit, select, review, finalize, preflight, train, evaluate, monitor, report, export, test. Read README.md.";;
esac
