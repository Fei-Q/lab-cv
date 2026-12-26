#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python}
cmd=${1:-help}; if (($#)); then shift; fi
case "$cmd" in
 prepare) exec "$PY" prepare.py "$@" ;;
 preflight|evaluate) exec "$PY" run.py "$cmd" "$@" ;;
 monitor) exec "$PY" monitor.py "$@" ;;
 report) exec "$PY" report.py "$@" ;;
 export) exec "$PY" export.py "$@" ;;
 test) exec "$PY" -m unittest discover -s tests -v "$@" ;;
 *) echo 'Commands: prepare, preflight, evaluate, monitor, report, export, test' ;;
esac
