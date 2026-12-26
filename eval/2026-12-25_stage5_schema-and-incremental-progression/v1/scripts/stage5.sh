#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
cmd=${1:-help}; if (($#)); then shift; fi
case "$cmd" in
 cpu-audit) exec "$PY" cpu_audit.py "$@" ;;
 prepare) exec "$PY" prepare.py "$@" ;;
 preflight|evaluate) exec "$PY" run.py "$cmd" "$@" ;;
 monitor) exec "$PY" monitor.py "$@" ;;
 report|score-review) exec "$PY" report.py "$cmd" "$@" ;;
 export) exec "$PY" export.py "$@" ;;
 test) exec "$PY" -m unittest discover -s tests -v "$@" ;;
 *) printf 'Commands: cpu-audit, prepare, preflight, evaluate, monitor, report, score-review, export, test\n' ;;
esac
