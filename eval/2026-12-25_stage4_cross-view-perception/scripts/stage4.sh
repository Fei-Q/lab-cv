#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
ROOT="${STAGE1_ROOT:-/mnt/disks/labcv/lsv-stage1-v2}"
RUN="${STAGE4_RUN:-/mnt/disks/labcv/lsv-stage4-v1}"
TPV="${STAGE4_TPV:-/mnt/disks/labcv/finebio-tpv}"
FPV="${STAGE4_FPV:-/mnt/disks/labcv/lsv-stage2-v1/panel/media}"
CPU="${STAGE4_CPU:-$ROOT/envs/cpu/bin/python}"
[[ -x "$CPU" ]] || CPU=python3
cmd="${1:-help}"; if [[ $# -gt 0 ]]; then shift; fi
case "$cmd" in
  extract) exec "$CPU" extract.py --root "$TPV" "$@" ;;
  inventory) exec "$CPU" inventory.py --tpv "$TPV" --run "$RUN" "$@" ;;
  audit|prepare) exec "$CPU" prepare_views.py "$cmd" --tpv "$TPV" --run "$RUN" --fpv "$FPV" "$@" ;;
  build) exec "$CPU" build_panel.py --run "$RUN" "$@" ;;
  preflight|run|evaluate) exec "$CPU" run.py "$cmd" --run "$RUN" --root "$ROOT" "$@" ;;
  monitor) exec "$CPU" monitor.py --run "$RUN" "$@" ;;
  report) exec "$CPU" report.py --run "$RUN" "$@" ;;
  export) exec "$CPU" export.py --run "$RUN" "$@" ;;
  verify) exec "$CPU" -c 'from util import verify_inputs;verify_inputs();print("Frozen inputs verified")' ;;
  test) exec "$CPU" -m unittest discover -s tests -v "$@" ;;
  *) echo "Usage: ./stage4.sh {extract|inventory|audit|prepare|build|preflight|run|evaluate|monitor|report|export|verify|test} [options]" ;;
esac
