#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
ROOT="${STAGE1_ROOT:-/mnt/disks/labcv/lsv-stage1-v2}"
CPU="${STAGE3_CPU:-$ROOT/envs/cpu/bin/python}"
if [[ ! -x "$CPU" ]]; then CPU=python3; fi
RUN="${STAGE3_RUN:-$PWD/run}"
MEDIA="${STAGE2_MEDIA:-/mnt/disks/labcv/lsv-stage2-v1/panel/media}"
cmd="${1:-help}"; if [[ $# -gt 0 ]]; then shift; fi
case "$cmd" in
  verify|prepare) exec "$CPU" stage3.py "$cmd" --run "$RUN" "$@" ;;
  preflight|run|evaluate) exec "$CPU" run_fusion.py "$cmd" --run "$RUN" --root "$ROOT" --media "$MEDIA" "$@" ;;
  monitor) exec "$CPU" monitor.py --run "$RUN" "$@" ;;
  report) exec "$CPU" report.py --run "$RUN" "$@" ;;
  audit) exec "$CPU" prepare_visual_audit.py --run "$RUN" --media "$MEDIA" "$@" ;;
  restore-media) exec "$CPU" restore_media.py --media "$MEDIA" "$@" ;;
  export) exec "$CPU" export_results.py --run "$RUN" "$@" ;;
  test) exec "$CPU" -m unittest discover -s tests -v "$@" ;;
  *) echo "Usage: ./stage3.sh {verify|prepare|preflight|run|evaluate|monitor|report|audit|restore-media|export|test} [options]";;
esac
