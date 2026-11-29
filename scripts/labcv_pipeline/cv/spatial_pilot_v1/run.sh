#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="$(realpath "${1:?Usage: bash run.sh WORK DATA OUT smoke|full [all|extract|detect|track|summarize|render]}")"; DATA="$(realpath "${2:?DATA required}")"; OUT="$(realpath -m "${3:?OUT required}")"; SCOPE="${4:?scope required}"; WHICH="${5:-all}"
case "$SCOPE" in smoke|full) ;; *) exit 2;; esac
case "$WHICH" in all|extract|detect|track|summarize|render) ;; *) exit 2;; esac
mkdir -p "$OUT/logs"
exec 9>"$OUT/.run.lock"; flock -n 9 || { echo 'Output directory already in use'; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$WORK/tracker_config"
PY="$WORK/env_mmdet/bin/python"; [[ -x "$PY" ]]; command -v ffmpeg >/dev/null; command -v ffprobe >/dev/null
for STEP in extract detect track summarize render; do
  [[ "$WHICH" == all || "$WHICH" == "$STEP" ]] || continue
  LOG="$OUT/logs/${SCOPE}_${STEP}_$(date -u +%Y%m%dT%H%M%SZ).log"
  if [[ "$STEP" == track ]]; then
    [[ -f "$WORK/tracker_deps_ultralytics_8_3_40/.ready" ]] || { echo 'Run setup_tracker.sh first'; exit 1; }
    PYTHONPATH="$WORK/tracker_deps_ultralytics_8_3_40:$ROOT" "$PY" "$ROOT/pilot.py" "$STEP" --work "$WORK" --data "$DATA" --out "$OUT" --scope "$SCOPE" |& tee "$LOG"
  else
    "$PY" "$ROOT/pilot.py" "$STEP" --work "$WORK" --data "$DATA" --out "$OUT" --scope "$SCOPE" |& tee "$LOG"
  fi
 done
