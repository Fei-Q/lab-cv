#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="$(realpath "${1:?WORK required}")"; DATA="$(realpath "${2:?DATA required}")"; OUT="$(realpath -m "${3:?OUT required}")"; REMOTE="${4:?REMOTE required}"; SPLIT="${5:?smoke|train|valid|test|all}"; MODE="${6:-all}"
mkdir -p "$OUT/logs"; exec 9>"$OUT/.run.lock"; flock -n 9 || { echo 'Output directory in use'; exit 2; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$WORK/tracker_config"
PY="$WORK/env_mmdet/bin/python"; [[ -x "$PY" ]]; command -v ffmpeg >/dev/null; command -v ffprobe >/dev/null; command -v rclone >/dev/null
if [[ "$MODE" != detect ]]; then TARGET="$WORK/tracker_deps_ultralytics_8_3_40"; [[ -f "$TARGET/.ready" ]] || { echo 'Run setup_tracker.sh first'; exit 1; }; export PYTHONPATH="$TARGET:$ROOT${PYTHONPATH:+:$PYTHONPATH}"; fi
"$PY" "$ROOT/dense.py" --work "$WORK" --data "$DATA" --out "$OUT" --remote "$REMOTE" --split "$SPLIT" --mode "$MODE" |& tee "$OUT/logs/${SPLIT}_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).log"
CHECK=all; [[ "$MODE" != detect ]] || CHECK=detect
"$PY" "$ROOT/verify.py" --out "$OUT" --split "$SPLIT" --mode "$CHECK"
