#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="$(realpath "${1:?Usage: bash run.sh WORK DATA OUT smoke|full [all|mstcn|actionformer|dino|deformable_detr|hand_object_dino]}")"
DATA="$(realpath "${2:?DATA required}")"; OUT="$(realpath -m "${3:?OUT required}")"; SCOPE="${4:?scope required}"; WHICH="${5:-all}"
[[ "$SCOPE" == smoke || "$SCOPE" == full ]] || exit 2
case "$WHICH" in all|mstcn|actionformer|dino|deformable_detr|hand_object_dino) ;; *) exit 2;; esac
mkdir -p "$OUT/logs"
# Prevent concurrent writers. Keep data and output on durable local disk.
exec 9>"$OUT/.run.lock"; flock -n 9 || { echo 'Output directory already in use'; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
PY="$WORK/env_temporal/bin/python"
"$PY" "$ROOT/preflight.py" --data "$DATA" --scope "$SCOPE" --model "$WHICH" | tee "$OUT/logs/preflight_${SCOPE}_$(date -u +%Y%m%dT%H%M%SZ).log"
nvidia-smi
for MODEL in mstcn actionformer dino deformable_detr hand_object_dino; do
  [[ "$WHICH" == all || "$WHICH" == "$MODEL" ]] || continue
  LOG="$OUT/logs/${MODEL}_${SCOPE}_$(date -u +%Y%m%dT%H%M%SZ).log"
  case "$MODEL" in
    mstcn|actionformer) "$PY" "$ROOT/temporal.py" --repo "$WORK/FineBio" --data "$DATA" --out "$OUT" --scope "$SCOPE" --model "$MODEL" |& tee "$LOG";;
    *) E=mmdet; [[ "$MODEL" != hand_object_dino ]] || E=hand
       "$WORK/env_$E/bin/python" "$ROOT/spatial.py" --repo "$WORK/FineBio" --mmdet "$WORK/mmdetection" --data "$DATA" --out "$OUT" --scope "$SCOPE" --model "$MODEL" |& tee "$LOG";;
  esac
done
"$PY" "$ROOT/coverage.py" --out "$OUT" --scope "$SCOPE" --model "$WHICH"
