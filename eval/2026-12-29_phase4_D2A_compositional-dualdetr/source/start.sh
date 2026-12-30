#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python}"
ROOT="${ROOT:-/mnt/disks/labcv/phase4-atomic/ready-v2}"
OUT="${OUT:-/mnt/disks/labcv/phase4-atomic/d2a-v1}"
case "${1:-}" in
  --scratch) modes=(scratch);;
  --warm) modes=(warm);;
  --both) modes=(scratch warm);;
  *) echo "Usage: $0 --scratch|--warm|--both"; exit 2;;
esac
"$PYTHON" -c 'import torch, scipy, numpy; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__,torch.cuda.get_device_name(0))'
mkdir -p "$OUT"
exec 9>"$OUT/queue.lock"
flock -n 9 || { echo "D2A queue already active"; exit 1; }
for mode in "${modes[@]}"; do
  d="$OUT/$mode"
  echo "$(date -u +%FT%TZ) Starting D2A $mode"
  if [[ -d "$d/runs/d2a" ]]; then
    echo "Existing run at $d/runs/d2a; refusing overwrite. Select remaining variant or resume explicitly."
    exit 1
  fi
  if [[ ! -f "$d/plan.json" ]]; then
    "$PYTHON" -u "$DIR/runner.py" prepare --stage1-out "$ROOT/stage1a" --d1-out "$ROOT/d1" --initialization "$mode" --out "$d"
  else
    "$PYTHON" -u "$DIR/runner.py" verify --out "$d"
  fi
  "$PYTHON" -u "$DIR/runner.py" preflight --out "$d" --device cuda:0
  PLAN="$(sha256sum "$d/plan.json" | awk '{print $1}')"
  "$PYTHON" -u "$DIR/runner.py" train --out "$d" --run d2a --approve-plan "$PLAN" --device cuda:0
  echo "$(date -u +%FT%TZ) Completed D2A $mode"
done
echo "Requested D2A runs finished. No automatic VM shutdown."
