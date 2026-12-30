#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-/mnt/disks/labcv/phase4-atomic/ready-v2}"
OUT="${OUT:-/mnt/disks/labcv/phase4-atomic/d2a-v1}"
dest="$HOME/LabCV_Phase4_D2A_Results_$(date -u +%Y%m%d-%H%M%S).tar.gz"
exec 9>"$OUT/queue.lock"
flock -n 9 || { echo "Queue active; wait before exporting"; exit 1; }
items=()
for mode in scratch warm; do
  [[ ! -d "$OUT/$mode" ]] || items+=("$mode")
done
(("${#items[@]}" > 0)) || { echo "No results"; exit 1; }
tar --exclude=__pycache__ --exclude='*.tmp' -czf "$dest.tmp" \
  -C "$OUT" "${items[@]}" \
  -C "$ROOT" stage1a/plan.json stage1a/train.json stage1a/validation.json stage1a/audit.json stage1a/vocabulary.json d1/plan.json \
  -C "$(dirname "$DIR")" "$(basename "$DIR")"
mv "$dest.tmp" "$dest"
sha256sum "$dest"
