#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
REMOTE="${1:?Usage: bash stage.sh REMOTE DATA smoke|full}"; DATA="${2:?DATA required}"; SCOPE="${3:-full}"
mkdir -p "$DATA/videos_fpv/train"
case "$SCOPE" in smoke) head -n1 "$ROOT/videos.txt" ;; full) cat "$ROOT/videos.txt" ;; *) exit 2 ;; esac | while IFS= read -r file; do
  rclone copyto "$REMOTE/videos_fpv/videos_fpv_train/$file" "$DATA/videos_fpv/train/$file" --progress
 done
# Checkpoint was already staged by specialist inference. Copy only if absent.
if [[ ! -f "$DATA/ckpts/deformable-detr.pth" ]]; then
  mkdir -p "$DATA/ckpts"
  rclone copyto "$REMOTE/ckpts/deformable-detr.pth" "$DATA/ckpts/deformable-detr.pth" --progress
fi
