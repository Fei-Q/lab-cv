#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
REMOTE="${1:?Usage: bash stage_assets.sh remote:lab-cv/FineBio_data /local/FineBio_data smoke|full}"
DATA="${2:?Local destination required}"; SCOPE="${3:?smoke or full required}"
[[ "$SCOPE" == smoke || "$SCOPE" == full ]] || exit 2
command -v rclone >/dev/null || { echo 'rclone required; configure existing Drive/GCS remote first.'; exit 1; }
mkdir -p "$DATA"
# copy is non-destructive to the remote; --files-from-raw restricts to exact assets; no MP4s or reference annotations.
rclone copy "$REMOTE" "$DATA" --files-from-raw "$ROOT/assets_${SCOPE}.txt" --transfers 4 --checkers 8 --retries 3 --progress
