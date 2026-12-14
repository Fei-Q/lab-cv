#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
BASE=${BASE:-/mnt/disks/labcv}
RUN=$BASE/phase4/runs/p4-correction-v1
[[ -f "$RUN/manifest.json" && ! -f "$RUN/completed.json" ]] || { echo 'Expected unfinished original run; no changes made.'; exit 1; }
# Do not clear a live worker's pause marker. Both locks are used by the existing runner.
exec 8>>"$BASE/execution/.execution-gpu.lock"
flock -n 8 || { echo 'Worker still live. Leave PAUSE in place and rerun after worker exits.'; exit 1; }
exec 9>>"$RUN/worker.lock"
flock -n 9 || { echo 'Worker still live. Leave PAUSE in place and rerun after worker exits.'; exit 1; }
rm -f "$RUN/PAUSE"
flock -u 9; exec 9>&-
flock -u 8; exec 8>&-
exec bash launch.sh --execute --resume --cache-gib 110 --feature-cache-gib 16 --budget-minutes 1500 --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
