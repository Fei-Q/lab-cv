#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
exec bash launch.sh --execute --resume --cache-gib 110 --reserve-gib 8 --feature-cache-gib 16 --budget-minutes 660 --remote columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4
