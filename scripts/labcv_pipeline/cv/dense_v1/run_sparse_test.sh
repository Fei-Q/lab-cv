#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="$(realpath "${1:?WORK required}")"; DATA="$(realpath "${2:?DATA required}")"; DENSE="$(realpath "${3:?Dense OUT required}")"; OUT="$(realpath -m "${4:?Separate test OUT required}")"; REMOTE="${5:?REMOTE required}"; SCOPE="${6:?smoke|full}"; MODEL="${7:-all}"
export PYTHONDONTWRITEBYTECODE=1
"$WORK/env_temporal/bin/python" "$ROOT/test_sparse/build_manifest.py" --out "$DENSE"
bash "$ROOT/test_sparse/stage_assets.sh" "$REMOTE" "$DATA" "$SCOPE"
bash "$ROOT/test_sparse/run.sh" "$WORK" "$DATA" "$OUT" "$SCOPE" "$MODEL"
