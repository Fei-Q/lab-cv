#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; WORK="$(realpath "${1:?Usage: bash setup_tracker.sh WORK}")"; PY="$WORK/env_mmdet/bin/python"; TARGET="$WORK/tracker_deps_ultralytics_8_3_40"
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$WORK/tracker_config" MPLBACKEND=Agg OMP_NUM_THREADS=2
command -v uv >/dev/null
# Never install into the working MMDetection environment. Target-only dependencies.
if [[ ! -f "$TARGET/.ready" ]]; then
  mkdir -p "$TARGET"
  uv pip install --python "$PY" --target "$TARGET" --no-deps --upgrade \
    'ultralytics==8.3.40' 'lap==0.5.12' 'pandas==2.1.4' 'seaborn==0.13.2' 'tqdm==4.66.5' \
    'psutil==6.1.0' 'py-cpuinfo==9.0.0' 'requests==2.32.3' 'PyYAML==6.0.2' 'ultralytics-thop==2.0.12' \
    'pytz==2024.2' 'tzdata==2024.2' 'python-dateutil==2.9.0.post0' 'six==1.16.0' 'urllib3==2.2.3' \
    'idna==3.10' 'certifi==2024.8.30' 'charset-normalizer==3.4.0'
fi
PYTHONPATH="$TARGET:$ROOT" "$PY" "$ROOT/test_local.py" --tracker
# Mark ready only after imports and actual synthetic tracking calls pass.
touch "$TARGET/.ready"
