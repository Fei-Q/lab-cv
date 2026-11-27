#!/usr/bin/env bash
set -euo pipefail

# Versioned A0/B0-only zero-shot smoke tests for the Qwen3-VL pilot.
# Archived test_v1, original prompts/, and scripts/infer.py are NOT modified.
# Default: inspect prompt hashes only, with ZERO GPU inference.
# Example: RUN_CONDITIONS=B0 CASE_IDS=VC_003,VC_053 bash scripts/run_prompt_test_v2.sh

EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTRACT="$EXP/prompt_versions/test_v2"
PKG="${PKG:-/workspace/pilot_v2/frames}"
OUTROOT="${OUTROOT:-/workspace/pilot_v2/prompt_tests/test_v2}"
MODEL_VARIANT="${MODEL_VARIANT:-Instruct}"
[[ "$MODEL_VARIANT" =~ ^(Instruct|Thinking)$ ]] || { echo 'MODEL_VARIANT must be Instruct or Thinking' >&2; exit 2; }
MODEL_ID="Qwen/Qwen3-VL-8B-$MODEL_VARIANT"
if [[ "$MODEL_VARIANT" == "Instruct" ]]; then
  REV="${REV:-0c351dd01ed87e9c1b53cbc748cba10e6187ff3b}"
else
  REV="${REV:-main}"   # Resolved SHA is recorded by inference; pin SHA for full pilot.
fi
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
QUANTIZATION="${QUANTIZATION:-nf4_4bit}"
RUN_CONDITIONS="${RUN_CONDITIONS:-}"
CASE_IDS="${CASE_IDS:-}"

for name in common_contract.txt A0_direct.txt B0_description_first.txt; do
  [[ -f "$CONTRACT/prompts/$name" ]] || { echo "Missing $CONTRACT/prompts/$name" >&2; exit 1; }
done
[[ -f "$EXP/scripts/infer_ab_v2.py" ]] || { echo "Missing $EXP/scripts/infer_ab_v2.py" >&2; exit 1; }

# Print SHA256 of the exact composed prompts, matching scripts/pilot_common.py.
python - "$CONTRACT" "$EXP" <<'PY'
import hashlib, sys
from pathlib import Path
root, exp = map(Path, sys.argv[1:])
sys.path.insert(0, str(exp / 'scripts'))
from pilot_common import build_prompt
print('Prompt bundle:', root)
for condition in ('A0', 'B0'):
    prompt = build_prompt(root, condition)
    print(f'{condition}: sha256={hashlib.sha256(prompt.encode("utf8")).hexdigest()}')
PY

if [[ -z "$RUN_CONDITIONS" ]]; then
  echo 'Preparation only: no inference launched.'
  echo 'To test B0: RUN_CONDITIONS=B0 CASE_IDS=VC_003,VC_053 bash scripts/run_prompt_test_v2.sh'
  exit 0
fi

[[ "$CASE_IDS" =~ ^VC_[0-9]{3}(,VC_[0-9]{3})*$ ]] || {
  echo 'Set CASE_IDS to an explicit comma-separated list, e.g. VC_003,VC_053' >&2; exit 2;
}
IFS=',' read -r -a selected_cases <<< "$CASE_IDS"
(( ${#selected_cases[@]} <= 10 )) || {
  echo 'Test runner limits selection to 10 clips; it cannot launch the 45-case pilot.' >&2; exit 2;
}
[[ -d "$PKG" ]] || { echo "Missing frame package: $PKG" >&2; exit 1; }
[[ "$RUN_CONDITIONS" =~ ^(A0|B0)(,(A0|B0))*$ ]] || {
  echo 'RUN_CONDITIONS must be A0, B0, A0,B0, or B0,A0. C0 is excluded.' >&2; exit 2;
}

mkdir -p "$OUTROOT"
cd "$EXP"
IFS=',' read -r -a conditions <<< "$RUN_CONDITIONS"
for cond in "${conditions[@]}"; do
  PROMPT_SHA="$(python - "$CONTRACT" "$EXP" "$cond" <<'PY'
import hashlib, sys
from pathlib import Path
root, exp, cond = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(exp / 'scripts'))
from pilot_common import build_prompt
print(hashlib.sha256(build_prompt(root, cond).encode('utf8')).hexdigest())
PY
)"
  model_tag="${MODEL_ID##*/}"
  model_tag="${model_tag//[^A-Za-z0-9_-]/_}"
  case_tag="${CASE_IDS//,/_}"
  out="$OUTROOT/${cond}_${PROMPT_SHA:0:12}_${model_tag}_${case_tag}"
  mkdir -p "$out/prompts_snapshot"
  for file in common_contract.txt "${cond}_$(case "$cond" in A0) echo direct;; B0) echo description_first;; esac).txt"; do
    source="$CONTRACT/prompts/$file"
    dest="$out/prompts_snapshot/$file"
    if [[ -f "$dest" ]] && ! cmp -s "$source" "$dest"; then
      echo "Refusing to overwrite an existing prompt snapshot: $dest" >&2; exit 1
    fi
    cp -n "$source" "$dest"
  done
  echo "Running $cond on $CASE_IDS (prompt SHA256: $PROMPT_SHA)"
  echo "Outputs: $out"
  python scripts/infer_ab_v2.py \
    --package "$PKG" \
    --contract-root "$CONTRACT" \
    --output "$out" \
    --condition "$cond" \
    --case-ids "$CASE_IDS" \
    --preflight \
    --quantization "$QUANTIZATION" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --model-id "$MODEL_ID" \
    --revision "$REV" \
    --abort-on-error 2>&1 | tee "$out/infer.log"
done
