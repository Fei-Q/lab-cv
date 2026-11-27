#!/usr/bin/env bash
set -euo pipefail
# True multimodal one-shot A1/B1 pilot runner; C0 excluded.
# Default is CHECK (CPU-only): no GPU calls.
# Smoke: ACTION=smoke CONDITION=A1 bash scripts/run_one_shot_v1.sh
# Full:  ACTION=full RUN_FULL=YES DEMO_APPROVED=YES CONDITION=B1 bash scripts/run_one_shot_v1.sh

EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTRACT="$EXP/prompt_versions/test_v2"
DEMO_ROOT="${DEMO_ROOT:-/workspace/pilot_v2/one_shot_demo_v1}"
PKG="${PKG:-/workspace/pilot_v2/frames}"
OUTROOT="${OUTROOT:-/workspace/pilot_v2/one_shot_v1/runs}"
ACTION="${ACTION:-check}"
CONDITION="${CONDITION:-A1}"
MODEL_VARIANT="${MODEL_VARIANT:-Instruct}"
REV="${REV:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
QUANTIZATION="${QUANTIZATION:-nf4_4bit}"
CASE_IDS="${CASE_IDS:-VC_003,VC_053}"

[[ "$CONDITION" =~ ^(A1|B1)$ ]] || { echo 'CONDITION must be A1 or B1. C0/C1 are excluded.' >&2; exit 2; }
[[ "$MODEL_VARIANT" =~ ^(Instruct|Thinking)$ ]] || { echo 'MODEL_VARIANT must be Instruct or Thinking' >&2; exit 2; }
[[ "$ACTION" =~ ^(check|smoke|full)$ ]] || { echo 'ACTION must be check, smoke, or full' >&2; exit 2; }
[[ "$MAX_NEW_TOKENS" =~ ^[0-9]+$ ]] && (( MAX_NEW_TOKENS >= 256 )) || { echo 'MAX_NEW_TOKENS must be integer >=256' >&2; exit 2; }
[[ "$QUANTIZATION" =~ ^(nf4_4bit|bf16)$ ]] || { echo 'Unknown QUANTIZATION' >&2; exit 2; }
if [[ "$MODEL_VARIANT" == Instruct ]]; then
  REV="${REV:-0c351dd01ed87e9c1b53cbc748cba10e6187ff3b}"
else
  REV="${REV:-main}"
fi

MODEL_ID="Qwen/Qwen3-VL-8B-$MODEL_VARIANT"
if [[ ! -f "$DEMO_ROOT/demo_manifest.json" ]]; then
  echo "Missing demonstration: $DEMO_ROOT/demo_manifest.json" >&2
  echo 'Upload finebio_one_shot_TR010_v1.zip to /workspace and run:' >&2
  echo '  mkdir -p /workspace/pilot_v2' >&2
  echo '  unzip -o /workspace/finebio_one_shot_TR010_v1.zip -d /workspace/pilot_v2' >&2
  exit 1
fi
[[ -f "$PKG/eval_manifest.jsonl" ]] || { echo "Missing validation frame package at $PKG" >&2; exit 1; }
case "$CONDITION" in A1) TASK_FILE=A0_direct.txt ;; B1) TASK_FILE=B0_description_first.txt ;; esac
for f in common_contract.txt "$TASK_FILE"; do
  [[ -f "$CONTRACT/prompts/$f" ]] || { echo "Missing frozen prompt $f" >&2; exit 1; }
done
cd "$EXP"

ARGS=(--package "$PKG" --demo-root "$DEMO_ROOT" --contract-root "$CONTRACT"
      --condition "$CONDITION" --model-id "$MODEL_ID"
      --revision "$REV" --quantization "$QUANTIZATION" --max-new-tokens "$MAX_NEW_TOKENS")
if [[ "$ACTION" == smoke ]]; then
  [[ "$CASE_IDS" =~ ^VC_[0-9]{3}(,VC_[0-9]{3})*$ ]] || { echo 'CASE_IDS must be comma-separated VC_NNN values' >&2; exit 2; }
  IFS=',' read -r -a selected <<< "$CASE_IDS"
  (( ${#selected[@]} <= 10 )) || { echo 'Smoke limited to ten cases' >&2; exit 2; }
  ARGS+=(--preflight --case-ids "$CASE_IDS")
fi

echo "Condition: $CONDITION; Model: $MODEL_ID; Action: $ACTION"
echo "Frozen prompts: $CONTRACT/prompts"
echo "Demonstration: $DEMO_ROOT (train TR_010)"
echo "Validation clips: $PKG"
# CPU-only validation, including all staged frame hashes and demo JSON/frame hashes.
python scripts/infer_one_shot_v1.py "${ARGS[@]}" --output "$OUTROOT/.dry_run_unused" --dry-run

if [[ "$ACTION" == check ]]; then
  echo 'CHECK COMPLETE: no inference launched.'
  echo 'To smoke-test: ACTION=smoke CONDITION=A1 bash scripts/run_one_shot_v1.sh'
  exit 0
fi
if [[ "$ACTION" == full ]]; then
  [[ "${RUN_FULL:-NO}" == YES ]] || { echo 'Set RUN_FULL=YES to authorize 45-case inference.' >&2; exit 2; }
  [[ "${DEMO_APPROVED:-NO}" == YES ]] || { echo 'Human review pending: set DEMO_APPROVED=YES only after reviewing the TR_010 answer drafts.' >&2; exit 2; }
fi

# Stable checkpoint SHA for versioned results.
PINNED_SHA="$(python - "$MODEL_ID" "$REV" <<'PY'
from huggingface_hub import model_info
import sys
print(model_info(sys.argv[1], revision=sys.argv[2]).sha)
PY
)"
[[ "$PINNED_SHA" =~ ^[a-f0-9]{40}$ ]] || { echo 'Unable to resolve model SHA' >&2; exit 1; }
ARGS=(--package "$PKG" --demo-root "$DEMO_ROOT" --contract-root "$CONTRACT"
      --condition "$CONDITION" --model-id "$MODEL_ID"
      --revision "$PINNED_SHA" --quantization "$QUANTIZATION" --max-new-tokens "$MAX_NEW_TOKENS")
if [[ "$ACTION" == smoke ]]; then ARGS+=(--preflight --case-ids "$CASE_IDS"); fi
prompt_sha="$(python - "$CONTRACT" "$CONDITION" "$EXP" <<'PY'
import sys
from pathlib import Path
root, cond, exp=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
sys.path.insert(0,str(exp/'scripts'))
from pilot_common import build_prompt,text_sha256
print(text_sha256(build_prompt(root,{'A1':'A0','B1':'B0'}[cond])))
PY
)"
demo_sha="$(sha256sum "$DEMO_ROOT/demo_manifest.json" | cut -d' ' -f1)"
if [[ "$ACTION" == smoke ]]; then
  cases_tag="${CASE_IDS//,/_}"
  OUT="$OUTROOT/smoke_${MODEL_VARIANT}_${CONDITION}_${PINNED_SHA:0:12}_${prompt_sha:0:10}_${demo_sha:0:10}_$cases_tag"
else
  OUT="$OUTROOT/full_${MODEL_VARIANT}_${CONDITION}_${PINNED_SHA:0:12}_${prompt_sha:0:10}_${demo_sha:0:10}_${MAX_NEW_TOKENS}tok"
fi
mkdir -p "$OUT/inputs_snapshot"
for f in common_contract.txt "$TASK_FILE"; do
  dest="$OUT/inputs_snapshot/$f"
  if [[ -f "$dest" ]] && ! cmp -s "$CONTRACT/prompts/$f" "$dest"; then
    echo "Refusing to overwrite changed prompt snapshot: $dest" >&2; exit 1
  fi
  cp -n "$CONTRACT/prompts/$f" "$dest"
done
for f in demo_manifest.json; do
  dest="$OUT/inputs_snapshot/$f"
  if [[ -f "$dest" ]] && ! cmp -s "$DEMO_ROOT/$f" "$dest"; then
    echo "Refusing to overwrite changed demo manifest snapshot: $dest" >&2; exit 1
  fi
  cp -n "$DEMO_ROOT/$f" "$dest"
done
for f in A1_TR_010.json B1_TR_010.json; do
  dest="$OUT/inputs_snapshot/$f"
  if [[ -f "$dest" ]] && ! cmp -s "$DEMO_ROOT/answers/$f" "$dest"; then
    echo "Refusing to overwrite changed demo answer: $dest" >&2; exit 1
  fi
  cp -n "$DEMO_ROOT/answers/$f" "$dest"
done
echo "Output: $OUT"
python scripts/infer_one_shot_v1.py "${ARGS[@]}" --output "$OUT" --abort-on-error 2>&1 | tee -a "$OUT/infer.log"
