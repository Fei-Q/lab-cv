#!/usr/bin/env bash
set -euo pipefail

# Explicit 45-case A0/B0-only pilot; one condition and model per invocation.
# Historical C0 and older prompts/results remain untouched.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTRACT="$EXP/prompt_versions/test_v2"
PKG="${PKG:-/workspace/pilot_v2/frames}"
OUTROOT="${OUTROOT:-/workspace/pilot_v2/pilot_ab_v2}"
MODEL_VARIANT="${MODEL_VARIANT:-}"
CONDITION="${CONDITION:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
QUANTIZATION="${QUANTIZATION:-nf4_4bit}"
REUSE_A0_DIR="${REUSE_A0_DIR:-/workspace/pilot_v2/pilot_v3fix_20261127/runs/full_A0}"

if [[ "${RUN_FULL:-}" != "YES" ]]; then
  echo 'No inference launched. To run a full 45-case condition:'
  echo ' RUN_FULL=YES MODEL_VARIANT=Instruct CONDITION=B0 bash scripts/run_pilot_ab_v2.sh'
  echo ' RUN_FULL=YES MODEL_VARIANT=Thinking CONDITION=A0 bash scripts/run_pilot_ab_v2.sh'
  echo ' RUN_FULL=YES MODEL_VARIANT=Thinking CONDITION=B0 bash scripts/run_pilot_ab_v2.sh'
  echo 'C0 is excluded. Existing Instruct A0 can be reused.'
  exit 0
fi
[[ "$MODEL_VARIANT" =~ ^(Instruct|Thinking)$ ]] || { echo 'MODEL_VARIANT must be Instruct or Thinking' >&2; exit 2; }
[[ "$CONDITION" =~ ^(A0|B0)$ ]] || { echo 'CONDITION must be A0 or B0 (not C0)' >&2; exit 2; }
[[ "$MAX_NEW_TOKENS" =~ ^[0-9]+$ ]] && (( MAX_NEW_TOKENS >= 256 )) || { echo 'Invalid MAX_NEW_TOKENS' >&2; exit 2; }
[[ "$QUANTIZATION" =~ ^(nf4_4bit|bf16)$ ]] || { echo 'Invalid QUANTIZATION' >&2; exit 2; }
case "$CONDITION" in
  A0) TASK_FILE=A0_direct.txt ;;
  B0) TASK_FILE=B0_description_first.txt ;;
esac
for file in common_contract.txt "$TASK_FILE"; do
  [[ -f "$CONTRACT/prompts/$file" ]] || { echo "Missing prompt: $file" >&2; exit 1; }
done
[[ -f "$PKG/eval_manifest.jsonl" ]] || { echo "Missing staged video frames at $PKG" >&2; exit 1; }

MODEL_ID="Qwen/Qwen3-VL-8B-$MODEL_VARIANT"
if [[ "$MODEL_VARIANT" == Instruct ]]; then
  REV="${REV:-0c351dd01ed87e9c1b53cbc748cba10e6187ff3b}"
else
  REV="${REV:-main}"
fi

cd "$EXP"
# CPU-only validation of all 45 staged clips and the exact composed prompt.
python scripts/infer_ab_v2.py --package "$PKG" --contract-root "$CONTRACT" \
  --output "$OUTROOT/.dry_run_unused" --condition "$CONDITION" \
  --quantization "$QUANTIZATION" --model-id "$MODEL_ID" \
  --revision "$REV" --max-new-tokens "$MAX_NEW_TOKENS" --dry-run

# Reuse the existing 45-case A0 Instruct run only if all invariants match.
if [[ "$MODEL_VARIANT" == Instruct && "$CONDITION" == A0 && "${IGNORE_EXISTING_A0:-NO}" != YES && -d "$REUSE_A0_DIR" ]]; then
  python - "$REUSE_A0_DIR" "$PKG" "$CONTRACT" "$MAX_NEW_TOKENS" "$QUANTIZATION" "$REV" <<'PY'
import json,sys
from pathlib import Path
prior,package,contract=map(Path,sys.argv[1:4])
limit=int(sys.argv[4]); quant=sys.argv[5]; revision=sys.argv[6]
sys.path.insert(0,str(Path.cwd()/'scripts'))
from pilot_common import build_prompt,read_jsonl,file_sha256,text_sha256
cfg=json.loads((prior/'run_config.json').read_text())
preds=list(read_jsonl(prior/'predictions_raw.jsonl'))
manifest=list(read_jsonl(package/'eval_manifest.jsonl'))
expected={
 'condition':'A0',
 'prompt_sha256':text_sha256(build_prompt(contract,'A0')),
 'source_manifest_sha256':file_sha256(package/'eval_manifest.jsonl'),
 'model_id':'Qwen/Qwen3-VL-8B-Instruct',
 'resolved_model_sha':revision,
 'quantization':quant,
 'max_new_tokens':limit,
 'preflight':False,
 'n_selected':45,
}
mismatch={key:(cfg.get(key),val) for key,val in expected.items() if cfg.get(key)!=val}
ids=[r['case_id'] for r in preds]
manifest_ids=[r['case_id'] for r in manifest]
if mismatch or len(ids)!=45 or len(set(ids))!=45 or set(ids)!=set(manifest_ids):
    raise SystemExit(f"Existing A0 is not safely reusable; no inference started. Mismatches: {mismatch}. Prediction count: {len(ids)}")
from collections import Counter
print('REUSE existing A0 Instruct results:',prior)
print('45/45 cases; statuses:',dict(Counter(r['status'] for r in preds)))
PY
  exit 0
fi

# Resolve a mutable Hugging Face ref once, then use the immutable commit SHA.
PINNED_SHA="$(python - "$MODEL_ID" "$REV" <<'PY'
from huggingface_hub import model_info
import sys
print(model_info(sys.argv[1],revision=sys.argv[2]).sha)
PY
)"
[[ "$PINNED_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo 'Failed to pin HF model SHA' >&2; exit 1; }

OUT="$OUTROOT/${MODEL_VARIANT}_${CONDITION}_${PINNED_SHA:0:12}_${MAX_NEW_TOKENS}tok"
mkdir -p "$OUT/prompts_snapshot"
for f in common_contract.txt "$TASK_FILE"; do
  if [[ -f "$OUT/prompts_snapshot/$f" ]] && ! cmp -s "$CONTRACT/prompts/$f" "$OUT/prompts_snapshot/$f"; then
    echo "Refusing to overwrite changed prompt snapshot at $OUT/prompts_snapshot/$f" >&2
    exit 1
  fi
  cp -n "$CONTRACT/prompts/$f" "$OUT/prompts_snapshot/$f"
done

echo "Running $MODEL_ID at $PINNED_SHA | $CONDITION | 45 cases | $OUT"
echo 'C0 is not included in the pilot.'
python scripts/infer_ab_v2.py --package "$PKG" --contract-root "$CONTRACT" \
  --output "$OUT" --condition "$CONDITION" --model-id "$MODEL_ID" \
  --revision "$PINNED_SHA" --quantization "$QUANTIZATION" \
  --max-new-tokens "$MAX_NEW_TOKENS" --abort-on-error 2>&1 | tee -a "$OUT/infer.log"
