#!/usr/bin/env bash
# Copies only official test assets. Does not start training or GPU evaluation.
set -euo pipefail
cd "$(dirname "$0")"
BASE=${BASE:-/mnt/disks/labcv}
PY=${PY:-$BASE/env_qwen_v210_blackwell_cu128/bin/python}
REMOTE=${REMOTE:-columbia:lab-cv/FineBio_data}
mkdir -p "$BASE/media/test" "$BASE/source/action_annotations_test"
"$PY" - "$BASE" <<'PY'
import json,sys,pathlib
base=pathlib.Path(sys.argv[1]);d=json.loads((base/'source/annotations_verb.json').read_text())['database'];tr={v for v,r in d.items() if r['subset']=='training'};va={v for v,r in d.items() if r['subset']=='validation'};te={v for v,r in d.items() if r['subset'] in ('test','testing')}
assert (len(tr),len(va),len(te))==(161,30,35) and not te&(tr|va), 'Official split mismatch'
assert set((base/'source/train.split1.bundle.bin').read_text().split())==tr
for suffix in ('mp4','txt'):
 pathlib.Path('test_'+suffix+'_files.txt').write_text(''.join(v+'.'+suffix+'\n' for v in sorted(te)))
print('Official held-out IDs:',len(te))
PY
# Inspect size/free space before copying; files-from restricts both media and annotation downloads.
df -h "$BASE"
rclone size "$REMOTE/videos_fpv/videos_fpv_test" --files-from-raw test_mp4_files.txt
rclone copy "$REMOTE/videos_fpv/videos_fpv_test" "$BASE/media/test" --files-from-raw test_mp4_files.txt --transfers 4 --checkers 8 --progress
rclone copy "$REMOTE/annotations/action_annotations" "$BASE/source/action_annotations_test" --files-from-raw test_txt_files.txt --transfers 4 --progress
rclone copyto "$REMOTE/results/full_cv_v1/specialists_test_v1.tar" "$BASE/source/specialists_test_v1.tar" --progress
printf '%s  %s\n' 50424cfcd84b45e1b8a87954550017235ec67b92627a52e000dba460604c2b88 "$BASE/source/specialists_test_v1.tar" | sha256sum -c -
while IFS= read -r f; do test -s "$BASE/media/test/$f" || { echo "Missing media $f" >&2; exit 1; }; done < test_mp4_files.txt
while IFS= read -r f; do test -s "$BASE/source/action_annotations_test/$f" || { echo "Missing annotation $f" >&2; exit 1; }; done < test_txt_files.txt
echo 'All 35 test video and annotation filenames present. Actual integrity/PTS and candidate coverage checks occur in prepare.'
