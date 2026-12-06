#!/usr/bin/env bash
set -euo pipefail
PATCH=$(cd "$(dirname "$0")" && pwd)
TRAINER=${TRAINER:-$HOME/LabCV_Correction_Training_Run}
BASE=${BASE:-/mnt/disks/labcv}
RUN=$BASE/phase4/runs/p4-correction-v1
RECLAIM=0
if [[ ${1:-} == --reclaim-old-caches ]]; then RECLAIM=1; shift; fi
[[ $# == 0 ]] || { echo 'Usage: bash apply.sh [--reclaim-old-caches]'; exit 1; }
(cd "$PATCH" && sha256sum -c SHA256SUMS)
[[ -f "$TRAINER/run_training.py" && -f "$RUN/manifest.json" && -f "$RUN/PAUSE" ]] || { echo 'Expected existing trainer/run and PAUSE marker. Request graceful pause first.'; exit 1; }
# Match the original runner's exclusive lock order. Refuse to install/clean while a worker is running.
exec 8>>"$BASE/execution/.execution-gpu.lock"
flock -n 8 || { echo 'GPU worker still holds lock. Run monitor and wait for graceful stop.'; exit 1; }
exec 9>>"$RUN/worker.lock"
flock -n 9 || { echo 'Training worker still holds lock.'; exit 1; }
python3 - "$TRAINER" "$PATCH" "$RUN" <<'PY'
import hashlib,json,os,pathlib,shutil,sys
trainer,patch,run=map(pathlib.Path,sys.argv[1:]); digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old='69e8ddfb983670a2207d735fc3064fb7b94e06f96263aec95b326411dd287aa3'; new=digest(patch/'run_training.py'); m=json.loads((run/'manifest.json').read_text());status=json.loads((run/'status.json').read_text())
assert status['phase']=='paused',f'Worker status is {status["phase"]}, not paused; inspect before continuing'
assert m['code_hashes']['run_training.py']==old and digest(run/'code/run_training.py')==old,'Unexpected original runner revision'
for name,h in m['code_hashes'].items():
    actual=digest(trainer/name)
    assert actual in (old,new) if name=='run_training.py' else actual==h, f'Unexpected file revision: {name}'
cps=sorted(p for p in (run/'checkpoints').glob('step-*') if p.is_dir());assert cps,'No checkpoint found'; cp=cps[-1];step=int(cp.name.split('-')[-1]);assert step==status['step'],f'Pause step {status["step"]} != checkpoint {step}'
assert json.loads((cp/'manifest.json').read_text())==m,'Checkpoint manifest differs'
for name,h in json.loads((cp/'hashes.json').read_text()).items():
    # Stream potentially large optimizer state instead of loading it all.
    hasher=hashlib.sha256()
    with (cp/name).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):hasher.update(block)
    actual=hasher.hexdigest()
    assert actual==h,f'Checkpoint integrity failed: {name}'
print(f'Verified complete checkpoint {cp.name}; {min(1177,step*8)} completed presentations.')
if digest(trainer/'run_training.py')==old:
    backup=trainer/'run_training.py.original';
    if backup.exists():assert digest(backup)==old,'Unexpected local original backup'
    else:shutil.copy2(trainer/'run_training.py',backup)
    tmp=trainer/'.run_training.py.prefetch.tmp';shutil.copy2(patch/'run_training.py',tmp);os.replace(tmp,trainer/'run_training.py')
assert digest(trainer/'run_training.py')==new
print('Installed resume-compatible prefetch patch; original manifest and checkpoints unchanged.')
PY
if (( RECLAIM )); then
    paths=("$BASE/cache/decoded_rgb" "$BASE/execution/run-v2/processor_cache" "$BASE/execution/run-v1/processor_cache")
    echo 'Reclaiming ONLY these regenerable caches:'
    for p in "${paths[@]}"; do
        if [[ -e "$p" ]]; then
            [[ -d "$p" && ! -L "$p" && $(realpath "$p") == "$p" ]] || { echo "Unexpected cache path: $p"; exit 1; }
            du -sh -- "$p"
        fi
    done
    for p in "${paths[@]}"; do [[ ! -e "$p" ]] || rm -rf -- "$p"; done
fi
df -h "$BASE"
echo 'Ready to resume. PAUSE marker deliberately retained until launch.'
