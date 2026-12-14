#!/usr/bin/env bash
set -euo pipefail
PATCH=$(cd "$(dirname "$0")" && pwd)
TRAINER=${TRAINER:-$HOME/LabCV_Correction_Training_Run}
BASE=${BASE:-/mnt/disks/labcv}
RUN=$BASE/phase4/runs/p4-correction-v1
[[ $# == 0 ]] || { echo 'Usage: bash apply.sh'; exit 1; }
(cd "$PATCH" && sha256sum -c SHA256SUMS)
[[ -f "$TRAINER/run_training.py" && -f "$RUN/manifest.json" && -f "$RUN/PAUSE" ]] || { echo 'Expected trainer, original run manifest and PAUSE marker. Pause gracefully first.'; exit 1; }
exec 8>>"$BASE/execution/.execution-gpu.lock"
flock -n 8 || { echo 'GPU worker still holds lock; do not install yet.'; exit 1; }
exec 9>>"$RUN/worker.lock"
flock -n 9 || { echo 'Training worker still holds lock.'; exit 1; }
python3 - "$TRAINER" "$PATCH" "$RUN" <<'PY'
import hashlib,json,os,pathlib,shutil,sys
trainer,patch,run=map(pathlib.Path,sys.argv[1:])
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
original='69e8ddfb983670a2207d735fc3064fb7b94e06f96263aec95b326411dd287aa3'
prefetch='315287fe5d8de00e89ef2ea444a355c3b1a784102617c9d67fdbffe382dee47f'
new=digest(patch/'run_training.py');helper=digest(patch/'gpu_speed.py')
m=json.loads((run/'manifest.json').read_text());status=json.loads((run/'status.json').read_text())
assert status['phase']=='paused',f'Expected graceful pause; actual stage {status["phase"]}'
assert m['code_hashes']['run_training.py']==original and digest(run/'code/run_training.py')==original,'Original run manifest or code snapshot differs'
for name,h in m['code_hashes'].items():
    actual=digest(trainer/name)
    assert (actual in (prefetch,new)) if name=='run_training.py' else actual==h, f'Unexpected file revision: {name}'
actual_files={p.name for p in trainer.glob('*.py')}|{'launch.sh'}
assert actual_files<=set(m['code_hashes'])|{'gpu_speed.py'},'Unexpected extra Python source files'
if (trainer/'gpu_speed.py').exists():assert digest(trainer/'gpu_speed.py')==helper,'Existing helper is a different revision'
cps=sorted(p for p in (run/'checkpoints').glob('step-*') if p.is_dir());assert cps,'No completed checkpoint'
cp=cps[-1];step=int(cp.name.split('-')[-1]);assert step==status['step'],f'Pause step {status["step"]} != latest checkpoint {step}'
assert json.loads((cp/'manifest.json').read_text())==m,'Checkpoint manifest differs'
for name,h in json.loads((cp/'hashes.json').read_text()).items():assert digest(cp/name)==h,f'Checkpoint integrity failed: {name}'
print(f'Verified checkpoint {cp.name}; {min(1177,step*8)} completed presentations.')
backup=trainer/'run_training.py.prefetch-v1'
if digest(trainer/'run_training.py')==prefetch:
    if backup.exists():assert digest(backup)==prefetch,'Unexpected existing backup'
    else:shutil.copy2(trainer/'run_training.py',backup)
# Write helper first; worker locks prevent a concurrent launch. Retain previous source for rollback.
for name in ('gpu_speed.py','run_training.py'):
    tmp=trainer/f'.{name}.gpu_speed.tmp';shutil.copy2(patch/name,tmp);os.replace(tmp,trainer/name)
assert digest(trainer/'run_training.py')==new and digest(trainer/'gpu_speed.py')==helper
print('Installed optimization runner. Original checkpoint, data and run manifest preserved.')
PY
printf 'Ready for --resume. PAUSE marker retained.\n'
