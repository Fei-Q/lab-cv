#!/usr/bin/env python3
"""Read-only live training status; reports real progress, not assumed running."""
import argparse,json,os,shutil,statistics,subprocess,time
from pathlib import Path
import sys
sys.path.insert(0,os.getenv("TRAINER",str(Path.home()/"LabCV_Correction_Training_Run")))
from telemetry import proc_identity

def read(p,default=None):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return default

def records(p):
    try:return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    except (OSError,ValueError):return []

def duration(s):
    if s is None:return 'N/A'
    s=int(max(0,s));return f'{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}'

def show(out):
    s=read(out/'status.json',{});now=time.time();u=records(out/'updates.jsonl');last=u[-1] if u else {};pid=s.get('pid');actual=proc_identity(pid) if pid else None;expected=s.get('identity') or {};live=bool(actual and all(actual.get(k)==expected.get(k) for k in ('start_ticks','boot_id','host')) and actual['proc_state']!='Z');age=now-s.get('updated',now)
    step=s.get('step',0);phase=s.get('phase','not started');target=s.get('target_updates',148);presentations=s.get('presentations',min(step*8,1177));recent=u[-10:];eta=(target-step)*statistics.mean(x['seconds'] for x in recent) if recent else None
    print(f'LabCV correction training | {out.name}\n{out}')
    print(f'Worker: {"LIVE" if live else "NOT LIVE"}  PID: {pid or "N/A"}  stage: {phase}  last progress: {duration(age) if s else "N/A"} ago')
    if live and age>180:print('WARNING: no measured progress for >3 min; long decode/forward/checkpoint possible, inspect logs.')
    if not live and phase not in ('completed','paused','preflight_complete','not started','error'):print('WARNING: worker stopped; status is stale. Check launch log before resume.')
    print(f'Elapsed this session: {duration(now-s["started"]) if "started" in s else "N/A"}  stage: {duration(now-s["stage_started"]) if "stage_started" in s else "N/A"}')
    print(f'Optimizer updates: {step}/{target} ({100*step/target:.1f}%)  examples: {presentations}/{({644:5137,520:4147,396:3157,148:1177}).get(target,s.get("target_presentations",1177))}  training-only ETA: {duration(eta)} (excludes remaining validation and backups)')
    print(f'Operation: {s.get("operation","N/A")}  case: {s.get("current","N/A")}')
    if phase=='training':print(f'Microbatch: {s.get("micro","?")}/{s.get("micro_total","?")}  active update: {s.get("active_step","?")}  input/visual/supervised tokens: {s.get("input_tokens","?")}/{s.get("visual_tokens","?")}/{s.get("supervised_tokens","?")}')
    if phase in ('validation','token_preflight'):print(f'{s.get("tag",phase)}: {s.get("completed",0)}/{s.get("total","?")}  generated tokens: {s.get("generated_current","N/A")}')
    if last:print(f'Last update: loss={last["loss"]:.4f}  lr={last["lr"]:.3g}  grad norm={last["gradient_norm"]:.3f}  duration={last["seconds"]:.1f}s  peak allocated={last["peak_allocated_bytes"]/1024**3:.2f} GiB')
    if recent:print('Recent loss: '+ ' | '.join(f'{r["step"]}:{r["loss"]:.4f}' for r in recent))
    print(f'Cache: {s.get("cache_gib","N/A")} GiB  hits={s.get("cache_hits","N/A")} misses={s.get("cache_misses","N/A")} evictions={s.get("cache_evictions","N/A")}')
    try:
        print('GPU: '+subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader'],text=True,timeout=4).strip())
    except (OSError,subprocess.SubprocessError):print('GPU: unavailable')
    try:
        mem={x.split(':')[0]:x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if ':' in x};print(f'Host available RAM: {int(mem["MemAvailable"])/1024**2:.1f} GiB  load: {os.getloadavg()[0]:.2f}')
    except (OSError,KeyError,ValueError):pass
    if out.exists():print(f'Disk free: {shutil.disk_usage(out).free/1024**3:.1f} GiB')
    print('Checkpoint: '+str(s.get('last_checkpoint') or next(iter(sorted((out/'checkpoints').glob('step-*'),reverse=True)), 'none')))
    b=records(out/'backups.jsonl');print('Latest backup: '+(str(b[-1]) if b else 'none'))
    for p in sorted((out/'validation').glob('*/metrics.json')):
        m=read(p,{})
        if not m:continue
        print(f'{p.parent.name}: step F1@.5={m["step"]["0.5"]["f1"]} | objects={m["objects"]["f1"]} | corrections={m.get("corrections",{}).get("enabled",{}).get("f1","N/A")} | valid={m.get("full_schema_valid",m.get("strict_valid"))}/{m["n"]}')
    err=read(out/'error.json');
    if phase=='error' and err:print('ERROR: '+err['error']+'\n'+err.get('traceback','')[-3500:])
    if (out/'PAUSE').exists():print('PAUSE requested; worker stops at a safe boundary.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--once',action='store_true');p.add_argument('--interval',type=float,default=5);a=p.parse_args()
    while True:
        if not a.once and os.isatty(1):print('\033[2J\033[H',end='')
        show(a.out)
        if a.once:return
        time.sleep(max(1,a.interval))
if __name__=='__main__':main()
