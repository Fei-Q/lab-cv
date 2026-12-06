#!/usr/bin/env python3
"""Read-only pass-level monitor; actual saved passes, not planned cases, drive ETA."""
import argparse,json,os,time,statistics,subprocess
from pathlib import Path
from monitor import Reader,System,bar,dur,stamp,proc_identity,NA

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--once',action='store_true');p.add_argument('--follow',action='store_true');p.add_argument('--interval',type=float,default=3);a=p.parse_args();r=Reader();out=a.out
    if a.interval<=0:raise ValueError('Positive interval required')
    while True:
        s=r.read(out/'status.json');m=r.read(out/'manifest.json');plan=m.get('plan',{});ps=[r.read(f) for f in (out/'passes').glob('*/*.json')];ps=[x for x in ps if x.get('example_id')];cs=[r.read(f) for f in (out/'validation/A3/cases').glob('*.json')];cs=[c for c in cs if c.get('example_id')];n=plan.get('passes');nc=plan.get('cases');pid=s.get('pid');actual=proc_identity(pid) if pid else None;ident=s.get('identity') or {};live=bool(actual and all(actual.get(k)==ident.get(k) for k in ('start_ticks','boot_id','host')) and actual.get('proc_state')!='Z');age=time.time()-s['progress_at'] if 'progress_at' in s else None;phase=s.get('phase','not started');state='terminal' if phase in ('completed','paused','error') else 'running' if live else 'no matching live worker';mean=statistics.mean(x['generation_s']+x.get('prepare_s',0) for x in ps) if ps else None
        if not a.once and not a.follow:print('\033[2J\033[H',end='')
        print('='*76+'\nLABCV A3 | TARGETED NATIVE VIDEO INSPECTION\n'+'='*76);print(f'Run: {out}\nStage: {phase} ({state}), PID: {pid or NA}\nOperation: {s.get("operation",NA)}\nHeartbeat age: {dur(age)}; session elapsed: {dur(time.time()-s["started"]) if "started" in s else NA}')
        if phase=='preprocessing':print('Media preparation: '+bar(s.get('completed'),s.get('total')))
        print('Inference passes:  '+bar(len(ps),n)+'\nFinalized cases:   '+bar(len(cs),nc))
        print(f'Current case: {s.get("current",NA)}   pass: {s.get("pass_number",NA)}/{s.get("case_passes",NA)}  generated: {s.get("generated_current",NA)}')
        print(f'Input/visual tokens: {s.get("input_tokens",NA)} / {s.get("visual_tokens",NA)}')
        print(f'Valid complete passes: {sum(x.get("schema_valid") and x.get("termination")=="eos" for x in ps)}/{len(ps)}  Mean pass time: {dur(mean)}  Inference-only ETA: {dur((n-len(ps))*mean) if n is not None and mean is not None else NA}')
        print(f'Cases using earlier valid draft: {sum(bool(c.get("used_earlier_draft")) for c in cs)}')
        try:
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True,timeout=3).strip();print('GPU (device report): '+gpu)
        except (OSError,subprocess.SubprocessError):print('GPU: N/A')
        if ps:print(f'Peak allocated GPU memory in saved passes: {max(x["peak_allocated_bytes"] for x in ps)/1024**3:.2f} GiB')
        if phase=='error':print('ERROR: '+str(s.get('error','see error.json')))
        c=r.read(out/'comparison.json')
        if c:
            print('\nMatched 50 cases:');print('Model    F1@.5     Objects    Recover    Reject    Damage')
            for tag,x in c['matched_50'].items():
                def pct(v):return f'{100*v:6.1f}%' if v is not None else '   N/A '
                print(f'{tag:5}    {pct(x["step"]["0.5"]["f1"])}    {pct(x["objects"]["f1"])}    {pct(x["recovery"]["rate"])}    {pct(x["rejection"]["rate"])}    {pct(x["damage"]["rate"])}')
        print('='*76,flush=True)
        if a.once or phase=='completed':return
        time.sleep(a.interval)
if __name__=='__main__':main()
