"""Compact live queue dashboard. Future-stage time estimates are provisional."""
import argparse, statistics, datetime
from common import *

def safe(p):
    try:return read(p)
    except (OSError,ValueError):return {}
def rr(p):
    try:return rows(p)
    except (OSError,ValueError):return []
def bar(frac,width=30):
    n=max(0,min(width,round(frac*width)));return '█'*n+'░'*(width-n)
def duration(sec):
    m=max(0,round(sec/60));return f'{m//60}h {m%60:02d}m'

def monitor(root):
    q=safe(root/'queue_status.json')
    if not q:print('Queue has not started.');return
    stages=q['stages'];done=set(q['completed']);active=q['active'];est=0;work=0;remain=0
    # Use observed step/case averages where available, otherwise prior rough estimates.
    alltrain=[];alleval=[]
    for s in stages:
        if s['kind']=='train':alltrain.extend(x['seconds'] for x in rr(Path(s['run'])/'train_log.jsonl')[-20:])
        elif s['kind']=='eval':alleval.extend(x['seconds'] for x in rr(Path(s['output']))[-20:])
    train_rate=statistics.mean(alltrain) if alltrain else 74.
    eval_rate=statistics.mean(alleval) if alleval else 15.
    print(f'STAGE 6A + 6B QUEUE | {q["status"].upper()}')
    print(f'Jobs: {len(done)}/{len(stages)} complete')
    print()
    details=None
    for i,s in enumerate(stages):
        kind=s['kind'];total=s['total'];n=total if i in done else 0
        rate=train_rate if kind=='train' else eval_rate if kind=='eval' else 90.
        if kind=='train':
            r=Path(s['run']);p=safe(r/'progress.json');logs=rr(r/'train_log.jsonl')
            if i not in done:n=min(total,max(0,p.get('step',0)))
            if logs:rate=statistics.mean(x['seconds'] for x in logs[-10:])
            if i==active:
                last=logs[-1] if logs else {}
                details=f'  Loss: {last.get("loss",0):.4f} | {rate:.1f} s/update | Peak VRAM: {last.get("peak_reserved_gib",0):.1f} GiB'
        elif kind=='eval':
            logs=rr(Path(s['output']))
            if i not in done:n=min(total,len({x['id'] for x in logs}))
            if logs:rate=statistics.mean(x['seconds'] for x in logs[-10:])
            if i==active:details=f'  {rate:.1f} s/case (observed or provisional)'
        est+=total*rate;work+=n*rate;remain+=(total-n)*rate
        mark='✓' if i in done else '▶' if i==active else ' '
        print(f'{mark} {s["name"]:<26} {n:>3}/{total:<3} {100*n/total:6.1f}%')
        if i==active:print(f'  [{bar(n/total)}]  ETA {duration((total-n)*rate)}')
    print()
    print(f'Approx. time-weighted progress: [{bar(work/est)}] {100*work/est:.1f}%')
    print(f'Estimated remaining: {duration(remain)} (rough; future stage rates may differ)')
    if details:print(details.strip())
    print('Status age:',round(time.time()-q['updated']),'s (queue updates at stage boundaries; use log activity for liveness)')
    if q.get('error'):print('ERROR:',q['error'])
    print('Logs:',root/'logs')

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(CFG['run']));a=p.parse_args();monitor(a.run)
