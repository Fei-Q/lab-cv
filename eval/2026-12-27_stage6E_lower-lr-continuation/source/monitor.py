"""Read-only dashboard; deliberately not covered by immutable science hash."""
import argparse, datetime, json, math, os, statistics, time
from pathlib import Path
DEFAULT=Path(__file__).resolve().parent/'config.json'
def safe(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}
def rr(p):
    try:
        out=[]
        for l in p.read_text().splitlines():
            try:out.append(json.loads(l))
            except ValueError:continue
        return out
    except OSError:return []
def identity_alive(obj):
    if not obj:return None
    try:
        fields=Path(f'/proc/{obj["pid"]}/stat').read_text().rsplit(')',1)[1].split()
        return fields[19]==obj['start_ticks'] and fields[0]!='Z'
    except (OSError,IndexError,KeyError):return False
def bar(frac,width=30):
    n=max(0,min(width,round(frac*width)));return '█'*n+'░'*(width-n)
def duration(sec):
    m=max(0,round(sec/60));return f'{m//60}h {m%60:02d}m'
def timestamp(t):
    return datetime.datetime.fromtimestamp(t).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z') if t else 'not yet'
def stattime(p):
    try:return p.stat().st_mtime
    except OSError:return 0
def monitor(root,now=None):
    now=time.time() if now is None else now
    q=safe(root/'queue_status.json')
    if not q:print('Queue has not started.');return
    stages=q['stages'];done=set(q['completed']);active=q['active']
    train=rr(root/'train_log.jsonl');p=safe(root/'progress.json')
    train_rate=statistics.mean(x['seconds'] for x in train[-20:]) if train else 83.
    eval_rates={'integrated':[],'focused':[]}
    for s in stages:
        if s['kind']=='eval':eval_rates[s['panel']].extend(x['seconds'] for x in rr(Path(s['output']))[-20:])
    rates={k:statistics.mean(v) if v else (4. if k=='focused' else 17.) for k,v in eval_rates.items()}
    queue_alive=identity_alive(q.get('queue_process'));worker_alive=identity_alive(q.get('worker_process'))
    alive_str=lambda v:'YES' if v is True else 'NO' if v is False else 'not assigned'
    print(f'STAGE 6E | {q["status"].upper()} | {len(done)}/{len(stages)} jobs complete')
    print('Dashboard refreshed:',timestamp(now))
    print(f'Queue alive: {alive_str(queue_alive)} | Worker alive: {alive_str(worker_alive)}')
    print()
    est=work=remaining=0.;details=''
    for i,s in enumerate(stages):
        kind=s['kind'];total=s['total'];n=total if i in done else 0
        rate=train_rate if kind=='train' else rates[s['panel']] if kind=='eval' else 90.
        if kind=='train':
            if i not in done:n=min(total,max(p.get('step',0),len(train)))
            if i==active and train:
                last=train[-1];details=f'Latest loss {last["loss"]:.4f} | {rate:.1f} s/update | Peak VRAM {last["peak_reserved_gib"]:.1f} GiB'
        elif kind=='eval':
            logs=rr(Path(s['output']))
            if i not in done:n=min(total,len({x['id'] for x in logs}))
            if logs:rate=statistics.mean(x['seconds'] for x in logs[-20:])
            if i==active:details=f'{rate:.1f} s/case (observed or provisional)'
        if i not in done:remaining+=(total-n)*rate
        est+=total*rate;work+=n*rate
        mark='✓' if i in done else '▶' if i==active else ' '
        print(f'{mark} {s["name"]:<23} {n:>3}/{total:<3} {100*n/total:6.1f}%')
        if i==active:print(f'  [{bar(n/total)}] ETA {duration((total-n)*rate)}')
    print(f'\nOverall approx. [{bar(work/est)}] {100*work/est:.1f}% | ETA {duration(remaining)}')
    if details:print(details)
    if active is not None:
        s=stages[active];start=q.get('active_started',q.get('updated',0));kind=s['kind']
        log=Path(q.get('log_path') or root/'logs'/f'{active:02d}.log')
        # Actual completed optimizer update, eval case or preflight output; log mtime is not a dashboard tick.
        last=0;heartbeat=0
        if kind=='train':
            last=stattime(root/'train_log.jsonl') if train else 0
            heartbeat=p.get('updated',0)
            threshold=max(240.,4*train_rate)
        elif kind=='eval':
            path=Path(s['output']); ep=safe(root/'eval_progress.json')
            last=stattime(path) if rr(path) else 0
            heartbeat=ep.get('updated',0) if ep.get('checkpoint')==f'step-{s["step"]:06d}' and ep.get('panel')==s['panel'] else 0
            threshold=max(180.,5*rates[s['panel']])
        else:
            last=stattime(log)
            threshold=600.
        actual=last or 0
        latest=max(start,last,heartbeat,stattime(log) if kind in ('preflight','report') else 0)
        age=max(0,now-latest)
        print('Last completed work:',timestamp(actual),f'({int(max(0,now-actual))}s ago)' if actual else '')
        if heartbeat:print('Last worker progress:',timestamp(heartbeat),f'({int(max(0,now-heartbeat))}s ago)')
        print(f'No progress for {int(age)}s | warning threshold {int(threshold)}s')
        print('Active log:',log)
        if q['status']=='running':
            if queue_alive is False:print('ERROR: Queue process has exited unexpectedly. Check logs before resuming.')
            elif worker_alive is False:print('WARNING: Worker process not alive; queue may be handling failure.')
            elif age>threshold:print('WARNING: POSSIBLY STALLED. No recent progress; inspect active log and GPU.')
    elif q['status']=='complete':
        print('Completed:',timestamp(q.get('finished',q.get('updated'))))
    if q['status']=='failed':
        print('ERROR: QUEUE FAILED', 'exit code:',q.get('exit_code'))
        print(q.get('error','No error message recorded.'))
        if q.get('error_log') and q['error_log'] not in q.get('error',''):print(q['error_log'])
    print('Queue state last updated:',timestamp(q.get('updated')))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(safe(DEFAULT)['run']));a=p.parse_args();monitor(a.run)
