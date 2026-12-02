#!/usr/bin/env python3
"""Read-only terminal dashboard for the v2.10 Blackwell runner (Python stdlib)."""
import argparse, json, math, re, subprocess, time
from pathlib import Path
from collections import defaultdict

FAMILIES = {"A":"Scene / object", "B":"Atomic action", "C":"Temporal grounding", "D":"Verification", "E":"Joint reconstruction", "F":"Procedure"}

def family(k):
    m = re.match(r"^T?([A-F])\d+$", k or "")
    return m.group(1) if m else None

def family_progress(ids, records):
    """Use planned IDs as denominators, completed unique IDs as numerators."""
    by_id = {x.get("example_id"):x for x in records if x.get("example_id") in ids}
    output=[]; estimates=[]
    for g,name in FAMILIES.items():
        planned=[k for k in ids if family(k)==g]
        if not planned: continue
        observed=[by_id[k] for k in planned if k in by_id]
        rate=mean_time(observed,["prepare_s","generation_s"])
        remaining=len(planned)-len(observed)
        if remaining and rate is None: estimates.append(None)
        else: estimates.append(remaining*(rate or 0))
        output.append(bar("  "+g+" "+name,len(observed),len(planned),rate))
    overall=mean_time(list(by_id.values()),["prepare_s","generation_s"])
    known=sum(x for x in estimates if x is not None)
    if any(x is None for x in estimates):
        output.append("  Family-aware ETA: "+duration(known)+" for timed families; other families not yet timed")
    else: output.append("  Family-aware ETA: "+duration(known))
    if overall is not None: output.append("  Pooled-rate ETA: "+duration((len(ids)-len(by_id))*overall)+" (rough; task lengths vary)")
    ended=sum(x.get("termination")=="eos" for x in by_id.values())
    limited=sum(x.get("termination")=="generation_limit" for x in by_id.values())
    output.append(f"  EOS: {ended} | Generation limit: {limited} | Completed: {len(by_id)}")
    return output

def load(p, default=None):
    try: return json.loads(p.read_text())
    except (OSError, ValueError): return default

def rows(p):
    out=[]
    try:
        with p.open() as f:
            for line in f:
                try: out.append(json.loads(line))
                except ValueError: pass # writer may not have flushed full line yet
    except OSError: pass
    return out

def newest(p, pattern='*'):
    paths=list(p.glob(pattern)); return max(paths,key=lambda x:x.stat().st_mtime,default=None)

def duration(s):
    if s is None or not math.isfinite(s): return 'estimating...'
    s=max(0,int(s)); return f'{s//3600}h {s%3600//60:02}m {s%60:02}s'

def bar(label,n,total,rate=None):
    if not total: return f'{label}: {n} processed (total unavailable)'
    frac=min(1,n/total); filled=int(frac*32)
    eta=duration((total-n)*rate if rate is not None else (0 if n>=total else None))
    return f'{label:20s} [{"#"*filled}{"-"*(32-filled)}] {n:>5}/{total:<5} {frac:6.1%}   ETA {eta}'

def mean_time(items, keys):
    vals=[sum(x.get(k,0) for k in keys) for x in items if all(k in x for k in keys)]
    return sum(vals)/len(vals) if vals else None

def cmd(args):
    try: return subprocess.check_output(args,text=True,stderr=subprocess.DEVNULL,timeout=3).strip()
    except (OSError,subprocess.SubprocessError): return ''

def stamp(path):
    """Compare UTC timestamps, ignoring recovery prefixes and normalizing fractions."""
    m=re.search(r'(\d{8}T\d{6})(\d{0,6})Z$',path.name)
    return m.group(1)+m.group(2).ljust(6,'0') if m else ''

def latest_stamped(directory):
    return max((p for p in directory.glob('*') if p.is_dir() and stamp(p)),key=stamp,default=None)

def live_commands(root):
    """Inspect local Linux process arguments without exposing credentials or command text."""
    out=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args=[x.decode(errors='replace') for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
        except OSError: continue
        if len(args)<2: continue
        # Runner launches Python with an absolute script path as argv[1].
        script=Path(args[1])
        if not script.is_absolute() or not script.is_relative_to(root): continue
        if script.name not in ('probe_processor.py','infer.py','train.py','labcv_v210_gpu_run.py','recover_pilot.py'): continue
        def flag(k):
            try: return args[args.index(k)+1]
            except (ValueError,IndexError): return None
        target=flag('--out')
        out.append({'script':script.name,'out':Path(target) if target else None,'split':flag('--split'),'stage':flag('--stage'),'condition':flag('--condition')})
    return out

def active_selection(root, processes):
    run=latest_stamped(root/'runs'); audit=latest_stamped(root/'token_audits')
    # Active training or generation takes precedence over all historical audits.
    for p in processes:
        dest=p['out']
        if p['script'] in ('train.py','infer.py') and dest and dest.parent.parent==root/'runs':
            return dest.parent,audit,False,dest.name
    # A genuine processor audit can occur before a run or within a training release.
    for p in processes:
        dest=p['out']
        if p['script']=='probe_processor.py' and dest and dest.parent.parent==root/'runs':
            return dest.parent,audit,False,dest.stem
        if p['script']=='probe_processor.py' and dest and dest.parent.parent==root/'token_audits':
            return run,dest.parent,True,None
    # Never let a completed recovery audit override a later run. No live process
    # means a newer unfinished report is historical, not proof of ongoing work.
    return run,audit,False,None

class Dashboard:
    def __init__(self,root,session):
        self.root=root; self.session=session; self.observed={}
    def observed_rate(self,key,n):
        now=time.monotonic(); first=self.observed.setdefault(key,(now,n)); elapsed=now-first[0]; delta=n-first[1]
        return elapsed/delta if delta>0 else None
    def render(self):
        root=self.root.resolve(); processes=live_commands(root)
        run,audit,audit_active,live_stage=active_selection(root,processes)
        status=load(run/'workflow_status.json',{}) if run else {}
        lines=['LAB-CV v2.10 | '+time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'Read-only monitor | Ctrl+C exits monitor only','']
        gpu=cmd(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'])
        lines+=['GPU: '+(gpu or 'query unavailable'),'']
        if audit_active:
            lines+=['STAGE: processor token audit (CPU; before training)',f'Audit: {audit}']
            pane=cmd(['tmux','capture-pane','-p','-t',self.session,'-S','-3000'])
            found={m.group(1) for m in re.finditer(r'^([A-Z][A-Z]?\d+)\s+\d+\s+\d+\s+\d+\s*$',pane,re.M)}
            recovery=audit.name.startswith('boundary_recovery_')
            for split,idsfile in [('train','p0_ids.json'),('valid','valid_ids.json')]:
                ids=load(run/idsfile,[]) if run else []
                if recovery and split=='train':
                    lines.append(bar('train audit (reused)',len(ids),len(ids))); continue
                if recovery and split=='valid':
                    remaining=[k for k in ids if family(k)=='F']
                    report=load(audit/'valid_F_only.json',{})
                    actual=report.get('results',[])
                    n=len(actual) if actual else len(found.intersection(remaining))
                    rate=mean_time(actual,['seconds']) if actual else self.observed_rate((str(audit),split),n)
                    lines.append(bar('valid F audit',n,len(remaining),rate))
                    lines.append(f'  A-E reused: {len(ids)-len(remaining)}; F newly audited: {n}')
                    continue
                report=load(audit/(split+'.json'),{})
                actual=report.get('results',[]); n=len(actual) if actual else len(found.intersection(ids))
                rate=mean_time(actual,['seconds']) if actual else self.observed_rate((str(audit),split),n)
                lines.append(bar(split+' audit',n,len(ids),rate))
            lines+=['Audit ETA uses newly observed completions; tmux history may omit older rows.']
            if pane: lines+=['','Recent terminal output:',*pane.splitlines()[-5:]]
            return '\n'.join(lines)
        if not run: return '\n'.join(lines+['No run found.'])
        done=status.get('completed',[]); logs=list((run/'logs').glob('*.txt')); log=max(logs,key=lambda p:p.stat().st_mtime,default=None)
        stage=live_stage or (log.stem if log else 'initializing')
        if live_stage and (run/'logs'/f'{live_stage}.txt').is_file(): log=run/'logs'/f'{live_stage}.txt'
        result=status.get('result'); lines += [f'Run: {run.name}',f'Mode: {status.get("mode","unknown")}  |  Stage: {stage}',f'Status: {result or ("active workload detected" if live_stage else "last recorded state; no active training/inference detected")}']
        if status.get('error'): lines.append('Error: '+status['error'])
        transfers=load(run/'.epoch_transfer/status.json',{})
        if transfers:
            entries=transfers.get('epochs',{})
            uploaded=sum(x.get('status')=='uploaded' for x in entries.values())
            lines.append(f'  Drive epoch uploads: {uploaded}/{len(entries)} attempted | latest recovery step: {transfers.get("latest_resume_step") or "pending"}')
            for step,x in sorted(entries.items(),key=lambda z:int(z[0])):
                lines.append(f'    Epoch {x["epoch"]}: {x["status"]} (attempts={x["attempts"]})')
            if transfers.get('resume_error'): lines.append('  Recovery upload retry pending')
        cfg=load(run/'train_config.json',{}); acc=cfg.get('accumulation',8)
        lines+=['','PHASE PROGRESS']
        if status.get('reused_pilot'):
            lines.append('Prior P0 and both frozen baselines verified/reused; no regeneration.')
        if live_stage in ('train_processor_audit','valid_processor_audit'):
            split=live_stage.split('_')[0]; ids=load(run/(split+'_ids.json'),[])
            audit_log=run/'logs'/(live_stage+'.txt')
            try: found={m.group(1) for m in re.finditer(r'^([A-Z][A-Z]?\d+)\s+\d+\s+\d+\s+\d+\s*$',audit_log.read_text(),re.M)}
            except OSError: found=set()
            n=len(found.intersection(ids));rate=self.observed_rate((str(run),live_stage),n)
            lines.append(bar(split+' release audit',n,len(ids),rate))
        cache=root/'cache'/'decoded_rgb'
        if cache.is_dir():
            size=sum(p.stat().st_size for p in cache.glob('*/rgb.npy') if p.is_file())
            lines.append(f'Local RGB cache: {size/2**30:.2f} GiB / {status.get("rgb_cache_gib","?")} GiB configured cap')
        if status.get('mode') in ('pilot','full','train','exploratory'):
            vids=load(run/'valid_ids.json',[]); total=2*len(vids)
            if total:
                nn=sum(len({x.get('example_id') for x in rows(run/k/'responses.jsonl')} & set(vids)) for k in ('B2','B1'))
                lines.append(bar('Combined B2 + B1',nn,total))
                # Use task-specific timings from both conditions only for a rough cross-condition ETA.
                rr_all=[x for k in ('B2','B1') for x in rows(run/k/'responses.jsonl') if x.get('example_id') in vids]
                remaining=[]; missing=[]
                for g in FAMILIES:
                    n_expected=2*sum(family(k)==g for k in vids)
                    seen=[x for x in rr_all if family(x.get('example_id'))==g]
                    n_left=max(0,n_expected-len(seen)); rate=mean_time(seen,['prepare_s','generation_s'])
                    if n_left and rate is None: missing.append(g)
                    elif n_left: remaining.append(n_left*rate)
                lines.append('  Combined inference ETA: '+duration(sum(remaining))+(' + untimed '+','.join(missing) if missing else '')+' (pooled by family; excludes evaluation/backup)')
        for label,idsfile in [('P0','p0_ids.json'),('B2_smoke','smoke_valid_ids.json'),('B2','valid_ids.json'),('B1','valid_ids.json'),('T0','t0_ids.json'),('T0_generation','t0_ids.json'),('M1','train_ids.json')]:
            ids=load(run/idsfile,[]); out=run/label
            if not ids: continue
            if label=='B2' and status.get('mode')=='smoke': continue
            if label=='B1' and status.get('mode')=='smoke': continue
            if label in ('P0','T0','M1'):
                if label=='P0' and status.get('mode') in ('train','exploratory'): continue
                if label!='P0' and not out.exists() and status.get('mode') in ('pilot','smoke'): continue
                mb=rows(out/'microbatches.jsonl'); updates=rows(out/'updates.jsonl'); spec=cfg.get('stages',{}).get(label,{})
                if label=='P0': total=len(ids); n=len(mb); rate=mean_time(mb,['prepare_s','forward_backward_s'])
                else:
                    total=spec.get('updates') or math.ceil(len(ids)/acc)*spec.get('epochs',0); n=updates[-1]['step'] if updates else 0; rate=mean_time(updates[-40:],['seconds'])
                lines.append(bar(label+(' examples' if label=='P0' else ' updates'),n,total,rate))
                if label=='M1' and mb:
                    ep=mb[-1]['epoch']; epmb=[x for x in mb if x['epoch']==ep]; maximum=spec.get('epochs',0)
                    lines.append(bar(f'  Epoch {ep}/{maximum}',len(epmb),len(ids),mean_time(epmb,['prepare_s','forward_backward_s'])))
                    for g,name in FAMILIES.items():
                        planned=[k for k in ids if family(k)==g]; observed=[x for x in epmb if family(x.get('example_id'))==g]
                        if planned: lines.append(bar('    '+g+' '+name,len(observed),len(planned),mean_time(observed,['prepare_s','forward_backward_s'])))
                    tokens=sum(x['supervised_tokens'] for x in epmb); loss=sum(x['loss_sum'] for x in epmb)/tokens if tokens else None
                    if loss is not None: lines.append(f'  Epoch running token-weighted loss: {loss:.5f}')
                    v=newest(out,'validation-*'); state=load(out/'monitor_state.json',{})
                    if v:
                        rr=rows(v/'responses.jsonl'); vids=load(run/'valid_ids.json',[]); lines.append(bar('  Latest validation',len(rr),len(vids),mean_time(rr,['prepare_s','generation_s'])))
                        lines.extend(family_progress(vids,rr))
                    for h in state.get('history',[]):
                        lines.append(f'  Epoch {h["epoch"]:2d}: {state.get("metric","score")}={h.get("score",h.get("f1",0)):.4f}  strict E F1={h.get("strict_e_f1",h.get("f1",0)):.4f}  loss={h.get("train_loss",float("nan")):.4f}')
                        if h.get("composite_dimensions"):lines.append("    "+" | ".join(f"{k}={v:.3f}" for k,v in h["composite_dimensions"].items()))
                    if state.get('best'): lines.append(f'  Best score {state["best"].get("score",state["best"].get("f1",0)):.4f} | plateau {state.get("epochs_without_improvement",0)}/{state.get("patience","?")}')
                    lines.append('  Update ETA excludes validation/checkpoint time; early stopping may shorten run.')
            else:
                if label=='T0_generation' and not out.exists() and status.get('mode') in ('pilot','smoke'): continue
                rr=rows(out/'responses.jsonl'); rr=list({x.get('example_id'):x for x in rr if x.get('example_id') in ids}.values()); lines.append(bar(label+' generation',len(rr),len(ids),mean_time(rr,['prepare_s','generation_s'])))
                if out.exists() or stage==label:
                    lines.extend(family_progress(ids,rr))
                if rr: lines.append(f'  Last: {rr[-1].get("example_id")} | {rr[-1].get("generated_tokens")} generated tokens | {rr[-1].get("generation_s",0):.1f}s generation')
        lines+=['','ETA based on measured processing times, not guaranteed wall-clock time.','Recent log: '+(str(log) if log else 'none')]
        if log:
            try:
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-5000)); lines.extend(f.read().decode(errors='replace').splitlines()[-6:])
            except OSError: pass
        return '\n'.join(lines)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/mnt/disks/labcv'));p.add_argument('--session',default='labcv');p.add_argument('--interval',type=float,default=3);p.add_argument('--once',action='store_true');a=p.parse_args(); d=Dashboard(a.root,a.session)
    try:
        while True:
            text=d.render(); print(('' if a.once else '\033[2J\033[H')+text,flush=True)
            if a.once:break
            time.sleep(max(1,a.interval))
    except KeyboardInterrupt: pass
if __name__=='__main__':main()
