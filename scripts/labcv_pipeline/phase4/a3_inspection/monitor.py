#!/usr/bin/env python3
"""Read-only Phase III/IV dashboard. Linux /proc; optional NVML; no torch imports."""
import argparse, collections, datetime, json, math, os, shutil, statistics, subprocess, sys, time
from pathlib import Path
from telemetry import proc_identity
NA='N/A'
TERMINAL={'completed','complete','preflight_complete','build_complete','validation_complete','inventory_only_complete','paused','ordinary_performance_guard','failed','error'}
# Stages may have substantial blocking I/O. These are suspicion thresholds, never kill criteria.
LIMITS={'loading':600,'preprocessing':300,'smoke':300,'training':180,'validation':300,'baseline':180,'checkpoint':300,'backup':660,'inventory':600,'window_inventory':300,'selecting':600,'building':180,'extracting_frames':900,'validating':300,'selection_complete':300,'inventory_complete':300}

def get(d,*keys,default=None):
    for k in keys:
        if not isinstance(d,dict):return default
        d=d.get(k)
    return d if d is not None else default

def shown(v):return NA if v is None else v
def num(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def fmt(v,fmtstr='.2f'):return format(v,fmtstr) if num(v) else NA
def pct(v):return f'{100*v:6.1f}%' if num(v) else NA
def ratio(a,b):return a/b if num(a) and num(b) and b>0 else None
def dur(v):
    if not num(v) or v<0:return NA
    h,r=divmod(int(v),3600);m,s=divmod(r,60);return f'{h:02d}:{m:02d}:{s:02d}'
def stamp(v):
    if not num(v):return NA
    try:return datetime.datetime.fromtimestamp(v).astimezone().strftime('%m-%d %H:%M:%S %Z')
    except (OSError,ValueError,OverflowError):return NA
def bar(a,b,width=26):
    r=ratio(a,b)
    if r is None:return NA
    n=max(0,min(width,int(r*width)));return f'[{"="*n}{"."*(width-n)}] {pct(r)} ({a}/{b})'
def mean(v):
    v=[x for x in v if num(x) and x>=0];return statistics.mean(v) if v else None
def eta_count(done,total,elapsed):return (total-done)*elapsed/done if num(done) and num(total) and num(elapsed) and total>=done>0 else None

class Reader:
    """Cache unchanged JSON/JSONL files. Ignore incomplete last JSONL record, retry on change."""
    def __init__(self):self.cache={};self.issues=[]
    def read(self,p,lines=False):
        p=Path(p);key=(p,lines)
        try:
            st=p.stat();sig=(st.st_ino,st.st_size,st.st_mtime_ns)
            if key in self.cache and self.cache[key][0]==sig:return self.cache[key][1]
            raw=p.read_text(errors='replace')
            if lines:
                data=[]
                parts=raw.splitlines()
                for i,line in enumerate(parts):
                    if not line.strip():continue
                    if i==len(parts)-1 and not raw.endswith('\n'):continue
                    try:data.append(json.loads(line))
                    except ValueError:self.issues.append(f'Malformed record {p.name}:{i+1}')
                data=[r for r in data if isinstance(r,dict)]
            else:data=json.loads(raw)
            self.cache[key]=(sig,data);return data
        except FileNotFoundError:return [] if lines else {}
        except (OSError,ValueError) as e:
            self.issues.append(f'{p.name}: {e}');return [] if lines else {}

class System:
    def __init__(self):self.cpu_prev=None;self.nvml=None;self.last_gpu=0;self.gpu=[];self.disk_cache={}
    def cpu(self):
        try:
            q=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]));total=sum(q);idle=q[3]+q[4];old=self.cpu_prev;self.cpu_prev=(total,idle)
            return 1-(idle-old[1])/(total-old[0]) if old and total>old[0] else None
        except (OSError,ValueError,IndexError):return None
    def ram(self):
        try:
            d={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()};return d['MemTotal']-d['MemAvailable'],d['MemTotal']
        except (OSError,KeyError,ValueError):return None,None
    def gpu_info(self,pid):
        if time.monotonic()-self.last_gpu<4:return self.gpu
        self.last_gpu=time.monotonic();rows=[]
        try:
            import pynvml as n
            if self.nvml is None:n.nvmlInit();self.nvml=n
            for i in range(n.nvmlDeviceGetCount()):
                h=n.nvmlDeviceGetHandleByIndex(i);name=n.nvmlDeviceGetName(h);name=name.decode() if isinstance(name,bytes) else name
                handles=[(h,'physical GPU')]
                try:
                    if n.nvmlDeviceGetMigMode(h)[0]:
                        for j in range(n.nvmlDeviceGetMaxMigDeviceCount(h)):
                            try:
                                mh=n.nvmlDeviceGetMigDeviceHandleByIndex(h,j)
                                ps=n.nvmlDeviceGetComputeRunningProcesses(mh)
                                if any(x.pid==pid for x in ps):handles.append((mh,'process MIG instance'))
                            except n.NVMLError:pass
                except n.NVMLError:pass
                for dev,scope in handles:
                    try:m=n.nvmlDeviceGetMemoryInfo(dev);mem=f'{m.used/2**30:.2f}/{m.total/2**30:.2f} GiB'
                    except n.NVMLError:mem=NA
                    try:u=f'{n.nvmlDeviceGetUtilizationRates(dev).gpu}%'
                    except n.NVMLError:u=NA
                    rows.append(f'{name} ({scope}): memory {mem}; utilization {u}')
        except Exception:
            try:
                r=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True,timeout=2,stderr=subprocess.DEVNULL)
                rows=[f'{l} (physical GPU; not MIG allocation)' for l in r.strip().splitlines() if l]
            except (OSError,subprocess.SubprocessError):pass
            try:
                r=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader'],text=True,timeout=2,stderr=subprocess.DEVNULL)
                rows.extend('Process GPU memory: '+l+'; MIG total/utilization N/A' for l in r.splitlines() if l.split(',')[0].strip()==str(pid))
            except (OSError,subprocess.SubprocessError):pass
        self.gpu=rows or ['GPU: N/A'];return self.gpu
    def storage(self,p):
        parent=p
        while not parent.exists() and parent!=parent.parent:parent=parent.parent
        try:d=shutil.disk_usage(parent);free=f'{d.free/2**30:.1f}/{d.total/2**30:.1f} GiB free'
        except OSError:free=NA
        # Do not traverse large datasets every refresh. du is bounded and throttled.
        old=self.disk_cache.get(p);now=time.monotonic()
        if old is None or now-old[0]>=60:
            try:
                b=int(subprocess.check_output(['du','-s','-B1',str(p)],text=True,timeout=1,stderr=subprocess.DEVNULL).split()[0]);old=(now,b)
            except (OSError,ValueError,IndexError,subprocess.SubprocessError):old=(now,None)
            self.disk_cache[p]=old
        return free, f'{old[1]/2**30:.2f} GiB (last scan)' if old and num(old[1]) else NA

def identity(s):
    pid=s.get('pid');record=s.get('identity')
    if not isinstance(pid,int) or pid<=0:return 'absent'
    actual=proc_identity(pid)
    if not actual or actual['proc_state']=='Z':return 'dead'
    if record:
        if any(record.get(k)!=actual.get(k) for k in ('start_ticks','boot_id','host')):return 'mismatch'
        return 'stopped' if actual['proc_state'] in ('T','t') else 'verified'
    try:
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');name=any(Path(os.fsdecode(x)).name in ('train.py','prepare.py') for x in cmd if x)
        # Legacy status has no process identity. Reject obviously newer PID if start time available.
        boot=next(int(l.split()[1]) for l in Path('/proc/stat').read_text().splitlines() if l.startswith('btime '));start=boot+actual['start_ticks']/os.sysconf('SC_CLK_TCK');recorded=s.get('started',s.get('updated',s.get('updated_unix')))
        if not name or (num(recorded) and start>recorded+3):return 'mismatch'
        return 'legacy stopped' if actual['proc_state'] in ('T','t') else 'legacy unverified'
    except (OSError,ValueError,StopIteration):return 'unverified'

def classify(s,ident,age,marker=False):
    phase=s.get('phase',s.get('stage'))
    if phase in ('error','failed'):return 'FAILED WITH EXCEPTION'
    if phase in ('paused','ordinary_performance_guard'):return 'PAUSED'
    if phase in ('completed','complete','preflight_complete','build_complete','validation_complete','inventory_only_complete') or (phase=='inventory_complete' and ident in ('dead','absent') and not s.get('identity')):return 'COMPLETED' if phase in ('completed','complete') else phase.upper().replace('_',' ')
    if not s:return 'COMPLETED (marker)' if marker else 'NOT YET STARTED'
    if ident=='mismatch':return 'STALE STATUS / PID REUSED'
    if ident in ('dead','absent'):return 'COMPLETED (marker)' if marker else 'PROCESS TERMINATED / STALE STATUS'
    if ident in ('stopped','legacy stopped'):return 'PAUSED (OS process stopped)'
    if num(age) and age>LIMITS.get(phase,300):return 'RUNNING / POSSIBLY STALLED'
    return 'RUNNING (recent progress)' if num(age) else 'RUNNING (progress unknown)'

def valid_metrics(m):return isinstance(m,dict) and num(m.get('n')) and isinstance(m.get('step'),dict)
def metric_table(metrics):
    if not metrics:return ['No completed metrics yet.']
    def line(tag,m):
        def f(*p):return pct(get(m,*p))
        n=m['n'];damage=get(m,'damage','rate');ret=1-damage if num(damage) else None
        rec=get(m,'recovery');rej=get(m,'rejection');corr=None
        if all(isinstance(q,dict) and num(q.get('numerator')) and num(q.get('denominator')) for q in (rec,rej)):corr=ratio(rec['numerator']+rej['numerator'],rec['denominator']+rej['denominator'])
        vs=f"{m.get('strict_valid',NA)}/{n}";eos=NA if tag=='B0' else f"{m.get('eos',NA)}/{n}"
        return f'{tag:<10} {f("step","0.3","f1"):>7} {f("step","0.5","f1"):>7} {f("step","0.7","f1"):>7} {f("objects","f1"):>7} {f("sequence_accuracy"):>7} {f("recovery","rate"):>7} {f("rejection","rate"):>7} {pct(ret):>7} {pct(corr):>7} {pct(damage):>7} {f("repeat_flag","rate"):>7} {vs:>7} {eos:>7}'
    return ['Checkpoint     F1.3    F1.5    F1.7     Obj     Seq Recover  Reject  Retain Correct  Damage  Repeat   Valid     EOS',*[line(t,m) for t,m in metrics.items()], 'Correct = (recovered misses + rejected false positives) / eligible specialist errors; repeat = repeat-flag recall.']

def dashboard(out,reader,system,now=None,resources=True):
    now=time.time() if now is None else now;s=reader.read(out/'status.json');mf=reader.read(out/'manifest.json');cfg=mf.get('config',{});marker=reader.read(out/'completed.json');summary=reader.read(out/'summary.json');attempt=reader.read(out/'launch_status.json');ident=identity(s);phase=s.get('phase',s.get('stage','unknown'));updated=s.get('updated',s.get('updated_unix'));age=max(0,now-updated) if num(updated) else None
    if attempt and num(attempt.get('started')) and (not num(updated) or attempt['started']>updated) and ident not in ('verified','legacy unverified','stopped','legacy stopped'):
        # Launch failure before the runner obtains its lock / writes status.
        s=attempt;ident=identity(s);phase=s.get('phase','starting');updated=s.get('updated');age=max(0,now-updated) if num(updated) else None
    state=classify(s,ident,age,bool(marker));live=ident in ('verified','legacy unverified','unverified','stopped','legacy stopped');terminal=state.startswith(('COMPLETED','FAILED','PAUSED','PROCESS TERMINATED','STALE')) or phase in TERMINAL and not live
    if phase=='preprocessing_complete' and not live:state='PREFLIGHT COMPLETE (CPU media prepared)';terminal=True
    if phase=='inventory_complete' and live:state='RUNNING (inventory complete)';terminal=False
    events=reader.read(out/'events.jsonl',True);session=s.get('session');current=[e for e in events if e.get('session')==session] if session else [];ends=[e for e in current if e.get('event')=='stage_end'];stage_times=collections.defaultdict(float)
    for e in ends:
        if num(e.get('seconds')):stage_times[e.get('stage','?')]+=e['seconds']
    start=s.get('started');elapsed=(updated if terminal and num(updated) else now)-start if num(start) else None;stage_elapsed=(updated if terminal and num(updated) else now)-s['stage_started'] if num(s.get('stage_started')) else None
    lines=['LABCV | REAL-TIME RUN STATUS','='*75,f'Run: {out.name}   Directory: {out}',f'Status: {state}   PID: {s.get("pid",NA)} ({ident})',f'Stage: {phase.upper()}   Operation: {s.get("operation",NA)}',f'Start: {stamp(start)}   Elapsed (this session): {dur(elapsed)}   Stage elapsed: {dur(stage_elapsed)}',f'Last progress: {stamp(updated)}   Age: {dur(age)} (progress heartbeat; not synthetic timer)']
    if live and num(start):lines.append(f'Process session runtime: {dur(now-start)}')
    lines.append('Completed stage time (this session): '+(', '.join(f'{k} {dur(v)}' for k,v in stage_times.items()) or NA))
    updates=reader.read(out/'updates.jsonl',True);micro=reader.read(out/'microbatches.jsonl',True);backups=reader.read(out/'backups.jsonl',True);metrics={}
    for p in sorted((out/'validation').glob('*/metrics.json')):
        m=reader.read(p)
        if valid_metrics(m):metrics[p.parent.name]=m
    if s.get('kind')=='evaluation' or mf.get('schema')=='phase4-full-validation-v1':
        tags=mf.get('evaluation_tags',s.get('evaluation_tags',[]));nval=len(mf.get('validation_ids',[])) or s.get('validation_total');bytag={tag:[reader.read(p) for p in (out/'validation'/tag/'cases').glob('*.json')] for tag in tags};bytag={tag:[c for c in cs if c.get('example_id')] for tag,cs in bytag.items()};allcases=[c for cs in bytag.values() for c in cs];counts=mf.get('plan',{}).get('per_config',{});target=sum(counts.values()) if counts else nval*len(tags) if num(nval) else None;reuse=sum(c.get('evaluation_origin')=='reused_training_screen' for c in allcases);new=[c for c in allcases if c.get('evaluation_origin')=='new_generation'];planned=mf.get('plan',{}).get('new_generations');avg=mean([c['generation_s']+c.get('prepare_s',0) for c in new if num(c.get('generation_s'))]);remaining=max(0,planned-len(new)) if num(planned) else None
        tag=s.get('tag');cases=bytag.get(tag,[]);stage_avg=mean([c['generation_s']+c.get('prepare_s',0) for c in cases if c.get('evaluation_origin')=='new_generation' and num(c.get('generation_s'))]);stage_eta=(counts.get(tag,nval)-len(cases))*stage_avg if num(nval) and stage_avg is not None and phase=='validation' else None;overall=remaining*avg if num(remaining) and avg is not None else None
        lines+=['','VISUAL EXPERIMENT 1 (no optimizer updates)' if mf.get('schema')=='phase4-visual-exp1-v1' else 'FULL VALIDATION (no optimizer updates)',bar(len(allcases),target),f'Historical responses reused: {reuse}   New inference: {bar(len(new),planned)}',f'Checkpoint: {tag or NA}   Case: {s.get("current",NA)}   Condition: {s.get("condition",NA)} / {s.get("view",NA)}']
        for tg in tags:lines.append(f'  {tg:<10} {bar(len(bytag[tg]),counts.get(tg,nval))}')
        lines += [f'Generated tokens (current): {s.get("generated_current",NA)}   Last case: {s.get("last_case",NA)}',f'Current checkpoint valid/invalid/truncated: {sum(c.get("schema_valid") is True for c in cases)}/{sum(c.get("schema_valid") is False for c in cases)}/{sum(c.get("termination")=="generation_limit" for c in cases)}',f'New inference mean prepare+generation: {dur(avg)} / case; cases/min: {fmt(60/avg if avg else None)}',f'Current-checkpoint inference ETA (~): {dur(stage_eta) if not terminal else NA}',f'Remaining inference ETA (~; excludes model loading and report/backup): {dur(overall) if not terminal else NA}',f'Pending evaluations: {", ".join(tg for tg in tags if tg not in metrics) or "none"}']
        if phase in ('preprocessing','preprocessing_complete'):
            lines.append('Source media jobs: '+bar(s.get('completed'),s.get('total')))
        lines+=['','COMPLETED EVALUATIONS',*metric_table(metrics)]
    elif cfg or updates or s.get('kind')=='training':
        step=max([int(u['step']) for u in updates if num(u.get('step'))]+[0]);total=s.get('target_updates');ep_total=s.get('epochs',cfg.get('planned_max_epochs',cfg.get('epochs')));per=s.get('updates_per_epoch') or (total//ep_total if num(total) and num(ep_total) and ep_total else None);ep=s.get('epoch') or (min(ep_total,step//per+1) if per and ep_total else None);per_examples=s.get('examples_per_epoch',cfg.get('examples_per_epoch'));target_examples=s.get('target_examples') or (sum(len(e) for e in mf['epoch_sample_ids']) if isinstance(mf.get('epoch_sample_ids'),list) else None) or (per_examples*ep_total if num(per_examples) and num(ep_total) else None)
        committed=sum(1 for r in micro if num(r.get('step')) and r['step']<=step);active=sum(1 for r in micro if r.get('step')==step+1);latest=updates[-1] if updates else {};last_micro=micro[-1] if micro else {};roll=updates[-10:];weight=sum(r.get('tokens',0) for r in roll);rolling=sum(r.get('loss',0)*r.get('tokens',0) for r in roll)/weight if weight else None
        avg=mean([u.get('seconds') for u in roll]);rate=ratio(60*committed,sum(u.get('seconds',0) for u in updates));train_eta=(total-step)*avg if num(total) and avg is not None else None;epoch_done=step-(ep-1)*per if num(ep) and per else None;epoch_eta=max(0,per-epoch_done)*avg if num(epoch_done) and avg is not None else None
        lines+=['','TRAINING (committed optimizer updates)',bar(step,total),f'Epoch: {ep or NA}/{ep_total or NA}   Current epoch: {bar(epoch_done,per)}',f'Examples committed: {bar(committed,target_examples)}; processed incl. current update {committed+active}   Current update microbatches finished: {active if phase=="training" and not terminal else NA}/{s.get("micro_total",cfg.get("accumulation",NA)) if phase=="training" and not terminal else NA}',f'Current case: {s.get("current",NA)}   Variant: {s.get("condition",NA)} / {s.get("view",NA)}',f'Update loss: {fmt(latest.get("loss"),".5f")}   Rolling token-weighted (10 updates): {fmt(rolling,".5f")}   LR used: {fmt(latest.get("lr"),".3g")}   Gradient norm (preclip): {fmt(latest.get("gradient_norm"),".4f")}',f'Last completed microbatch: input {last_micro.get("input_tokens",NA)}, visual {last_micro.get("visual_tokens",NA)}, supervised {last_micro.get("tokens",NA)}; update supervised tokens {latest.get("tokens",NA)}',f'Current input/visual/target tokens: {shown(s.get("input_tokens"))} / {shown(s.get("visual_tokens"))} / {shown(s.get("supervised_tokens"))} (last reported)',f'Avg update (last 10): {dur(avg)}   Examples/min (update time): {fmt(rate)}   Epoch training-only ETA: {dur(epoch_eta) if not terminal else NA}',f'Training-only ETA (~): {dur(train_eta) if not terminal else NA}']
        if per:
            for e in sorted({u.get('epoch') for u in updates if isinstance(u.get('epoch'),int)}):
                q=[u for u in updates if u.get('epoch')==e];n=sum(u.get('tokens',0) for u in q)
                if len(q)>=per and n:lines.append(f'  Epoch {e} mean token-weighted update loss: {sum(u["loss"]*u["tokens"] for u in q)/n:.5f}')
        # Remaining validation/backup/checkpoint overhead only where observed. No estimate from training alone.
        required=((["E3"] if mf.get('schema')=='phase4-run-v1' or s.get('kind')=='training' else ['M0'])+[f'epoch-{i:02d}' for i in range(1,ep_total+1)]) if isinstance(ep_total,int) and s.get('mode','training')=='training' else [];pending=[t for t in required if t not in metrics];nval=len(mf.get('validation_ids',[])) or s.get('validation_total');samples=[]
        for t in metrics:
            if t!='B0':samples.extend(reader.read(p) for p in (out/'validation'/t/'cases').glob('*.json'))
        tag=s.get('tag');cases=[reader.read(p) for p in (out/'validation'/str(tag)/'cases').glob('*.json')] if tag and phase in ('validation','baseline') else [];cases=[c for c in cases if c.get('example_id')];done=len(cases);val_avg=mean([c['generation_s']+c.get('prepare_s',0) for c in samples+cases if num(c.get('generation_s'))]);val_eta=(nval-done)*val_avg if num(nval) and val_avg is not None and phase=='validation' else None
        if phase in ('validation','baseline'):
            lines+=['','VALIDATION',f'Checkpoint: {tag}   Case: {s.get("current",NA)}   Condition: {s.get("condition",NA)}',bar(done,nval),f'Generated tokens (current): {s.get("generated_current",NA)}   Last case: {s.get("last_case",NA)}',f'Valid/invalid/truncated: {sum(c.get("schema_valid") is True for c in cases) if phase=="validation" else NA}/{sum(c.get("schema_valid") is False for c in cases) if phase=="validation" else NA}/{sum(c.get("termination")=="generation_limit" for c in cases)}   Mean measured case time: {dur(val_avg)}   Validation ETA (~): {dur(val_eta)}']
        ck_avg=mean([e.get('seconds') for e in ends if e.get('stage')=='checkpoint']);bk_avg=mean([e.get('seconds') for e in ends if e.get('stage')=='backup']);interval=s.get('checkpoint_interval');remote=s.get('remote_enabled',bool(mf.get('remote')));remaining_ck=len({i for i in range(step+1,total+1) if (interval and i%interval==0) or (per and i%per==0)}) if num(total) and interval else None;attempted_paths={r.get('path') for r in backups if r.get('status') in ('verified','failed')};remaining_bk=(sum(f'checkpoints/step-{i*per:05d}' not in attempted_paths for i in range(1,ep_total+1))+int(f'report-epoch-{ep_total}' not in attempted_paths)) if remote and per and isinstance(ep_total,int) else (None if remote else 0)
        # Report packaging time is not measured independently; do not imply exact overall ETA.
        overhead_known=all(x is not None for x in (train_eta,remaining_ck)) and (not pending or (val_avg is not None and num(nval))) and (not remaining_ck or ck_avg is not None) and remaining_bk is not None and (not remaining_bk or bk_avg is not None)
        overall=(train_eta+(sum(max(0,nval-done) if phase=='validation' and t==tag else nval for t in pending)*val_avg if pending else 0)+(remaining_ck*ck_avg if remaining_ck else 0)+(remaining_bk*bk_avg if remaining_bk else 0)) if overhead_known and s.get('mode','training')=='training' and phase in ('training','epoch_complete','validation','checkpoint','backup') else None
        stage_eta=val_eta if phase=='validation' else eta_count(s.get('completed'),s.get('total'),stage_elapsed) if phase=='preprocessing' else None
        if phase=='training':stage_eta=epoch_eta
        if phase in ('checkpoint','backup'):
            m=ck_avg if phase=='checkpoint' else bk_avg;stage_eta=max(0,m-stage_elapsed) if num(m) and num(stage_elapsed) else None
        lines.append(f'Current-stage ETA (~): {dur(stage_eta) if not terminal else NA}')
        lines+= [f'Remaining evaluations: {", ".join(pending) or "none"}   Planned checkpoint saves remaining: {remaining_ck if remaining_ck is not None else NA}',f'Overall ETA (~; measured validation/save/backup averages; excludes unmeasured final packaging): {dur(overall) if not terminal else NA}   Est. finish: {stamp(now+overall) if overall is not None and not terminal else NA}']
        lines+=['','COMPLETED EVALUATIONS',*metric_table(metrics)]
    else:
        done,total=s.get('completed'),s.get('total');frames=s.get('frames_done');ft=s.get('frames_total');est=eta_count(frames,ft,stage_elapsed) if phase=='extracting_frames' else eta_count(done,total,stage_elapsed)
        lines+=['','DATASET PREPARATION',f'Split: {s.get("split",NA)}   Current: {s.get("current",NA)}',bar(done,total),f'Unique windows processed: {done if phase=="building" else NA}   Generated variants (current split): {s.get("variants",NA)}',f'Conditions (last reported split): {s.get("conditions",NA)}   Virtual edits (last reported split): {s.get("edits",NA)}',f'Edit rejections (eligibility reasons, not failed videos): {s.get("edit_rejections",NA)}',f'Timestamp-transformed windows: {s.get("transformed_windows",NA)}   Proposed windows: {s.get("windows",NA)}',f'Unique source frames ready: {bar(frames,ft)}',f'Cache hits/misses (recordings): {s.get("cache_hits",NA)} / {s.get("cache_misses",NA)}; reused/decoded frames: {s.get("cache_hit_frames",NA)} / {s.get("decoded_frames",NA)}',f'Stage throughput/min: {fmt(ratio(60*(frames if phase=="extracting_frames" and num(frames) else done),stage_elapsed) if num(done) and num(stage_elapsed) else None)}   Stage ETA (~): {dur(est) if not terminal else NA}', 'Overall preparation ETA: N/A (future selection/edit/decode workload not fully measured).']
        for split,c in summary.get('counts',{}).items():lines.append(f'{split}: {c.get("base_windows",NA)} underlying windows, {c.get("variants",NA)} variants; {c.get("conditions",NA)}; virtual edits {c.get("edits",NA)}')
        if summary.get('status')=='frames_materialized':lines.append('Dataset manifest reports frames materialized.')
        lines.append('Stages: inventory → window inventory/selection → build/virtual edits → structural checks → frame extraction → media checks → complete')
    # Local checkpoint directories are committed by atomic rename. Historical exports may not include weights.
    cps=[]
    for p in (out/'checkpoints').glob('step-*'):
        try:
            if p.is_dir() and (p/'hashes.json').is_file() and (p/'adapter/adapter_model.safetensors').is_file():cps.append((int(p.name.split('-')[-1]),p))
        except ValueError:pass
    latest_cp=max(cps,default=None);verified=[r for r in backups if r.get('status')=='verified'];verified_steps=[int(r['path'].split('-')[-1]) for r in verified if str(r.get('path','')).startswith('checkpoints/step-') and str(r['path']).split('-')[-1].isdigit()];last_verified=max(verified_steps,default=None);step=max([u.get('step',0) for u in updates]+[0]);lines+=['','CHECKPOINTS / BACKUPS',f'Latest local: {latest_cp[1].name if latest_cp else NA}   Saved: {stamp(latest_cp[1].stat().st_mtime) if latest_cp else NA}   Updates since save: {step-latest_cp[0] if latest_cp else NA}',f'Latest verified remote: {verified[-1].get("path") if verified else NA}   At: {stamp(verified[-1].get("time")) if verified else NA}',f'Updates beyond verified remote checkpoint: {step-last_verified if last_verified is not None else (step if (mf.get("remote") or s.get("remote_enabled")) and not verified else NA)}   Backup: {s.get("backup",NA)}']
    if phase=='backup':
        # rclone JSON stats format varies by version. Only report numeric fields actually present.
        log=reader.read(Path(s['backup_log']),True) if s.get('backup_log') else [];stats=next((r['stats'] for r in reversed(log) if isinstance(r.get('stats'),dict)),{});lines.append(f'Backup telemetry (current operation only): bytes {stats.get("bytes",NA)}/{stats.get("totalBytes",NA)}; bytes/s {fmt(stats.get("speed"))}; ETA {dur(stats.get("eta"))}; errors {stats.get("errors",NA)}');lines.append(f'Backup progress: {bar(stats.get("bytes"),stats.get("totalBytes"))}')
    failed=[r for r in backups if r.get('status')=='failed'];
    if failed:lines.append(f'Backup failures: {len(failed)}; latest {failed[-1].get("path")} {failed[-1].get("error","")}')
    if resources:
        used,ram=system.ram();free,size=system.storage(out);lines+=['','SYSTEM RESOURCES',*system.gpu_info(s.get('pid')),f'Host CPU: {pct(system.cpu())}   Host RAM: {fmt(used/2**30) if num(used) else NA}/{fmt(ram/2**30) if num(ram) else NA} GiB',f'Disk: {free}   Run storage: {size}']
    lines+=['','RECENT EVENTS']
    for e in current[-5:]:lines.append(f'{stamp(e.get("time"))} {e.get("stage")} {e.get("event")} {e.get("operation",e.get("current",""))}')
    error=reader.read(out/'error.json');
    if s.get('error'):lines.append('ERROR: '+str(s['error']))
    if phase in ('error','failed') and error.get('traceback'):lines.extend(error['traceback'].strip().splitlines()[-6:]);lines.append(f'Full traceback: {out/"error.json"}')
    logpath=attempt.get('log_path')
    if logpath:
        lines.append(f'Runner log: {logpath}')
        try:
            with Path(logpath).open('rb') as f:f.seek(max(0,os.fstat(f.fileno()).st_size-16000));tail=f.read().decode(errors='replace').splitlines()
            lines.extend(l[:240] for l in tail if any(k in l.lower() for k in ('warning','traceback','error:','exception','deprecated')) )
        except OSError:pass
    lines.extend(reader.issues[-3:]);reader.issues.clear();lines.append(f'Status: {out/"status.json"}  | Events: {out/"events.jsonl"}');lines.append('='*75)
    return '\n'.join(lines),state

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path(os.getenv('RUN','/mnt/disks/labcv/phase4/runs/p4-v1')));p.add_argument('--interval',type=float,default=3);p.add_argument('--once',action='store_true');p.add_argument('--no-resources',action='store_true');p.add_argument('--follow',action='store_true',help='Keep refreshing even after a terminal status');a=p.parse_args();reader=Reader();system=System()
    try:
        while True:
            text,state=dashboard(a.out.resolve(),reader,system,resources=not a.no_resources)
            if sys.stdout.isatty() and not a.once:print('\033[H\033[2J',end='')
            print(text,flush=True)
            if a.once or (not sys.stdout.isatty() and not a.follow) or (not a.follow and state.startswith(('COMPLETED','FAILED','PAUSED','PROCESS TERMINATED','STALE','PREFLIGHT COMPLETE','BUILD COMPLETE','VALIDATION COMPLETE','INVENTORY ONLY COMPLETE'))):break
            time.sleep(max(2,min(30,a.interval)))
    except KeyboardInterrupt:pass
if __name__=='__main__':main()
