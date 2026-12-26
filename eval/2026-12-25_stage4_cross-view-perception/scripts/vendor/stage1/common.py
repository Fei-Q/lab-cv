import json, hashlib, os, sys, sqlite3, time, collections, random
from pathlib import Path
HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())
TASKS=list(CFG['tasks']); MODELS=list(CFG['models'])
def paths(root):
    r=Path(root).expanduser().resolve()
    return r,r/'lsv',r/'models',r/'hf'
def upstream(root):
    p=paths(root)[1]
    if not (p/'lsvbench/tasks/__init__.py').exists(): raise RuntimeError("Missing upstream package; run prepare first")
    sys.path.insert(0,str(p))
    from lsvbench.tasks import get_task
    return get_task
def key(r): return str(r.get('eval_id') or r['video_id'])
def rows(root,task):
    get=upstream(root)
    r=paths(root)[1]
    xs=get(task).load_examples(benchmark_root=r,video_root=r)
    if len(xs)!=CFG['tasks'][task] or len({key(x) for x in xs})!=len(xs): raise RuntimeError(f"Unexpected manifest count/duplicates for {task}: {len(xs)}")
    for x in xs:
        x['prompt']=x.get('prompt') or (r/'lsvbench/tasks/prompts/pmd.md').read_text().strip()
    return xs
def semantic_target(t,r): return str(r['target_step_id'] if t=='monitoring_step' else r['target_current_step_id'])
def controls(root,t):
    # Matched donor within SAME protocol, different depicted target; prioritize diversity.
    # For delta prompts match start step, clean history, and advancement status difference.
    if t=='pmd':return []
    rs=rows(root,t)
    rng=random.Random(CFG['controls']['seed'])
    eligible=[]
    for r in rs:
        if t=='monitor_next_step' and r.get('history_variant')!='clean':continue
        donors=[d for d in rs if d['protocol_title']==r['protocol_title'] and
          semantic_target(t,d)!=semantic_target(t,r) and
          (d['clip_id']!=r['clip_id'] or d['video_end']<=r['video_start'] or d['video_start']>=r['video_end']) and
          (t!='monitor_next_step' or (d.get('history_variant')=='clean' and d['target_start_step_id']==r['target_start_step_id'] and d['target_advances_step']!=r['target_advances_step']))]
        if donors:
            donors.sort(key=lambda d:(d['clip_id']!=r['clip_id'],d['view_role']!=r['view_role'],abs((d['video_end']-d['video_start'])-(r['video_end']-r['video_start'])),key(d)))
            eligible.append((r,donors[0]))
    rng.shuffle(eligible)
    # Round-robin across view/target-status strata, then prefer unique source clips.
    groups=collections.defaultdict(list)
    for r,d in eligible:groups[(r.get('subset'),str(r.get('target_advances_step','step')))].append((r,d))
    picked=[];seen=set(); extra=[]
    while any(groups.values()):
        for g in sorted(groups):
            if groups[g]:
                r,d=groups[g].pop()
                if r['clip_id'] in seen:extra.append((r,d))
                else:seen.add(r['clip_id']);picked.append((r,d))
    picked=(picked+extra)[:CFG['controls']['per_monitoring_task']]
    return [(r,d) for r,d in picked]
def jobs(root, tasks, conditions, preflight=False):
    out=[]
    for t in tasks:
        rr=rows(root,t)
        if preflight:
            # long, short, mid-duration and varied cases; diagnostic only, separate DB.
            rr=sorted(rr,key=lambda r:float(r.get('duration_s') or (r.get('video_end',0)-r.get('video_start',0))))
            idx=sorted(set([0,len(rr)//3,2*len(rr)//3,len(rr)-1]))
            rr=[rr[i] for i in idx]
        if 'native' in conditions:out.extend((t,'native',r,None) for r in rr)
        if not preflight and t!='pmd' and any(x in conditions for x in ('text','swap')):
            for r,d in controls(root,t):
                if 'text' in conditions:out.append((t,'text',r,None))
                if 'swap' in conditions:out.append((t,'swap',r,d))
        if preflight and t!='pmd':
            cc=controls(root,t)
            if cc:
                r,d=cc[0]
                if 'text' in conditions:out.append((t,'text',r,None))
                if 'swap' in conditions:out.append((t,'swap',r,d))
    return out
def db_open(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=60)
    db.execute('PRAGMA busy_timeout=60000');db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS results(model TEXT, task TEXT, condition TEXT, id TEXT, data TEXT NOT NULL, status TEXT NOT NULL, seconds REAL, updated REAL, PRIMARY KEY(model,task,condition,id))')
    db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    db.commit()
    return db
def fingerprint(attn):
    # code and config changes cannot silently mix old/new outputs.
    h=hashlib.sha256()
    for p in ['config.json','common.py','backends.py','worker.py']:h.update((HERE/p).read_bytes())
    h.update(attn.encode())
    return h.hexdigest()
def check_meta(db,attn):
    v=fingerprint(attn)
    db.execute('INSERT OR IGNORE INTO meta VALUES (?,?)',('fingerprint',v))
    db.commit()
    if db.execute('SELECT value FROM meta WHERE key=?',('fingerprint',)).fetchone()[0]!=v:raise RuntimeError('Run configuration/code changed. Use a new run directory; do not mix predictions.')
def done(db,model,task,cond,rid,retry=False):
    res=db.execute('SELECT status FROM results WHERE model=? AND task=? AND condition=? AND id=?',(model,task,cond,rid)).fetchone()
    return res is not None and (not retry or res[0]=='ok')
def save(db,model,task,cond,rid,data,status,seconds):
    db.execute('INSERT INTO results VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(model,task,condition,id) DO UPDATE SET data=excluded.data,status=excluded.status,seconds=excluded.seconds,updated=excluded.updated',(model,task,cond,rid,json.dumps(data,ensure_ascii=False,default=str),status,seconds,time.time()))
    db.commit()
def write_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str)+'\n');os.replace(tmp,p)
def verify_local_adapter(root,name):
    p=paths(root)[2]/name
    for filename,expected in CFG['assets'][name]['hashes'].items():
        file=p/filename
        if not file.is_file():raise RuntimeError(f'Missing {file}; use register_labcv.py')
        h=hashlib.sha256()
        with open(file,'rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest()!=expected:raise RuntimeError(f'Historical checkpoint SHA256 mismatch: {file}')
    return p
