"""Single-GPU preflight-gated resumable runner with immutable plan and provenance."""
from data import *
from score import *
import argparse, fcntl, importlib.metadata as md, os, signal, sqlite3, subprocess, sys, time, traceback
CFG=read(HERE/'config.json')
def connect(p):
    p.parent.mkdir(parents=True,exist_ok=True);d=sqlite3.connect(p,timeout=60)
    d.execute('PRAGMA journal_mode=WAL');d.execute('PRAGMA synchronous=FULL')
    d.execute('CREATE TABLE IF NOT EXISTS records(model TEXT,id TEXT,status TEXT,seconds REAL,data TEXT,PRIMARY KEY(model,id))')
    d.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT)');d.commit();return d
def fingerprint(run):
    files=[HERE/n for n in ('config.json','data.py','prepare_fusion.py','score.py','run_fusion.py','vendor/stage1/config.json','vendor/stage1/common.py','vendor/stage1/backends.py','INPUT_SHA256.json')]+[run/'plan'/n for n in ('jobs.json','references.json','pairs.json','evidence.json','manifest.json')]
    return {str(p.relative_to(HERE) if p.is_relative_to(HERE) else p.name):sha(p) for p in files}
def bind(db,fp):
    val=json.dumps(fp,sort_keys=True);db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint',?)",(val,));db.commit()
    need(db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()[0]==val,'Run fingerprint changed; use a new --run')
def completed(db,m):return {r[0] for r in db.execute("SELECT id FROM records WHERE model=? AND status='ok'",(m,))}
def smoke(jobs):
    grouped=C.defaultdict(list)
    for j in jobs:grouped[j['task'],j['condition']].append(j)
    return [rows[0] for rows in grouped.values()]
def jobs_for(run,phase):
    j=read(run/'plan/jobs.json');return smoke(j) if phase=='preflight' else j
def provenance(a,torch,c):
    return dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),backend=c.CFG['models'][a.model]['backend'],packages={x:md.version(x) for x in ('transformers','peft','accelerate','qwen-vl-utils','decord')},root=str(a.root.resolve()),media=str(a.media.resolve()),policy=CFG['qwen_policy'],attention=CFG['attention'])
def worker(a):
    sys.path.insert(0,str(HERE/'vendor/stage1'))
    import common as c, backends as b
    import torch
    os.environ.update(HF_HOME=str(a.root/'hf'),HF_HUB_CACHE=str(a.root/'hf/hub'),TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    c.CFG['qwen']['pmd'].update(CFG['qwen_policy'])
    db=connect(a.run/a.phase/'results.sqlite');bind(db,fingerprint(a.run))
    jobs=jobs_for(a.run,a.phase);done=completed(db,a.model)
    pending=[j for j in jobs if j['id'] not in done]
    if not pending:print('Already complete',flush=True);return
    prov=provenance(a,torch,c)
    expected={'transformers':'4.57.3','peft':'0.18.0','accelerate':'1.11.0','qwen-vl-utils':'0.0.14'}
    need(prov['torch']=='2.8.0+cu128' and prov['cuda']=='12.8' and all(prov['packages'][k]==v for k,v in expected.items()),'Runtime does not match archived Qwen3 environment; do not silently substitute')
    p=a.run/f'runtime-{a.model}.json'
    if p.exists():need(read(p)==prov,'Runtime differs; use new run')
    else:write(p,prov)
    print('Loading',a.model,len(pending),'pending cases',flush=True);backend=b.load(a.root,a.model,CFG['attention'])
    for i,j in enumerate(pending,1):
        st=time.monotonic();row={'prompt':j['prompt']}
        if j['clip']:row['_video_abs']=str(a.media/(j['clip']+'.mp4'))
        c.CFG['qwen']['pmd']['max_new_tokens']=j['cap']
        try:
            result=backend.generate([('pmd','native' if j['clip'] else 'text',row,None)])
            need(len(result)==1 and isinstance(result[0]['raw_response'],str),'Malformed backend output');z=result[0];need(not z.get('error'),'Backend error');status='ok'
        except Exception:
            z={'raw_response':'','error':traceback.format_exc()};status='error'
        elapsed=time.monotonic()-st
        db.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?)',(a.model,j['id'],status,elapsed,json.dumps(dict(z,job=j,provenance=prov),ensure_ascii=False)));db.commit()
        print(f'{i}/{len(pending)} {a.model} {j["id"]} {status} {elapsed:.2f}s peak={z.get("peak_allocated_gib","?")}',flush=True)
        if a.phase=='preflight':print('RAW:',z['raw_response'][:1000],flush=True)
        if status!='ok':raise RuntimeError(z['error'])
def gate(a,m):
    p=a.run/'preflight/results.sqlite';need(p.exists(),'Preflight missing')
    db=connect(p);bind(db,fingerprint(a.run))
    jobs=jobs_for(a.run,'preflight');rows={i:json.loads(z) for i,z in db.execute('SELECT id,data FROM records WHERE model=? AND status="ok"',(m,))}
    need(set(j['id'] for j in jobs)<=rows.keys(),'Preflight incomplete '+m)
    refs={r['id']:r for r in read(a.run/'plan/references.json')};ns=read(INPUT/'vocabulary.json')['namespaces']
    stat=C.Counter()
    for j in jobs:
        raw=rows[j['id']]['raw_response']
        if j['task']=='atomic':
            parse,vals,status=parse_atomic(raw,ns);stat['atomic_valid']+=int(parse=='valid' and any(x=='valid' for x in status.values()))
        else:stat['step_valid']+=int(parse_step(raw,refs[j['id']]['options'])[0]=='valid')
    print('Preflight parsing',m,dict(stat),flush=True)
    need(stat['atomic_valid']>0 and stat['step_valid']>0,'Preflight has no usable atomic or step response; inspect raw log before changing design')
    db.close()
def verify_inputs():
    for n,h in read(HERE/'INPUT_SHA256.json').items():need(sha(HERE/n)==h,'Bundled input changed: '+n)
def launch(a):
    verify_inputs();need((a.run/'plan/jobs.json').is_file(),'Run prepare first')
    manifest=read(a.run/'plan/manifest.json')
    need(manifest['config']==sha(HERE/'config.json') and manifest['input_manifest']==sha(HERE/'INPUT_SHA256.json') and manifest['planner']==sha(HERE/'prepare_fusion.py'),'Frozen plan configuration changed')
    for n,h in manifest['files'].items():need(sha(a.run/'plan'/n)==h,'Frozen plan file changed: '+n)
    media=read(INPUT/'panel/media_receipts.json');needed={j['clip'] for j in jobs_for(a.run,'full') if j['clip']}
    for c in sorted(needed):
        p=a.media/(c+'.mp4');r=media[c];need(p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'Frozen media missing/changed: '+str(p))
    a.run.mkdir(parents=True,exist_ok=True);locks=[]
    other=[p for p in (a.root/'runs').glob('*/launch.lock') if p.is_file()]
    s2=pathlib.Path(CFG['stage2_run']);other += [s2/'launch.lock'] if (s2/'launch.lock').exists() else []
    for p in [a.run/'launch.lock',a.root/'stage3-gpu.lock']+other:
        p.parent.mkdir(parents=True,exist_ok=True);f=open(p,'a');locks.append(f)
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another active GPU run: '+str(p))
    errors={}
    def go(m,phase):
        db=connect(a.run/phase/'results.sqlite');bind(db,fingerprint(a.run))
        ids={j['id'] for j in jobs_for(a.run,phase)};remaining=ids-completed(db,m);db.close()
        if not remaining:print(m,phase,'already complete',flush=True);return
        py=a.root/'envs/qwen3/bin/python';need(py.is_file(),f'Missing verified environment {py}')
        logs=a.run/'logs';logs.mkdir(exist_ok=True);log=logs/f'{time.strftime("%Y%m%d-%H%M%S")}-{m}-{phase}.log'
        cmd=[str(py),str(HERE/'run_fusion.py'),'worker','--root',str(a.root),'--media',str(a.media),'--run',str(a.run),'--model',m,'--phase',phase]
        with log.open('w') as f:
            sub=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=os.environ|{'CUDA_VISIBLE_DEVICES':a.gpu,'PYTHONUNBUFFERED':'1'},pass_fds=tuple(x.fileno() for x in locks))
            write(a.run/'active.json',dict(model=m,phase=phase,pid=sub.pid,controller_pid=os.getpid(),log=str(log),started=time.time()))
            print(m,phase,'PID',sub.pid,'log',log,flush=True)
            try:code=sub.wait()
            except BaseException:
                sub.terminate()
                try:sub.wait(timeout=20)
                except subprocess.TimeoutExpired:sub.kill();sub.wait()
                raise
        need(code==0,'Worker failed; inspect '+str(log))
        db=connect(a.run/phase/'results.sqlite');need(ids<=completed(db,m),'Incomplete worker');db.close()
    try:
        for m in a.models:
            if a.command in ('evaluate','preflight'):go(m,'preflight');gate(a,m)
            if a.command in ('evaluate','run'):gate(a,m);go(m,'full')
    except BaseException as e:errors['error']=str(e);raise
    finally:write(a.run/'active.json',dict(model=None,phase=None,errors=errors,finished=time.time()))
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['worker','preflight','run','evaluate'])
    p.add_argument('--root',type=pathlib.Path,default=pathlib.Path(CFG['stage1_root']));p.add_argument('--media',type=pathlib.Path,default=pathlib.Path(CFG['stage2_media']))
    p.add_argument('--run',type=pathlib.Path,default=HERE/'run');p.add_argument('--models',nargs='+',choices=CFG['models'],default=CFG['models']);p.add_argument('--gpu',default='0');p.add_argument('--model',choices=CFG['models']);p.add_argument('--phase',choices=['preflight','full'])
    a=p.parse_args();a.run=a.run.resolve();a.root=a.root.resolve();a.media=a.media.resolve()
    need(len(set(a.models))==len(a.models),'Duplicate model selection')
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if a.command=='worker':worker(a)
    else:launch(a)
if __name__=='__main__':main()
