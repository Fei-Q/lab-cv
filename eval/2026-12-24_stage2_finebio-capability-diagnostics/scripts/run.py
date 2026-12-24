#!/usr/bin/env python3
"""Resumable preflight + inference on existing Stage 1 environments. Batch size 1."""
import argparse, collections as C, fcntl, gc, importlib.metadata as md, json, os, re, sqlite3, subprocess, sys, time, traceback
from pathlib import Path
from prepare import HERE, BASE, need, sha, read, dump, validate

EXPECTED=read(HERE/'reference/stage1_expected.json')
MODELS=['qwen7','labos7','cambrian7','labcv_m0','labcv_e3','labcv_e5']
DEFAULT=['qwen7','labos7','cambrian7','labcv_m0','labcv_e5']
POLICY={'qwen':{'fps':4,'min_frames':4,'max_frames':64,'min_pixels':50176,'max_pixels':200704},'cambrian':{'fps':1,'max_frames':128},'attention':'sdpa','sampling':'greedy','batch_size':1}
def parse(raw,opts):
    # Strict single-letter output, allow only harmless wrappers/punctuation.
    x=raw.strip()
    m=re.fullmatch(r'(?:\*\*|\x60)?\s*(?:answer\s*:\s*)?([A-DU])\s*[.)]?\s*(?:\*\*|\x60)?',x,re.I)
    if m:
        k=m[1].upper()
        if k=='U':return 'abstain',None
        if k in opts:return 'valid',k
    return 'unparsed',None
def db_open(p):
    p.parent.mkdir(parents=True,exist_ok=True);d=sqlite3.connect(p,timeout=60)
    d.execute('PRAGMA journal_mode=WAL');d.execute('PRAGMA synchronous=FULL');d.execute('PRAGMA busy_timeout=60000')
    d.execute('CREATE TABLE IF NOT EXISTS records(model TEXT,id TEXT,status TEXT,seconds REAL,data TEXT,PRIMARY KEY(model,id))')
    d.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT)');d.commit();return d
def settings(a):
    # Bind frozen panel and media identities, actual VM backend source/config, and runner.
    x={'panel':sha(a.panel/'panel_manifest.json'),'media':sha(a.panel/'media_receipts.json'),'policy':POLICY,'stage2':{n:sha(HERE/n) for n in ('run.py','prepare.py','reference/stage1_expected.json')},'stage1':{n:sha(a.stage1_code/n) for n in ('config.json','common.py','backends.py')}}
    cfg=read(a.stage1_code/'config.json')
    for m in MODELS:
        need(cfg['models'][m]==EXPECTED['models'][m],f'Stage 1 model spec mismatch: {m}')
        for n in [cfg['models'][m]['base']]+([cfg['models'][m]['adapter']] if 'adapter' in cfg['models'][m] else []):
            need(cfg['assets'][n]==EXPECTED['assets'][n],f'Stage 1 asset mismatch: {n}')
    need(cfg['assets']['siglip']==EXPECTED['assets']['siglip'] and cfg['cambrian_code']==EXPECTED['cambrian_code'],'Cambrian assets differ')
    return x
def bind(d,cfg):
    v=json.dumps(cfg,sort_keys=True);d.execute("INSERT OR IGNORE INTO meta VALUES ('configuration',?)",(v,));d.commit()
    need(d.execute("SELECT value FROM meta WHERE key='configuration'").fetchone()[0]==v,'Run fingerprint differs; create new --run directory')
def smoke(jobs):
    # One case of each task/condition; add a long description clip.
    groups={}
    for j in jobs:
        k=(j['task'],j['condition'])
        if k not in groups:groups[k]=j
    out=list(groups.values());extra=next((j for j in jobs if j['task']=='describe' and j['case_id'].startswith('S')),None)
    if extra and extra not in out:out.append(extra)
    return out
def completed(d,m):
    return {r[0] for r in d.execute("SELECT id FROM records WHERE model=? AND status='ok'",(m,))}
def worker(a):
    # Worker loads only the existing VM backend, with Stage 2 settings changed in memory.
    sys.path.insert(0,str(a.stage1_code))
    import common as c
    import backends as b
    a.root=a.root.resolve()
    os.environ.update(HF_HOME=str(a.root/'hf'),HF_HUB_CACHE=str(a.root/'hf/hub'),TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    jobs=read(a.panel/'jobs.json')
    if a.phase=='preflight':jobs=smoke(jobs)
    db=db_open(a.run/a.phase/'results.sqlite');bind(db,settings(a))
    done_ids=completed(db,a.model);pending=[j for j in jobs if j['id'] not in done_ids]
    if not pending:print('All selected cases already complete.',flush=True);return
    import torch
    # Explicitly avoid outdated stage1 source from package. VM has verified working loader.
    # 'pmd' is internal whole-file input path, NOT the LSV task prompt or scorer.
    c.CFG['qwen']['pmd'].update(POLICY['qwen'])
    c.CFG['cambrian'].update(POLICY['cambrian'])
    print(f'Loading {a.model}: {len(pending)} pending on {torch.cuda.get_device_name(0)}',flush=True)
    prov={'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'transformers':md.version('transformers'),'peft':md.version('peft'),'backend':c.CFG['models'][a.model]['backend'],'policy':POLICY}
    # Do not mix environments mid-run. Record actual installed versions and GPU identity.
    prov['packages']={k:md.version(k) for k in ('accelerate','qwen-vl-utils','decord','diffusers') if any(d.metadata.get('Name','').lower()==k for d in md.distributions())}
    runtime=a.run/f'runtime-{a.model}.json'
    if runtime.exists():need(read(runtime)==prov,f'Runtime changed for {a.model}; use a separate --run directory')
    else:dump(runtime,prov)
    backend=b.load(a.root,a.model,'sdpa');print('Model loaded',flush=True)
    for j in pending:
        st=time.monotonic();out=None;err=None
        row={'prompt':j['prompt']}
        if j['clip'] is not None:row['_video_abs']=str((a.panel/'media'/(j['clip']+'.mp4')).resolve())
        cond='native' if j['clip'] else 'text'
        c.CFG['qwen']['pmd']['max_new_tokens']=j['cap'];c.CFG['cambrian']['pmd_max_new_tokens']=j['cap']
        try:
            z=backend.generate([('pmd',cond,row,None)])
            need(len(z)==1 and isinstance(z[0].get('raw_response'),str),'Malformed backend response')
            out=z[0]
        except Exception as e:
            err=traceback.format_exc();print(err,flush=True)
        if out is None:
            gc.collect();torch.cuda.empty_cache();out={'raw_response':'','error':err}
        sec=time.monotonic()-st;status='error' if err or out.get('error') else 'ok'
        data=dict(out,job=j,provenance=prov,wall_seconds=sec)
        db.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?)',(a.model,j['id'],status,sec,json.dumps(data,ensure_ascii=False,default=str)));db.commit()
        raw=out['raw_response']
        print(f'{a.model} {j["id"]} {status} {sec:.2f}s peak={out.get("peak_allocated_gib","?")}' + (f' RAW={raw[:300]!r}' if a.phase=='preflight' else ''),flush=True)
        # Stop on first runtime error: preserve it, avoid wasting time on repeated incompatible jobs.
        if status=='error':raise RuntimeError(f'Failed {j["id"]}; see log; rerun after repair')
def launch(a):
    a.panel=a.panel.resolve();a.root=a.root.resolve();a.run=a.run.resolve();a.stage1_code=a.stage1_code.resolve()
    need(not a.run.is_relative_to(a.root/'runs') and not a.run.is_relative_to(a.panel),'Stage 2 run must be separate from Stage 1 results and panel')
    jobs,refs=validate(a.panel);cfg=settings(a);ref={r['id']:r for r in refs}
    a.run.mkdir(parents=True,exist_ok=True)
    guards=[]
    for p in [a.run/'launch.lock']+[p for p in (a.root/'runs').glob('*/launch.lock') if p.is_file()]:
        f=open(p,'a');guards.append(f)
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f'Another evaluation is active: {p}; wait for it to finish')
    print(f'Panel {len(jobs)} jobs/model; {len(smoke(jobs))} preflight jobs/model',flush=True)
    def go(m,phase):
        db=db_open(a.run/phase/'results.sqlite');bind(db,cfg);ids={j['id'] for j in (smoke(jobs) if phase=='preflight' else jobs)}
        remaining=ids-completed(db,m);db.close()
        if not remaining:print(m,phase,'already complete',flush=True);return
        env=EXPECTED['models'][m]['backend'];py=a.root/'envs'/env/'bin/python';need(py.is_file(),f'Missing {py}')
        logs=a.run/'logs';logs.mkdir(exist_ok=True);log=logs/f'{time.strftime("%Y%m%d-%H%M%S")}-{m}-{phase}.log'
        cmd=[str(py),str(HERE/'run.py'),'worker','--root',str(a.root),'--panel',str(a.panel),'--run',str(a.run),'--stage1-code',str(a.stage1_code),'--model',m,'--phase',phase]
        print(f'{m} {phase}: {log}',flush=True)
        dump(a.run/'active.json',{'model':m,'phase':phase,'log':str(log),'started':time.time()})
        with open(log,'w') as f:
            sub=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=os.environ|{'CUDA_VISIBLE_DEVICES':a.gpu,'PYTHONUNBUFFERED':'1'},pass_fds=tuple(x.fileno() for x in guards))
            try:code=sub.wait()
            except BaseException:
                sub.terminate()
                try:sub.wait(timeout=20)
                except subprocess.TimeoutExpired:sub.kill();sub.wait()
                raise
        need(code==0,f'Worker exited {code}; inspect {log}')
        db=db_open(a.run/phase/'results.sqlite');need(ids<=completed(db,m),f'Incomplete {m}/{phase}');db.close()
    def gate(m):
        d=db_open(a.run/'preflight/results.sqlite');bind(d,cfg);j=smoke(jobs);need({x['id'] for x in j}<=completed(d,m),f'Preflight incomplete for {m}; use evaluate')
        dct={i:json.loads(data) for i,data in d.execute('SELECT id,data FROM records WHERE model=?',(m,))}
        mc=[x for x in j if x['task']!='describe'];valid=sum(parse(dct[x['id']]['raw_response'],ref[x['id']]['options'])[0]=='valid' for x in mc)
        print(f'{m}: preflight runtime complete; {valid}/{len(mc)} multiple-choice responses parsed',flush=True)
        need(valid>0 or a.allow_zero_parse,f'No parseable preflight choices for {m}; inspect log before explicit --allow-zero-parse')
        d.close()
    errors={}
    try:
        for m in a.models:
            try:
                if a.command in ('evaluate','preflight'):go(m,'preflight');gate(m)
                if a.command in ('evaluate','run'):gate(m);go(m,'full')
            except Exception as e:
                errors[m]=str(e);print('MODEL STOPPED:',m,e,flush=True)
                if not a.continue_on_model_error:raise
    finally:dump(a.run/'active.json',{'model':None,'phase':None,'errors':errors})
    need(not errors,f'Incomplete models: {errors}')
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['evaluate','preflight','run','worker'])
    p.add_argument('--root',type=Path,default=BASE/'lsv-stage1-v2');p.add_argument('--panel',type=Path,default=BASE/'lsv-stage2-v1/panel');p.add_argument('--run',type=Path,default=BASE/'lsv-stage2-v1/run')
    p.add_argument('--stage1-code',type=Path,default=Path.home()/'labos_stage1_v2');p.add_argument('--models',nargs='+',choices=MODELS,default=DEFAULT);p.add_argument('--gpu',default='0')
    p.add_argument('--continue-on-model-error',action='store_true');p.add_argument('--allow-zero-parse',action='store_true');p.add_argument('--model',choices=MODELS);p.add_argument('--phase',choices=['preflight','full'])
    a=p.parse_args();need(len(set(a.models))==len(a.models),'Duplicate model selection')
    if a.command=='worker':worker(a)
    else:launch(a)
if __name__=='__main__':main()
