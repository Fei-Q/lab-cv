"""Resumable Stage5 GPU runner; separate preflight and plan approval."""
from util import *
from schema import *
from prepare import code_hashes
import argparse,sqlite3,sys,time,fcntl,signal,traceback,importlib.metadata as md
def connect(p):
    p.parent.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(p,timeout=60);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS records(model TEXT,id TEXT,status TEXT,seconds REAL,data TEXT,PRIMARY KEY(model,id))')
    db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT)');db.commit();return db
def bind(db,fp):
    db.execute("INSERT OR IGNORE INTO meta VALUES('plan',?)",(fp,));db.commit()
    need(db.execute("SELECT value FROM meta WHERE key='plan'").fetchone()[0]==fp,'Database bound to another plan')
def verified_plan(run):
    verify_inputs();p=read(run/'plan.json')
    need(p['source_sha']==sha(run/'source_manifest.json') and p['media_sha']==sha(run/'media_manifest.json'),'Media/source manifest changed')
    need(p['code_sha']==code_hashes(),'Code/config changed; freeze new plan')
    return p
def phase_jobs(p,phase):
    if phase=='full':return p['jobs']
    return [j for j in p['jobs'] if j['recording']==p['preflight_recording'] and j['index']<2]
def completed(db,m):return {r[0] for r in db.execute('SELECT id FROM records WHERE model=? AND status="ok"',(m,))}
def get_result(db,m,jid):
    r=db.execute('SELECT data FROM records WHERE model=? AND id=? AND status="ok"',(m,jid)).fetchone()
    need(r is not None,'Missing predecessor '+jid);return json.loads(r[0])
def previous_state(db,m,j):
    if j['condition']=='independent':return None
    state=empty_state()
    for i in range(j['index']):
        window=f'{j["recording"]}_w{i}';cond='independent' if i==0 else 'history'
        prev=get_result(db,m,f'{window}/{j["representation"]}/{cond}')
        update_state(state,prev['parsed'],i*CFG['window_s'],window)
    return state
def response(backend,j,media):
    torch=backend.torch;cfg=CFG;blocks=[]
    for v in [{'key':j['window'],'nframes':j['nframes']}]:
        blocks.append(dict(type='video',video=media[v['key']]['path'],nframes=v['nframes'],resized_height=cfg['canvas'],resized_width=cfg['canvas']))
    blocks.append(dict(type='text',text=j['prompt']));msgs=[[dict(role='user',content=blocks)]]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    texts=[backend.processor.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in msgs]
    im,vitems,kw=backend.vision(msgs,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
    vid,metadata=map(list,zip(*vitems));kw['video_metadata']=metadata;kw['do_resize']=False
    inp=backend.processor(text=texts,images=im,videos=vid,padding=True,return_tensors='pt',**kw).to('cuda:0')
    grids=inp['video_grid_thw'].tolist();expected=[[v['nframes']//2,cfg['canvas']//16,cfg['canvas']//16] for v in [{'nframes':j['nframes']}]]
    need(grids==expected,f'Visual budget mismatch: actual {grids}, expected {expected}')
    visual=sum(t*h*w//4 for t,h,w in grids);need(visual==j['expected_visual_tokens'],'Visual token mismatch')
    torch.cuda.synchronize();prepared=time.perf_counter()
    with torch.inference_mode():
        out=backend.model.generate(**inp,max_new_tokens=j['cap'],do_sample=False,temperature=None,top_p=None)
    torch.cuda.synchronize();end=time.perf_counter()
    seq=out[:,inp['input_ids'].shape[1]:];raw=backend.processor.batch_decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
    eos=backend.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos or [])
    ids=seq[0].tolist();n=next((i+1 for i,x in enumerate(ids) if x in eos),len(ids))
    def jsonmeta(x):
        if hasattr(x,'tolist'):return x.tolist()
        if hasattr(x,'__dict__'):return vars(x)
        return str(x)
    return dict(raw_response=raw,input_tokens=int(inp['attention_mask'].sum().item()),visual_tokens=visual,output_tokens=n,generation_cap_hit=n==j['cap'] and (not ids or ids[-1] not in eos),video_grid_thw=grids,video_metadata=json.loads(json.dumps(metadata,default=jsonmeta)),seconds=end-start,preprocess_seconds=prepared-start,generation_seconds=end-prepared,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
def worker(a):
    os.environ.update(HF_HOME=str(a.root/'hf'),HF_HUB_CACHE=str(a.root/'hf/hub'),TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0,str(HERE/'vendor/stage1'));import backends as b
    import torch
    p=verified_plan(a.run);media=read(a.run/'media_manifest.json');db=connect(a.run/a.phase/'results.sqlite');bind(db,sha(a.run/'plan.json'))
    prov={'torch':torch.__version__,'cuda':torch.version.cuda,**{k:md.version(k) for k in ('transformers','peft','accelerate','qwen-vl-utils')}}
    need(prov==CFG['environment'],'Environment mismatch: '+str(prov))
    base=a.root/'models/qwen3_4';need(base.is_dir() and base.resolve().name=='b5de4d4fe33c25175f7c795d8926a4915d264377','Base revision mismatch')
    prov.update(gpu=torch.cuda.get_device_name(0),base=str(base.resolve()),attention=CFG['attention'],decord=md.version('decord'))
    pfile=a.run/f'runtime-{a.model}.json'
    if pfile.exists():need(read(pfile)==prov,'Runtime changed; use new run')
    else:write(pfile,prov)
    done=completed(db,a.model);pending=[j for j in phase_jobs(p,a.phase) if j['id'] not in done]
    if not pending:return
    backend=b.load(a.root,a.model,CFG['attention'])
    for i,j in enumerate(pending,1):
        start=time.monotonic();state=previous_state(db,a.model,j);ctx=history_context(state) if state is not None else None
        prompt=make_prompt(j['representation'],state,j['offset'])
        job=dict(j,prompt=prompt)
        try:
            z=response(backend,job,media);parsed=parse(z['raw_response'],j['representation'],ctx['known'] if ctx else None,ctx['new_ids_start_at'] if ctx else 1);status='ok'
        except Exception:z={'raw_response':'','error':traceback.format_exc()};parsed=None;status='error'
        elapsed=time.monotonic()-start
        data=dict(z,job=job,parsed=parsed,history_context=ctx,history_full_input=state,wall_seconds=elapsed)
        db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?,?,?)',(a.model,j['id'],status,elapsed,json.dumps(data,ensure_ascii=False,allow_nan=False)));db.commit()
        print(f'{i}/{len(pending)} {a.model} {j["id"]} {status} valid={parsed and parsed["valid"]} {elapsed:.2f}s output={z.get("output_tokens")}',flush=True)
        if a.phase=='preflight':print('RAW:',z['raw_response'][:2500],flush=True)
        if status!='ok':raise RuntimeError(z['error'])
    db.close()
def gate(run,p,m,allow):
    db=connect(run/'preflight/results.sqlite');bind(db,sha(run/'plan.json'))
    grouped=collections.defaultdict(list)
    for j in phase_jobs(p,'preflight'):
        r=get_result(db,m,j['id']);need(r['visual_tokens']==j['expected_visual_tokens'],'Wrong visual budget')
        grouped[j['representation'],j['condition']].append(r['parsed']['valid'])
    db.close()
    counts={str(k):f'{sum(v)}/{len(v)}' for k,v in grouped.items()}
    print('Preflight normalized validity:',m,counts,flush=True)
    bad=[k for k,v in grouped.items() if not any(v)]
    if bad:
        print('Zero usable preflight responses in:',bad,'Inspect logs; these are format failures, not proven perception failures.',flush=True)
        need(allow,'Full evaluation requires --accept-invalid-preflight after review, or a new plan')
def launch(a):
    p=verified_plan(a.run);fp=sha(a.run/'plan.json')
    need(a.approve_plan==fp,'Pass --approve-plan with reviewed SHA256: '+fp)
    media=read(a.run/'media_manifest.json')
    for k,r in media.items():
        path=pathlib.Path(r['path']);need(path.is_file() and path.stat().st_size==r['bytes'] and sha(path)==r['sha256'],'Media changed '+k)
    check_space(a.run)
    locks=[];other=list((a.root/'runs').glob('*/launch.lock'))+[pathlib.Path(CFG['root'])/'lsv-stage2-v1/run/launch.lock',pathlib.Path.home()/'stage3_package/run/launch.lock',pathlib.Path(CFG['root'])/'lsv-stage4-v1/launch.lock']
    for path in [a.run/'launch.lock',a.root/'stage3-gpu.lock']+[x for x in other if x.exists() and x!=a.run/'launch.lock']:
        path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a');locks.append(f)
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another evaluation active: '+str(path))
    def go(m,phase):
        db=connect(a.run/phase/'results.sqlite');bind(db,fp);remaining={j['id'] for j in phase_jobs(p,phase)}-completed(db,m);db.close()
        if not remaining:print(m,phase,'complete',flush=True);return
        py=a.root/'envs/qwen3/bin/python';need(py.is_file(),'Missing archived Qwen3 environment')
        logs=a.run/'logs';logs.mkdir(exist_ok=True);log=logs/f'{time.strftime("%Y%m%d-%H%M%S")}-{m}-{phase}.log'
        cmd=[str(py),str(HERE/'run.py'),'worker','--root',str(a.root),'--run',str(a.run),'--model',m,'--phase',phase]
        with log.open('w') as f:
            sub=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=os.environ|{'CUDA_VISIBLE_DEVICES':a.gpu,'PYTHONUNBUFFERED':'1'},pass_fds=tuple(x.fileno() for x in locks))
            write(a.run/'active.json',dict(model=m,phase=phase,pid=sub.pid,log=str(log),started=time.time()))
            print(m,phase,'PID',sub.pid,'log',log,flush=True)
            try:rc=sub.wait()
            except BaseException:
                sub.terminate()
                try:sub.wait(timeout=20)
                except subprocess.TimeoutExpired:sub.kill();sub.wait()
                raise
        need(rc==0,'Worker failed; inspect '+str(log));db=connect(a.run/phase/'results.sqlite');need({j['id'] for j in phase_jobs(p,phase)}<=completed(db,m),'Incomplete worker');db.close()
    error=None
    try:
        if a.command=='preflight':
            for m in a.models:go(m,'preflight')
            for m in a.models:gate(a.run,p,m,True)
        else:
            for m in a.models:gate(a.run,p,m,a.accept_invalid_preflight)
            for m in a.models:go(m,'full')
    except BaseException as exc:error=str(exc);raise
    finally:write(a.run/'active.json',dict(model=None,phase=None,finished=time.time(),error=error))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['worker','preflight','evaluate']);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--root',type=pathlib.Path,default=pathlib.Path(CFG['stage1_root']));p.add_argument('--models',nargs='+',choices=CFG['models'],default=CFG['models']);p.add_argument('--gpu',default='0');p.add_argument('--approve-plan');p.add_argument('--accept-invalid-preflight',action='store_true');p.add_argument('--model',choices=CFG['models']);p.add_argument('--phase',choices=['preflight','full']);a=p.parse_args()
    a.run=a.run.resolve();a.root=a.root.resolve();need(len(a.models)==len(set(a.models)),'Duplicate model')
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if a.command=='worker':worker(a)
    else:launch(a)
