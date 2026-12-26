"""Native-video matched ablations; resumable preflight subset of full plan."""
from util import *
from schema import *
from prepare import code_hashes,phase_jobs
import visual_media as vm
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
    need(p['schema']==CFG['schema'] and p['code_sha']==code_hashes(),'Changed plan/code')
    for n,h in p['files'].items():need(sha(run/n)==h,'Changed frozen file '+n)
    return p
def completed(db,m):return {r[0] for r in db.execute('SELECT id FROM records WHERE model=? AND status="ok"',(m,))}
def get_result(db,m,jid):
    r=db.execute('SELECT data FROM records WHERE model=? AND id=? AND status="ok"',(m,jid)).fetchone()
    need(r is not None,'Missing predecessor '+jid);return json.loads(r[0])
def prior_results(db,m,j):
    if j['condition']=='independent':return []
    result=[]
    for i in range(j['index']):
        w=f'{j["recording"]}_w{i}';cond='independent' if i==0 else 'history'
        result.append(get_result(db,m,f'{w}/{j["representation"]}/{cond}'))
    return result
def response(backend,j,media):
    import numpy as np,re
    torch=backend.torch;proc=backend.processor;p=media[j['window']]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    prompt=j['prompt'];a,b=p['interval']
    label=f'\nFull overview: recording-relative interval [{a:.6f}, {b:.6f}) seconds; nominal {p["fps"]} FPS. Embedded timestamps are recording-relative pair centers.'
    msgs=[{'role':'system','content':[{'type':'text','text':prompt['system']}]},{'role':'user','content':[{'type':'text','text':prompt['user_text']},{'type':'text','text':label},{'type':'video'}]}]
    txt=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    expected,visual,times=vm.expected_tokens(proc,txt,p);need(expected+j['cap']<=65536 and visual==j['expected_visual_tokens'],'Context/visual token budget mismatch')
    lookup={i:k for k,i in enumerate(p['indices'])};rgb=np.memmap(p['path'],mode='r',dtype=np.uint8,shape=(len(lookup),576,768,3))
    arr=torch.from_numpy(np.asarray(rgb[[lookup[x['source']] for x in p['frames']]])).permute(0,3,1,2).contiguous()
    meta=dict(total_num_frames=p['timeline_frames'],fps=float(vm.FPS),frames_indices=[x['output'] for x in p['frames']],width=768,height=576,duration=p['timeline_frames']/float(vm.FPS),video_backend='exact_ffmpeg_cfr')
    z=dict(proc(text=[txt],videos=[arr],videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':[meta]},text_kwargs={'add_special_tokens':False},return_tensors='pt',padding=False,truncation=False))
    need(set(z)=={'input_ids','attention_mask','pixel_values_videos','video_grid_thw'},'Processor keys changed')
    grid=z['video_grid_thw'].tolist();need(grid==[[48,36,48]] and z['input_ids'].shape[1]==expected and int((z['input_ids']==proc.video_token_id).sum())==visual,'Processor changed native grid/token count')
    ids=z['input_ids'][0];decoded=proc.tokenizer.decode(ids[ids!=proc.video_token_id].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    need(re.findall(r'<\d+\.\d seconds>',decoded)==times,'Processor changed recording-relative timestamps')
    inp={k:v.to('cuda:0') for k,v in z.items()};torch.cuda.synchronize();prepared=time.perf_counter()
    with torch.inference_mode():
        out=backend.model.generate(**inp,max_new_tokens=j['cap'],do_sample=False,temperature=None,top_p=None)
    torch.cuda.synchronize();end=time.perf_counter()
    seq=out[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
    eos=backend.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos or [])
    ids=seq[0].tolist();n=next((i+1 for i,x in enumerate(ids) if x in eos),len(ids))
    term='eos' if any(x in eos for x in ids) else 'cap' if n==j['cap'] else 'other'
    return dict(raw_response=raw,termination=term,input_tokens=expected,visual_tokens=visual,output_tokens=n,generation_cap_hit=term=='cap',video_grid_thw=grid,pair_timestamps=times,seconds=end-start,preprocess_seconds=prepared-start,generation_seconds=end-prepared,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
def worker(a):
    os.environ.update(HF_HOME=str(a.root/'hf'),HF_HUB_CACHE=str(a.root/'hf/hub'),TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0,str(HERE/'vendor/stage1'));import backends as b
    import torch
    p=verified_plan(a.run);media=read(a.run/'media_manifest.json');inputs=read(a.run/'model_inputs.json');db=connect(a.run/'results.sqlite');bind(db,sha(a.run/'plan.json'))
    prov={'torch':torch.__version__,'cuda':torch.version.cuda,**{k:md.version(k) for k in ('transformers','peft','accelerate','qwen-vl-utils')}}
    need(prov==CFG['environment'],'Environment mismatch: '+str(prov))
    base=a.root/'models/qwen3_4';need(base.is_dir() and base.resolve().name=='b5de4d4fe33c25175f7c795d8926a4915d264377','Base revision mismatch')
    prov.update(gpu=torch.cuda.get_device_name(0),base=str(base.resolve()),attention=CFG['attention'],precision='BF16 native Stage1 backend')
    pfile=a.run/f'runtime-{a.model}.json'
    if pfile.exists():need(read(pfile)==prov,'Runtime changed; use new run')
    else:write(pfile,prov)
    done=completed(db,a.model);pending=[j for j in phase_jobs(p,a.phase) if j['id'] not in done]
    if not pending:return
    backend=b.load(a.root,a.model,CFG['attention'])
    for i,j in enumerate(pending,1):
        start=time.monotonic();prior=prior_results(db,a.model,j);ctx=history_context(prior) if j['condition']=='history' else None
        inp=inputs[j['window']];job=dict(j,prompt=make_prompt(j['representation'],inp,ctx))
        try:
            z=response(backend,job,media);parsed=parse(z['raw_response'],j['representation'],inp['interval']);status='ok'
        except Exception:z={'raw_response':'','error':traceback.format_exc()};parsed=None;status='error'
        elapsed=time.monotonic()-start;data=dict(z,job=job,parsed=parsed,history_context=ctx,wall_seconds=elapsed,execution_phase=a.phase)
        db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?,?,?)',(a.model,j['id'],status,elapsed,json.dumps(data,ensure_ascii=False,allow_nan=False)));db.commit()
        print(f'{i}/{len(pending)} {a.model} {j["id"]} {status} valid={parsed and parsed["valid"]} steps={len(parsed["steps"]) if parsed else 0} {elapsed:.2f}s output={z.get("output_tokens")}',flush=True)
        if a.phase=='preflight':print('RAW:',z['raw_response'],flush=True)
        if status!='ok':raise RuntimeError(z['error'])
    db.close()
def gate(run,p,m,allow):
    db=connect(run/'results.sqlite');bind(db,sha(run/'plan.json'));grouped=collections.defaultdict(list)
    for j in phase_jobs(p,'preflight'):
        r=get_result(db,m,j['id']);need(r['visual_tokens']==j['expected_visual_tokens'],'Wrong visual budget')
        grouped[j['representation'],j['condition']].append((r['parsed']['valid'] and r['termination']=='eos',len(r['parsed']['steps'])))
    db.close()
    print('Pilot validity/nonempty:',m,{str(k):dict(valid=sum(x[0] for x in v),n=len(v),nonempty=sum(x[1]>0 for x in v)) for k,v in grouped.items()},flush=True)
    bad=[k for k,v in grouped.items() if not any(x[0] for x in v)]
    need(allow or not bad,'Zero completed valid outputs: '+str(bad)+'. Inspect preflight or explicitly accept failures.')
def launch(a):
    p=verified_plan(a.run);fp=sha(a.run/'plan.json');need(a.approve_plan==fp,'Pass --approve-plan with reviewed SHA256: '+fp)
    media=read(a.run/'media_manifest.json');seen=set()
    for r in media.values():
        path=pathlib.Path(r['path'])
        if path in seen:continue
        seen.add(path);need(path.is_file() and path.stat().st_size==r['bytes'] and sha(path)==r['sha256'],'RGB cache changed '+str(path))
    check_space(a.run);locks=[]
    other=list((a.root/'runs').glob('*/launch.lock'))+[pathlib.Path(CFG['root'])/'lsv-stage2-v1/run/launch.lock',pathlib.Path.home()/'stage3_package/run/launch.lock',pathlib.Path(CFG['root'])/'lsv-stage4-v1/launch.lock',pathlib.Path(CFG['v1'])/'launch.lock']
    for path in [a.run/'launch.lock',a.root/'stage3-gpu.lock']+[x for x in other if x.exists() and x!=a.run/'launch.lock']:
        path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a');locks.append(f)
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another evaluation active: '+str(path))
    phase='preflight' if a.command=='preflight' else 'full';models=a.models or (CFG['models'] if phase=='preflight' else ['labcv_e5'])
    error=None
    try:
        if phase=='full':
            for m in models:gate(a.run,p,m,a.accept_invalid_preflight)
        for m in models:
            db=connect(a.run/'results.sqlite');bind(db,fp);remaining={j['id'] for j in phase_jobs(p,phase)}-completed(db,m);db.close()
            if not remaining:print(m,phase,'complete',flush=True);continue
            py=a.root/'envs/qwen3/bin/python';need(py.is_file(),'Missing archived Qwen3 environment')
            logs=a.run/'logs';logs.mkdir(exist_ok=True);log=logs/f'{time.strftime("%Y%m%d-%H%M%S")}-{m}-{phase}.log'
            cmd=[str(py),str(HERE/'run.py'),'worker','--root',str(a.root),'--run',str(a.run),'--model',m,'--phase',phase]
            with log.open('w') as f:
                sub=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=os.environ|{'CUDA_VISIBLE_DEVICES':a.gpu,'PYTHONUNBUFFERED':'1'},pass_fds=tuple(x.fileno() for x in locks))
                write(a.run/'active.json',dict(model=m,phase=phase,pid=sub.pid,log=str(log),started=time.time()));print(m,phase,'PID',sub.pid,'log',log,flush=True)
                try:rc=sub.wait()
                except BaseException:
                    sub.terminate()
                    try:sub.wait(timeout=20)
                    except subprocess.TimeoutExpired:sub.kill();sub.wait()
                    raise
            need(rc==0,'Worker failed; inspect '+str(log))
        if phase=='preflight':
            for m in models:gate(a.run,p,m,True)
    except BaseException as exc:error=str(exc);raise
    finally:write(a.run/'active.json',dict(model=None,phase=None,finished=time.time(),error=error))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['worker','preflight','evaluate']);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--root',type=pathlib.Path,default=pathlib.Path(CFG['stage1_root']));p.add_argument('--models',nargs='+',choices=CFG['models']);p.add_argument('--gpu',default='0');p.add_argument('--approve-plan');p.add_argument('--accept-invalid-preflight',action='store_true');p.add_argument('--model',choices=CFG['models']);p.add_argument('--phase',choices=['preflight','full']);a=p.parse_args()
    a.run=a.run.resolve();a.root=a.root.resolve();signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if a.command=='worker':worker(a)
    else:launch(a)
