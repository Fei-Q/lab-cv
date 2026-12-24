"""Launch resumable GPU jobs. One resident model per process and per GPU."""
import argparse,fcntl,subprocess,signal,datetime
from common import *
def plan_update(path,model,jj):
    plan=json.loads(path.read_text()) if path.exists() else {}
    for t,c,r,d in jj:
        k=f'{model}/{t}/{c}'
        plan.setdefault(k,[])
        if key(r) not in plan[k]:plan[k].append(key(r))
    write_json(path,plan)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','run']);p.add_argument('--root',required=True);p.add_argument('--run',default='stage1');p.add_argument('--models',nargs='+',choices=MODELS,default=CFG['default_models']);p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS);p.add_argument('--conditions',nargs='+',choices=['native','text','swap'],default=['native']);p.add_argument('--gpus',nargs='+',default=['0']);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--attention',choices=['sdpa','flash_attention_2'],default='sdpa');p.add_argument('--retry-errors',action='store_true');p.add_argument('--skip-preflight',action='store_true');a=p.parse_args()
    if a.batch_size<1 or len(set(a.gpus))!=len(a.gpus):p.error('positive batch size and distinct GPU IDs required')
    root=paths(a.root)[0];run=root/'runs'/a.run;run.mkdir(parents=True,exist_ok=True)
    lock=open(run/'launch.lock','a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another launcher is active for this run')
    stage=run/'preflight' if a.mode=='preflight' else run
    stage.mkdir(parents=True,exist_ok=True);dbpath=stage/'results.sqlite';db=db_open(dbpath);check_meta(db,a.attention)
    jj=jobs(root,a.tasks,a.conditions,a.mode=='preflight')
    if not jj:raise SystemExit('No jobs for task/condition selection')
    for t,c,r,d in jj:
        if c!='text' and not Path((d or r)['_video_abs']).is_file():raise SystemExit(f'Missing media: {(d or r)["_video_abs"]}; run prepare.py')
    if a.mode=='run' and not a.skip_preflight:
        pre=run/'preflight/results.sqlite'
        if not pre.exists():raise SystemExit('Run preflight with the same selected models/tasks/conditions first')
        pd=db_open(pre);check_meta(pd,a.attention)
        for m in a.models:
            for t,c,r,_ in jobs(root,a.tasks,a.conditions,True):
                if not done(pd,m,t,c,key(r),True):raise SystemExit(f'Preflight incomplete or failed: {m}/{t}/{c}/{key(r)}')
        pd.close()
    for m in a.models:plan_update(stage/'plan.json',m,jj)
    stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    write_json(stage/f'invocation-{stamp}.json',vars(a)|{'fingerprint':fingerprint(a.attention),'config':CFG})
    logs=stage/'logs';logs.mkdir(exist_ok=True)
    try:
        for m in a.models:
            procs=[];backend=CFG['models'][m]['backend'];exe=root/'envs'/backend/'bin/python'
            if not exe.is_file():raise RuntimeError(f'Missing {exe}; run setup_env.sh')
            for s,gpu in enumerate(a.gpus):
                if not any(i%len(a.gpus)==s and not done(db,m,t,c,key(r),a.retry_errors) for i,(t,c,r,d) in enumerate(jj)):continue
                cmd=[str(exe),str(HERE/'worker.py'),'--root',str(root),'--db',str(dbpath),'--model',m,'--tasks',*a.tasks,'--conditions',*a.conditions,'--attention',a.attention,'--batch-size',str(a.batch_size),'--shard',str(s),'--shards',str(len(a.gpus))]
                if a.mode=='preflight':cmd+=['--preflight']
                if a.retry_errors:cmd+=['--retry-errors']
                lp=logs/f'{stamp}-{m}-gpu{gpu}.log'
                with open(lp,'w') as log:
                    proc=subprocess.Popen(cmd,env=os.environ|{'CUDA_VISIBLE_DEVICES':gpu,'PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                procs.append((proc,lp));print(f'{m} GPU {gpu}: {lp}',flush=True)
            write_json(stage/'active.json',{'model':m,'pids':[proc.pid for proc,_ in procs],'gpus':a.gpus,'started':time.time()})
            while any(proc.poll() is None for proc,_ in procs):time.sleep(2)
            failures=[str(lp) for proc,lp in procs if proc.returncode]
            if failures:raise RuntimeError(f'Worker failed; see {failures}. Resume same command after repair.')
    finally:
        for proc,lp in locals().get('procs',[]):
            if proc.poll() is None:proc.terminate()
        for proc,lp in locals().get('procs',[]):
            if proc.poll() is None:
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        write_json(stage/'active.json',{'model':None,'pids':[],'gpus':[]})
    errors=sum(1 for m in a.models for t,c,r,d in jj if not done(db,m,t,c,key(r),True))
    print(f'Finished selection: {errors} missing/failed cases; use monitor.py and --retry-errors')
    raise SystemExit(1 if errors else 0)
if __name__=='__main__':main()
