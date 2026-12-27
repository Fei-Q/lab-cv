"""Sequential, restartable Stage 6A/6B GPU queue. No process is killed."""
import argparse, fcntl, sys, time, traceback
from common import *
from build import checked_parent,make

def pid_is_training(pid,parent,approval):
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        args=[os.fsdecode(x) for x in args]
        return 'train' in args and any(x.endswith('gpu.py') for x in args) and str(parent) in args and approval in args
    except (OSError,ValueError):return False

def parent_finished(parent,approval):
    try:
        checked_parent(parent,approval)
        with (parent/'gpu.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return True
    except (OSError,RuntimeError,KeyError,ValueError):return False

def complete_eval(path,ref):
    if not path.exists():return False
    a=rows(path);b=rows(ref)
    return len(a)==len(b) and len({r['id'] for r in a})==len(a) and {r['id'] for r in a}=={r['id'] for r in b} and len({r['fingerprint'] for r in a})==1

def train_complete(run,plan,total=100):
    try:
        p=read(run/'progress.json');c=run/'checkpoints'/f'step-{total:06d}'
        return p['status']=='complete' and p['step']==p['total']==total and read(c/'receipt.json')==dict(step=total,plan_sha=plan) and all((c/f).stat().st_size>0 for f in ('state.pt','adapter/adapter_config.json','adapter/adapter_model.safetensors'))
    except (OSError,ValueError,KeyError):return False

def stage_defs(parent,root,epoch1):
    s=[dict(name='Wait for 6A training',kind='train',run=str(parent),total=200)]
    for model,tag in [('m0','M0'),('e5','E5')]+([('checkpoint','6A epoch 1')] if epoch1 else [])+[('checkpoint','6A final')]:
        cp='step-000100' if tag=='6A epoch 1' else 'step-000200'
        output=parent/'eval'/f'{model}-{cp if model=="checkpoint" else "base"}-video.jsonl'
        s.append(dict(name=f'{tag} integrated eval',kind='eval',run=str(parent),total=120,output=str(output),model=model,cp=cp))
    s.append(dict(name='Build matched branches',kind='cpu',total=1))
    s.append(dict(name='6A focused eval',kind='eval',run=str(root/'A'),total=60,output=str(root/'A'/'eval_focus'/'parent-base-video.jsonl'),model='parent',panel='focused'))
    for b in ('A','C'):
        run=root/b
        s += [dict(name=f'6B-{b} preflight',kind='preflight',run=str(run),total=1,branch=b),
              dict(name=f'6B-{b} train',kind='train',run=str(run),total=100,branch=b),
              dict(name=f'6B-{b} integrated eval',kind='eval',run=str(run),total=120,output=str(run/'eval'/'checkpoint-step-000100-video.jsonl'),model='checkpoint',panel='integrated',branch=b),
              dict(name=f'6B-{b} focused eval',kind='eval',run=str(run),total=60,output=str(run/'eval_focus'/'checkpoint-step-000100-video.jsonl'),model='checkpoint',panel='focused',branch=b)]
    s.append(dict(name='Report and export',kind='cpu',total=1))
    return s

def run_cmd(cmd,cwd,log,env=None):
    print('RUN',cmd,flush=True);log.parent.mkdir(exist_ok=True,parents=True)
    with log.open('a') as f:
        # stdout goes to per-stage log, queue log remains concise.
        subprocess.run([str(x) for x in cmd],cwd=cwd,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)

def queue(a):
    parent=a.parent.resolve();root=a.run.resolve();pkg=a.parent_package.resolve()
    need(root!=parent and parent not in root.parents,'Stage6B must have separate run directory')
    need((pkg/'stage6a.sh').is_file(),'Parent package missing');checked_parent(parent,a.parent_plan,False)
    subprocess.run([sys.executable,'-c','from common import *; import sys; load_plan(Path(sys.argv[1]),sys.argv[2])',str(parent),a.parent_plan],cwd=pkg,check=True)
    stages=stage_defs(parent,root,a.epoch1)
    root.mkdir(parents=True,exist_ok=True)
    state=dict(status='running',stages=stages,completed=[],active=None,updated=time.time(),parent_plan=a.parent_plan,started=time.time())
    status=root/'queue_status.json'
    def update(**kw):
        state.update(kw,updated=time.time());write(status,state)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if status.exists():
            old=read(status);need(old['parent_plan']==a.parent_plan and old['stages']==stages,'Existing queue differs; do not change plan on resume')
        try:
            for i,s in enumerate(stages):
                update(active=i);name=s['name'];print(f'[{i+1}/{len(stages)}] {name}',flush=True)
                log=root/'logs'/f'{i:02d}.log';r=Path(s.get('run',root))
                if i==0:
                    while not parent_finished(parent,a.parent_plan):
                        need(a.train_pid and pid_is_training(a.train_pid,parent,a.parent_plan),'6A training is not complete and specified worker is not alive; queue stopped')
                        time.sleep(15);update()
                    checked_parent(parent,a.parent_plan)
                elif name=='Build matched branches':
                    make(root,parent,a.parent_plan)
                elif name=='Report and export':
                    run_cmd([sys.executable,HERE/'compare.py','--run',root,'--parent',parent,'--epoch1' if a.epoch1 else '--no-epoch1'],HERE,log)
                elif s['kind']=='eval' and r==parent:
                    # Always invoke parent evaluator for its exact fingerprint checks.
                    args=['bash',pkg/'stage6a.sh','evaluate','--run',parent,'--gpu',str(a.gpu),'--approve-plan',a.parent_plan,'--model',s['model']]
                    if s['model']=='checkpoint':args+=['--adapter',parent/'checkpoints'/s['cp']/'adapter']
                    run_cmd(args,pkg,log,dict(os.environ,PYTHON=a.python));need(complete_eval(Path(s['output']),parent/'valid.jsonl'),'Incomplete parent evaluation')
                    if name=='6A final integrated eval':need(any(x['strict_valid'] for x in rows(Path(s['output']))),'6A final produced zero parseable outputs; inspect before further training')
                else:
                    plan=sha(r/'plan.json');load_plan(r,plan)
                    args=[a.python,HERE/'gpu.py'];common=['--run',r,'--approve-plan',plan]
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONUNBUFFERED='1')
                    if s['kind']=='preflight':
                        pf=r/'preflight.json'
                        if not (pf.exists() and read(pf).get('completed') and read(pf).get('plan_sha')==plan):run_cmd(args+['preflight']+common,HERE,log,env)
                        need(read(pf).get('completed') and read(pf).get('plan_sha')==plan,'Preflight incomplete')
                    elif s['kind']=='train':
                        if not train_complete(r,plan):
                            resume=any((p/'state.pt').is_file() for p in (r/'checkpoints').glob('step-*'))
                            run_cmd(args+['train']+common+(['--resume'] if resume else []),HERE,log,env)
                        need(train_complete(r,plan),'Branch training not complete')
                    elif s['kind']=='eval':
                        extra=['--model',s['model'],'--panel',s['panel']]
                        if s['model']=='checkpoint':extra+=['--adapter',r/'checkpoints'/'step-000100'/'adapter']
                        run_cmd(args+['evaluate']+common+extra,HERE,log,env)
                        need(complete_eval(Path(s['output']),r/('valid_focus.jsonl' if s['panel']=='focused' else 'valid.jsonl')),'Incomplete 6B evaluation')
                    else:raise RuntimeError('Unknown stage')
                state['completed'].append(i);update(active=None)
            update(status='complete');print('QUEUE COMPLETE',flush=True)
        except BaseException as e:
            update(status='failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--parent',type=Path,default=Path('/mnt/disks/labcv/lsv-stage6a-v1'));p.add_argument('--parent-package',type=Path,default=Path.home()/'stage6a_package')
    p.add_argument('--parent-plan',required=True);p.add_argument('--train-pid',type=int);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--python',default=os.environ.get('PYTHON','/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python'));p.add_argument('--epoch1',action='store_true')
    args=p.parse_args();queue(args)
