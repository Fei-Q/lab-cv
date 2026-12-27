"""Sequential preflight, training, fixed checkpoint validation, export; restartable."""
import argparse, fcntl, sys,time
from common import *
from compare import complete_eval
def jobs(run,total):
    out=[dict(name='Preflight',kind='preflight',total=1),dict(name='Training',kind='train',total=total)]
    # Full fixed panel at four checkpoints; no new GPU baselines.
    for f in CFG['checkpoint_fractions']:
        step=math.ceil(f*total);cp=f'step-{step:06d}'
        for panel,n,folder in [('integrated',120,'eval'),('focused',60,'eval_focus')]:
            out.append(dict(name=f'{f:.0%} {panel}',kind='eval',total=n,step=step,panel=panel,output=str(run/folder/f'checkpoint-{cp}-video.jsonl')))
    out.append(dict(name='Report/export',kind='report',total=1))
    return out
def train_complete(run,h,total):
    try:
        p=read(run/'progress.json');c=run/'checkpoints'/f'step-{total:06d}'
        return p['status']=='complete' and p['step']==p['total']==total and read(c/'receipt.json')==dict(step=total,plan_sha=h) and all((c/f).stat().st_size>0 for f in ('state.pt','adapter/adapter_config.json','adapter/adapter_model.safetensors'))
    except (OSError,ValueError,KeyError):return False
def main(a):
    run=a.run.resolve();h=a.approve_plan;load_plan(run,h)
    total=math.ceil(len(rows(run/'train.jsonl'))/CFG['grad_accum'])*CFG['epochs'];stages=jobs(run,total)
    state=dict(status='running',stages=stages,completed=[],active=None,updated=time.time(),started=time.time(),plan=h)
    q=run/'queue_status.json';env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONUNBUFFERED='1')
    def update(**kw):state.update(kw,updated=time.time());write(q,state)
    def invoke(args,i,python=a.python):
        path=run/'logs'/f'{i:02d}.log';path.parent.mkdir(exist_ok=True)
        with path.open('a') as f:subprocess.run([python,*map(str,args)],cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (run/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if q.exists():need(read(q)['plan']==h and read(q)['stages']==stages,'Existing queue differs')
        try:
            for i,s in enumerate(stages):
                update(active=i);print(f'[{i+1}/{len(stages)}] {s["name"]}',flush=True)
                common=['--run',run,'--approve-plan',h]
                if s['kind']=='preflight':
                    p=run/'preflight.json'
                    if not (p.exists() and read(p).get('completed') and read(p).get('plan_sha')==h):invoke([HERE/'gpu.py','preflight',*common],i)
                    need(read(p)['completed'],'Preflight incomplete')
                elif s['kind']=='train':
                    if not train_complete(run,h,total):
                        found=any((x/'receipt.json').is_file() for x in (run/'checkpoints').glob('step-*'))
                        # Preserve any uncommitted first-block log on restart.
                        if not found and (run/'train_log.jsonl').exists():os.rename(run/'train_log.jsonl',run/f'uncommitted_{time.time_ns()}.jsonl')
                        invoke([HERE/'gpu.py','train',*common,*(['--resume'] if found else [])],i)
                    need(train_complete(run,h,total),'Training incomplete')
                elif s['kind']=='eval':
                    cp=run/'checkpoints'/f'step-{s["step"]:06d}'/'adapter'
                    # Evaluator independently verifies existing output fingerprint.
                    invoke([HERE/'gpu.py','evaluate',*common,'--model','checkpoint','--adapter',cp,'--panel',s['panel']],i)
                    need(complete_eval(Path(s['output']),run/('valid_focus.jsonl' if s['panel']=='focused' else 'valid.jsonl')),'Incomplete evaluation')
                else:invoke([HERE/'compare.py','--run',run],i,sys.executable)
                state['completed'].append(i);update(active=None)
            update(status='complete');print('QUEUE COMPLETE',flush=True)
        except BaseException as e:update(status='failed',error=str(e));raise
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--approve-plan',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--python',default=os.environ.get('PYTHON','/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python'));main(p.parse_args())
