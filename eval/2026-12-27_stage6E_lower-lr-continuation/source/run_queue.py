"""Restartable sequential queue with process identity and explicit error reporting."""
import argparse, fcntl, sys, time
from common import *
from compare import complete_eval, export_results

def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start_ticks=fields[19],state=fields[0])
    except (OSError,IndexError):return None

def alive(obj):
    cur=identity(obj['pid']) if obj else None
    return bool(cur and cur['start_ticks']==obj['start_ticks'] and cur['state']!='Z')

def jobs(run,total):
    out=[dict(name='Preflight',kind='preflight',total=1),dict(name='Training',kind='train',total=total)]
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

def tail(path,n=20):
    try:return '\n'.join(path.read_text(errors='replace').splitlines()[-n:])
    except OSError:return ''

def main(a):
    run=a.run.resolve();h=a.approve_plan;load_plan(run,h)
    total=math.ceil(len(rows(run/'train.jsonl'))/CFG['grad_accum'])*CFG['epochs'];stages=jobs(run,total)
    state=dict(status='running',stages=stages,completed=[],active=None,updated=time.time(),started=time.time(),plan=h,queue_process=identity(os.getpid()),worker_process=None)
    q=run/'queue_status.json';env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONUNBUFFERED='1')
    def update(**kw):state.update(kw,updated=time.time());write(q,state)
    def invoke(args,i,python=a.python):
        path=run/'logs'/f'{i:02d}.log';path.parent.mkdir(exist_ok=True)
        cmd=[python,*map(str,args)]
        with path.open('a') as f:
            f.write(f'\n--- JOB START {time.strftime("%Y-%m-%d %H:%M:%S %z")} ---\n');f.flush()
            with subprocess.Popen(cmd,cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT) as child:
                update(worker_process=identity(child.pid),log_path=str(path))
                rc=child.wait()
                update(worker_process=None,exit_code=rc)
                if rc:
                    raise RuntimeError(f'{stages[i]["name"]} exited {rc}; log: {path}\n{tail(path)}')
    with (run/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if q.exists():
            old=read(q);need(old['plan']==h and old['stages']==stages,'Existing queue differs')
            need(not alive(old.get('worker_process')),'Previous worker still alive; do not launch duplicate')
        try:
            for i,s in enumerate(stages):
                update(active=i,active_started=time.time(),worker_process=None,log_path=str(run/'logs'/f'{i:02d}.log'),exit_code=None)
                print(f'[{i+1}/{len(stages)}] {s["name"]}',flush=True)
                common=['--run',run,'--approve-plan',h]
                if s['kind']=='preflight':
                    p=run/'preflight.json'
                    if not (p.exists() and read(p).get('completed') and read(p).get('plan_sha')==h):invoke([HERE/'gpu.py','preflight',*common],i)
                    need(read(p)['completed'] and read(p)['plan_sha']==h,'Preflight incomplete')
                elif s['kind']=='train':
                    if not train_complete(run,h,total):
                        found=any((x/'receipt.json').is_file() for x in (run/'checkpoints').glob('step-*'))
                        if not found and (run/'train_log.jsonl').exists():os.rename(run/'train_log.jsonl',run/f'uncommitted_{time.time_ns()}.jsonl')
                        invoke([HERE/'gpu.py','train',*common,*(['--resume'] if found else [])],i)
                    need(train_complete(run,h,total),'Training incomplete')
                elif s['kind']=='eval':
                    cp=run/'checkpoints'/f'step-{s["step"]:06d}'/'adapter'
                    invoke([HERE/'gpu.py','evaluate',*common,'--model','checkpoint','--adapter',cp,'--panel',s['panel']],i)
                    need(complete_eval(Path(s['output']),run/('valid_focus.jsonl' if s['panel']=='focused' else 'valid.jsonl')),'Incomplete evaluation')
                else:invoke([HERE/'compare.py','--run',run],i,sys.executable)
                state['completed'].append(i);update(active=None)
            update(status='complete',finished=time.time())
            # Refresh archive after final queue status, so downloaded queue metadata is complete.
            export_results(run)
            print('QUEUE COMPLETE',flush=True)
        except BaseException as e:
            update(status='failed',error=str(e),error_log=tail(Path(state['log_path'])) if state.get('log_path') else '');raise
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--approve-plan',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--python',default=os.environ.get('PYTHON','/mnt/disks/labcv/lsv-stage1-v2/envs/qwen3/bin/python'));main(p.parse_args())
