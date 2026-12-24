import argparse,shutil,subprocess,datetime
from common import *
def show(stage):
    db=db_open(stage/'results.sqlite');plan=json.loads((stage/'plan.json').read_text()) if (stage/'plan.json').exists() else {}
    active=json.loads((stage/'active.json').read_text()) if (stage/'active.json').exists() else {}
    def live(pid):
        try:os.kill(pid,0);return True
        except OSError:return False
    n_gpu=sum(live(p) for p in active.get('pids',[]))
    print(datetime.datetime.now().isoformat(timespec='seconds'), 'Active:',active.get('model') if n_gpu else 'none','workers:',n_gpu)
    print(f'{"model/task/condition":45} {"OK":>5} {"ERR":>5} {"TODO":>5} {"TOTAL":>5} {"s/case":>9} {"peak GiB":>9}')
    eta=0;unknown=False
    for group,ids in plan.items():
        m,t,c=group.split('/')
        rr=db.execute('SELECT id,status,seconds,data FROM results WHERE model=? AND task=? AND condition=?',(m,t,c)).fetchall()
        rr=[x for x in rr if x[0] in ids];ok=[x for x in rr if x[1]=='ok'];err=len(rr)-len(ok);todo=len(ids)-len(rr)
        avg=sum(x[2] or 0 for x in ok)/len(ok) if ok else None
        peaks=[json.loads(x[3]).get('peak_allocated_gib',0) for x in ok]
        print(f'{group:45} {len(ok):5} {err:5} {todo:5} {len(ids):5} {avg if avg is not None else 0:9.2f} {max(peaks,default=0):9.2f}')
        if todo:
            if avg is None:unknown=True
            else:eta+=todo*avg
    print(f'Estimated remaining GPU-hours for measured groups: {eta/3600:.2f}'+(' (unmeasured groups excluded)' if unknown else ''))
    if n_gpu:print(f'Idealized wall-time for measured groups at current worker count: {eta/n_gpu/3600:.2f} h (excludes loads, retries and imbalance)')
    if shutil.which('nvidia-smi'):
        subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv'],check=False)
    db.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',default='stage1');p.add_argument('--preflight',action='store_true');p.add_argument('--watch',type=float,default=0);a=p.parse_args()
    stage=paths(a.root)[0]/'runs'/a.run
    if a.preflight:stage=stage/'preflight'
    while True:
        show(stage)
        if not a.watch:break
        time.sleep(a.watch)
