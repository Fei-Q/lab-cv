from util import *
import argparse,sqlite3,time
def show(run):
    p=read(run/'plan.json');n=len(p['jobs']);active=read(run/'active.json') if (run/'active.json').exists() else {}
    print(time.strftime('%F %T'), 'active:',active)
    pid=active.get('pid')
    if pid:
        try:os.kill(pid,0);print('Worker PID exists')
        except OSError:print('Worker PID not live')
    dbpath=run/'full/results.sqlite'
    if not dbpath.exists():return
    db=sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True);r=db.execute('SELECT model,status,count(*),avg(seconds) FROM records GROUP BY model,status').fetchall();db.close()
    for m,st,k,avg in r:print(f'{m}: {k}/{n} {st}; avg {avg:.2f}s; remaining inference estimate {(n-k)*avg/60:.1f} min' if st=='ok' else f'{m}: {k} {st}')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--watch',type=float,default=0);a=p.parse_args()
    while True:
        show(a.run)
        if a.watch<=0:break
        time.sleep(a.watch)
