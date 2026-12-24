"""Read-only progress monitor: actual PID, expected/committed, rates and ETA."""
from data import *
import argparse,os,sqlite3,time,statistics
def live(pid):
    if not pid:return False
    try:
        os.kill(pid,0)
        return pathlib.Path(f'/proc/{pid}/stat').read_text().split(') ')[-1].split()[0]!='Z'
    except (OSError,IndexError):return False
def snapshot(run):
    p=run/'plan/jobs.json'
    if not p.exists():print('Waiting for frozen plan:',p);return
    jobs=read(p);g=C.defaultdict(list)
    for j in jobs:g[j['task'],j['condition']].append(j)
    idgroup={j['id']:(j['task'],j['condition']) for j in jobs};active=read(run/'active.json') if (run/'active.json').exists() else {}
    print(time.strftime('%F %T'),'active:',active.get('model'),active.get('phase'),'PID',active.get('pid'),'live',live(active.get('pid')))
    if active.get('errors'):print('Errors:',active['errors'])
    for phase in ('preflight','full'):
        p=run/phase/'results.sqlite'
        if not p.exists():continue
        db=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=10);rs=db.execute('SELECT model,id,status,seconds FROM records').fetchall();db.close()
        expected={k:1 if phase=='preflight' else len(v) for k,v in g.items()}
        for model in read(HERE/'config.json')['models']:
            rr=[x for x in rs if x[0]==model];ok=[x for x in rr if x[2]=='ok'];err=len(rr)-len(ok);print(f'{phase:9} {model:10} {len(ok)}/{sum(expected.values())} OK  errors={err}')
            remaining_s=0.;unmeasured=[]
            for k,n in sorted(expected.items()):
                zz=[x for x in ok if idgroup[x[1]]==k];remaining=n-len(zz)
                if remaining and not zz:unmeasured.append('/'.join(k))
                elif remaining:remaining_s+=remaining*statistics.mean(z[3] for z in zz)
                if phase=='full':print(f'  {k[0]:6} {k[1]:12} {len(zz):3}/{n:<3} | mean {statistics.mean(z[3] for z in zz):.2f}s' if zz else f'  {k[0]:6} {k[1]:12} 0/{n}')
            print(f'  measured remaining ~{remaining_s/60:.1f} min; unmeasured groups={len(unmeasured)} (excludes load/setup)')
    log=active.get('log')
    if log and pathlib.Path(log).is_file():
        print('Latest log:');print('\n'.join(pathlib.Path(log).read_text(errors='replace').splitlines()[-4:]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,default=HERE/'run');p.add_argument('--watch',type=float);a=p.parse_args()
    while True:
        if a.watch:print('\033[2J\033[H',end='')
        try:snapshot(a.run)
        except (OSError,sqlite3.Error,ValueError) as e:print('Monitor:',e)
        if not a.watch:break
        time.sleep(a.watch)
