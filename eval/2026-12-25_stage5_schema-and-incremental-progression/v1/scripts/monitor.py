"""Read-only progress and recent throughput."""
from util import *
import argparse,sqlite3,time
from run import phase_jobs
p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));a=p.parse_args()
planfile=a.run/'plan.json'
if not planfile.exists():print('No prepared plan at',planfile);raise SystemExit(0)
plan=read(planfile)
active=a.run/'active.json'
if active.exists():print('Active record:',read(active))
for phase in ('preflight','full'):
    dbpath=a.run/phase/'results.sqlite';n=len(phase_jobs(plan,phase))
    if not dbpath.exists():print(phase,': not started');continue
    with sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True) as db:
        for m in plan['models']:
            r=db.execute("SELECT count(*),sum(seconds) FROM records WHERE model=? AND status='ok'",(m,)).fetchone()
            done=r[0];recent=db.execute("SELECT seconds FROM records WHERE model=? AND status='ok' ORDER BY rowid DESC LIMIT 12",(m,)).fetchall()
            eta=(n-done)*sum(x[0] for x in recent)/len(recent)/60 if recent else None
            print(f'{phase} {m}: {done}/{n} ({100*done/n:.1f}%), case time {(r[1] or 0)/60:.1f} min, per-model remaining estimate {eta:.1f} min (excludes loading/other models)' if eta is not None else f'{phase} {m}: {done}/{n}')
