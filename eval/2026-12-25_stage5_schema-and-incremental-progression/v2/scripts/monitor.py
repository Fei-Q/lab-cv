from util import *
from prepare import phase_jobs
import argparse,sqlite3
p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));a=p.parse_args();plan=read(a.run/'plan.json');dbp=a.run/'results.sqlite'
if (a.run/'active.json').exists():print(read(a.run/'active.json'))
if not dbp.exists():print('No GPU runs started');raise SystemExit(0)
with sqlite3.connect(f'file:{dbp}?mode=ro',uri=True) as db:
    for m in plan['models']:
        rr=dict(db.execute("SELECT id,seconds FROM records WHERE model=? AND status='ok'",(m,)))
        for phase in ('preflight','full'):
            ids={j['id'] for j in phase_jobs(plan,phase)};done=ids&rr.keys();print(m,phase,f'{len(done)}/{len(ids)}',f'case-minutes {sum(rr[i] for i in done)/60:.1f}')
