"""Export compact data and logs, not large models/videos/optimizer states."""
import argparse,zipfile,datetime
from common import *
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--out',type=Path);a=p.parse_args()
out=a.out or Path.home()/f'LabCV_Stage6A_Results_{datetime.datetime.now():%Y%m%d-%H%M%S}.zip'
need(not out.exists(),'Output exists')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for q in sorted(a.run.rglob('*')):
        if not q.is_file():continue
        r=q.relative_to(a.run)
        if r.parts[0] in ('checkpoints','review_exports') or q.suffix not in ('.json','.jsonl','.log','.csv'):continue
        z.write(q,Path('run')/r)
    for q in sorted(HERE.rglob('*')):
        if q.is_file() and '__pycache__' not in q.parts:z.write(q,Path('package')/q.relative_to(HERE))
print(out,out.stat().st_size)
