"""Export raw results, plan and review/report data; exclude private video media."""
from util import *
import argparse,sqlite3,tempfile,zipfile,time
ap=argparse.ArgumentParser(__doc__);ap.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));ap.add_argument('--out',type=pathlib.Path);a=ap.parse_args()
run=a.run.resolve();out=a.out or (pathlib.Path.cwd()/f'LabCV_Stage5_V2_Results_{time.strftime("%Y%m%d-%H%M%S")}.zip');out=out.resolve();need(not out.exists(),'Refusing to overwrite export');need((run/'plan.json').is_file(),'No plan')
with tempfile.TemporaryDirectory() as t:
    d=pathlib.Path(t);files=[]
    for p in sorted(run.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(run)
        if rel.parts[0] in ('media','rgb') or p.suffix in ('.lock','.mp4','.zip') or p.name.endswith(('-wal','-shm')):continue
        if p.suffix=='.sqlite':
            dst=d/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as src,sqlite3.connect(dst) as target:src.backup(target)
            files.append((dst,str(rel)))
        else:files.append((p,str(rel)))
    # Include reproducible source (not duplicate Stage 1/2 archives).
    for p in [*HERE.glob('*.py'),*HERE.glob('*.sh'),HERE/'README.md',HERE/'config.json',HERE/'INPUT_SHA256.json',* (HERE/'vendor').rglob('*.py'),HERE/'vendor/stage1/config.json',HERE/'inputs/sources.json',HERE/'inputs/panel_manifest.json',HERE/'inputs/specialists.json',* (HERE/'vendor/native/reference').glob('*.json')]:
        files.append((p,'package/'+str(p.relative_to(HERE))))
    receipt=d/'SHA256SUMS.json';write(receipt,{n:sha(p) for p,n in files});files.append((receipt,receipt.name))
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for p,n in files:z.write(p,n)
    with zipfile.ZipFile(out) as z:need(z.testzip() is None,'Corrupt ZIP')
print(out,sha(out))
