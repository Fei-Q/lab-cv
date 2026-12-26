"""Export reproducibility files and SQLite consistent backups, no video footage or weights."""
from util import *
import argparse,sqlite3,tempfile,zipfile,time
def export(run,out,audit=False):
    out=out.resolve();need(not out.exists(),'Output exists')
    with tempfile.TemporaryDirectory() as d:
        temp=pathlib.Path(d)
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            if audit:
                for p in sorted((run/'audit').rglob('*')):
                    if p.is_file():z.write(p,p.relative_to(run))
            else:
                for name in ['plan.json','mapping.csv','inventory.csv','media_manifest.json','source_manifest.json','case_visibility_review.csv','active.json']:
                    p=run/name
                    if p.is_file():z.write(p,name)
                for pattern in ['runtime-*.json','logs/*','report/*']:
                    for p in sorted(run.glob(pattern)):
                        if p.is_file():z.write(p,p.relative_to(run))
                for phase in ['preflight','full']:
                    p=run/phase/'results.sqlite'
                    if p.is_file():
                        dest=temp/(phase+'.sqlite');src=sqlite3.connect(f'file:{p}?mode=ro',uri=True);db=sqlite3.connect(dest);src.backup(db);db.close();src.close();z.write(dest,phase+'/results.sqlite')
                for p in sorted(HERE.rglob('*')):
                    if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc'):z.write(p,'source/'+str(p.relative_to(HERE)))
    print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--out',type=pathlib.Path);p.add_argument('--audit',action='store_true');a=p.parse_args();out=a.out or pathlib.Path.home()/('LabCV_Stage4_'+('Audit_' if a.audit else 'Results_')+time.strftime('%Y%m%d-%H%M%S')+'.zip');export(a.run,out,a.audit)
