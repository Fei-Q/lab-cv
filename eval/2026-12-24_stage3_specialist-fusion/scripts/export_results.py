"""Export completed requested models, DB backups, logs, CPU tables, and frozen plan."""
from data import *
from report import report
from monitor import live
import argparse,sqlite3,tempfile,shutil,zipfile,time
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,default=HERE/'run');p.add_argument('--models',nargs='+',choices=read(HERE/'config.json')['models'],default=read(HERE/'config.json')['models']);p.add_argument('--out',type=pathlib.Path);a=p.parse_args()
    active=read(a.run/'active.json') if (a.run/'active.json').exists() else {};need(not live(active.get('controller_pid')) and not live(active.get('pid')),'Stop/wait for GPU job before final export')
    jobs=read(a.run/'plan/jobs.json');ids={j['id'] for j in jobs}
    dst=a.out or a.run.parent/f'LabCV_Stage3_Results_{time.strftime("%Y%m%d-%H%M%S")}.zip';need(not dst.exists(),'Export already exists')
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td)
        for n in ('cpu','plan','logs'):
            if (a.run/n).exists():shutil.copytree(a.run/n,root/n)
        for p in a.run.glob('*.json'):shutil.copy2(p,root/p.name)
        for phase in ('preflight','full'):
            p=a.run/phase/'results.sqlite';need(p.is_file(),'DB missing '+str(p));(root/phase).mkdir()
            with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as src,sqlite3.connect(root/phase/'results.sqlite') as dest:
                src.backup(dest)
                if phase=='full':
                    for m in a.models:need(ids=={r[0] for r in src.execute('SELECT id FROM records WHERE model=? AND status="ok"',(m,))},'Incomplete requested model '+m)
        report(root,root/'report')
        for n in ('config.json','INPUT_SHA256.json','README.md'):shutil.copy2(HERE/n,root/n)
        write(root/'export_manifest.json',{'requested_complete_models':a.models,'expected_jobs_per_model':len(ids),'files':{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}})
        dst.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p in sorted(root.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(root))
    print('Export complete:',dst)
if __name__=='__main__':main()
