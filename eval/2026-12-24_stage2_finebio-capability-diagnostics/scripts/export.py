#!/usr/bin/env python3
"""Snapshot Stage 2 results, reports, provenance. No clip, model or source footage transfer."""
import argparse, shutil, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path
from prepare import BASE,HERE,panel,need
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--panel',type=Path,default=BASE/'lsv-stage2-v1/panel');p.add_argument('--run',type=Path,default=BASE/'lsv-stage2-v1/run');a=p.parse_args()
    panel(a.panel)
    need((a.run/'full/results.sqlite').is_file(),'No full evaluation results')
    with tempfile.TemporaryDirectory() as x:
        dst=Path(x);pd=dst/'panel';rd=dst/'run';pd.mkdir();rd.mkdir()
        for f in a.panel.iterdir():
            if f.is_file() and f.suffix in ('.json','.csv'):shutil.copy2(f,pd/f.name)
        for phase in ('preflight','full'):
            src=a.run/phase/'results.sqlite'
            if not src.exists():continue
            target=rd/phase;target.mkdir()
            with sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True) as s,sqlite3.connect(target/'results.sqlite') as d:
                s.backup(d);need(d.execute('PRAGMA integrity_check').fetchone()[0]=='ok','SQLite backup integrity failure')
        for f in a.run.glob('*.json'):shutil.copy2(f,rd/f.name)
        if (a.run/'logs').exists():shutil.copytree(a.run/'logs',rd/'logs')
        subprocess.run([sys.executable,str(HERE/'report.py'),'--panel',str(pd),'--run',str(rd),'--export',str(dst/'report'),'--quiet'],check=True)
        path=Path.home()/f'LabCV_Stage2_Results_{time.strftime("%Y%m%d-%H%M%S")}'
        need(not path.with_suffix('.zip').exists(),'Archive path already exists')
        print(shutil.make_archive(str(path),'zip',dst))
if __name__=='__main__':main()
