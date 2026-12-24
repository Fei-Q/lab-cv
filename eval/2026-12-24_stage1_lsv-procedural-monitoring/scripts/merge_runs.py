"""Merge stopped VM results into a fresh local run, preserving source records."""
import argparse
from common import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',default='stage1-merged');p.add_argument('--sources',nargs='+',required=True,help='Directories copied from each stopped VM, each containing results.sqlite and plan.json');a=p.parse_args()
    dest=paths(a.root)[0]/'runs'/a.run
    if dest.exists():raise RuntimeError('Choose new destination run; no overwrite')
    merged={};plan={};meta=None
    for source in a.sources:
        src=Path(source).resolve()
        with sqlite3.connect(f'file:{src/"results.sqlite"}?mode=ro',uri=True) as db:
            m=dict(db.execute('SELECT key,value FROM meta'))
            if meta is None:meta=m
            elif m!=meta:raise RuntimeError(f'Fingerprint mismatch: {source}')
            for row in db.execute('SELECT * FROM results'):
                k=row[:4]
                if k in merged and merged[k]!=row:raise RuntimeError(f'Conflicting duplicate result: {k}')
                merged[k]=row
        for group,ids in json.loads((src/'plan.json').read_text()).items():
            plan[group]=sorted(set(plan.get(group,[]))|set(ids))
    out=db_open(dest/'results.sqlite')
    with out:
        out.executemany('INSERT INTO meta VALUES (?,?)',list(meta.items()))
        out.executemany('INSERT INTO results VALUES (?,?,?,?,?,?,?,?)',list(merged.values()))
    out.close();write_json(dest/'plan.json',plan);write_json(dest/'merge_sources.json',list(a.sources))
    print(f'Merged {len(merged)} unique results to {dest}')
if __name__=='__main__':main()
