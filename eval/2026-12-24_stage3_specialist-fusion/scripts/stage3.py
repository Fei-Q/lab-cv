"""CPU preparation entry point (no GPU)."""
from data import *
from analyze_specialists import analyze
from prepare_fusion import plan
import argparse
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','prepare']);p.add_argument('--run',type=pathlib.Path,default=HERE/'run');a=p.parse_args()
    manifest=read(HERE/'INPUT_SHA256.json')
    for n,h in manifest.items():need(sha(HERE/n)==h,'Input digest mismatch '+n)
    d=Dataset();print('Verified 30 recordings, frozen 576 jobs, 2880 prior predictions and both specialist caches',flush=True)
    if a.command=='prepare':
        a.run.mkdir(parents=True,exist_ok=True)
        prep={str(p.relative_to(HERE)):sha(p) for p in [HERE/'config.json',HERE/'INPUT_SHA256.json',HERE/'data.py',HERE/'analyze_specialists.py',HERE/'prepare_fusion.py']}
        q=a.run/'preparation_fingerprint.json'
        if q.exists():need(read(q)==prep,'Preparation fingerprint changed; use a new run directory')
        else:write(q,prep)
        analyze(d,a.run/'cpu');plan(d,a.run/'plan')
        print('CPU preparation complete. Inspect cpu/summary.json and paired_summary.csv before GPU launch.',flush=True)
if __name__=='__main__':main()
