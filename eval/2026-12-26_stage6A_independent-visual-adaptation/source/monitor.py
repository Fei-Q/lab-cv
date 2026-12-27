import argparse,time,datetime
from common import *
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--once',action='store_true');p.add_argument('--interval',type=float,default=5);a=p.parse_args()
while True:
    print('\033[2J\033[H' if not a.once else '',end='')
    print(datetime.datetime.now().isoformat(timespec='seconds'),a.run)
    z=a.run/'progress.json';f=a.run/'train_log.jsonl'
    if z.exists():
        x=read(z);print('TRAIN',x,'age seconds',round(time.time()-x['updated']))
    if f.exists():
        rr=rows(f);last=rr[-1];print('Last completed update',last)
        avg=sum(r['seconds'] for r in rr[-10:])/len(rr[-10:]);print('Estimated remaining minutes',round((last['total']-last['step'])*avg/60,1))
    if (a.run/'valid.jsonl').exists():
        n=len(rows(a.run/'valid.jsonl'))
        for q in sorted((a.run/'eval').glob('*.jsonl')):
            rr=rows(q);print(q.stem,len(rr),'/',n,'valid',sum(x['strict_valid'] for x in rr))
    for q in sorted((a.run/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)[-1:]:
        print('Latest log:',q);print('\n'.join(q.read_text(errors='replace').splitlines()[-5:]))
    if a.once:break
    time.sleep(a.interval)
