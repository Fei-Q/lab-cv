#!/usr/bin/env python3
"""Status and process liveness, not a job launcher."""
import argparse,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--once',action='store_true');a=p.parse_args()
while True:
    q=a.out/'status.json'
    if not q.exists():print('No status file:',q);break
    s=json.loads(q.read_text());pid=s.get('pid');alive=False
    if isinstance(pid,int) and pid>0:
        try:
            os.kill(pid,0);cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ');alive=b'train.py' in cmd
        except OSError:pass
    print(json.dumps(dict(phase=s.get('phase'),pid=pid,process_seen=alive,heartbeat_age_s=round(time.time()-s.get('updated',0),1),step=s.get('step'),total=s.get('target_updates'),epoch=s.get('epoch'),current=s.get('current'),operation=s.get('operation'),loss=s.get('loss'),validation=s.get('tag'),validation_done=s.get('validation_done'),validation_total=s.get('validation_total'),checkpoint=s.get('last_checkpoint'),backup=s.get('backup'),error=s.get('error'))),flush=True)
    if a.once or not alive or s.get('phase') in ('completed','paused','error','preflight_complete','ordinary_performance_guard'):break
    time.sleep(5)
