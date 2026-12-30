"""Display-only monitoring; excluded from immutable science hash."""
import os
import time
from pathlib import Path
from stage1 import CFG,read,now

def monitor(args):
    state=args.out.resolve()/"runs"/args.run/"status.json"
    if not state.exists():
        print(f"No worker status: {state}");return
    s=read(state); now_t=time.time()
    age=now_t-s["last_progress_epoch"]
    live=False
    try:
        os.kill(s["pid"],0)
        proc=Path(f"/proc/{s['pid']}/cmdline")
        live=not proc.exists() or b"baseline_worker.py" in proc.read_bytes()
    except (OSError,KeyError): pass
    limit=CFG["monitor_stale_seconds"].get(s["phase"],300)
    status=s["status"]
    warn=""
    if status=="running" and not live: warn=" | DEAD WORKER"
    elif status=="running" and age>limit: warn=f" | STALE (>{limit}s)"
    total=s["total"];done=s["completed"];pct=done/max(1,total)
    bar="#"*int(pct*30)+"-"*(30-int(pct*30))
    eta="unknown" if done==0 or status!="running" else f"{(total-done)*s.get('mean_recording_s',0)/60:.1f} min"
    print(f"{status.upper()}{warn} | {s['phase']} | {done}/{total} [{bar}] {pct:.1%} | ETA {eta}")
    print(f"PID {s['pid']} live={live} | Last actual progress: {s['last_progress_utc']} ({age:.0f}s ago) | Refresh: {now()}")
    print(f"Current: {s.get('current')} | Log: {s['log']}")
    if s.get("error"): print("Failure:",s["error"])

