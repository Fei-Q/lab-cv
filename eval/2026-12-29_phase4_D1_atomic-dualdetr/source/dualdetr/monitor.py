"""Read-only monitor, outside immutable experiment hash."""
import os,time
from pathlib import Path
from common import read,now
def show(out,run):
    f=out/"runs"/run/"status.json"
    if not f.exists(): print(f"No worker status: {f}");return
    s=read(f);age=time.time()-s["last_progress_epoch"]
    phase=s["phase"];limits={"initializing":600,"training":300,"validation":300,"scoring":600,"checkpoint":600}
    try:
        os.kill(s["pid"],0)
        p=Path(f"/proc/{s['pid']}/cmdline")
        live=not p.exists() or b"runner.py" in p.read_bytes()
    except OSError:live=False
    warning=""
    if s["status"]=="running":
        if not live:warning=" | DEAD WORKER"
        elif age>limits.get(phase,300):warning=" | STALE"
    done,total=s["completed"],s["total"];progress=done/max(1,total)
    bar="#"*int(30*progress)+"-"*(30-int(30*progress))
    sec=s.get("mean_update_s")
    eta=f"{(total-done)*sec/60:.1f} min training (excludes validation)" if sec and s["status"]=="running" else "unknown"
    print(f"{s['status'].upper()}{warning} | {phase} | Epoch {s['epoch']}/{s['epochs']} | [{bar}] {done}/{total} ({progress:.1%})")
    print(f"Phase {s['phase_done']}/{s['phase_total']} | ETA {eta} | PID {s['pid']} live={live}")
    print(f"Last worker progress: {s['last_progress_utc']} ({age:.0f}s ago) | Refresh: {now()}")
    print("Log:",s["log"])
    if s.get("error"):print("Failure:",s["error"])
