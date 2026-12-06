"""Persist runner stdout/stderr and early launch failures without changing trainer state."""
import os,sys,subprocess,time,signal,uuid
from pathlib import Path
from telemetry import write_json,proc_identity

def main():
    out=Path(sys.argv[1]).resolve();cmd=sys.argv[2:]
    # Only apply these guards to the actual runner, not standalone CPU fixtures.
    names=[Path(x).name for x in cmd[:4]]
    if 'train.py' in names and not out.is_relative_to(Path('/mnt/disks/labcv/phase4/runs').resolve()):raise ValueError('Training output must be inside phase4/runs')
    if 'prepare.py' in names:
        base=Path(cmd[cmd.index('--base')+1] if '--base' in cmd else '/mnt/disks/labcv').resolve()
        if any(out.is_relative_to(base/x) for x in ('execution','source','media')):raise ValueError('Preparation output must be separate from historical roots')
    out.mkdir(parents=True,exist_ok=True)
    logs=out/'launcher_logs';logs.mkdir(exist_ok=True);log=logs/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]+'.log');start=time.time();state={'phase':'starting','started':start,'log_path':str(log)}
    try:
        with log.open('w',buffering=1) as f:
            p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,errors='replace');state.update(pid=p.pid,identity=proc_identity(p.pid),updated=time.time());write_json(out/'launch_status.json',state)
            def relay(sig,frame):
                if p.poll() is None:p.send_signal(sig)
            signal.signal(signal.SIGTERM,relay);signal.signal(signal.SIGINT,relay)
            for line in p.stdout:
                f.write(line)
                try:sys.stdout.write(line);sys.stdout.flush()
                except BrokenPipeError:pass
            rc=p.wait();state.update(phase='launcher_finished' if rc==0 else 'error',exit_code=rc,updated=time.time())
            if rc:state['error']=f'Runner exited with code {rc}; inspect {log}'
            write_json(out/'launch_status.json',state);return rc if rc>=0 else 128-rc
    except Exception as e:
        state.update(phase='error',error=repr(e),updated=time.time());write_json(out/'launch_status.json',state);raise
if __name__=='__main__':sys.exit(main())
