"""Local append-only instrumentation; no threads and no model/device dependencies."""
import json, os, time, uuid, socket
from pathlib import Path

def proc_identity(pid):
    try:
        raw=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return {'start_ticks':int(raw[19]),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'host':socket.gethostname(),'proc_state':raw[0]}
    except (OSError,ValueError,IndexError):return None

def write_json(path,obj):
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));os.replace(tmp,path)

def append_json(path,obj):
    with path.open('a') as f:f.write(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')

class Telemetry:
    def __init__(self,out,kind,**initial):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.state=dict(pid=os.getpid(),identity=proc_identity(os.getpid()),session=uuid.uuid4().hex,kind=kind,started=time.time(),**initial);self.phase=None;self.stage_start=time.monotonic();self.last=time.time()
    def update(self,**fields):
        now=time.time();phase=fields.get('phase',fields.get('stage',self.phase[0] if self.phase else 'starting'));key=(phase,fields.get('split',self.state.get('split')) if phase in ('building','selecting','window_inventory','validating') else None,fields.get('tag',self.state.get('tag')) if phase=='validation' else None)
        if key!=self.phase:
            if self.phase is not None:append_json(self.out/'events.jsonl',dict(session=self.state['session'],time=now,event='stage_end',stage=self.phase[0],scope=self.phase[1:] ,seconds=time.monotonic()-self.stage_start))
            self.phase=key;self.stage_start=time.monotonic();self.state['stage_started']=now
            # stage-specific counters must not carry into a new stage
            for k in ('completed','total','operation','generated_current','backup_log','backup_operation','error','last_case','input_tokens','visual_tokens','supervised_tokens'):self.state.pop(k,None)
            append_json(self.out/'events.jsonl',dict(session=self.state['session'],time=now,event='stage_start',stage=phase,scope=key[1:]))
        self.state.update(fields,phase=phase,updated=now,updated_unix=now);self.state['progress_at']=now
        write_json(self.out/'status.json',self.state)
        append_json(self.out/'events.jsonl',dict(session=self.state['session'],time=now,event='progress',stage=phase,**{k:v for k,v in fields.items() if k not in ('phase','stage','metrics','counts')}))
    def beat(self,**fields):
        # Called only on measured generation progress, not an artificial heartbeat.
        self.update(**fields)
