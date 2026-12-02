"""Read-only asynchronous uploader of finalized M1 epoch artifacts.
No GPU imports. Ready manifests are written atomically by the trainer after validation.
Only the parent process transfers; no concurrent writers to a remote run directory.
"""
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

LIMIT = 20_000_000_000
STATE = 'trusted_local_state.pt'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n'); tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def files_in(p):
    return sorted(x for x in Path(p).rglob('*') if x.is_file() and '__pycache__' not in x.parts and x.suffix != '.pyc')


def ready_snapshot(m1, validation, ckpt, epoch, step):
    """Small, synchronous snapshot; large adapter/state files are already immutable."""
    m1, validation, ckpt = map(Path, (m1, validation, ckpt)); root = m1.parent
    if validation != m1/f'validation-{step:05d}' or ckpt != m1/f'checkpoint-{step:05d}':
        raise ValueError('Epoch paths do not match checkpoint step')
    state = read(ckpt/'monitor_state.json')
    if state['history'][-1]['epoch'] != epoch or state['history'][-1]['step'] != step:
        raise ValueError('Checkpoint monitor state not complete')
    for name in ('responses.jsonl','metrics.json','manifest.json','completed.json'):
        if not (validation/name).is_file(): raise ValueError('Missing validation artifact: '+name)
    if not (ckpt/'adapter/adapter_model.safetensors').is_file() or not (ckpt/STATE).is_file():
        raise ValueError('Missing adapter/optimizer checkpoint')
    snap=validation/'epoch_snapshot'; snap.mkdir(exist_ok=False)
    for name in ('updates.jsonl','microbatches.jsonl'):
        # Training flushes both files before validate_epoch. Copy only the completed prefix.
        shutil.copyfile(m1/name,snap/name)
    shutil.copyfile(ckpt/'monitor_state.json',snap/'monitor_state.json')
    paths=files_in(validation)+[p for p in files_in(ckpt) if p.name!=STATE]
    # Inputs/reference files needed for independent scoring; all are immutable by M1.
    for name in ('valid_released','train_released','inspection','B1','B2'):
        paths.extend(files_in(root/name))
    for name in ('train_config.json','train_ids.json','valid_ids.json','finebio_vocabulary_v1.json',
                 'baseline_reuse.json','exploratory_policy.json','B0_metrics.json','B1_metrics.json','B2_metrics.json','B1_vs_B2.json','B1_semantic_metrics.json','B2_semantic_metrics.json','T0_semantic_metrics.json'):
        if (root/name).is_file(): paths.append(root/name)
    receipt={'epoch':epoch,'step':step,'paths':sorted({p.relative_to(root).as_posix() for p in paths}),
             'checkpoint':ckpt.relative_to(root).as_posix(),'optimizer':(ckpt/STATE).relative_to(root).as_posix()}
    # The worker never sees a half-written receipt.
    write(validation/'epoch_ready.json',receipt)


def final_files(root, selective=True):
    """Keep all local states; only remote final M1 optimizer copies are selective."""
    root=Path(root); paths=files_in(root); m1=root/'M1'; keep=set()
    states=sorted(m1.glob('checkpoint-*/'+STATE))
    if states: keep.add(states[-1]) # also retain latest unvalidated checkpoint on failure
    if (m1/'monitor_state.json').is_file():
        state=read(m1/'monitor_state.json')
        for row in (state.get('best'),state.get('history',[None])[-1]):
            if row:
                p=Path(row['checkpoint'])/STATE
                if p.parent.parent==m1 and p.is_file(): keep.add(p)
    return [p for p in paths if '.epoch_transfer' not in p.relative_to(root).parts and
            (not selective or p not in states or p in keep)]


class EpochUploader:
    """Parent-owned worker; retry failures without aborting training."""
    def __init__(self, root, remote, rclone='rclone', env=None, interval=10, timeout=900):
        self.root=Path(root); self.remote=remote.rstrip('/'); self.rclone=rclone; self.env=env
        self.interval=interval; self.timeout=timeout; self.stop_event=threading.Event()
        self.local=self.root/'.epoch_transfer'; self.local.mkdir(exist_ok=True)
        self.status_path=self.local/'status.json'; self.status={'epochs':{},'latest_resume_step':None}
        if self.status_path.is_file(): self.status=read(self.status_path)
        self.thread=threading.Thread(target=self.loop,name='labcv-epoch-uploader',daemon=True)

    def save(self): write(self.status_path,self.status)

    def command(self, args):
        # Timeout bounds hung transfers. rclone itself retries transient failures.
        with (self.local/'transfer.log').open('a') as log:
            subprocess.run([self.rclone,*map(str,args),'--retries','3','--low-level-retries','5'],
                stdout=log,stderr=subprocess.STDOUT,env=self.env,timeout=self.timeout,check=True)

    def copy_paths(self, paths):
        with tempfile.NamedTemporaryFile(mode='w',dir=self.local,encoding='utf-8') as f:
            f.write('\n'.join(paths)+'\n'); f.flush()
            args=['--files-from-raw',f.name]
            self.command(['copy',self.root,self.remote,*args,'--immutable','--checksum','--transfers','2','--checkers','4'])
            self.command(['check',self.root,self.remote,*args,'--one-way','--checkers','4'])

    def resolved(self, rel):
        p=self.root/rel
        if Path(rel).is_absolute() or '..' in Path(rel).parts or not p.is_file() or not p.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('Unsafe or missing epoch artifact: '+rel)
        return p

    def publish_epoch(self, ready):
        job=read(ready); step=job['step']; epoch=job['epoch']; key=str(step)
        expected=f'M1/validation-{step:05d}/epoch_ready.json'
        if ready.relative_to(self.root).as_posix()!=expected: raise ValueError('Invalid ready receipt path')
        entry=self.status['epochs'].setdefault(key,{'epoch':epoch,'attempts':0})
        if entry.get('status')=='uploaded': return
        entry.update(status='uploading',attempts=entry['attempts']+1); self.save()
        try:
            paths=sorted(set(job['paths']+[expected])); sources=[self.resolved(p) for p in paths]
            if sum(p.stat().st_size for p in sources)>LIMIT: raise ValueError('Epoch payload exceeds backup budget')
            # Bound retained remote payload (including the rolling state) before transfer.
            budget=sum(p.stat().st_size for p in final_files(self.root))+self.resolved(job['optimizer']).stat().st_size
            if budget>LIMIT: raise ValueError('Projected run backup exceeds 20 GB; local artifacts preserved')
            self.copy_paths(paths)
            # Only publish a completion marker AFTER remote file verification. Retry is idempotent.
            marker=self.local/f'epoch-{step:05d}.json'
            write(marker,{'epoch':epoch,'step':step,'ready_sha256':sha(ready),'n_files':len(paths),'status':'verified'})
            self.command(['copyto',marker,self.remote+'/'+expected.rsplit('/',1)[0]+'/epoch_upload_complete.json','--immutable','--checksum'])
            entry.update(status='uploaded'); entry.pop('error',None); self.save()
            print(f'[epoch backup] epoch {epoch}, step {step}: results verified on Drive',flush=True)
        except Exception as e:
            entry.update(status='retry_pending',error=str(e)); self.save()
            print(f'[epoch backup] epoch {epoch}: {e}; local data retained, retry pending',flush=True)

    def publish_resume(self, ready):
        job=read(ready); step=job['step']; current=self.status.get('latest_resume_step')
        if current is not None and current>=step: return
        if self.status['epochs'].get(str(step),{}).get('status')!='uploaded': return
        p=self.resolved(job['optimizer']); dest=self.remote+'/latest_resume'
        try:
            # Rolling copy, separate from the immutable epoch tree. Commit manifest last;
            # consumers must verify SHA-256 before trusting it (including mid-update).
            manifest=self.local/'latest_resume.json'
            write(manifest,{'epoch':job['epoch'],'step':step,'checkpoint':job['checkpoint'],
                            'optimizer_sha256':sha(p),'optimizer_bytes':p.stat().st_size,
                            'note':'Pair with the indicated immutable checkpoint directory. Verify hash before exact resume.'})
            self.command(['copyto',p,dest+'/'+STATE,'--checksum'])
            self.command(['check',p.parent,dest,'--include','/'+STATE,'--one-way'])
            self.command(['copyto',manifest,dest+'/manifest.json','--checksum'])
            self.status['latest_resume_step']=step; self.status.pop('resume_error',None); self.save()
        except Exception as e:
            self.status['resume_error']=str(e); self.save()
            print(f'[epoch backup] rolling resume state retry pending: {e}',flush=True)

    def scan(self):
        jobs=sorted((self.root/'M1').glob('validation-*/epoch_ready.json'))
        for ready in jobs:
            try: self.publish_epoch(ready)
            except Exception as e: print(f'[epoch backup] invalid receipt {ready}: {e}',flush=True)
        # Never roll back to an older checkpoint. Only the newest verified job needs state.
        for ready in reversed(jobs):
            try:
                job=read(ready)
                if self.status['epochs'].get(str(job['step']),{}).get('status')=='uploaded':
                    self.publish_resume(ready); break
            except Exception as e: print(f'[epoch backup] resume receipt error: {e}',flush=True)

    def loop(self):
        while not self.stop_event.is_set():
            try: self.scan()
            except Exception as e: print(f'[epoch backup] worker retry pending: {e}',flush=True)
            self.stop_event.wait(self.interval)
        # Reconcile after trainer exits (including exception). One bounded retry pass.
        try: self.scan()
        except Exception as e: print(f'[epoch backup] final scan: {e}',flush=True)

    def start(self): self.thread.start()
    def close(self): self.stop_event.set(); self.thread.join()
