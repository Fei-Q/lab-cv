#!/usr/bin/env python3
"""Portable warm-start QLoRA using the original finalized correction supervision.
Not a bitwise resume of E1–E5. No uploads or GPU work without --execute.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PIN = json.loads((HERE / 'finetune_manifest.json').read_text())

def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(f)

def _digest(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def check(p, expected):
    if not p.is_file() or digest(p) != expected:
        raise ValueError(f'Missing or hash mismatch: {p}')

def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def resolve(root, value, default):
    p = Path(value or default).expanduser()
    return (p if p.is_absolute() else root / p).resolve()

def stage_trainer(archive, trainer):
    if trainer.exists():
        if not trainer.is_dir(): raise ValueError(f'Not a directory: {trainer}')
        return
    check(archive, PIN['trainer_zip_sha256'])
    trainer.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=trainer.parent) as tmp, zipfile.ZipFile(archive) as z:
        stage = Path(tmp)
        seen = set()
        for m in z.infolist():
            p = stage / m.filename
            if m.filename in seen or not p.resolve().is_relative_to(stage.resolve()) or (m.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe or duplicate archive member')
            seen.add(m.filename)
        z.extractall(stage)
        src = stage / 'LabCV_Correction_Training_Run'
        verify_trainer(src)
        src.rename(trainer)

def verify_trainer(trainer):
    # Verify against a repository-pinned executed manifest, not a supplied mutable index.
    for group in ('code_hashes', 'data_hashes', 'reference_hashes'):
        for name, h in PIN[group].items(): check(trainer / name, h)
    if json.loads((trainer/'data_file_hashes.json').read_text()) != PIN['data_hashes']:
        raise ValueError('Finalized data index differs from original run')

def load_data(trainer):
    verify_trainer(trainer)
    # The historical runner reads its own adjacent data; execute in a fresh process.
    sys.path.insert(0, str(trainer))
    from run_training import prepare_data
    if Path(sys.modules['run_training'].__file__).resolve().parent != trainer:
        raise RuntimeError('Wrong trainer imported; use a fresh process')
    data, inventory, _, _ = prepare_data()
    return data, inventory

def make_groups(train, epochs, accumulation, max_updates, seed, pool, selected=None):
    ids = [i for i, x in train.items() if pool == 'all' or x['supervision']['mode'] != 'steps_direct_loss_only']
    if selected:
        if len(set(selected)) != len(selected) or not set(selected) <= set(ids):
            raise ValueError('Explicit training IDs must be unique members of the selected training pool')
        ids = list(selected)
    if not ids or min(epochs, accumulation, max_updates) < 1: raise ValueError('Empty training plan or invalid limits')
    groups = []
    for epoch in range(epochs):
        order = ids.copy(); random.Random(seed + epoch).shuffle(order)
        for j in range(0, len(order), accumulation):
            groups.append(order[j:j+accumulation])
            if len(groups) == max_updates: return groups
    return groups

def media_paths(inventory, rows, root):
    paths, missing = {}, []
    for x in rows:
        vid = x['video_id']
        if vid in paths: continue
        inv = inventory[vid]
        candidates = [root/inv['split']/f'{vid}.mp4', root/f'{vid}.mp4', root/f'videos_fpv_{inv["split"]}'/f'{vid}.mp4', root/'videos_fpv'/f'videos_fpv_{inv["split"]}'/f'{vid}.mp4']
        p = next((p for p in candidates if p.is_file()), None)
        paths[vid] = p
        if p is None: missing.append(f'{inv["split"]}/{vid}.mp4')
    return paths, missing

def select_adapter(root, checkpoint, override):
    adapter = resolve(root, override, f'checkpoints/{checkpoint}/adapter')
    if (adapter/'adapter').is_dir(): adapter = adapter/'adapter'
    hashes = {n: digest(adapter/n) for n in ('adapter_config.json','adapter_model.safetensors') if (adapter/n).is_file()}
    if len(hashes) != 2: return adapter, None
    if checkpoint != 'custom' and hashes != PIN['adapters'][checkpoint]:
        raise ValueError(f'{checkpoint} adapter hash mismatch: {adapter}')
    cfg=json.loads((adapter/'adapter_config.json').read_text())
    if cfg.get('r')!=PIN['config']['rank'] or cfg.get('lora_alpha')!=PIN['config']['alpha'] or cfg.get('lora_dropout')!=PIN['config']['lora_dropout']:
        raise ValueError('Adapter LoRA configuration differs from the supported original architecture')
    return adapter, hashes

def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default=str(REPO/'assets'))
    p.add_argument('--trainer'); p.add_argument('--trainer-zip'); p.add_argument('--media-root'); p.add_argument('--hf-home')
    p.add_argument('--checkpoint', choices=['E0','E3','E5','custom'], default='E5'); p.add_argument('--adapter')
    p.add_argument('--output', help='New run directory; required for --execute. Relative to data root.')
    p.add_argument('--epochs',type=int,default=1); p.add_argument('--max-updates',type=int,default=1)
    p.add_argument('--accumulation',type=int,default=1); p.add_argument('--seed',type=int,default=46)
    p.add_argument('--lr',type=float,default=5e-6); p.add_argument('--warmup-updates',type=int,default=0)
    p.add_argument('--pool',choices=['filtered','all'],default='filtered')
    p.add_argument('--train-id',action='append',default=[],help='Restrict to a specific training ID; repeat for more')
    p.add_argument('--valid-id',action='append',default=[],help='Select explicit validation IDs instead of --valid-count')
    p.add_argument('--valid-count',type=int,default=1,help='Deterministic held-out validation subset; 0 disables loss check')
    p.add_argument('--cache-gib',type=float,default=12); p.add_argument('--reserve-gib',type=float,default=2)
    p.add_argument('--save-every',type=int,default=5); p.add_argument('--allow-model-download',action='store_true')
    p.add_argument('--execute',action='store_true',help='Explicitly permit GPU training; otherwise CPU plan only')
    return p

def prepare(a):
    if not all(math.isfinite(x) and x>0 for x in (a.lr,a.cache_gib)) or not math.isfinite(a.reserve_gib) or a.reserve_gib<0 or min(a.epochs,a.max_updates,a.accumulation,a.save_every)<1 or min(a.valid_count,a.warmup_updates,a.seed)<0:
        raise ValueError('Invalid training configuration')
    if a.checkpoint=='custom' and not a.adapter: raise ValueError('--checkpoint custom requires --adapter')
    root = Path(a.data_root).expanduser().resolve()
    trainer = resolve(root,a.trainer,'finebio/prepared/LabCV_Correction_Training_Run')
    archive = resolve(root,a.trainer_zip,'archives/LabCV_Correction_Training_Run.zip')
    media = resolve(root,a.media_root,'finebio/media')
    hf = resolve(root,a.hf_home,'checkpoints/hf_cache')
    stage_trainer(archive,trainer)
    data, inventory = load_data(trainer)
    groups = make_groups(data['train'],a.epochs,a.accumulation,a.max_updates,a.seed,a.pool,a.train_id)
    if len(set(a.valid_id))!=len(a.valid_id) or not set(a.valid_id)<=set(data['valid']):
        raise ValueError('Explicit validation IDs must be unique members of the validation split')
    val_ids = a.valid_id or list(data['valid'])[:a.valid_count]
    if a.warmup_updates >= len(groups): raise ValueError('Warmup must be shorter than selected update count')
    chosen = [data['train'][i] for g in groups for i in g] + [data['valid'][i] for i in val_ids]
    paths, missing = media_paths(inventory,chosen,media)
    adapter, hashes = select_adapter(root,a.checkpoint,a.adapter)
    summary = dict(mode='new warm-start run; fresh optimizer',data_root=str(root),trainer=str(trainer),media_root=str(media),hf_home=str(hf),adapter=str(adapter),adapter_hashes=hashes,train_pool=a.pool,train_cases=len(data['train']),filtered_cases=sum(x['supervision']['mode']!='steps_direct_loss_only' for x in data['train'].values()),valid_cases=len(data['valid']),groups=groups,valid_ids=val_ids,required_recordings=[{'recording':v,'split':inventory[v]['split'],'path':str(p) if p else None} for v,p in paths.items()],missing_recordings=missing,optimizer_updates=len(groups),presentations=sum(map(len,groups)),parameters=vars(a),source_revision=PIN['revision'])
    return summary,data,inventory,paths,adapter,hashes,hf

def train(a, bundle):
    import os
    plan,data,inventory,paths,adapter,hashes,hf = bundle
    if plan['missing_recordings'] or hashes is None: raise FileNotFoundError('Stage the missing recordings and adapter listed in the CPU plan first')
    if not a.output: raise ValueError('--execute requires --output (a new directory)')
    out = resolve(Path(plan['data_root']),a.output,a.output)
    if out.exists(): raise FileExistsError(f'Output already exists: {out}')
    if any(out.is_relative_to(Path(p)) for p in (plan['trainer'],plan['media_root'],plan['hf_home'],str(adapter))):
        raise ValueError('Output must be outside the input trainer, media, cache and adapter directories')
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'): raise RuntimeError('FFmpeg and FFprobe required')
    os.environ['HF_HOME']=str(hf)
    if a.allow_model_download:
        os.environ.pop('HF_HUB_OFFLINE',None); os.environ.pop('TRANSFORMERS_OFFLINE',None)
    import torch
    import bitsandbytes as bnb
    from transformers import get_cosine_schedule_with_warmup
    from modeling import load_model,seed_all,to_cuda,assistant_ce,normalize_grads
    from native_train import encode
    from media_cache import FrameCache
    from visual_media import probe
    from collections import defaultdict
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16-capable CUDA GPU required')
    chosen = [data['train'][i] for g in plan['groups'] for i in g]+[data['valid'][i] for i in plan['valid_ids']]
    jobs=defaultdict(set); relocated={}; receipts={}
    for row in chosen:
        vid=row['video_id']
        for p in row['plans']: jobs[vid].update(f['source'] for f in p['frames'])
    for vid,path in paths.items():
        info=probe(path); h=digest(path); inv=inventory[vid]
        if info['native_frames']!=inv['native_frames']: raise ValueError(f'Frame count differs: {vid}')
        for k in ('video_sha256','source_sha256'):
            if inv.get(k) and inv[k]!=h: raise ValueError(f'Source hash mismatch: {vid}')
        relocated[vid]=dict(inv,video=str(path)); receipts[vid]=dict(source_sha256=h,native_frame_count=info['native_frames'])
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'plan.json',plan); write_json(out/'media_receipts.json',receipts)
    # New run only. Exact original input IDs, direct-loss masks and frame plans are unchanged.
    seed_all(a.seed)
    model,proc,audit=load_model(PIN['revision'],'sdpa',not a.allow_model_download,True,str(adapter),PIN['config'])
    write_json(out/'model_audit.json',audit)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=bnb.optim.AdamW8bit(params,lr=a.lr,betas=(.9,.999),weight_decay=.01)
    sched=get_cosine_schedule_with_warmup(opt,a.warmup_updates,len(plan['groups']))
    cache=FrameCache(out/'frame_cache',relocated,jobs,receipts,a.cache_gib,a.reserve_gib)
    def batch(row):
        b,meta=encode(proc,row['prompt'],row['plans'],cache,row['video_id'],row['supervision'],65536)
        return to_cuda(b),meta
    def validation():
        if not plan['valid_ids']: return None
        model.eval(); total=0.; nt=0
        with torch.no_grad():
            for i in plan['valid_ids']:
                b,meta=batch(data['valid'][i]); loss,n=assistant_ce(model,b)
                if not torch.isfinite(loss).item() or n!=meta['supervised_tokens']: raise ValueError('Invalid validation loss or mask count')
                total+=loss.item(); nt+=n; del b,loss
        return {'teacher_forced_masked_loss':total/nt,'tokens':nt,'cases':len(plan['valid_ids'])}
    def save(step):
        path=out/f'step-{step:05d}'
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            p=Path(tmp)/'checkpoint';p.mkdir();model.save_pretrained(p/'adapter',safe_serialization=True);proc.save_pretrained(p/'processor')
            write_json(p/'checkpoint.json',{'step':step,'kind':'warm-start adapter; not exact optimizer resume','parent':str(adapter),'parent_hashes':hashes})
            write_json(p/'hashes.json',{str(f.relative_to(p)):digest(f) for f in sorted(p.rglob('*')) if f.is_file()});p.rename(path)
        return path
    before=validation(); write_json(out/'validation_before.json',before)
    for step,ids in enumerate(plan['groups'],1):
        model.train()
        for name,module in model.named_modules():
            if name.endswith('.visual'): module.eval()
        opt.zero_grad(set_to_none=True); total=0.; nt=0
        for i in ids:
            b,meta=batch(data['train'][i]); loss,n=assistant_ce(model,b)
            if not torch.isfinite(loss).item() or n!=meta['supervised_tokens']: raise ValueError('Invalid training loss or mask count')
            loss.backward();total+=loss.detach().item();nt+=n;del b,loss
        normalize_grads(params,nt); gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        lr=opt.param_groups[0]['lr'];opt.step();sched.step();opt.zero_grad(set_to_none=True)
        record=dict(step=step,ids=ids,loss=total/nt,tokens=nt,lr=lr,gradient_norm=float(gn))
        with (out/'updates.jsonl').open('a') as f: f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record),flush=True)
        if step%a.save_every==0 or step==len(plan['groups']): final=save(step)
    after=validation();write_json(out/'validation_after.json',after)
    write_json(out/'completed.json',dict(checkpoint=str(final),updates=len(plan['groups']),validation_before=before,validation_after=after))
    print(f'New adapter: {final}/adapter',flush=True)

def main():
    a=make_parser().parse_args();bundle=prepare(a)
    print(json.dumps(bundle[0],indent=2),flush=True)
    if a.execute: train(a,bundle)
    else: print('CPU plan only; no model loaded or training performed. Missing assets are listed above.')

if __name__=='__main__': main()
