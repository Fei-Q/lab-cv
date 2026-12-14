"""Shared input validation, immutable-run receipts and native export helpers."""
import hashlib, json, os, sys, time
from pathlib import Path
from fractions import Fraction
from datetime import datetime, timezone
BASE=Path(__file__).resolve().parent
MANIFEST=Path(os.environ.get('LABCV_SPECIALIST_MANIFEST', str(BASE/'input_manifest.json'))).expanduser().resolve()
M=json.loads(MANIFEST.read_text())
COMMIT=M['finebio_commit']
MODELS=('mstcn','actionformer','dino','deformable_detr','hand_object_dino')
# Explicit names rather than reliance on JSON object ordering.
CKPTS={'mstcn':'mstcn.model','actionformer':'actionformer.pth.tar','dino':'dino.pth','deformable_detr':'deformable-detr.pth','hand_object_dino':'handobj_checkpoint_e5.pth'}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False)+'\n');tmp.replace(p)
def utc():return datetime.now(timezone.utc).isoformat()
def select(scope):
    return ([r for r in M['recordings'] if scope=='full' or r['video_id'] in M['smoke_recordings']], [i for i in M['images'] if scope=='full' or i['file_name'] in M['smoke_images']])
def checkpoint(data,model):
    name=CKPTS[model];p=data/'ckpts'/name
    if p.stat().st_size!=M['checkpoints'][name]:raise ValueError(f'Checkpoint size mismatch: {p}')
    h=sha(p);expected=M['checkpoint_sha256_known'].get(name)
    if expected and h!=expected:raise ValueError(f'Checkpoint hash mismatch: {p}')
    return p,h
def feature_path(data,model,rec):
    f='step_segmentation' if model=='mstcn' else 'atomic_operation_detection'
    return data/'features'/f'i3d_features_{f}_fpv'/(rec['video_id']+'.npy')
def feature(data,model,rec,full_check=True):
    import numpy as np
    p=feature_path(data,model,rec);a=np.load(p,mmap_mode='r',allow_pickle=False)
    n=rec['frame_count'];expected=n if model=='mstcn' else (n+3)//4
    if a.shape!=(expected,2048) or a.dtype!=np.float32:raise ValueError(f'{p}: {a.shape}/{a.dtype}, expected {(expected,2048)}/float32')
    if full_check and not np.isfinite(a).all():raise ValueError(f'Nonfinite feature: {p}')
    return p,a

def verify_finebio_checkout(repo):
    """Permit only regenerated tracked binary/cache artifacts, not source edits."""
    import subprocess
    changed = subprocess.check_output(
        ['git', '-C', str(repo), 'diff', '--name-only', '--no-renames', '-z', 'HEAD', '--'],
        text=True,
    ).split(chr(0))
    generated_prefix = 'atomic_operation_detection/actionformer2/libs/utils/build/'
    unexpected = [
        f for f in changed if f
        and not (f.endswith('.pyc') and '__pycache__' in Path(f).parts)
        and not (f.startswith(generated_prefix) and f.endswith(('.so', '.o')))
    ]
    if unexpected:
        raise RuntimeError(f'Unexpected source modifications: {unexpected}')
    return [f for f in changed if f]

def environment_fingerprint(model,repo,checkpoint_hash,extra=None):
    import torch, importlib.metadata as md, subprocess
    packages={d.metadata.get('Name',str(i)):d.version for i,d in enumerate(md.distributions())}
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=COMMIT:raise ValueError('FineBio commit mismatch')
    verify_finebio_checkout(repo)
    official={x.removesuffix('.txt') for x in (repo/'step_segmentation/data/splits/train.bundle').read_text().split()}
    if official!={r['video_id'] for r in M['recordings']}:raise ValueError('Official training split differs from packaged manifest')
    # Track changed runner code as well as dependency/runtime identity.
    payload={'model':model,'finebio_commit':COMMIT,'checkpoint_sha256':checkpoint_hash,'packages':packages,'python':sys.version,'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'input_manifest_sha256':sha(MANIFEST),'code':{p.name:sha(p) for p in sorted(BASE.glob('*.py'))},'extra':extra or {}}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),payload

def resume(folder,key,input_hash,fingerprint,files):
    p=folder/'receipt.json'
    if not p.exists():return False
    try:r=json.loads(p.read_text())
    except (ValueError,OSError):raise RuntimeError(f'Invalid receipt {p}; use a new output directory or explicitly repair')
    if r.get('key')!=key or r.get('input_sha256')!=input_hash or r.get('run_fingerprint')!=fingerprint:raise RuntimeError(f'Existing output provenance differs: {folder}. Use a new output directory.')
    if set(r.get('files',{}))!=set(files):raise RuntimeError(f'Unexpected receipt file list {p}')
    if not all((folder/f).is_file() and sha(folder/f)==r['files'][f] for f in files):raise RuntimeError(f'Corrupt output {folder}; explicitly repair before resuming')
    return True

def receipt(folder,key,input_hash,fingerprint,files,elapsed):
    atomic_json(folder/'receipt.json',{'key':key,'input_sha256':input_hash,'run_fingerprint':fingerprint,'files':{f:sha(folder/f) for f in files},'elapsed_s':elapsed,'completed_utc':utc()})
