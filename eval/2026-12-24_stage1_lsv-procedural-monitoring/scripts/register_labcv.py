"""Register immutable existing LabCV weights; no copies or modifications to old files."""
import argparse
from common import *
def link(dst,src):
    src=src.resolve()
    if dst.exists() or dst.is_symlink():
        if dst.resolve()!=src:raise RuntimeError(f'{dst} already refers to another path; refusing overwrite')
    else:dst.symlink_to(src,target_is_directory=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--source-root',default='/mnt/disks/labcv');p.add_argument('--e3');p.add_argument('--e5');p.add_argument('--base-snapshot');a=p.parse_args()
    _,_,models,_=paths(a.root);models.mkdir(parents=True,exist_ok=True);src=Path(a.source_root)
    for ck,step,explicit in [('e3','00396',a.e3),('e5','00644',a.e5)]:
        options=[Path(explicit)] if explicit else [src/'phase4/runs/p4-correction-v1/checkpoints'/f'step-{step}'/'adapter',src/'checkpoints'/ck.upper()/'adapter']
        hits=[x for x in options if (x/'adapter_model.safetensors').is_file()]
        if not hits:
            if explicit:raise RuntimeError(f'Not an adapter: {explicit}')
            print(f'{ck} not found; provide --{ck} /absolute/adapter/dir if needed');continue
        name='labcv_'+ck
        # Verify source before installing symlink.
        for fn,expected in CFG['assets'][name]['hashes'].items():
            h=hashlib.sha256()
            with open(hits[0]/fn,'rb') as f:
                for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
            if h.hexdigest()!=expected:raise RuntimeError(f'{ck} hash mismatch: {hits[0]/fn}')
        link(models/name,hits[0]);print(f'{name}: verified {hits[0]}')
    rev=CFG['assets']['qwen3_4']['revision']
    if a.base_snapshot: candidates=[Path(a.base_snapshot)]
    else:candidates=list(src.glob('**/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/'+rev))
    for b in candidates:
        if b.name==rev and (b/'config.json').is_file() and list(b.glob('*.safetensors')):
            link(models/'qwen3_4',b);print(f'Pinned base cache reused: {b}');break
    else:print('No matching base snapshot found; prepare.py will download pinned base')
if __name__=='__main__':main()
