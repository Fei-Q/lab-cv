#!/usr/bin/env python3
"""Stage authorized data locally. No remote access, no publication."""
from pathlib import Path
import argparse,zipfile,shutil,os,tempfile
from labcv_demo.replay import available_cases,stage_inputs,load_example
from labcv_demo.media import source_path,make_preview
from labcv_demo.config import config

def stage_features(archive,data):
    data=Path(data).expanduser().resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            parts=Path(name).parts
            if len(parts)!=3 or parts[0]!='feature_arrays' or parts[1] not in ('atomic','step') or not parts[2].endswith('.npy'):continue
            if parts[2] not in {'P05_03_01.npy','P05_04_02.npy','P32_06_01.npy'}:raise ValueError(f'Unexpected feature filename {parts[2]}')
            typ='atomic_operation_detection' if parts[1]=='atomic' else 'step_segmentation'
            dest=data/'features'/f'i3d_features_{typ}_fpv'/parts[2];dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():print('Preserve existing:',dest);continue
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                path=Path(tmp)/dest.name
                with z.open(name) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst)
                import numpy as np
                arr=np.load(path,mmap_mode='r',allow_pickle=False)
                if arr.ndim!=2 or arr.shape[1]!=2048 or arr.dtype!=np.float32:raise ValueError(f'Invalid feature shape or dtype: {name}')
                del arr
                if dest.exists():raise FileExistsError(dest)
                path.replace(dest)
            print('Staged',dest)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--assets',type=Path);p.add_argument('--media-root',type=Path);p.add_argument('--features-zip',type=Path);p.add_argument('--finebio-data',type=Path);a=p.parse_args();root=a.root.resolve();cfg=config(root);assets=stage_inputs(root,a.assets)
    if a.features_zip:stage_features(a.features_zip,a.finebio_data or cfg['finebio_data'])
    for i in available_cases(assets):
        path,m,x=load_example(assets,i);clip=path/'clip_preview.mp4';src=source_path(a.media_root or cfg['media_root'],m['recording'])
        if not clip.exists() and src:make_preview(src,clip,m)
        print(i, 'video ready' if clip.exists() else 'video missing (CPU timeline still works)', m['drive']['video'])
if __name__=='__main__':main()
