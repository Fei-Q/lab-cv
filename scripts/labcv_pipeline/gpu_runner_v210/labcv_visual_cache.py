"""Optional bounded local SSD cache of exact decoded RGB pixels, never embeddings.
No target, CV evidence or prompt caching. No network/Drive writes. Single runner writer.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

@lru_cache(maxsize=4096)
def _source_sha(path,identity):
    return sha(path)

def source_sha(path):
    path=Path(path).resolve();s=path.stat()
    return _source_sha(path,(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))

@lru_cache(maxsize=1)
def decoder_identity():
    from PIL import __version__ as pillow_version
    return {'decoder_sha256':sha(Path(__file__).with_name('data.py')),
            'cache_code_sha256':sha(__file__), 'pillow':pillow_version,
            'ffmpeg':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]}


def cache_key(record,source_hash,identity):
    # Include original frame plan and window; do NOT include labels/evidence.
    obj={'split':record['split'],'video_id':record['video_id'],
         'visual':record['visual'],'window':record['window'],
         'source_sha256':source_hash,'decoder':identity}
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

class VisualCache:
    def __init__(self,root,max_bytes,reserve_bytes):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.max_bytes=max_bytes;self.reserve_bytes=reserve_bytes
        self.used=sum(p.stat().st_size for p in self.root.glob('*/*') if p.is_file())
        self.hits=self.misses=self.skips=0

    def read(self,key,record,source_hash):
        import numpy as np
        p=self.root/key
        if not p.exists():return None
        m=json.loads((p/'meta.json').read_text());f=p/'rgb.npy'
        if m['key']!=key or m['media']['source_sha256']!=source_hash or sha(f)!=m['rgb_sha256']:
            raise ValueError(f'Corrupt visual cache entry {p}; move it aside and rerun')
        x=np.load(f,allow_pickle=False)
        if x.dtype!=np.uint8 or list(x.shape)!=m['shape']:
            raise ValueError(f'Invalid cached RGB shape or dtype {p}')
        # Never reuse another example's evidence or supervision.
        r=copy.deepcopy(record);r['visual']=m['visual']
        self.hits+=1
        return r,x,m['media']

    def write(self,key,r,pixels,info):
        import numpy as np
        self.misses+=1; n=pixels.nbytes+1024*1024
        if self.used+n>self.max_bytes or shutil.disk_usage(self.root).free<n+self.reserve_bytes:
            self.skips+=1;return
        target=self.root/key
        if target.exists():return
        with tempfile.TemporaryDirectory(dir=self.root,prefix='.rgb-') as tmp:
            p=Path(tmp)/'payload';p.mkdir();f=p/'rgb.npy'
            np.save(f,pixels,allow_pickle=False)
            meta={'key':key,'visual':r['visual'],'media':info,'shape':list(pixels.shape),'rgb_sha256':sha(f)}
            (p/'meta.json').write_text(json.dumps(meta,allow_nan=False))
            size=sum(x.stat().st_size for x in p.iterdir())
            if self.used+size>self.max_bytes:return
            try:p.rename(target)
            except FileExistsError:return
            self.used+=size

@lru_cache(maxsize=1)
def configured_cache():
    root=os.environ.get('LABCV_RGB_CACHE')
    if not root:return None
    return VisualCache(root,int(os.environ['LABCV_RGB_CACHE_BYTES']),int(os.environ['LABCV_RGB_CACHE_RESERVE_BYTES']))


def decode_cached(record,video_dir,image_dir,manifest,decode):
    from data import safe_media,require
    cache=configured_cache()
    if cache is None:return decode(record,video_dir,image_dir,manifest)
    require(record['split'] in ('train','valid'),'cache restricted to development splits')
    v=record['visual'];source=safe_media(video_dir if v['kind']=='video' else image_dir,v['source_file'])
    h=source_sha(source)
    if v['kind']=='video':
        expected=manifest['recordings'].get(record['video_id'],{}).get('local_video_sha256')
        if expected:require(h==expected,'video hash differs from source manifest')
    key=cache_key(record,h,decoder_identity())
    result=cache.read(key,record,h)
    if result is None:
        result=decode(record,video_dir,image_dir,manifest)
        require(result[2]['source_sha256']==h,'source changed during decode')
        cache.write(key,*result)
    # Ensure release checks and manifests reflect the current provenance, not an old draft.
    r,x,info=result
    if v['kind']=='video':info=dict(info,source_hash_previously_verified=bool(expected))
    return r,x,info
