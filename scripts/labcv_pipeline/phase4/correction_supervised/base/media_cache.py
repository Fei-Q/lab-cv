"""Lossless indexed compressed frame cache, bounded and lazy per recording."""
import json,os,shutil,tempfile,time,zlib
from pathlib import Path
import numpy as np
from execution_data import require,sha,atomic
from visual_media import probe,decode
GIB=1024**3

class FrameCache:
    def __init__(self,root,inventory,jobs,source_receipts,cap_gib=48,reserve_gib=8,progress=None):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.inventory=inventory;self.jobs=jobs;self.receipts=source_receipts
        self.cap=int(cap_gib*GIB);self.reserve=int(reserve_gib*GIB);self.progress=progress or (lambda **kw:None);self.verified={};self.source_verified=set();self.hits=0;self.misses=0;self.evictions=0
        require(self.cap>0 and self.reserve>=0,'Invalid cache budget')
    def folder(self,vid):return self.root/vid
    def usage(self):return sum(p.stat().st_size for p in self.root.glob('*/frames.zlib'))
    def room(self,needed,vid):
        require(needed<=self.cap,'One recording cache exceeds configured budget')
        while self.usage()+needed>self.cap or shutil.disk_usage(self.root).free<needed+self.reserve:
            candidates=[p.parent for p in self.root.glob('*/frames.zlib') if p.parent.name!=vid]
            require(candidates,'Insufficient disk/cache budget; increase space or cache limit, no old runs touched')
            old=min(candidates,key=lambda p:p.stat().st_mtime);shutil.rmtree(old);self.verified.pop(old.name,None);self.evictions+=1
    def ensure(self,vid):
        folder=self.folder(vid);path=folder/'frames.zlib';rp=folder/'receipt.json';rec=self.receipts[vid];inds=sorted(self.jobs[vid]);source=Path(self.inventory[vid]['video'])
        if vid not in self.source_verified:
            require(source.is_file() and sha(source)==rec['source_sha256'],f'Source MP4 missing or changed: {vid}')
            self.source_verified.add(vid)
        if path.is_file() and rp.is_file():
            r=json.loads(rp.read_text())
            if r.get('source_sha256')==rec['source_sha256'] and r.get('indices')==inds and r.get('width')==768 and r.get('height')==576 and r.get('format')=='zlib-rgb-v1' and r.get('size')==path.stat().st_size:
                if vid not in self.verified:
                    require(sha(path)==r['sha256'],f'Cache hash failed: {vid}');self.verified[vid]={int(i):v for i,v in r['index'].items()}
                os.utime(folder,None);self.hits+=1;return path,self.verified[vid]
        if folder.exists():shutil.rmtree(folder)
        self.verified.pop(vid,None);self.misses+=1;self.progress(operation='Decoding exact source frames',cache_recording=vid,cache_hits=self.hits,cache_misses=self.misses,cache_evictions=self.evictions)
        raw_bytes=len(inds)*768*576*3
        # Raw scratch + compressed worst-case, but reserve only compressed cache cap.
        require(raw_bytes+1024*1024<=self.cap,'One recording exceeds cache cap')
        while shutil.disk_usage(self.root).free<2*raw_bytes+self.reserve+1024*1024:
            candidates=[p.parent for p in self.root.glob('*/frames.zlib')]
            require(candidates,'Not enough space for temporary exact decode plus reserved free space')
            old=min(candidates,key=lambda p:p.stat().st_mtime);shutil.rmtree(old);self.verified.pop(old.name,None);self.evictions+=1
        with tempfile.TemporaryDirectory(dir=self.root,prefix='.partial-') as td:
            t=Path(td);info=probe(source);require(info['native_frames']==self.inventory[vid]['native_frames']==rec['native_frame_count'],'Native frame count mismatch')
            decode(source,info,inds,768,576,t/'raw',rec['source_sha256']);q=t/'compressed';q.mkdir();idx={};n=768*576*3
            with (t/'raw/frames.rgb').open('rb') as inp,(q/'frames.zlib').open('wb') as out:
                for i in inds:
                    b=inp.read(n);require(len(b)==n,'Short raw frame');c=zlib.compress(b,1);idx[str(i)]=[out.tell(),len(c)];out.write(c)
                require(not inp.read(1),'Extra raw bytes')
            shutil.rmtree(t/'raw');size=(q/'frames.zlib').stat().st_size
            # Actual bytes already exist in scratch; room conservatively reserves them again.
            self.room(size,vid);r=dict(format='zlib-rgb-v1',source_sha256=rec['source_sha256'],indices=inds,width=768,height=576,index=idx,size=size,sha256=sha(q/'frames.zlib'))
            atomic(q/'receipt.json',r);os.rename(q,folder)
        self.verified[vid]={int(i):v for i,v in idx.items()};return path,self.verified[vid]
    def load(self,vid,plan):
        path,lookup=self.ensure(vid);h,w=plan['height'],plan['width'];out=np.empty((len(plan['frames']),h,w,3),np.uint8)
        with path.open('rb') as f:
            for j,x in enumerate(plan['frames']):
                off,n=lookup[x['source']];f.seek(off);raw=zlib.decompress(f.read(n));require(len(raw)==h*w*3,'Corrupt compressed frame');out[j]=np.frombuffer(raw,np.uint8).reshape(h,w,3)
        return out
