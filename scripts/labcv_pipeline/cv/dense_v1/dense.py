"""Frozen DETR and optional BoT-SORT. Per-video NPZ caches, verified PTS, no image files."""
import argparse,bisect,copy,hashlib,json,math,os,re,subprocess,tempfile,time,sys
from fractions import Fraction
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
from common import M,COMMIT,sha,atomic_json,verify_finebio_checkout,checkpoint
from pilot import FixedWarp,xywh
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'dense_manifest.json').read_text())
FPS=PLAN['fps']; CLASSES=M['classes']; MMREV='44ebd17b145c2372c4b700bfb9cb20dbd28ab64a'

def read(p):return json.loads(Path(p).read_text())
def run(*cmd):return subprocess.check_output(list(map(str,cmd)),text=True)
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def same(p,d):
    if p.exists() and read(p)!=d:raise RuntimeError(f'Provenance changed: {p}; use a new output root')
    if not p.exists():atomic_json(p,d)
def save_npz(p,**arrays):
    tmp=p.with_suffix('.partial.npz');np.savez_compressed(tmp,**arrays);tmp.replace(p)
def bundle(p,payload,meta):
    p.mkdir(parents=True,exist_ok=True);save_npz(p/'data.npz',**payload);atomic_json(p/'receipt.json',{**meta,'data_sha256':sha(p/'data.npz')})
def existing(p,required):
    if not (p/'receipt.json').exists():return None
    r=read(p/'receipt.json');assert all(r.get(k)==v for k,v in required.items()),f'Provenance mismatch {p}'
    assert sha(p/'data.npz')==r['data_sha256'],f'Corrupt cache {p}'
    return r

def split_check(work):
    repo=work/'FineBio';assert run('git','-C',repo,'rev-parse','HEAD').strip()==COMMIT;verify_finebio_checkout(repo)
    for split,rs in PLAN['splits'].items():
        ids={x.removesuffix('.txt') for x in (repo/f'step_segmentation/data/splits/{split}.bundle').read_text().split()}
        assert ids=={r['video_id'] for r in rs},f'Split mismatch {split}'

def sampling(ticks,base,duration):
    """Nearest presentation timestamp to k/8, ties earlier. Half-open [0,duration)."""
    relative=[Fraction(x-ticks[0])*base for x in ticks];n=math.ceil(duration*FPS);indices=[]
    for k in range(n):
        t=Fraction(k,FPS);j=bisect.bisect_left(relative,t);choices=[x for x in (j-1,j) if 0<=x<len(relative)]
        i=min(choices,key=lambda x:(abs(relative[x]-t),x))
        # Last sample can be just beyond last frame, but no farther than one source-frame period.
        if abs(relative[i]-t)>Fraction(1,25):raise ValueError(f'No nearby source frame at {t}')
        indices.append(i)
    assert len(set(indices))==n and indices==sorted(indices)
    return np.asarray(indices,np.int64),np.asarray([ticks[i] for i in indices],np.int64)

def probe(src,expected):
    p=json.loads(run('ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_packets','-show_entries','stream=width,height,time_base,avg_frame_rate,nb_frames,codec_name,duration:packet=pts','-of','json',src));s=p['streams'][0];assert s['codec_name']=='h264',s
    ticks=sorted(int(f['pts']) for f in p['packets']);base=Fraction(s['time_base']);fps=Fraction(s['avg_frame_rate']);n=len(ticks)
    assert n==int(s['nb_frames']) and all(b>a for a,b in zip(ticks,ticks[1:])),f'Nonunique packet PTS or count mismatch: {src}'
    assert fps==Fraction(30000,1001),f'Unexpected nominal fps: {fps}'
    duration=Fraction(n)/fps
    if 'frame_count' in expected:
        assert n==expected['frame_count'] and fps==Fraction(expected['fps']) and abs(float(duration)-expected['duration_s'])<1e-4,(expected,n,fps)
    assert abs(float(duration)-float(s['duration']))<.04, f'Video duration/timebase mismatch {src}'
    indices,pts=sampling(ticks,base,duration)
    meta={'video_id':expected['video_id'],'fps':str(fps),'frame_count':n,'duration_s':float(duration),'timebase_source':'verified_packet_and_selected_decoder_pts','time_base':str(base),'first_pts':ticks[0],'image_wh':[s['width'],s['height']]}
    return meta,indices,pts

def select_expr(indices):
    # Balanced binary tree: exact source frame selection, logarithmic lookup; filter script avoids argv limits.
    def rec(a):
        if len(a)==1:return f'eq(n,{a[0]})'
        k=len(a)//2;return f'if(lt(n,{a[k]}),{rec(a[:k])},{rec(a[k:])})'
    return "select='"+rec(list(map(int,indices)))+"',showinfo"

@contextmanager
def stream(src,meta,indices,pts):
    """Decode original pixels, only selected frames on rawvideo pipe; confirm actual PTS from showinfo."""
    w,h=meta['image_wh'];size=w*h*3
    with tempfile.TemporaryDirectory(prefix='labcv_decode_') as tmp:
        tmp=Path(tmp);(tmp/'filter.txt').write_text(select_expr(indices));log=tmp/'ffmpeg.log'
        with log.open('wb') as f:
            proc=subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','info','-copyts','-threads','2','-i',str(src),'-map','0:v:0','-filter_script:v',str(tmp/'filter.txt'),'-vsync','0','-an','-pix_fmt','bgr24','-threads','2','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE,stderr=f)
            def frames():
                for _ in indices:
                    data=proc.stdout.read(size)
                    if len(data)!=size:raise RuntimeError(f'Incomplete raw frame: {src}; {log.read_text(errors="replace")[-2000:]}')
                    yield np.frombuffer(data,np.uint8).reshape(h,w,3).copy()
            try:
                yield frames()
                assert not proc.stdout.read(1),'Unexpected extra decoded frame'
                assert proc.wait()==0,log.read_text(errors='replace')[-2000:]
                actual=[int(x) for x in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',log.read_text(errors='replace'))]
                assert actual==pts.tolist(),f'Decoded PTS mismatch {src}: expected {len(pts)} got {len(actual)}'
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                proc.stdout.close()

class Detector:
    def __init__(self,work,data):
        import torch
        from mmcv.transforms import Compose
        from mmdet.utils import get_test_pipeline_cfg
        from mmdet.apis import inference_detector
        from spatial import load_detector
        assert torch.cuda.is_available();torch.manual_seed(42);torch.set_num_threads(2)
        mm=work/'mmdetection';assert run('git','-C',mm,'rev-parse','HEAD').strip()==MMREV
        cp,ch=checkpoint(data,'deformable_detr');assert ch==PLAN['checkpoint_hashes'][cp.name]
        self.model,self.audit=load_detector(mm,'deformable_detr',cp);cfg=copy.deepcopy(get_test_pipeline_cfg(self.model.cfg));rs=[t for t in cfg if t['type'].split('.')[-1]=='Resize'];assert len(rs)==1 and rs[0]['keep_ratio'] and list(rs[0]['scale'])==PLAN['resize_scale_wh'];cfg[0]['type']='mmdet.LoadImageFromNDArray';self.pipe=Compose(cfg);self.infer=inference_detector;self.torch=torch
        import importlib.metadata as md
        self.prov={'checkpoint_sha256':ch,'mmdet_commit':MMREV,'finebio_commit':COMMIT,'config_sha256':hashlib.sha256(self.audit['resolved_config'].encode()).hexdigest(),'resize_scale_wh':PLAN['resize_scale_wh'],'fps':FPS,'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'cuda':torch.version.cuda,'versions':{k:md.version(k) for k in ['mmdet','mmcv','mmengine','numpy']},'ffmpeg':run('ffmpeg','-version').splitlines()[0],'code_sha256':sha(ROOT/'dense.py'),'source_runner_sha256':sha(ROOT/'spatial.py'),'amp':False}
    def detect(self,im):
        t=time.perf_counter()
        with self.torch.inference_mode():p=self.infer(self.model,im,test_pipeline=self.pipe)
        x=p.pred_instances;b=x.bboxes.detach().cpu().numpy().astype(np.float32,copy=False);s=x.scores.detach().cpu().numpy().astype(np.float32,copy=False);c=x.labels.detach().cpu().numpy();self.torch.cuda.synchronize()
        assert np.isfinite(b).all() and np.isfinite(s).all() and len(b)==len(s)==len(c) and (s>=0).all() and (s<=1).all() and (c>=0).all() and (c<len(CLASSES)).all();assert list(p.metainfo['ori_shape'][:2])==list(im.shape[:2]);shape=list(p.metainfo['img_shape'][:2]);assert shape==PLAN['expected_input_hw'],shape
        return b,s,c.astype(np.uint8),time.perf_counter()-t

class Tracker:
    def __init__(self):
        import ultralytics,cv2,importlib.metadata as md
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.utils.gmc import GMC
        assert ultralytics.__version__=='8.3.40';cv2.setNumThreads(2);self.args=SimpleNamespace(**PLAN['tracker_settings']);self.trackers=[BOTSORT(args=self.args,frame_rate=FPS) for _ in CLASSES];self.warp=FixedWarp();self.gmc=GMC(method=self.args.gmc_method)
        for t in self.trackers:t.gmc=self.warp
        self.prov={'algorithm':'BoT-SORT','version':ultralytics.__version__,'lap_version':md.version('lap'),'opencv_version':cv2.__version__,'numpy_version':np.__version__,'settings':PLAN['tracker_settings'],'fps':FPS,'class_aware':True,'code_sha256':sha(ROOT/'dense.py'),'source_tracker_helper_sha256':sha(ROOT/'pilot.py'),'id_scope':'recording + class; not verified physical identity','ffmpeg':run('ffmpeg','-version').splitlines()[0]}
    def update(self,im,b,s,k):
        t=time.perf_counter();h,w=im.shape[:2];b=b.copy();b[:,[0,2]]=np.clip(b[:,[0,2]],0,w);b[:,[1,3]]=np.clip(b[:,[1,3]],0,h);good=(b[:,2]>b[:,0])&(b[:,3]>b[:,1])&(s>self.args.track_low_thresh);orig=np.flatnonzero(good);b,s,k=b[good],s[good],k[good];self.warp.warp=self.gmc.apply(im,b[s>=self.args.track_high_thresh]);assert np.isfinite(self.warp.warp).all();boxes=[];ids=[];classes=[];matches=[]
        for cls,tr in enumerate(self.trackers):
            ix=np.flatnonzero(k==cls);res=SimpleNamespace(conf=s[ix],xywh=xywh(b[ix]),cls=k[ix].astype(np.float32));raw=tr.update(res,img=im)
            for row in raw:
                assert len(row)==8 and np.isfinite(row).all();x1,y1,x2,y2,tid,score,label,local=row;local=int(local);assert 0<=local<len(ix) and int(label)==cls;boxes.append([x1,y1,x2,y2]);ids.append(int(tid));classes.append(cls);matches.append(int(orig[ix[local]]))
        assert len(set(zip(classes,ids)))==len(ids)
        return np.asarray(boxes,np.float32).reshape(-1,4),np.asarray(ids,np.int64),np.asarray(classes,np.uint8),np.asarray(matches,np.int32),time.perf_counter()-t

def pack(parts,dtypes):return [np.concatenate(p,axis=0).astype(dt,copy=False) for p,dt in zip(parts,dtypes)]
def make_detection(det,src,meta,indices,pts,folder,required):
    boxes=[];scores=[];classes=[];offsets=[0];times=[]
    with stream(src,meta,indices,pts) as frames:
        for i,im in enumerate(frames):
            b,s,c,t=det.detect(im);boxes.append(b);scores.append(s);classes.append(c);offsets.append(offsets[-1]+len(b));times.append(t)
            if (i+1)%400==0:print('DETR',meta['video_id'],i+1,'/',len(indices),flush=True)
    b,s,c=pack([boxes,scores,classes],[np.float32,np.float32,np.uint8]);bundle(folder,dict(source_frame_index=indices,source_pts=pts,frame_offsets=np.asarray(offsets,np.int64),bbox_xyxy_px=b,score_native=s,class_id=c,elapsed_s=np.asarray(times,np.float32)),{**required,'timebase':meta,'n_frames':len(indices),'n_candidates':len(b),'mean_detector_ms':float(np.mean(times)*1000)})

def make_tracks(tr,src,meta,indices,pts,detfolder,folder,required):
    parts=[[],[],[],[]];off=[0];times=[]
    with np.load(detfolder/'data.npz',allow_pickle=False) as z:
        assert np.array_equal(z['source_frame_index'],indices) and np.array_equal(z['source_pts'],pts);offsets=z['frame_offsets'];b=z['bbox_xyxy_px'];s=z['score_native'];c=z['class_id']
        with stream(src,meta,indices,pts) as frames:
            for i,im in enumerate(frames):
                lo,hi=offsets[i:i+2];bb,ids,cc,match,t=tr.update(im,b[lo:hi],s[lo:hi],c[lo:hi]);assert np.array_equal(cc,c[lo:hi][match]);
                for p,x in zip(parts,[bb,ids,cc,match]):p.append(x)
                off.append(off[-1]+len(bb));times.append(t)
                if (i+1)%400==0:print('TRACK',meta['video_id'],i+1,'/',len(indices),flush=True)
    bb,ids,cc,match=pack(parts,[np.float32,np.int64,np.uint8,np.int32]);bundle(folder,dict(source_frame_index=indices,source_pts=pts,frame_offsets=np.asarray(off,np.int64),bbox_xyxy_px=bb,track_id=ids,class_id=cc,matched_native_candidate_index=match,elapsed_s=np.asarray(times,np.float32)),{**required,'timebase':meta,'n_frames':len(indices),'n_tracks_observations':len(bb),'mean_tracking_ms':float(np.mean(times)*1000)})

def stage_video(a,split,vid):
    root=a.remote.split(':',1)[0]+':';src=a.spool/split/(vid+'.mp4');src.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['rclone','copyto',root+vid+'.mp4',str(src),'--drive-root-folder-id',PLAN['remote_folder_ids'][split],'--checksum','--retries','3','--stats','30s'],check=True)
    return src

def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--remote',required=True);p.add_argument('--split',choices=['smoke','train','valid','test','all'],required=True);p.add_argument('--mode',choices=['all','detect','track'],default='all');a=p.parse_args();a.work=a.work.resolve();a.data=a.data.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);a.spool=a.out/'_video_spool';split_check(a.work);same(a.out/'dense_manifest.json',PLAN)
    import cv2;cv2.setNumThreads(2)
    det=Detector(a.work,a.data) if a.mode!='track' else None
    if det:same(a.out/'detector_provenance.json',det.prov);same(a.out/'detector_checkpoint_audit.json',det.audit)
    elif not (a.out/'detector_provenance.json').exists():raise RuntimeError('Run detector first')
    d_fp=digest(read(a.out/'detector_provenance.json'));t_fp=None
    if a.mode!='detect':
        sample_tracker=Tracker();same(a.out/'tracker_provenance.json',sample_tracker.prov);t_fp=digest(sample_tracker.prov);del sample_tracker
    splits=['test','train','valid'] if a.split=='all' else ['train' if a.split=='smoke' else a.split]
    for split in splits:
        recs=PLAN['splits'][split];recs=[r for r in recs if r['video_id']==PLAN['smoke_video']] if a.split=='smoke' else recs
        for r in recs:
            vid=r['video_id'];df=a.out/split/'detections'/vid;tf=a.out/split/'tracks'/vid;base={'split':split,'video_id':vid,'detector_fingerprint':d_fp};d=existing(df,base);t=existing(tf,{**base,'tracker_fingerprint':t_fp,'detector_data_sha256':d['data_sha256']}) if d and a.mode!='detect' else None
            if d and (a.mode=='detect' or t):print('SKIP',split,vid,flush=True);continue
            if a.mode=='track' and not d:raise RuntimeError(f'Missing detections: {vid}')
            src=stage_video(a,split,vid);source_hash=sha(src);meta,indices,pts=probe(src,r);required={**base,'source_video_sha256':source_hash};
            if d:assert d['source_video_sha256']==source_hash and d['timebase']==meta
            else:
                make_detection(det,src,meta,indices,pts,df,required);d=existing(df,required)
            if a.mode!='detect':
                tr=Tracker();assert digest(tr.prov)==t_fp;make_tracks(tr,src,meta,indices,pts,df,tf,{**required,'tracker_fingerprint':t_fp,'detector_data_sha256':d['data_sha256']});del tr
            src.unlink();print('OK',split,vid,len(indices),'frames',flush=True)
        print('SPLIT COMPLETE',split,len(recs),'recordings',a.mode,flush=True)
if __name__=='__main__':main()
