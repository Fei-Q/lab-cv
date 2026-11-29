"""Seven-clip spatial pilot; raw detector outputs and derived tracker outputs remain separate."""
import argparse, bisect, copy, csv, hashlib, json, math, os, re, subprocess, time
from pathlib import Path
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
from common import atomic_json, sha, M, checkpoint, utc, verify_finebio_checkout, COMMIT
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'pilot_manifest.json').read_text())
CLASSES=M['classes']

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def cmd(*args):return subprocess.check_output([str(a) for a in args],text=True)
def chosen(args):return PLAN['clips'][:1] if args.scope=='smoke' else PLAN['clips']
def frames_for(clip,rate):
    assert PLAN['sampling_fps']%rate==0
    return list(range(0,clip['duration_s']*PLAN['sampling_fps'],PLAN['sampling_fps']//rate))
def read(p):return json.loads(Path(p).read_text())
def require_same(path,value):
    if path.exists() and read(path)!=value:raise RuntimeError(f'Provenance mismatch: {path}. Use a fresh output directory.')
    if not path.exists():atomic_json(path,value)

def sample_pts(ticks,base,clip):
    """Nearest presentation time to each exact requested time; ties choose earlier."""
    rel=[Fraction(t-ticks[0])*base for t in ticks]
    out=[]
    for i in frames_for(clip,8):
        t=Fraction(clip['start_s'])+Fraction(i,8);j=bisect.bisect_left(rel,t)
        choices=[x for x in (j-1,j) if 0<=x<len(rel)]
        k=min(choices,key=lambda x:(abs(rel[x]-t),x))
        if abs(rel[k]-t)>Fraction(1,30):raise ValueError(f'No nearby decoded frame at {t}')
        out.append({'sample_index':i,'source_frame_index':k,'source_pts':ticks[k],'source_time_base':str(base),'requested_time_s':float(t),'actual_time_s':float(rel[k]),'file':f'{i:04d}.png'})
    assert len({x['source_frame_index'] for x in out})==len(out)
    return out

def extract(a):
    import cv2
    for c in chosen(a):
        src=a.data/'videos_fpv'/'train'/(c['video_id']+'.mp4')
        if not src.is_file():raise FileNotFoundError(src)
        dest=a.out/'frames'/c['clip_id'];dest.mkdir(parents=True,exist_ok=True)
        h=sha(src);receipt=dest/'frames.json'
        if receipt.exists():
            d=read(receipt);assert d['source_sha256']==h and d['clip']==c
            assert all(sha(dest/f['file'])==f['sha256'] for f in d['frames']);print('SKIP frames',c['clip_id'],flush=True);continue
        p=json.loads(cmd('ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_packets','-show_entries','stream=width,height,time_base,avg_frame_rate,nb_frames,codec_name:packet=pts','-of','json',src))
        s=p['streams'][0];assert s['codec_name']=='h264';ticks=sorted(int(f['pts']) for f in p['packets']);base=Fraction(s['time_base']);assert int(s['nb_frames'])==len(ticks)
        assert all(b>a for a,b in zip(ticks,ticks[1:])),'Nonmonotonic presentation timestamps'
        assert len(ticks)==c['expected_video_frames'],(c['clip_id'],len(ticks),c['expected_video_frames'])
        assert Fraction(s['avg_frame_rate'])==Fraction(c['expected_fps'])
        fs=sample_pts(ticks,base,c)
        # ffmpeg uses decoded presentation-order frame index n; no seek or rate conversion.
        for old in dest.glob('*.png'):old.unlink()
        expr='+'.join(f"eq(n\\,{f['source_frame_index']})" for f in fs)
        proc=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','info','-copyts','-threads','2','-i',str(src),'-map','0:v:0','-vf','select='+expr+',showinfo','-vsync','0','-frames:v',str(len(fs)),'-c:v','png','-compression_level','1','-threads','2','-start_number','0',str(dest/'%04d.png')],check=True,capture_output=True,text=True)
        # Validate actual decoder timestamps rather than assuming packet/frame correspondence.
        decoded_pts=[int(x) for x in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',proc.stderr)]
        assert decoded_pts[:len(fs)]==[f['source_pts'] for f in fs],(decoded_pts[:10],[f['source_pts'] for f in fs[:10]])
        (dest/'decode.log').write_text(proc.stderr)
        assert len(list(dest.glob('*.png')))==len(fs)
        for f in fs:
            path=dest/f['file'];im=cv2.imread(str(path));assert im is not None and im.shape[:2]==(s['height'],s['width']);f['sha256']=sha(path)
        atomic_json(receipt,{'clip':c,'source_sha256':h,'source_path':str(src),'image_wh':[s['width'],s['height']],'ffmpeg_version':cmd('ffmpeg','-version').splitlines()[0],'frames':fs})
        print('OK frames',c['clip_id'],len(fs),flush=True)

def detect(a):
    import torch, cv2, importlib.metadata as md
    from mmcv.transforms import Compose
    from mmdet.utils import get_test_pipeline_cfg
    from mmdet.apis import inference_detector
    from spatial import load_detector
    assert torch.cuda.is_available(),'CUDA unavailable'
    torch.manual_seed(42);torch.set_num_threads(2);cv2.setNumThreads(2)
    repo=a.work/'FineBio';mm=a.work/'mmdetection'
    assert cmd('git','-C',repo,'rev-parse','HEAD').strip()==COMMIT;verify_finebio_checkout(repo)
    assert cmd('git','-C',mm,'rev-parse','HEAD').strip()=='44ebd17b145c2372c4b700bfb9cb20dbd28ab64a'
    cp,ch=checkpoint(a.data,'deformable_detr');model,audit=load_detector(mm,'deformable_detr',cp)
    # Inspect resolved upstream test resize rather than assuming dimensions.
    native=get_test_pipeline_cfg(model.cfg);resizes=[t for t in native if t['type'].split('.')[-1]=='Resize'];assert len(resizes)==1 and resizes[0]['keep_ratio'];native_scale=tuple(resizes[0]['scale']);assert native_scale==(1333,800),native_scale
    provenance={'checkpoint_sha256':ch,'finebio_commit':COMMIT,'mmdet_commit':cmd('git','-C',mm,'rev-parse','HEAD').strip(),'resolved_config_sha256':hashlib.sha256(audit['resolved_config'].encode()).hexdigest(),'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'versions':{k:md.version(k) for k in ['mmdet','mmcv','mmengine','numpy','opencv-python-headless']},'code_sha256':sha(ROOT/'pilot.py'),'plan_sha256':sha(ROOT/'pilot_manifest.json'),'original_resize':list(native_scale),'amp':False}
    require_same(a.out/'detector_provenance.json',provenance);atomic_json(a.out/'checkpoint_audit.json',audit)
    for edge in PLAN['detector_short_edges']:
        cfg=copy.deepcopy(native);cfg[0]['type']='mmdet.LoadImageFromNDArray';r=next(t for t in cfg if t['type'].split('.')[-1]=='Resize');r['scale']=(1333,800) if edge==800 else (round(edge*4/3),edge)
        # Resize from original frame once; MMDetection returns original-pixel boxes.
        pipe=Compose(cfg)
        # Warmup outside measured time, once per resolution.
        first=chosen(a)[0];fd=a.out/'frames'/first['clip_id'];im=cv2.imread(str(fd/'0000.png'));assert im is not None
        with torch.inference_mode():inference_detector(model,im,test_pipeline=pipe)
        torch.cuda.synchronize()
        for c in chosen(a):
            fd=a.out/'frames'/c['clip_id'];fr=read(fd/'frames.json');out=a.out/'detections'/f'h{edge}'/c['clip_id'];out.mkdir(parents=True,exist_ok=True)
            meta={'frame_manifest_sha256':sha(fd/'frames.json'),'detector_provenance_sha256':sha(a.out/'detector_provenance.json'),'resize_scale':list(r['scale'])};require_same(out/'provenance.json',meta)
            for f in fr['frames']:
                path=out/(Path(f['file']).stem+'.json')
                if path.exists():
                    d=read(path);assert d['frame']==f and d['provenance']==meta;continue
                im=cv2.imread(str(fd/f['file']));assert im is not None
                t=time.perf_counter()
                with torch.inference_mode(): pred=inference_detector(model,im,test_pipeline=pipe)
                x=pred.pred_instances;b=x.bboxes.detach().cpu().numpy();s=x.scores.detach().cpu().numpy();l=x.labels.detach().cpu().numpy();torch.cuda.synchronize();elapsed=time.perf_counter()-t
                assert len(b)==len(s)==len(l) and np.isfinite(b).all() and np.isfinite(s).all() and (s>=0).all() and (s<=1).all() and all(0<=int(k)<len(CLASSES) for k in l)
                assert list(pred.metainfo['ori_shape'][:2])==list(im.shape[:2]);shape=list(pred.metainfo['img_shape'][:2]);assert shape[0]<=edge and shape[1]<=r['scale'][0],shape
                atomic_json(path,{'frame':f,'provenance':meta,'input_shape_hw':shape,'elapsed_s':elapsed,'predictions':[{'native_candidate_index':j,'class_id':int(k),'class_name':CLASSES[int(k)],'bbox_xyxy_px':box.tolist(),'score_native':float(score)} for j,(box,score,k) in enumerate(zip(b,s,l))]})
                if f['sample_index']%40==0:print('DETR',edge,c['clip_id'],f['sample_index'],flush=True)
            print('OK DETR',edge,c['clip_id'],flush=True)

def detection_arrays(rows,w,h):
    # Tracker-only sanitization: clip coordinates, preserve original indices and native cache.
    boxes=np.array([r['bbox_xyxy_px'] for r in rows],dtype=np.float32).reshape(-1,4);scores=np.array([r['score_native'] for r in rows],np.float32);cls=np.array([r['class_id'] for r in rows],np.int64)
    boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h)
    good=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])&(scores>PLAN['tracker_settings']['track_low_thresh'])
    return boxes[good],scores[good],cls[good],np.flatnonzero(good)

def xywh(boxes):
    return np.column_stack(((boxes[:,0]+boxes[:,2])/2,(boxes[:,1]+boxes[:,3])/2,boxes[:,2]-boxes[:,0],boxes[:,3]-boxes[:,1])).astype(np.float32)

class FixedWarp:
    """Share one global camera-motion estimate across independent class trackers."""
    def __init__(self):self.warp=np.eye(2,3,dtype=np.float32)
    def apply(self,*args):return self.warp.copy()

def run_tracker(a,c,edge,fps,name):
    import cv2, ultralytics
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.utils.gmc import GMC
    assert ultralytics.__version__=='8.3.40'
    fd=a.out/'frames'/c['clip_id'];fr=read(fd/'frames.json');dd=a.out/'detections'/f'h{edge}'/c['clip_id'];dest=a.out/'tracks'/f'h{edge}'/f'{fps}fps'/name/(c['clip_id']+'.json')
    indices=frames_for(c,fps);source_hashes={str(i):sha(dd/f'{i:04d}.json') for i in indices};meta={'detector_hashes':source_hashes,'frame_manifest_sha256':sha(fd/'frames.json'),'tracker_version':ultralytics.__version__,'algorithm':name,'settings':PLAN['tracker_settings'],'class_aware':True,'fps':fps,'code_sha256':sha(ROOT/'pilot.py')}
    if dest.exists():
        d=read(dest);assert d['provenance']==meta;return d
    args=SimpleNamespace(**PLAN['tracker_settings']);typ=BYTETracker if name=='bytetrack' else BOTSORT
    # Instantiate all classes before updates because upstream constructors reset global ID counter.
    trackers=[typ(args=args,frame_rate=fps) for _ in CLASSES]
    warp=FixedWarp();gmc=GMC(method=args.gmc_method) if name=='botsort' else None
    if gmc:
        for tr in trackers:tr.gmc=warp
    w,h=fr['image_wh'];frames=[];total_time=0
    for i in indices:
        d=read(dd/f'{i:04d}.json');b,s,k,orig=detection_arrays(d['predictions'],w,h)
        im=cv2.imread(str(fd/fr['frames'][i]['file'])) if gmc else None
        if gmc:assert im is not None
        t=time.perf_counter()
        if gmc:warp.warp=gmc.apply(im,b[s>=args.track_high_thresh]);assert np.isfinite(warp.warp).all()
        out=[]
        for cls,tr in enumerate(trackers):
            ix=np.flatnonzero(k==cls);res=SimpleNamespace(conf=s[ix],xywh=xywh(b[ix]),cls=k[ix].astype(np.float32))
            # Advance even empty frames, preserving elapsed time. Upstream returns active matched tracks only.
            raw=tr.update(res,img=im if gmc else None)
            for row in raw:
                assert len(row)==8 and np.isfinite(row).all(),row
                x1,y1,x2,y2,tid,score,label,local=row;local=int(local);assert 0<=local<len(ix) and int(label)==cls
                j=int(orig[ix[local]]);out.append({'track_id':f'{cls}:{int(tid)}','class_id':cls,'class_name':CLASSES[cls],'bbox_xyxy_px':[float(x1),float(y1),float(x2),float(y2)],'matched_native_candidate_index':j,'score_native':d['predictions'][j]['score_native']})
        elapsed=time.perf_counter()-t;total_time+=elapsed
        assert len({x['track_id'] for x in out})==len(out)
        frames.append({'sample_index':i,'actual_time_s':fr['frames'][i]['actual_time_s'],'tracks':out,'eligible_detections':len(b),'elapsed_s':elapsed})
    obj={'clip':c,'provenance':meta,'frames':frames,'tracking_compute_s':total_time,'identity_scope':'clip + resolution + fps + algorithm; not verified physical identity'};atomic_json(dest,obj);return obj

def track(a):
    import cv2
    cv2.setNumThreads(2)
    for c in chosen(a):
        for edge in PLAN['detector_short_edges']:
            for fps in PLAN['tracking_fps']:
                for name in ('bytetrack','botsort'):
                    run_tracker(a,c,edge,fps,name);print('OK tracker',c['clip_id'],edge,fps,name,flush=True)

def summarize(a):
    import collections
    rows=[];detrows=[]
    for c in chosen(a):
        for edge in PLAN['detector_short_edges']:
            dd=a.out/'detections'/f'h{edge}'/c['clip_id'];ds=[read(dd/f'{i:04d}.json') for i in frames_for(c,8)];times=[d['elapsed_s'] for d in ds];n=[sum(x['score_native']>=PLAN['review_score'] for x in d['predictions']) for d in ds]
            detrows.append({'clip':c['clip_id'],'short_edge':edge,'frames':len(ds),'mean_ms':1000*np.mean(times),'median_ms':1000*np.median(times),'p90_ms':1000*np.quantile(times,.9),'mean_boxes_score_ge_0_3':np.mean(n),'actual_input_hw':str(ds[0]['input_shape_hw'])})
            for fps in PLAN['tracking_fps']:
                for name in ('bytetrack','botsort'):
                    d=read(a.out/'tracks'/f'h{edge}'/f'{fps}fps'/name/(c['clip_id']+'.json'));counts=collections.Counter(x['track_id'] for f in d['frames'] for x in f['tracks']);idxs=collections.defaultdict(list)
                    for i,f in enumerate(d['frames']):
                        for x in f['tracks']:idxs[x['track_id']].append(i)
                    rows.append({'clip':c['clip_id'],'short_edge':edge,'fps':fps,'tracker':name,'frames':len(d['frames']),'unique_track_ids':len(counts),'single_frame_tracks':sum(v==1 for v in counts.values()),'mean_visible_track_s':np.mean(list(counts.values()))/fps if counts else 0,'track_reappearance_gaps':sum(sum(b-a>1 for a,b in zip(v,v[1:])) for v in idxs.values()),'mean_active_tracks':sum(counts.values())/len(d['frames']),'tracking_ms_per_frame':1000*d['tracking_compute_s']/len(d['frames']),'manual_identity_switches':'','manual_missed_relevant_objects':'','manual_notes':''})
    for filename,data in [('detector_summary.csv',detrows),('tracker_summary.csv',rows)]:
        path=a.out/filename;tmp=path.with_suffix('.partial');
        with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
        tmp.replace(path)
    print('Summaries:',len(detrows),'detector rows;',len(rows),'tracker rows. Track counts are diagnostics, not accuracy.',flush=True)

def render(a):
    import cv2
    cv2.setNumThreads(2);dest=a.out/'review';dest.mkdir(exist_ok=True)
    def draw(im,rows,tracked):
        for x in rows:
            if not tracked and x['score_native']<PLAN['review_score']:continue
            b=np.asarray(x["bbox_xyxy_px"])
            x1,y1,x2,y2=np.round(b).astype(int); key=x.get('track_id',str(x['class_id']));col=tuple(int(v) for v in hashlib.sha256(key.encode()).digest()[:3]);col=tuple(70+v%186 for v in col)
            cv2.rectangle(im,(x1,y1),(x2,y2),col,1);label=x['class_name']+((' #'+x['track_id'].split(':')[1]) if tracked else f" {x['score_native']:.2f}");cv2.putText(im,label,(max(0,x1),max(12,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,.35,col,1,cv2.LINE_AA)
        return im
    for c in chosen(a):
        fd=a.out/'frames'/c['clip_id'];fr=read(fd/'frames.json');w,h=fr['image_wh']
        for edge in PLAN['detector_short_edges']:
            for fps in PLAN['tracking_fps']:
                if not a.render_all and edge!=800 and fps!=8:continue
                target=dest/f"{c['clip_id']}_h{edge}_{fps}fps.mp4";part=target.with_suffix('.partial.mp4')
                sources=[read(a.out/'tracks'/f'h{edge}'/f'{fps}fps'/name/(c['clip_id']+'.json')) for name in ('bytetrack','botsort')]
                dd=a.out/'detections'/f'h{edge}'/c['clip_id'];ids=frames_for(c,fps)
                proc=subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x480','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','25','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(part)],stdin=subprocess.PIPE)
                try:
                    for j,i in enumerate(ids):
                        im=cv2.imread(str(fd/fr['frames'][i]['file']));assert im is not None;im=cv2.resize(im,(640,480));d=read(dd/f'{i:04d}.json');panels=[]
                        for label,rows,tracked in [('DETR score >= .3',d['predictions'],False),('ByteTrack',sources[0]['frames'][j]['tracks'],True),('BoT-SORT',sources[1]['frames'][j]['tracks'],True)]:
                            rr=[{**x,'bbox_xyxy_px':(np.asarray(x['bbox_xyxy_px'])*[640/w,480/h,640/w,480/h]).tolist()} for x in rows];panel=draw(im.copy(),rr,tracked);cv2.rectangle(panel,(0,0),(640,24),(0,0,0),-1);cv2.putText(panel,f'{label} | {fr["frames"][i]["actual_time_s"]:.2f}s',(7,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA);panels.append(panel)
                        proc.stdin.write(np.concatenate(panels,axis=1).tobytes())
                    proc.stdin.close();assert proc.wait()==0;part.replace(target)
                except BaseException:
                    if proc.stdin and not proc.stdin.closed:proc.stdin.close()
                    proc.terminate();proc.wait();raise
                print('OK review',target.name,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','detect','track','summarize','render']);p.add_argument('--work',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',choices=['smoke','full'],default='full');p.add_argument('--render-all',action='store_true');a=p.parse_args();a.work=a.work.resolve();a.data=a.data.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);require_same(a.out/'pilot_manifest.json',PLAN);globals()[a.stage](a)
if __name__=='__main__':main()
