"""Validate dense coverage/checksums, sample timestamps and candidate-to-track correspondence; no accuracy scoring."""
import argparse,json,math
from pathlib import Path
from fractions import Fraction
import numpy as np
from dense import PLAN,FPS,CLASSES,read,sha,digest,atomic_json

def check_frame_arrays(z,r):
    n=r['n_frames'];m=r['timebase'];assert n==math.ceil(Fraction(m['frame_count'])/Fraction(m['fps'])*FPS);idx=z['source_frame_index'];pts=z['source_pts'];off=z['frame_offsets'];assert idx.shape==pts.shape==(n,) and np.all(np.diff(idx)>0) and np.all(np.diff(pts)>0);assert idx[0]==0 and idx[-1]<m['frame_count'];assert np.max(np.abs((pts-m['first_pts'])*float(Fraction(m['time_base']))-np.arange(n)/FPS))<=.040001;assert off.shape==(n+1,) and off[0]==0 and np.all(np.diff(off)>=0);b=z['bbox_xyxy_px'];k=z['class_id'];assert b.shape==(off[-1],4) and k.shape==(off[-1],) and np.isfinite(b).all() and (k<len(CLASSES)).all();assert z['elapsed_s'].shape==(n,) and np.isfinite(z['elapsed_s']).all();return off,k

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--split',choices=['smoke','train','valid','test','all'],default='all');p.add_argument('--mode',choices=['all','detect'],default='all');a=p.parse_args();summary={};detfp=digest(read(a.out/'detector_provenance.json'));trfp=digest(read(a.out/'tracker_provenance.json')) if a.mode=='all' else None
    for split in (PLAN['splits'] if a.split=='all' else ['train' if a.split=='smoke' else a.split]):
        recs=PLAN['splits'][split];recs=[r for r in recs if r['video_id']==PLAN['smoke_video']] if a.split=='smoke' else recs;complete=0;nf=0;errors=[]
        for v in recs:
            vid=v['video_id'];d=a.out/split/'detections'/vid;t=a.out/split/'tracks'/vid
            try:
                r=read(d/'receipt.json');assert r['split']==split and r['video_id']==vid and r['detector_fingerprint']==detfp and sha(d/'data.npz')==r['data_sha256'];assert r['timebase']['video_id']==vid
                with np.load(d/'data.npz',allow_pickle=False) as z:
                    off,k=check_frame_arrays(z,r);s=z['score_native'];assert s.shape==k.shape and np.isfinite(s).all() and ((s>=0)&(s<=1)).all() and off[-1]==r['n_candidates']
                    if a.mode=='all':
                        q=read(t/'receipt.json');assert q['split']==split and q['video_id']==vid and q['detector_data_sha256']==r['data_sha256'] and q['source_video_sha256']==r['source_video_sha256'] and q['timebase']==r['timebase'] and q['tracker_fingerprint']==trfp and q['detector_fingerprint']==detfp and sha(t/'data.npz')==q['data_sha256']
                        with np.load(t/'data.npz',allow_pickle=False) as y:
                            o,cl=check_frame_arrays(y,q);assert np.array_equal(y['source_pts'],z['source_pts']) and np.array_equal(y['source_frame_index'],z['source_frame_index']);mi=y['matched_native_candidate_index'];ids=y['track_id'];assert mi.shape==ids.shape==cl.shape and o[-1]==q['n_tracks_observations'];
                            for j in range(r['n_frames']):
                                m=mi[o[j]:o[j+1]];assert np.all((m>=0)&(m<off[j+1]-off[j]));assert np.array_equal(cl[o[j]:o[j+1]],k[off[j]+m]);assert len(set(zip(cl[o[j]:o[j+1]].tolist(),ids[o[j]:o[j+1]].tolist())))==len(m)
                complete+=1;nf+=r['n_frames']
            except Exception as e:errors.append({'video_id':vid,'error':str(e) or type(e).__name__})
        summary[split]={'required':len(recs),'complete':complete,'frames':nf,'errors':errors}
    print(json.dumps(summary,indent=2));atomic_json(a.out/f'coverage_{a.split}_{a.mode}.json',summary)
    if any(r['errors'] for r in summary.values()):raise SystemExit(2)
if __name__=='__main__':main()
