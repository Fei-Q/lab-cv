"""Evidence-guided frame plans and optional exact CPU extraction to lossless PNG."""
import bisect, collections, json, math, re, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from build_evidence import overlap, sec

FPS=Fraction(30000,1001)
W,H=768,576

def plan(s,e,ms,af,native_count):
    lo=max(0,math.ceil(s*float(FPS)-1e-7));hi=min(native_count-1,math.ceil(e*float(FPS)-1e-7)-1)
    if hi<lo:raise ValueError('No native frame in requested interval')
    n=min(32 if e-s>45 or len([r for r in ms if r['label']!='background'])>=3 else 16,hi-lo+1)
    def idx(t):return min(hi,max(lo,round(t*float(FPS))))
    keep=set()
    def add(t):
        if len(keep)<n:keep.add(idx(t))
    # Reserve approximately half for uniform coverage, including both endpoints.
    for k in range(max(2,n//2)):
        add(s+(e-s)*k/(max(2,n//2)-1))
    # Candidate step transitions, then temporally distributed atomic candidates.
    for r in ms:
        for t in (r['start_s'],r['end_s']):
            if s<t<e:add(t)
    for r in sorted(af,key=lambda r:(-r['score_native'],r['start_s'])):
        if len(keep)>=n:break
        a,b=max(s,r['start_s']),min(e,r['end_s'])
        if b>a:add((a+b)/2)
    # Fill via largest uncovered gap, with no duplicate indices.
    while len(keep)<n:
        z=sorted(keep|{lo,hi}); gaps=[(b-a,a,b) for a,b in zip(z,z[1:]) if b-a>1]
        if not gaps:
            remaining=[i for i in range(lo,hi+1) if i not in keep]
            if not remaining:break
            keep.add(remaining[0]);continue
        _,a,b=max(gaps);keep.add((a+b)//2)
    return [{'id':f'F{i+1:02d}','source_frame_index':k,'time_s':sec(Fraction(k,1)/FPS),'path':f'frames/{k:07d}.png'} for i,k in enumerate(sorted(keep))]

def decode_recording(video, frames, dest, expected_count=None):
    """One decode per recording; validate CFR and exact packet PTS, not approximate seeks."""
    dest.mkdir(parents=True,exist_ok=True); wanted=sorted(set(frames))
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams','-show_entries','stream=width,height,time_base,avg_frame_rate,nb_frames:packet=pts','-of','json',str(video)]))
    st=probe['streams'][0]; pts=sorted(int(p['pts']) for p in probe['packets']); tb=Fraction(st['time_base'])
    if Fraction(st['avg_frame_rate'])!=FPS or len(pts)!=int(st['nb_frames']) or len(set(pts))!=len(pts) or any(abs(float((p-pts[0])*tb-i/FPS))>1e-6 for i,p in enumerate(pts)):
        raise ValueError(f'Unexpected non-CFR timebase {video}')
    if (expected_count is not None and len(pts)!=expected_count) or wanted[-1]>=len(pts) or abs(st['width']/st['height']-W/H)>.01:raise ValueError(f'Invalid frame plan or geometry {video}')
    import tempfile
    with tempfile.TemporaryDirectory(dir=dest) as td:
        tmp=Path(td);filt=tmp/'select.txt';filt.write_text("select='"+'+'.join(f'eq(n,{i})' for i in wanted)+f"',showinfo,scale={W}:{H}:flags=bicubic,format=rgb24")
        cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','info','-copyts','-threads','2','-i',str(video),'-map','0:v:0','-filter_script:v',str(filt),'-vsync','0','-an','-frames:v',str(len(wanted)),'-threads','2',str(tmp/'%07d.png')]
        p=subprocess.run(cmd,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-3000:])
        actual=[int(x) for x in re.findall(rb'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',p.stderr)]
        imgs=sorted(tmp.glob('*.png'))
        if actual!=[pts[i] for i in wanted] or len(imgs)!=len(wanted):raise ValueError(f'Decoded PTS/frame count mismatch {video}')
        for i,path in zip(wanted,imgs):path.replace(dest/f'{i:07d}.png')
    return {str(k):{'pts':pts[k],'time_base':str(tb),'actual_time_s':sec((pts[k]-pts[0])*tb)} for k in wanted}

def materialize(out, evidence, video_dirs, workers=4, expected_counts=None,progress=None):
    tasks=collections.defaultdict(set)
    for r in evidence:
        tasks[(r['split'],r['video_id'])].update(f['source_frame_index'] for f in r['frames'])
    def job(item):
        (split,vid),inds=item;d=out/'frames'/split/vid
        from build_evidence import dump,sha,load
        video=video_dirs[split]/(vid+'.mp4'); expected=(expected_counts or {}).get(vid); source_hash=sha(video)
        if (d/'receipt.json').is_file():
            receipt=load(d/'receipt.json')
            if receipt['source_sha256']==source_hash and receipt.get('native_frame_count')==expected and set(receipt['frames'])=={str(i) for i in inds} and all((d/f'{i:07d}.png').is_file() for i in inds):
                print(f'Reusing {split}/{vid}: {len(inds)} frames',flush=True);return ('hit',len(inds))
        result=decode_recording(video,inds,d,expected)
        dump(d/'receipt.json',{'source_video':str(video_dirs[split]/(vid+'.mp4')),'source_sha256':source_hash,'native_frame_count':expected,'width':W,'height':H,'frames':result})
        print(f'Cached {split}/{vid}: {len(inds)} frames',flush=True);return ('miss',len(inds))
    done=frames=hits=misses=hit_frames=decoded_frames=0;total_frames=sum(map(len,tasks.values()))
    def report(**kw):
        if progress:progress(completed=done,total=len(tasks),frames_done=frames,frames_total=total_frames,cache_hits=hits,cache_misses=misses,cache_hit_frames=hit_frames,decoded_frames=decoded_frames,**kw)
    report(operation='decoding recordings / validating cache')
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fs={ex.submit(job,item):item[0] for item in sorted(tasks.items())}
        for f in as_completed(fs):
            try:kind,n=f.result()
            except Exception as exc:report(current=str(fs[f]),error=str(exc),operation='frame extraction failed');raise
            done+=1;frames+=n;hits+=kind=='hit';misses+=kind=='miss';hit_frames+=n if kind=='hit' else 0;decoded_frames+=n if kind=='miss' else 0;report(current='/'.join(fs[f]),operation='decoding recordings / validating cache')
