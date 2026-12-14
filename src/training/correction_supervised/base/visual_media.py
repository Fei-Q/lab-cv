"""Native-video experiment media, exact CFR source frames; no annotations in model input."""
import collections, json, math, re, subprocess, os, shutil, time
from fractions import Fraction
from pathlib import Path
from execution_data import require, atomic, sha
FPS=Fraction(30000,1001)
CONFIGS={'V1':(4,768,576),'V2':(6,768,576),'V3':(4,1024,768)}

def frame_plan(m,fps):
    # Uniform grid anchored at window start; sample the nearest source frame INSIDE half-open interval.
    a,b=map(float,m['window']); f=float(FPS);lo=math.ceil(a*f-1e-7);hi=min(m['timeline'][-1]['output_end_frame']-1,math.ceil(b*f-1e-7)-1)
    require(hi>=lo,'No frame in interval')
    out=[]
    for i in range(math.ceil((b-a)*fps-1e-8)):
        t=a+i/fps;k=min(hi,max(lo,round(t*f)))
        if out and k==out[-1]['output']:continue
        seg=next(s for s in m['timeline'] if s['output_start_frame']<=k<s['output_end_frame'])
        src=seg['source_start_frame']+k-seg['output_start_frame']
        out.append({'output':k,'source':src,'time_s':k/f,'source_time_s':src/f})
    require(len(out)>=2 and all(x['output']<y['output'] for x,y in zip(out,out[1:])),'Invalid video frame plan')
    return out

def probe(path):
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams','-show_entries','stream=width,height,time_base,avg_frame_rate,nb_frames:packet=pts','-of','json',str(path)]))
    st=d['streams'][0];pts=sorted(int(p['pts']) for p in d['packets']);tb=Fraction(st['time_base'])
    require(Fraction(st['avg_frame_rate'])==FPS and len(pts)==int(st['nb_frames']) and len(set(pts))==len(pts) and all(abs(float((p-pts[0])*tb-i/FPS))<=1e-6 for i,p in enumerate(pts)),f'Unexpected non-CFR video {path}')
    require(abs(st['width']/st['height']-4/3)<.01,f'Unexpected source aspect ratio {path}')
    return {'width':st['width'],'height':st['height'],'native_frames':len(pts),'time_base':str(tb),'pts':pts}

def decode(path,info,inds,w,h,folder,source_hash):
    """One exact decode per recording and resolution; selected RGB frames stored in raw order."""
    folder.mkdir(parents=True,exist_ok=True); raw=folder/'frames.rgb'; receipt=folder/'receipt.json';want=sorted(set(inds))
    require(want and want[0]>=0 and want[-1]<info['native_frames'],'Source index out of range')
    expected={'source_sha256':source_hash,'width':w,'height':h,'indices':want,'pts':[info['pts'][i] for i in want],'time_base':info['time_base']}
    if receipt.exists() and raw.exists():
        r=json.loads(receipt.read_text())
        if all(r.get(k)==v for k,v in expected.items()) and raw.stat().st_size==len(want)*w*h*3 and sha(raw)==r.get('rgb_sha256'):return r
    tmp=folder/'frames.tmp.rgb';filt=folder/'select.txt';filt.write_text("select='"+'+'.join(f'eq(n,{i})' for i in want)+f"',showinfo,scale={w}:{h}:flags=bicubic,format=rgb24")
    cmd=['ffmpeg','-y','-nostdin','-hide_banner','-loglevel','info','-copyts','-threads','2','-filter_threads','2','-i',str(path),'-map','0:v:0','-filter_script:v',str(filt),'-vsync','0','-an','-frames:v',str(len(want)),'-threads','2','-f','rawvideo','-pix_fmt','rgb24',str(tmp)]
    p=subprocess.run(cmd,capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-3000:])
    actual=[int(x) for x in re.findall(rb'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',p.stderr)]
    require(actual==expected['pts'] and tmp.stat().st_size==len(want)*w*h*3,f'PTS/count mismatch {path}')
    tmp.replace(raw);expected['rgb_sha256']=sha(raw);atomic(receipt,expected);filt.unlink();return expected

def make_jobs(plans,requests):
    jobs=collections.defaultdict(set)
    for tag,items in plans.items():
        for eid,p in items.items():
            if p.get('excluded'):continue
            v=requests[eid]['video_id']; jobs[(v,p['width'],p['height'])].update(x['source'] for x in p['frames'])
    return jobs

def load_rgb(cache,vid,p):
    import numpy as np
    from functools import lru_cache
    folder=cache/f'{p["width"]}x{p["height"]}'/vid
    rec=json.loads((folder/'receipt.json').read_text());lookup={k:i for i,k in enumerate(rec['indices'])}
    rgb=np.memmap(folder/'frames.rgb',dtype=np.uint8,mode='r',shape=(len(lookup),p['height'],p['width'],3))
    # Advanced indexing gives a writable independent array, preserving repeated/edited frame order.
    return np.asarray(rgb[[lookup[x['source']] for x in p['frames']]])

def native_prompt(row,proc):
    # Preserve prompt verbatim except old image-specific frame manifest; no edit metadata or GT.
    s,e=row['input']['interval'];before,raw=row['prompt']['user_text'].split('\nEvidence:\n',1); payload=json.loads(raw);payload.pop('frames')
    user=before+'\nEvidence:\n'+json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    user+=f'\nNative video covers recording-relative interval [{s:.6f}, {e:.6f}) seconds. Embedded video timestamps are recording-relative seconds (the center of each pair of sampled frames). Return recording-relative times as requested, not times relative to the clip start.'
    return proc.apply_chat_template([{'role':'system','content':[{'type':'text','text':row['prompt']['system']}]},{'role':'user','content':[{'type':'text','text':user},{'type':'video'}]}],tokenize=False,add_generation_prompt=True)

def expected_tokens(proc,text,p):
    # Exact pinned v4.57.3 expansion: two source frames per temporal patch, last repeated if odd.
    indices=[x['output'] for x in p['frames']]; times=proc._calculate_timestamps(indices.copy(),float(FPS),2); n=(p['width']//32)*(p['height']//32)
    a=proc.vision_start_token+proc.video_token+proc.vision_end_token
    require(text.count(a)==1,'Native video placeholder mismatch')
    # Count text with one visual token per group; add the remaining repeated special tokens.
    short=text.replace(a,''.join(f'<{t:.1f} seconds>'+proc.vision_start_token+proc.video_token+proc.vision_end_token for t in times),1)
    ids=proc.tokenizer(short,add_special_tokens=False)['input_ids'];require(ids.count(proc.video_token_id)==len(times),'Video placeholder tokenization mismatch')
    return len(ids)+len(times)*(n-1),len(times)*n,[f'<{t:.1f} seconds>' for t in times]

def encode(proc,row,p,rgb,cap,max_tokens):
    import torch
    text=native_prompt(row,proc);expected,visual,times=expected_tokens(proc,text,p)
    require(expected+cap<=max_tokens,'Context ceiling exceeded')
    indices=[x['output'] for x in p['frames']]
    # Use actual edited timeline indices and source FPS, NOT nominal sampling FPS or source indices.
    metadata={'total_num_frames':p['timeline_frames'],'fps':float(FPS),'frames_indices':indices.copy(),'width':p['width'],'height':p['height'],'duration':p['timeline_frames']/float(FPS),'video_backend':'exact_ffmpeg_cfr'}
    arr=torch.from_numpy(rgb).permute(0,3,1,2).contiguous()
    z=dict(proc(text=[text],videos=[arr],videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':[metadata]},text_kwargs={'add_special_tokens':False},return_tensors='pt',padding=False,truncation=False))
    grid=[[math.ceil(len(indices)/2),p['height']//16,p['width']//16]]
    require(set(z)=={'input_ids','attention_mask','pixel_values_videos','video_grid_thw'},f'Unexpected processor keys {set(z)}')
    require(z['video_grid_thw'].tolist()==grid,'Processor changed frame count/resolution')
    require(int((z['input_ids']==proc.video_token_id).sum())==visual and z['input_ids'].shape[1]==expected,'Native video token count mismatch')
    # Decode only non-visual tokens to verify the exact timestamp strings actually sent to Qwen.
    ids=z['input_ids'][0];decoded=proc.tokenizer.decode(ids[ids!=proc.video_token_id].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    require(re.findall(r'<\d+\.\d seconds>',decoded)==times,'Processor changed recording-relative timestamps')
    return z,{'input_tokens':expected,'visual_tokens':visual,'video_grid_thw':grid,'frames':len(indices),'pair_timestamps':times,'width':p['width'],'height':p['height'],'fps':p['fps']}
