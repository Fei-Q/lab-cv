"""Exact-frame Qwen input adapter. No GPU work or weight download at import.
Requires the v2.10 pilot record format (compatible with archived pilot records). Physical batch size one by design.
"""
import copy, hashlib, json, math, re, subprocess, tempfile
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
import numpy as np
from PIL import Image
from jsonschema import Draft202012Validator
from render_examples import render

HERE=Path(__file__).resolve().parent
SCHEMA=Draft202012Validator(json.loads((HERE/'schemas/output.schema.json').read_text()))

def require(ok,message):
    if not ok: raise ValueError(message)

def read_rows(path):
    rows=[json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    return rows

def index(rows,key):
    d={}
    for r in rows:
        require(r[key] not in d,f'duplicate {key}: {r[key]}');d[r[key]]=r
    return d

@lru_cache(maxsize=32)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def safe_media(root,name):
    require(Path(name).name==name,'expected basename only')
    root=Path(root).resolve();p=(root/name).resolve()
    require(p.is_relative_to(root) and p.is_file(),f'missing/invalid media {p}')
    return p

@lru_cache(maxsize=16)
def probe(path):
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams','-show_entries','stream=width,height,time_base,avg_frame_rate,nb_frames:packet=pts','-of','json',str(path)]))
    s=data['streams'][0]; pts=sorted(int(x['pts']) for x in data['packets'])
    require(len(pts)==int(s['nb_frames']) and len(set(pts))==len(pts),'unsupported packet/frame correspondence')
    fps=Fraction(s['avg_frame_rate']);tb=Fraction(s['time_base'])
    require(fps>0 and all(abs(float((p-pts[0])*tb-i/fps))<1e-6 for i,p in enumerate(pts)),'this adapter requires verified CFR')
    return s,pts,fps,tb

def decode_visual(record,video_dir,image_dir,manifest):
    r=copy.deepcopy(record);v=r['visual'];w,h=v['config']['width'],v['config']['height']
    require(w%32==0 and h%32==0 and w>0 and h>0,'dimensions must be positive multiples of 32')
    if v['kind']=='image':
        p=safe_media(image_dir,v['source_file'])
        with Image.open(p) as im:
            require(abs(im.width/im.height-w/h)<.01,'image geometry differs')
            pixels=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BICUBIC)).copy()
        return r,pixels,{'source_sha256':digest(p),'kind':'image','width':w,'height':h,'frame_count':1}
    p=safe_media(video_dir,v['source_file']);sha=digest(p)
    expected=manifest['recordings'].get(r['video_id'],{}).get('local_video_sha256')
    if expected: require(sha==expected,'video hash differs from source manifest')
    s,pts,fps,tb=probe(p)
    require(abs(s['width']/s['height']-w/h)<.01,'video geometry differs')
    start,end=r['window']['start_s'],r['window']['end_s'];idx=[];times=[]
    for f in v['frames']:
        n=f.get('source_frame_index',f.get('planned_source_frame_index'))
        require(isinstance(n,int) and 0<=n<len(pts),'invalid frame index')
        t=float((pts[n]-pts[0])*tb)
        require(start-1e-6<=t<end+1e-6,'frame outside observation window')
        require(abs(t-f['requested_time_s'])<=.5/float(fps)+1e-5,'sample not nearest native frame')
        if 'source_pts' in f:
            require(pts[n]==f['source_pts'] and Fraction(f['time_base'])==tb and abs(t-f['actual_time_s'])<1e-6,'cached frame timestamp differs')
        f.update(source_frame_index=n,source_pts=pts[n],time_base=str(tb),actual_time_s=t,status='decoded_pts_verified')
        idx.append(n);times.append(t-start)
    require(len(idx)>=2 and idx==sorted(set(idx)),'video needs at least two unique ordered frames')
    # Source-index selection is intentionally exact; no seek approximation or repeated JPEG encoding.
    with tempfile.TemporaryDirectory() as td:
        filt=Path(td)/'select.txt';filt.write_text("select='"+'+'.join(f'eq(n,{i})' for i in idx)+f"',showinfo,scale={w}:{h}:flags=bicubic,format=rgb24")
        cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','info','-copyts','-threads','2','-i',str(p),'-map','0:v:0','-filter_script:v',str(filt),'-vsync','0','-an','-frames:v',str(len(idx)),'-threads','2','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
        q=subprocess.run(cmd,capture_output=True,check=True)
        got=[int(x) for x in re.findall(rb'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',q.stderr)]
        require(got==[pts[i] for i in idx],'decoded PTS mismatch')
        require(len(q.stdout)==len(idx)*w*h*3,'decoded frame size/count mismatch')
        pixels=np.frombuffer(q.stdout,np.uint8).reshape(len(idx),h,w,3).copy()
    # Native Qwen timestamps refer to first sampled frame; text provides exact clip offset.
    # Preserve an explicit odd-frame repeat instead of allowing an implicit mutation of metadata.
    relative=[i-idx[0] for i in idx]; padded=len(idx)%2
    if padded:pixels=np.concatenate([pixels,pixels[-1:]],axis=0);relative.append(relative[-1])
    info={'kind':'video','source_sha256':sha,'source_hash_previously_verified':bool(expected),'width':w,'height':h,'frame_count':len(idx),'processor_frame_count':len(relative),'padded_last_frame':bool(padded),'native_fps':float(fps),'native_indices_relative':relative,'native_timestamp_offset_s':times[0],'clip_relative_s':times,'source_indices':idx,'source_pts':[pts[i] for i in idx],'time_base':str(tb)}
    return r,pixels,info

class Dataset:
    def __init__(self,dataset,vocab,video_dir,image_dir,mode='inspect',split='train',ids=None):
        self.root=Path(dataset);self.records=index(read_rows(self.root/'evidence_records.jsonl'),'record_id');self.examples=index(read_rows(self.root/'examples.jsonl'),'example_id');self.manifest=json.loads((self.root/'source_manifest.json').read_text());self.video_dir=video_dir;self.image_dir=image_dir;self.mode=mode
        require(mode in ('inspect','train','eval'),'invalid mode');require(split in ('train','valid'),'test data is gated out of this development adapter')
        if mode=='train':require(split=='train','training requires train split')
        ns=json.loads(Path(vocab).read_text())['namespaces'];self.vocab={'hands':['left_hand','right_hand'],'verbs':list(ns['verb']),'objects':list(ns['coco_category']),'affected_object_absence':'none','step_labels':[k for k in ns['step'] if k!='background']}
        self.ids=list(ids) if ids is not None else [k for k,e in self.examples.items() if e['split']==split]
        self.release=None
        if mode=='train':
            from release_dataset import load_release
            self.release=load_release(self.root,split,self.ids,vocab=vocab)
        require(len(self.ids)==len(set(self.ids)),'duplicate example ID')
        for k in self.ids:
            e=self.examples[k];r=self.records[e['record_id']];require(e['split']==r['split']==split,'split mismatch');SCHEMA.validate(e['target']);require(set(e['target'])==set(e['requested_components']),'target projection mismatch')
            if mode=='train':require(e['eligibility']['sft_ready'] and e['supervision']['status']!='review_required',f'{k}: not released for SFT')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        e=self.examples[self.ids[i]];r,pixels,info=decode_visual(self.records[e['record_id']],self.video_dir,self.image_dir,self.manifest)
        if self.release:require(info['source_sha256']==self.release['source_media_sha256_by_example'][e['example_id']],'released media hash differs')
        # Renderer consumes no target fields. Preserve availability; do not synthesize missing inputs.
        prompt=render(r,e,self.vocab)
        if info['kind']=='video':
            prompt['user_text']=prompt['user_text'].replace('Verified cache frame timestamps','Verified decoded frame timestamps')
            prompt['user_text']+=f"\n\nNative video timestamp origin is the first sampled frame, {info['native_timestamp_offset_s']:.6f}s after clip start. Add this offset to native video timestamps; output clip-relative seconds. Exact decoded clip-relative timestamps in order: "+json.dumps(info['clip_relative_s'])+'. Native temporal patch timestamps are rounded pair averages.'
            if info['padded_last_frame']:prompt['user_text']+=' Final frame repeated once solely for temporal patch padding.'
        return {'example_id':e['example_id'],'family':e['family'],'prompt':prompt,'target':e['target'],'pixels':pixels,'media':info,'sft_ready':e['eligibility']['sft_ready']}

def assistant_labels(prompt_ids,answer_ids,termination_id):
    import torch
    require(prompt_ids.ndim==2 and prompt_ids.shape[0]==1,'batch one only')
    require(answer_ids and termination_id not in answer_ids,'empty target or embedded terminator')
    tail=torch.tensor([answer_ids+[termination_id]],dtype=prompt_ids.dtype,device=prompt_ids.device)
    ids=torch.cat([prompt_ids,tail],dim=1);labels=ids.clone();labels[:,:prompt_ids.shape[1]]=-100
    return ids,labels

class Collator:
    """Native video, explicit no-resize/no-resample. Prompt-only encoding plus assistant suffix.
    Inspect mode must be explicitly requested to process unreleased labels; never starts training.
    """
    def __init__(self,processor,max_tokens=32768,mode='train'):
        self.p=processor;self.max_tokens=max_tokens;self.mode=mode;self.last_report=None
        require(mode in ('train','inspect','inference'),'invalid collator mode')
    def __call__(self,items):
        import torch
        from transformers.video_utils import VideoMetadata
        require(len(items)==1,'physical batch size must be one');x=items[0];p=self.p;m=x['media'];k=m['kind']
        if self.mode=='train':require(x['sft_ready'],'example not released for training')
        # Render template but supply arrays directly, never invoke file-loader sampling.
        content=[{'type':k},{'type':'text','text':x['prompt']['user_text']}]
        messages=[{'role':'system','content':[{'type':'text','text':x['prompt']['system']}]},{'role':'user','content':content}]
        text=p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        require(text.count(p.video_token if k=='video' else p.image_token)==1,'wrong placeholder count')
        kwargs={'text':[text],'return_tensors':'pt','padding':False,'truncation':False}
        if k=='video':
            metadata=VideoMetadata(total_num_frames=m['native_indices_relative'][-1]+1,fps=m['native_fps'],frames_indices=np.asarray(m['native_indices_relative']),height=m['height'],width=m['width'])
            kwargs.update(videos=[x['pixels']],videos_kwargs={'video_metadata':[metadata],'do_sample_frames':False,'do_resize':False})
        else:kwargs.update(images=[x['pixels']],images_kwargs={'do_resize':False})
        z=dict(p(**kwargs));grid=z['video_grid_thw' if k=='video' else 'image_grid_thw'];t= m['processor_frame_count']//2 if k=='video' else 1
        expected=[t,m['height']//16,m['width']//16];require(grid.tolist()==[expected],f'visual grid changed: {grid.tolist()} != {expected}')
        token_id=p.video_token_id if k=='video' else p.image_token_id;count=int((z['input_ids']==token_id).sum());require(count==math.prod(expected)//4,'visual placeholder mismatch')
        if k=='video':
            native=p.tokenizer.decode(z['input_ids'][0].tolist(),skip_special_tokens=False)
            actual=re.findall(r'<([0-9.]+) seconds>',native);ii=m['native_indices_relative'];expected_ts=[f'{(ii[i]+ii[i+1])/(2*m["native_fps"]):.1f}' for i in range(0,len(ii),2)]
            require(actual==expected_ts,'native timestamp tokens differ')
        prefix=z['input_ids'];n=prefix.shape[1];supervised=0
        if self.mode!='inference':
            answer=json.dumps(x['target'],ensure_ascii=False,separators=(',',':'),allow_nan=False)
            full=p.apply_chat_template(messages+[{'role':'assistant','content':[{'type':'text','text':answer}]}],tokenize=False,add_generation_prompt=False)
            require(full.startswith(text+answer),'chat template assistant boundary differs')
            suffix=full[len(text)+len(answer):];require(suffix.strip()=='<|im_end|>','unexpected assistant terminator')
            eos=p.tokenizer.convert_tokens_to_ids('<|im_end|>');a=p.tokenizer.encode(answer,add_special_tokens=False)
            require(p.tokenizer.decode(a,skip_special_tokens=False,clean_up_tokenization_spaces=False)==answer,'target token round-trip failed')
            special=set(p.tokenizer.all_special_ids);require(not special.intersection(a),'target contains special tokens')
            z['input_ids'],z['labels']=assistant_labels(prefix,a,eos);supervised=len(a)+1
            z['attention_mask']=torch.ones_like(z['input_ids'])
        require(z['input_ids'].shape[1]<=self.max_tokens,'sequence exceeds configured limit; no truncation performed')
        require(set(z)<= {'input_ids','attention_mask','labels','pixel_values','pixel_values_videos','image_grid_thw','video_grid_thw'},f'unexpected processor keys {set(z)}')
        self.last_report={'example_id':x['example_id'],'family':x['family'],'input_tokens':n,'visual_tokens':count,'supervised_tokens':supervised,'total_tokens':z['input_ids'].shape[1],'grid_thw':grid.tolist(),'media':m}
        return z
