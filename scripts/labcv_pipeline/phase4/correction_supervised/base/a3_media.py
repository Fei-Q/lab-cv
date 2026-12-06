"""Multiple native-video inputs using the pinned Qwen3-VL 4.57.3 API."""
import json, math, re
from execution_data import require
from visual_media import FPS, load_rgb

INSTRUCTION=("The first video is the full overview. Subsequent videos are detailed views of intervals in the SAME recording, not additional operations. "
 "Inspect the detailed clips carefully to verify actual actions, objects and temporal boundaries. "
 "Reconcile all visual observations with the fallible specialist hypotheses. Do not assume a highlighted interval contains an error. "
 "Return one complete execution log for the requested window, in recording-relative seconds. Do not count duplicated views as repeated actions.")
REVISION=("A previous model-generated draft follows. It is fallible, not ground truth. Revise it using the overview and new detailed clips. "
 "Retain previous occurrences and details outside the newly inspected intervals unless the supplied evidence supports changing them. "
 "Return the complete updated log, not a patch or list of changes.\nPrevious draft:\n")

def prompt(proc,row,plans,draft=None):
    before,raw=row['prompt']['user_text'].split('\nEvidence:\n',1)
    payload=json.loads(raw);payload.pop('frames')
    user=before+'\nEvidence:\n'+json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'+INSTRUCTION
    if draft is not None:
        # Draft is a prior generated JSON only. No evaluator metadata or special-token injection.
        require(not any(t in draft for t in (proc.video_token,proc.image_token,proc.vision_start_token,proc.vision_end_token,'<|im_start|>','<|im_end|>')),'Unexpected special token in draft')
        user+='\n'+REVISION+draft
    content=[{'type':'text','text':user}]
    for k,p in enumerate(plans):
        a,b=p['interval'];label='Full overview' if k==0 else f'Detailed clip {k}'
        content.extend([{'type':'text','text':f'\n{label}: recording-relative interval [{a:.6f}, {b:.6f}) seconds; nominal {p["fps"]} FPS. Embedded timestamps are recording-relative pair centers.'},{'type':'video'}])
    return proc.apply_chat_template([{'role':'system','content':[{'type':'text','text':row['prompt']['system']}]},{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)

def token_plan(proc,text,plans):
    a=proc.vision_start_token+proc.video_token+proc.vision_end_token
    pieces=text.split(a);require(len(pieces)==len(plans)+1,'Incorrect video placeholder count')
    short=pieces[0];visual=0;groups=0;times=[];grids=[]
    for k,p in enumerate(plans):
        indices=[x['output'] for x in p['frames']];ts=proc._calculate_timestamps(indices.copy(),float(FPS),2)
        require(len(ts)==math.ceil(len(indices)/2),'Timestamp group count mismatch')
        ts=[f'<{t:.1f} seconds>' for t in ts];times+=ts;n=(p['width']//32)*(p['height']//32);groups+=len(ts);visual+=len(ts)*n
        grids.append([len(ts),p['height']//16,p['width']//16]);short+=''.join(t+a for t in ts)+pieces[k+1]
    ids=proc.tokenizer(short,add_special_tokens=False)['input_ids'];require(ids.count(proc.video_token_id)==groups,'Unexpected video tokenization')
    return dict(input_tokens=len(ids)+visual-groups,visual_tokens=visual,video_grid_thw=grids,pair_timestamps=times,frames=sum(len(p['frames']) for p in plans),frames_per_video=[len(p['frames']) for p in plans])

def encode(proc,row,plans,cache,vid,cap,limit,draft=None):
    import torch
    text=prompt(proc,row,plans,draft);meta=token_plan(proc,text,plans);require(meta['input_tokens']+cap<=limit,'Exact context ceiling exceeded; no truncation')
    arrays=[];metadata=[]
    for p in plans:
        rgb=load_rgb(cache,vid,p);arrays.append(torch.from_numpy(rgb).permute(0,3,1,2).contiguous())
        metadata.append(dict(total_num_frames=p['timeline_frames'],fps=float(FPS),frames_indices=[x['output'] for x in p['frames']],width=p['width'],height=p['height'],duration=p['timeline_frames']/float(FPS),video_backend='exact_ffmpeg_cfr'))
    z=dict(proc(text=[text],videos=arrays,videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':metadata},text_kwargs={'add_special_tokens':False},return_tensors='pt',padding=False,truncation=False))
    require(set(z)=={'input_ids','attention_mask','pixel_values_videos','video_grid_thw'},f'Unexpected processor keys: {set(z)}')
    require(z['video_grid_thw'].tolist()==meta['video_grid_thw'],'Processor changed frame counts or resolution')
    require(z['input_ids'].shape[1]==meta['input_tokens'] and int((z['input_ids']==proc.video_token_id).sum())==meta['visual_tokens'],'Processor token count mismatch')
    ids=z['input_ids'][0];decoded=proc.tokenizer.decode(ids[ids!=proc.video_token_id].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    require(re.findall(r'<\d+\.\d seconds>',decoded)==meta['pair_timestamps'],'Processor changed absolute timestamps or video order')
    return z,meta
