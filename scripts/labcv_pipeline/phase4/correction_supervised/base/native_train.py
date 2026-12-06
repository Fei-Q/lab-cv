"""Exact Qwen3-VL native-video training encoding, with direct-loss masks."""
import hashlib, math, re
from execution_data import require,compact
from visual_media import FPS,frame_plan
from supervision import mask_overlapping_offsets
from a3_media import token_plan


def plans_for(p,edit,inventory):
    require(edit['video_id']==p['video_id'],'Media identity mismatch')
    out=[]
    for v in [p['overview']]+p['clips']:
        f=frame_plan(dict(edit,window=v['interval']),v['fps'])
        require(len(f)==v['frame_count'] and math.ceil(len(f)/2)*432==v['visual_tokens'],'Frame/token count mismatch')
        require((v['width'],v['height'])==(768,576),'Unexpected video size')
        require(hashlib.sha256(compact(f).encode()).hexdigest()==v['frame_plan_sha256'],'Frame plan hash mismatch')
        require(all(0<=x['source']<inventory['native_frames'] for x in f),'Source frame out of bounds')
        out.append(dict(v,frames=f,timeline_frames=edit['timeline'][-1]['output_end_frame']))
    return out


def messages(prompt,plans,answer=None):
    content=[{'type':'text','text':prompt['user_text']}]
    for k,p in enumerate(plans):
        a,b=p['interval'];label='Full overview' if k==0 else f'Detailed clip {k}'
        content.extend([{'type':'text','text':f'\n{label}: recording-relative interval [{a:.6f}, {b:.6f}) seconds; nominal {p["fps"]} FPS. Embedded timestamps are recording-relative pair centers.'},{'type':'video'}])
    m=[{'role':'system','content':[{'type':'text','text':prompt['system']}]},{'role':'user','content':content}]
    if answer is not None:m.append({'role':'assistant','content':[{'type':'text','text':answer}]})
    return m


def render(proc,prompt,plans,answer=None):
    return proc.apply_chat_template(messages(prompt,plans,answer),tokenize=False,add_generation_prompt=answer is None)


def expand(proc,text,plans):
    """Reproduce 4.57.3 timestamp expansion; actual processor IDs must match."""
    slot=proc.vision_start_token+proc.video_token+proc.vision_end_token
    pieces=text.split(slot);require(len(pieces)==len(plans)+1,'Incorrect video placeholder count')
    parts=[pieces[0]]
    for k,p in enumerate(plans):
        times=proc._calculate_timestamps([x['output'] for x in p['frames']],float(FPS),2)
        n=(p['width']//32)*(p['height']//32)
        parts.extend(f'<{t:.1f} seconds>'+proc.vision_start_token+proc.video_token*n+proc.vision_end_token for t in times)
        parts.append(pieces[k+1])
    return ''.join(parts)


def label_mask(ids,offsets,answer_start,supervision,eos_id):
    answer=supervision['answer_text'];end=answer_start+len(answer)
    suppressed=mask_overlapping_offsets(offsets,answer_start,supervision['masked_char_spans'])
    labels=[-100]*len(ids);eos=[];step_n=0;entry_n=[0]*len(supervision['correction_entry_spans']);sa,sb=supervision['steps_span']
    for k,(a,b) in enumerate(offsets):
        if a>=answer_start and b<=end and b>a and not suppressed[k]:
            labels[k]=ids[k]
            if b>answer_start+sa and a<answer_start+sb:step_n+=1
            for j,(s,t) in enumerate(supervision['correction_entry_spans']):
                if b>answer_start+s and a<answer_start+t:entry_n[j]+=1
        elif ids[k]==eos_id and a>=end and b>a:eos.append(k)
    require(len(eos)==1,'Assistant EOS offset missing or ambiguous');labels[eos[0]]=eos_id
    require(step_n>0 and labels[0]==-100,'Missing step supervision')
    for j,(s,t) in enumerate(supervision['correction_entry_spans']):
        masked=any(a<=s and b>=t for a,b in supervision['masked_char_spans'])
        require((entry_n[j]==0) if masked else (entry_n[j]>0),'Correction token coverage differs from mask')
    require(all(not suppressed[i] or labels[i]==-100 for i in range(len(ids))),'Masked token supervised')
    return labels,dict(supervised_tokens=sum(x!=-100 for x in labels),step_tokens=step_n,correction_tokens=entry_n,masked_tokens=sum(suppressed),eos_index=eos[0])


def text_encoding(proc,prompt,plans,supervision=None):
    prefix=render(proc,prompt,plans);meta=token_plan(proc,prefix,plans)
    expanded_prefix=expand(proc,prefix,plans)
    if supervision is None:
        ids=proc.tokenizer(expanded_prefix,add_special_tokens=False)['input_ids']
        require(len(ids)==meta['input_tokens'],'Exact prefix token count mismatch')
        return prefix,ids,None,meta
    answer=supervision['answer_text'];full=render(proc,prompt,plans,answer)
    require(full.startswith(prefix+answer),'Assistant content/template changed')
    expanded=expand(proc,full,plans);require(expanded.startswith(expanded_prefix+answer),'Expanded assistant prefix mismatch')
    tok=proc.tokenizer(expanded,add_special_tokens=False,return_offsets_mapping=True)
    ids=tok['input_ids'];offsets=tok['offset_mapping'];eos_id=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    labels,stats=label_mask(ids,offsets,len(expanded_prefix),supervision,eos_id)
    # Independent compact expansion count verifies full length, including suffix.
    full_meta=token_plan(proc,full,plans);require(len(ids)==full_meta['input_tokens'],'Exact full token count mismatch')
    require(sum(i==proc.video_token_id for i in ids)==meta['visual_tokens'],'Visual token count mismatch')
    # EOS inclusive, exclude template trailing newline from generation cap.
    meta.update(stats,total_tokens=len(ids),target_tokens_with_eos=stats['eos_index']+1-meta['input_tokens'])
    require(meta['target_tokens_with_eos']>0,'Invalid target length')
    return full,ids,labels,meta


def encode(proc,prompt,plans,cache,vid,supervision=None,limit=65536,cap=0):
    import torch
    text,ids,labels,meta=text_encoding(proc,prompt,plans,supervision)
    require(len(ids)+(cap if supervision is None else 0)<=limit,'Context exceeded; no truncation')
    arrays=[];metadata=[]
    for p in plans:
        rgb=cache.load(vid,p);arrays.append(torch.from_numpy(rgb).permute(0,3,1,2).contiguous())
        metadata.append(dict(total_num_frames=p['timeline_frames'],fps=float(FPS),frames_indices=[x['output'] for x in p['frames']],width=p['width'],height=p['height'],duration=p['timeline_frames']/float(FPS),video_backend='exact_ffmpeg_cfr'))
    z=dict(proc(text=[text],videos=arrays,videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':metadata},text_kwargs={'add_special_tokens':False},return_tensors='pt',padding=False,truncation=False))
    require(set(z)=={'input_ids','attention_mask','pixel_values_videos','video_grid_thw'},f'Unexpected processor keys: {set(z)}')
    require(z['video_grid_thw'].tolist()==meta['video_grid_thw'],'Processor changed video grids')
    require(z['input_ids'][0].tolist()==ids,'Processor/tokenizer IDs differ; cannot safely map masks')
    if labels is not None:z['labels']=torch.tensor([labels],dtype=torch.long)
    return z,meta
