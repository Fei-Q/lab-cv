"""Native model-specific inference. Imported only in the model's own environment."""
import os,time,math
from common import *
def duration(r):return float(r.get('duration_s') or (r.get('video_end',0)-r.get('video_start',0)))
def media(r,d):return d if d is not None else r
class Qwen:
    def __init__(self,root,name,attention):
        import torch
        from transformers import AutoProcessor
        spec=CFG["models"][name];self.qwen3=spec["backend"]=="qwen3"
        if self.qwen3:
            from transformers import Qwen3VLForConditionalGeneration as Model
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        from peft import PeftModel
        os.environ['FORCE_QWENVL_VIDEO_READER']='decord'
        from qwen_vl_utils import process_vision_info
        self.torch=torch;self.vision=process_vision_info
        p=paths(root)[2]
        self.processor=AutoProcessor.from_pretrained(p/spec['base'],local_files_only=True,trust_remote_code=True)
        self.processor.tokenizer.padding_side='left'
        self.model=Model.from_pretrained(p/spec['base'],torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation=attention,local_files_only=True,trust_remote_code=True)
        if 'adapter' in spec:
            adapter=spec['adapter'];ap=verify_local_adapter(root,adapter) if CFG['assets'][adapter].get('local') else p/adapter
            self.model=PeftModel.from_pretrained(self.model,ap,is_trainable=False)
        self.model.eval()
    def generate(self,batch):
        t,cond,*_=batch[0];cfg=CFG['qwen']['pmd' if t=='pmd' else 'monitoring'];torch=self.torch
        msgs=[]
        for _,_,r,d in batch:
            v=media(r,d);c=[]
            if cond!='text':
                video={'type':'video','video':v['_video_abs'],**{k:x for k,x in cfg.items() if k!='max_new_tokens'}}
                if t!='pmd':video.update(video_start=float(v['video_start']),video_end=float(v['video_end']))
                c.append(video)
            c.append({'type':'text','text':r['prompt']});msgs.append([{'role':'user','content':c}])
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        texts=[self.processor.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in msgs]
        if cond=='text':im,vid,kw=None,None,{}
        elif self.qwen3:
            im,vitems,kw=self.vision(msgs,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
            vid,metadata=map(list,zip(*vitems));kw['video_metadata']=metadata;kw['do_resize']=False
        else:im,vid,kw=self.vision(msgs,return_video_kwargs=True)
        inputs=self.processor(text=texts,images=im,videos=vid,padding=True,return_tensors='pt',**kw).to('cuda:0')
        torch.cuda.synchronize();prepared=time.perf_counter()
        with torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=cfg['max_new_tokens'],do_sample=False,temperature=None,top_p=None)
        torch.cuda.synchronize();end=time.perf_counter()
        seq=generated[:,inputs['input_ids'].shape[1]:]
        raw=self.processor.batch_decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        lens=inputs['attention_mask'].sum(dim=1).tolist();grids=inputs.get('video_grid_thw')
        eos=self.model.generation_config.eos_token_id
        if isinstance(eos,int):eos=[eos]
        eos=set(eos or [])
        out=[]
        for i,s in enumerate(raw):
            ids=seq[i].tolist();n=next((j+1 for j,x in enumerate(ids) if x in eos),len(ids))
            out.append(dict(raw_response=s.strip(),input_tokens=lens[i],output_tokens=n,generation_cap_hit=n==cfg['max_new_tokens'] and (not ids or ids[-1] not in eos),video_grid_thw=grids[i].tolist() if grids is not None else None,seconds=(end-start)/len(batch),batch_seconds=end-start,preprocess_seconds=prepared-start,generation_seconds=end-prepared,batch_size=len(batch),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        return out
class Cambrian:
    def __init__(self,root,name,attention):
        import torch
        from cambrian.model.builder import load_pretrained_model
        from cambrian.constants import IMAGE_TOKEN_INDEX
        from cambrian.conversation import conv_templates
        from cambrian.mm_utils import tokenizer_image_token,expand2square
        self.torch=torch;self.idx=IMAGE_TOKEN_INDEX;self.conv=conv_templates;self.tokenize=tokenizer_image_token;self.square=expand2square
        self.tokenizer,self.model,self.processors,_=load_pretrained_model(str(paths(root)[2]/'cambrian7'),None,'Cambrian-S-7B-LFP',device_map='cuda:0')
        self.model.eval();self.model.config.miv_token_len=64;self.model.config.si_token_len=729;self.model.config.video_fps=1;self.model.config.video_max_frames=128;self.model.config.video_force_sample=False;self.model.config.image_aspect_ratio='anyres';self.model.config.anyres_max_subimages=9
    def generate(self,batch):
        import numpy as np
        from PIL import Image
        from decord import VideoReader,cpu
        torch=self.torch;t,cond,r,d=batch[0];v=media(r,d);cfg=CFG['cambrian']
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        tensors=None;sizes=None;inds=[];times=[]
        if cond!='text':
            vr=VideoReader(v['_video_abs'],ctx=cpu(0),num_threads=2);fps=vr.get_avg_fps()
            st=0 if t=='pmd' else float(v['video_start']);en=len(vr)/fps if t=='pmd' else float(v['video_end'])
            if t=='pmd':lo,hi=0,len(vr)
            else:
                ts=np.asarray(vr.get_frame_timestamp(range(len(vr))))[:,0];lo=int(np.searchsorted(ts,st));hi=int(np.searchsorted(ts,en))
            if hi<=lo:raise ValueError('No frames in annotated window')
            inds=list(range(lo,hi,max(1,round(fps/cfg['fps']))))
            if len(inds)>cfg['max_frames']:inds=np.linspace(lo,hi-1,cfg['max_frames'],dtype=int).tolist()
            frames=vr.get_batch(inds).asnumpy();times=np.asarray(vr.get_frame_timestamp(inds))[:,0].tolist()
            ims=[Image.fromarray(x) for x in frames];w,h=ims[0].size;sizes=[(w,h,len(ims))]
            tensors=[]
            for p in self.processors:
                imgs=[self.square(i,tuple(int(x*255) for x in p.image_mean)) for i in ims]
                tensors.append(p.preprocess(imgs,return_tensors='pt')['pixel_values'].unsqueeze(0).half().cuda())
        conv=self.conv[cfg['conv_template']].copy();conv.append_message(conv.roles[0],('<image>\n' if cond!='text' else '')+r['prompt']);conv.append_message(conv.roles[1],None)
        ids=self.tokenize(conv.get_prompt(),self.tokenizer,self.idx,return_tensors='pt').unsqueeze(0).cuda()
        cap=cfg['pmd_max_new_tokens' if t=='pmd' else 'monitoring_max_new_tokens']
        torch.cuda.synchronize();prepared=time.perf_counter()
        with torch.inference_mode():
            out=self.model.generate(inputs=ids,images=tensors,image_sizes=sizes,do_sample=False,temperature=0,top_p=None,num_beams=1,max_new_tokens=cap,use_cache=True)
        torch.cuda.synchronize();end=time.perf_counter()
        raw=self.tokenizer.batch_decode(out,skip_special_tokens=True)[0].strip()
        return [dict(raw_response=raw,input_tokens=ids.shape[1],output_tokens=out.shape[1],generation_cap_hit=out.shape[1]>=cap,frame_indices=inds,frame_timestamps_s=times,seconds=end-start,batch_seconds=end-start,batch_size=1,preprocess_seconds=prepared-start,generation_seconds=end-prepared,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)]
def load(root,name,attention):
    return Qwen(root,name,attention) if CFG['models'][name]['backend'] in ('qwen','qwen3') else Cambrian(root,name,attention)
