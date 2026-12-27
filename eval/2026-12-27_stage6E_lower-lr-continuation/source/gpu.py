"""Qwen3-VL native video; assistant-only loss, visual + decoder LoRA, no specialist input."""
import argparse, collections, importlib.metadata as md, random, shutil,time
from common import *
from prepare import vf
from focus import validate_answer
DECODER=re.compile(r'^model\.language_model\.layers\.\d+\.(?:self_attn|mlp)\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$')
VISUAL=re.compile(r'^model\.visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.(?:linear_fc1|linear_fc2))$')
def env():
    import torch
    versions={k:md.version(k) for k in CFG['versions']}
    need(versions==CFG['versions'],f'Pinned versions required: {versions}')
    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA GPU required')
    return dict(versions=versions,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),vram_gib=torch.cuda.get_device_properties(0).total_memory/2**30)
def seed(n):
    import torch,numpy as np
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def load(mode,base,adapter=None):
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from peft import LoraConfig,get_peft_model,PeftModel
    info=env();need(Path(base).is_dir(),'Local model missing: '+str(base))
    proc=AutoProcessor.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    model=Qwen3VLForConditionalGeneration.from_pretrained(base,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation=CFG['attention'])
    if mode=='train':
        d=[n for n,m in model.named_modules() if DECODER.fullmatch(n) and isinstance(m,torch.nn.Linear)]
        v=[n for n,m in model.named_modules() if VISUAL.fullmatch(n) and isinstance(m,torch.nn.Linear)]
        need(len(d)==36*7 and len(v)>0,f'Unexpected target modules: decoder={len(d)} vision={len(v)}')
        # Ensure each vision block has both attention projections and both MLP projections.
        depth=model.config.vision_config.depth
        need(len(v)==depth*4,f'Expected four visual linear modules per block: {len(v)} vs {depth*4}')
        for param in model.parameters():param.requires_grad_(False)
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=True,autocast_adapter_dtype=True)
        else:model=get_peft_model(model,LoraConfig(r=CFG['rank'],lora_alpha=CFG['alpha'],lora_dropout=CFG['dropout'],target_modules=d+v,bias='none',task_type='CAUSAL_LM'),autocast_adapter_dtype=True)
        pp=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        need(len(pp)==2*(len(d)+len(v)) and all(('lora_A.' in n or 'lora_B.' in n) and p.dtype==torch.float32 for n,p in pp),'Unexpected trainable parameters')
        need(all(('model.visual.blocks.' in n) != ('model.language_model.layers.' in n) for n,p in pp),'Unexpected trainable group')
        info.update(decoder_targets=d,visual_targets=v,trainable_names=[n for n,p in pp],trainable_parameters=sum(p.numel() for n,p in pp));model.train()
    else:
        if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
        model.eval()
    return model,proc,info
def media(x):
    import torch,numpy as np
    m=x['media'];verify_stat({k:m[k] for k in ('path','mtime_ns','size')})
    filt,w,h=vf(m,CFG['fps'],CFG['long_edge'])
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-threads','2','-ss',str(x['window'][0]),'-i',m['path'],'-t',str(x['duration']),'-an','-vf',filt,'-pix_fmt','rgb24','-f','rawvideo','-threads','1','pipe:1'])
    need(len(raw)%(w*h*3)==0,'Incomplete decoded frame')
    arr=np.frombuffer(raw,dtype=np.uint8).reshape(-1,h,w,3).copy();n=len(arr)
    need(n>=2 and abs(n/CFG['fps']-x['duration'])<=.5,f'Decode duration mismatch: {x["id"]} {n}')
    t=torch.from_numpy(arr).permute(0,3,1,2).contiguous()
    meta=dict(total_num_frames=n,fps=float(CFG['fps']),frames_indices=list(range(n)),width=w,height=h,duration=x['duration'],video_backend='ffmpeg_clip_cfr')
    return t,meta
def encode(proc,x,training=False,condition='video'):
    import torch
    c=[{'type':'text','text':x.get('focus',{}).get('prompt',PROMPT)+f' Video window duration: {x["duration"]:.3f} seconds.'}]
    if condition in ('video','static'):c.append({'type':'video'})
    msgs=[{'role':'user','content':c}]
    prefix=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    answer=compact(x.get('focus',{}).get('answer',x['target'])) if training else None
    text=proc.apply_chat_template(msgs+[{'role':'assistant','content':[{'type':'text','text':answer}]}],tokenize=False,add_generation_prompt=False) if training else prefix
    if training:need(text.startswith(prefix+answer),'Assistant template mismatch')
    if condition in ('video','static'):
        video,meta=media(x)
        if condition=='static':video=video[len(video)//2:len(video)//2+1].repeat(len(video),1,1,1)
        # Same native processor and clip-relative timestamps as prior native pipeline; no resizing by processor.
        result=dict(proc(text=[text],videos=[video],videos_kwargs={'do_resize':False,'do_sample_frames':False,'video_metadata':[meta]},text_kwargs={'add_special_tokens':False},return_tensors='pt',padding=False,truncation=False))
    else:result=dict(proc(text=[text],text_kwargs={'add_special_tokens':False},return_tensors='pt',padding=False,truncation=False))
    if training:
        # Reproduce the processor's timestamp/video-token expansion, then assert exact token equality.
        slot=proc.vision_start_token+proc.video_token+proc.vision_end_token
        need(prefix.count(slot)==1 and text.count(slot)==1,'Video placeholder count')
        grid=result['video_grid_thw'][0].tolist();merge=proc.video_processor.merge_size
        tokens=grid[1]*grid[2]//(merge*merge)
        times=proc._calculate_timestamps(meta['frames_indices'],meta['fps'],merge)
        need(len(times)==grid[0],'Timestamp/grid mismatch')
        expanded=''.join(f'<{t:.1f} seconds>'+proc.vision_start_token+proc.video_token*tokens+proc.vision_end_token for t in times)
        ep=prefix.replace(slot,expanded);et=text.replace(slot,expanded)
        need(et.startswith(ep+answer),'Expanded prefix mismatch')
        tk=proc.tokenizer(et,add_special_tokens=False,return_offsets_mapping=True);ids=tk['input_ids']
        need(ids==result['input_ids'][0].tolist(),'Processor/tokenizer mismatch: refusing unsafe mask')
        a,b=len(ep),len(ep)+len(answer);labels=[-100]*len(ids);covered=set();eosid=proc.tokenizer.convert_tokens_to_ids('<|im_end|>');ends=[]
        for i,(lo,hi) in enumerate(tk['offset_mapping']):
            if max(lo,a)<min(hi,b) and not et[lo:min(hi,a)].strip() and not et[max(lo,b):hi].strip():
                labels[i]=ids[i];covered.update(range(max(lo,a),min(hi,b)))
            elif ids[i]==eosid and lo>=b and hi>lo:ends.append(i)
        need(len(ends)==1 and any(i!=-100 for i in labels),'Missing answer or EOS')
        labels[ends[0]]=eosid
        need(labels[0]==-100 and all(i in covered or et[i].isspace() for i in range(a,b)),'Answer mask coverage mismatch')
        result['labels']=torch.tensor([labels],dtype=torch.long)
    need(result['input_ids'].shape[1]+(0 if training else CFG['max_new_tokens'])<=CFG['max_context'],'Context limit exceeded; no truncation')
    return {k:v.to('cuda:0',dtype=torch.bfloat16 if k.startswith('pixel_values') else v.dtype) for k,v in result.items()}
def loss(model,z):
    import torch
    import torch.nn.functional as F
    y=z['labels'];pos=torch.where(y[0,1:]!=-100)[0];need(len(pos)>0,'No supervised tokens')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=model(**{k:v for k,v in z.items() if k!='labels'},logits_to_keep=pos,use_cache=False)
    need(out.logits.shape[:2]==(1,len(pos)),'Selective logits mismatch')
    return F.cross_entropy(out.logits[0].float(),y[0,pos+1],reduction='sum'),len(pos)
def group_params(model):
    return [[p for n,p in model.named_parameters() if p.requires_grad and key in n] for key in ('model.language_model.layers.','model.visual.blocks.')]
def grad_check(groups):
    import torch
    out=[]
    for g in groups:
        need(g,'Empty LoRA group')
        got=[p.grad for p in g if p.grad is not None]
        need(got and all(torch.isfinite(x).all().item() for x in got),'Missing/nonfinite gradient group')
        scale=sum(float(x.detach().float().norm().item()) for x in got);need(scale>0,'Zero gradient group');out.append(scale)
    return out
def eventlog(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(compact(x)+'\n');f.flush()
def preflight(run,approval,base):
    import torch
    plan=load_plan(run,approval);seed(CFG['seed'])
    init=plan['initial_adapter']['path'];model,proc,info=load('train',base,init);groups=group_params(model)
    data=rows(run/'train.jsonl');picked=[]
    for key in ['FPV','TPV']:
        pool=[x for x in data if (x['view']=='FPV')==(key=='FPV') and 'focus' not in x]
        if pool:picked.append(max(pool,key=lambda x:(x['duration'],x['media']['width']*x['media']['height'],len(x['target']))))
    if len(picked)<2:picked.append(min(data,key=lambda x:x['duration']))
    for task in ('object','action','interaction','temporal'):
        pool=[x for x in data if x.get('focus',{}).get('task')==task]
        if pool:picked.append(max(pool,key=lambda x:(x['duration'],x['media']['width']*x['media']['height'])))
    rs=[]
    for x in picked:
        model.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        z=encode(proc,x,True);l,n=loss(model,z);need(torch.isfinite(l).item(),'Nonfinite loss');(l/n).backward();g=grad_check(groups)
        rs.append(dict(id=x['id'],tokens=z['input_ids'].shape[1],supervised_tokens=n,loss=float(l.item()/n),grad_norm_sum=g,peak_gib=torch.cuda.max_memory_reserved()/2**30,seconds=time.perf_counter()-start));print(rs[-1],flush=True);del z,l
    # Test actual optimizer allocation/update as well (discarded model; no checkpoint).
    opt=torch.optim.AdamW([{'params':groups[0],'lr':CFG['decoder_lr']},{'params':groups[1],'lr':CFG['vision_lr']}],fused=True)
    before=[next(p for p in g if p.grad is not None and p.grad.abs().sum().item()>0).detach().clone() for g in groups]
    selected=[next(p for p in g if p.grad is not None and p.grad.abs().sum().item()>0) for g in groups]
    opt.step();need(all(not torch.equal(a,b.detach()) for a,b in zip(before,selected)),'Optimizer did not update both groups')
    write(run/'preflight.json',dict(plan_sha=approval,base=str(Path(base).resolve()),info=info,cases=rs,optimizer_peak_gib=torch.cuda.max_memory_reserved()/2**30,completed=True))
    print('Preflight passed: both LoRA groups received gradients and changed after optimizer update. No trained adapter retained.')
def order(data,epoch):
    v=list(range(len(data)));random.Random(CFG['seed']+epoch).shuffle(v);return v
def train(run,approval,base,resume,max_updates):
    import torch,numpy as np
    plan=load_plan(run,approval);pf=read(run/'preflight.json');need(pf['completed'] and pf['plan_sha']==approval and pf['base']==str(Path(base).resolve()),'Matching preflight required')
    data=rows(run/'train.jsonl');n=len(data);per=math.ceil(n/CFG['grad_accum']);total=per*CFG['epochs']
    ckroot=run/'checkpoints';ckroot.mkdir(exist_ok=True);found=sorted([p for p in ckroot.glob('step-*') if (p/'state.pt').is_file() and (p/'receipt.json').is_file()],key=lambda p:int(p.name.split('-')[1]))
    need(not found or resume,'Checkpoints already exist; use --resume')
    need(not resume or found,'No checkpoint to resume')
    cp=found[-1] if resume else None;seed(CFG['seed'])
    model,proc,info=load('train',base,str(cp/'adapter') if cp else plan['initial_adapter']['path']);groups=group_params(model)
    opt=torch.optim.AdamW([{'params':groups[0],'lr':CFG['decoder_lr']},{'params':groups[1],'lr':CFG['vision_lr']}],fused=True)
    step=0
    if cp:
        state=torch.load(cp/'state.pt',map_location='cpu',weights_only=False)
        need(state['plan_sha']==approval and state['base']==str(Path(base).resolve()),'Resume fingerprint mismatch')
        opt.load_state_dict(state['optimizer']);step=state['step'];random.setstate(state['random']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])
    logpath=run/'train_log.jsonl'
    if logpath.exists():
        previous=rows(logpath)
        need(not previous or resume,'Existing log requires --resume or fresh run')
        kept={x['step']:x for x in previous if x['step']<=step}
        need(set(kept)==set(range(1,step+1)),'Missing committed training logs')
        if len(previous)!=len(kept):
            write_rows(run/f'replayed_log_{time.time_ns()}.jsonl',previous)
            write_rows(logpath,[kept[i] for i in sorted(kept)])
    write(run/'training_info.json',dict(**info,plan_sha=approval,total_updates=total,examples=n,base=str(Path(base).resolve())))
    limit=min(total,step+max_updates) if max_updates else total
    warm=max(1,math.ceil(total*CFG['warmup_fraction']))
    while step<limit:
        epoch,j=divmod(step,per);indices=order(data,epoch)[j*CFG['grad_accum']:(j+1)*CFG['grad_accum']]
        scale=min(1,(step+1)/warm)*max(.1,1-max(0,step-warm)/max(1,total-warm))
        for g,lr in zip(opt.param_groups,[CFG['decoder_lr'],CFG['vision_lr']]):g['lr']=lr*scale
        opt.zero_grad(set_to_none=True);tokens=0;sumloss=0.;example_loss_sum=0.;task_stats=collections.defaultdict(lambda:dict(examples=0,tokens=0,loss_sum=0.,example_loss_sum=0.));start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for i in indices:
            x=data[i];z=encode(proc,x,True);l,t=loss(model,z);need(torch.isfinite(l).item(),'Nonfinite loss '+x['id']);(l/t).backward();tokens+=t;lv=float(l.item());sumloss+=lv;example_loss_sum+=lv/t;ts=task_stats[x.get('focus',{}).get('task','integrated')];ts['examples']+=1;ts['tokens']+=t;ts['loss_sum']+=lv;ts['example_loss_sum']+=lv/t;del l,z
            write(run/'progress.json',dict(status='training',step=step,total=total,epoch=epoch+1,micro_example=x['id'],micro_done=indices.index(i)+1,micro_total=len(indices),updated=time.time()))
        params=[p for g in groups for p in g]
        for p in params:
            if p.grad is not None:p.grad.div_(len(indices))
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();step+=1
        log=dict(step=step,total=total,epoch=epoch+1,examples=len(indices),tokens=tokens,loss=example_loss_sum/len(indices),token_mean_loss=sumloss/tokens,grad_norm=float(norm),lr=[g['lr'] for g in opt.param_groups],seconds=time.perf_counter()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,task_stats=dict(task_stats))
        eventlog(run/'train_log.jsonl',log);print(log,flush=True)
        if step%CFG['save_every']==0 or step%per==0 or step==limit or step in {math.ceil(total*f) for f in CFG['checkpoint_fractions']}:
            dest=ckroot/f'step-{step:06d}';tmp=ckroot/f'.step-{step:06d}.tmp';need(not dest.exists(),'Checkpoint collision')
            if tmp.exists():shutil.rmtree(tmp)
            tmp.mkdir();model.save_pretrained(tmp/'adapter');torch.save(dict(plan_sha=approval,base=str(Path(base).resolve()),step=step,optimizer=opt.state_dict(),random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),tmp/'state.pt')
            write(tmp/'receipt.json',dict(step=step,plan_sha=approval));os.rename(tmp,dest)
        write(run/'progress.json',dict(status='complete' if step==total else 'paused' if step==limit else 'training',step=step,total=total,updated=time.time()))
    print('Finished at update',step,'/',total)
def evaluate(run,approval,base,which,adapter,condition,panel):
    import torch
    plan=load_plan(run,approval)
    if which=='parent':
        need(not adapter,'Parent adapter determined by branch plan');adapter=plan['initial_adapter']['path']
    if which=='e5':
        adapter=adapter or CFG['e5']
        expected={'adapter_config.json':'aca5e0959903ea23297bf5cfea965f61c8a4e302c95ba5a2b5d45839b3c06451','adapter_model.safetensors':'cce2e481409437833e6c9a1f213b78c63f3a652c87c89e2ec1a00aa7fb8e1abd'}
        for f,h in expected.items():need(sha(Path(adapter)/f)==h,'E5 checkpoint identity mismatch')
    if which=='checkpoint':
        need(adapter,'--adapter required');r=read(Path(adapter).parent/'receipt.json');need(r['plan_sha']==approval,'Stage6 checkpoint plan mismatch')
    if which=='m0':need(not adapter,'M0 must have no adapter')
    data=rows(run/('valid_focus.jsonl' if panel=='focused' else 'valid.jsonl'));folder='eval_focus' if panel=='focused' else 'eval';path=run/folder/f'{which}-{Path(adapter).parent.name if which=="checkpoint" else "base"}-{condition}.jsonl'
    fingerprint=digest(dict(plan=approval,model=which,base=str(Path(base).resolve()),adapter=str(adapter),adapter_hash=sha(Path(adapter)/'adapter_model.safetensors') if adapter else None,condition=condition,panel=panel))
    prior=rows(path) if path.exists() else [];need(all(x['fingerprint']==fingerprint for x in prior),'Evaluation fingerprint mismatch');done={x['id'] for x in prior}
    need(len(done)==len(prior) and done<={x['id'] for x in data},'Duplicate or unknown evaluation IDs')
    if len(done)==len(data):print('Already complete',path);return
    write(run/'eval_progress.json',dict(model=which,panel=panel,checkpoint=Path(adapter).parent.name if adapter else None,done=len(done),total=len(data),updated=time.time()))
    model,proc,info=load('eval',base,adapter)
    for x in data:
        if x['id'] in done:continue
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        z=encode(proc,x,False,condition);torch.cuda.synchronize();prepared=time.perf_counter()
        cap=CFG['focus_max_new_tokens'] if panel=='focused' else CFG['max_new_tokens']
        with torch.inference_mode():out=model.generate(**z,max_new_tokens=cap,do_sample=False,temperature=None,top_p=None,use_cache=True)
        torch.cuda.synchronize();end=time.perf_counter();n=z['input_ids'].shape[1];suffix=out[0,n:];raw=proc.tokenizer.decode(suffix,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        try:pred=json.loads(raw)
        except (ValueError,TypeError):pred=None
        if panel=='focused':pred,strict=validate_answer(raw,x)
        else:strict=valid_events(pred,x['duration'])
        eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
        eventlog(path,dict(id=x['id'],fingerprint=fingerprint,raw=raw,pred=pred if strict else None,strict_valid=strict,input_tokens=n,output_tokens=len(suffix),cap_hit=len(suffix)>=cap and int(suffix[-1]) not in eos,seconds=end-start,preprocess_seconds=prepared-start,generation_seconds=end-prepared,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30));print(which,condition,x['id'],strict,round(end-start,2),flush=True);done.add(x['id']);write(run/'eval_progress.json',dict(model=which,panel=panel,checkpoint=Path(adapter).parent.name if adapter else None,done=len(done),total=len(data),updated=time.time()));del z,out
    print(path)
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['preflight','train','evaluate']);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--approve-plan',required=True);p.add_argument('--base',default=CFG['base']);p.add_argument('--resume',action='store_true');p.add_argument('--max-updates',type=int);p.add_argument('--model',choices=['m0','e5','checkpoint','parent'],default='checkpoint');p.add_argument('--adapter');p.add_argument('--condition',choices=['video','text','static'],default='video');p.add_argument('--panel',choices=['integrated','focused'],default='integrated');a=p.parse_args()
    need(a.max_updates is None or a.max_updates>0,'Positive max-updates required')
    need(str(Path(a.base).resolve())==str(Path(CFG['base']).resolve()),'Stage 6E fixed backbone required')
    # One active GPU command per run, including preflight.
    import fcntl
    a.run.mkdir(parents=True,exist_ok=True)
    with (a.run/'gpu.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
        if a.command=='preflight':preflight(a.run,a.approve_plan,a.base)
        elif a.command=='train':train(a.run,a.approve_plan,a.base,a.resume,a.max_updates)
        else:evaluate(a.run,a.approve_plan,a.base,a.model,a.adapter,a.condition,a.panel)
if __name__=='__main__':main()
