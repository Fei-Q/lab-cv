"""Inference-only adapter around the original, hash-pinned correction trainer.
No training, optimizer state, or reference target is used during generation.
"""
from pathlib import Path
import hashlib, sys, json, tempfile, time, importlib, copy
from .replay import read
from .config import adapter_dir

MANIFEST=Path(__file__).with_name('training_manifest.json')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def check(path,expected):
    if not Path(path).is_file():raise FileNotFoundError(str(path))
    if sha(path)!=expected:raise ValueError(f'Hash mismatch: {path}')

def one(path,key,val):
    hits=[]
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                x=json.loads(line)
                if x[key]==val:hits.append(x)
    if len(hits)!=1:raise ValueError(f'Expected one {key}={val} in {path}')
    return hits[0]

def trainer_modules(trainer):
    root=Path(trainer).expanduser().resolve();m=read(MANIFEST)
    for n in ('modeling.py','native_train.py','visual_media.py','a3_media.py','execution_data.py','supervision.py','evaluate.py','correction_eval.py','core.py','build_evidence.py','sample_frames.py','prompts.py','prepare_corrections.py'):
        check(root/n,m['code_hashes'][n])
    # Reject name collisions instead of accidentally importing another repo's modules.
    sys.path.insert(0,str(root))
    for name in ('modeling','native_train','visual_media','correction_eval','evaluate','prepare_corrections','build_evidence','core'):
        mod=importlib.import_module(name)
        if not Path(mod.__file__).resolve().is_relative_to(root):raise RuntimeError(f'Wrong module: {name}; restart kernel')
    return root,m

class ExactFrames:
    def __init__(self,source,info):self.source=source;self.info=info
    def load(self,vid,plan):
        from visual_media import decode
        import numpy as np
        indices=[x['source'] for x in plan['frames']]
        with tempfile.TemporaryDirectory(prefix='labcv_rgb_') as tmp:
            folder=Path(tmp);receipt=decode(self.source,self.info,indices,plan['width'],plan['height'],folder,sha(self.source));lookup={k:i for i,k in enumerate(receipt['indices'])};rgb=np.memmap(folder/'frames.rgb',dtype=np.uint8,mode='r',shape=(len(lookup),plan['height'],plan['width'],3));out=np.asarray(rgb[[lookup[i] for i in indices]]).copy();del rgb
        return out

def adapter_identity(checkpoint, checkpoint_name):
    folder=adapter_dir(Path(checkpoint).expanduser().resolve())
    pin=read(Path(__file__).resolve().parents[2]/'src/training/finetune_manifest.json')
    names=('adapter_config.json','adapter_model.safetensors')
    hashes={n:sha(folder/n) for n in names}
    if checkpoint_name in ('E3','E5'):
        if hashes!=pin['adapters'][checkpoint_name]:raise ValueError(f'{checkpoint_name} adapter hash mismatch')
    elif checkpoint_name=='custom':
        cfg=read(folder/'adapter_config.json'); c=pin['config']
        if any(cfg.get(k)!=c[v] for k,v in [('r','rank'),('lora_alpha','alpha'),('lora_dropout','lora_dropout')]):raise ValueError('Custom adapter architecture differs from original LoRA configuration')
    else:raise ValueError('Unknown checkpoint')
    return folder,hashes


def run_vlm(*,assets,meta,inputs,source,trainer,checkpoint,checkpoint_name=None,local_only=True,fresh_evidence=None):
    """Fresh generation from E3, E5 or a compatible custom adapter. Exact mode requires original finalized input files.
    Fresh specialist evidence is a different experiment; never claimed as exact replay.
    """
    root,m=trainer_modules(trainer);data=root/'data';cp=Path(checkpoint).expanduser().resolve();source=Path(source).expanduser().resolve()
    for n in ('data/valid/prompts.jsonl','data/valid/video_plans.jsonl','data/edit_manifests.jsonl','data/recording_inventory.json'):
        check(root/n,m['data_hashes'][n])
    checkpoint_name=checkpoint_name or ('E3' if meta.get('epoch')==3 else 'E5')
    adapter,hashes=adapter_identity(cp,checkpoint_name)
    step={'E3':396,'E5':644,'custom':None}[checkpoint_name]
    case=meta['case_id'];vid=meta['recording'];p=one(data/'valid/video_plans.jsonl','example_id',case);edit=one(data/'edit_manifests.jsonl','media_id',p['media_id']);inv=read(data/'recording_inventory.json')[vid]
    from native_train import plans_for,encode
    from modeling import load_model,to_cuda,seed_all
    from visual_media import probe
    from prepare_corrections import prompt as make_prompt
    from correction_eval import parse
    from evaluate import baseline
    import torch
    if p['video_id']!=vid or edit['kind']!='original' or p['clips']:raise ValueError('Only unedited overview windows are supported')
    plans=plans_for(p,edit,inv)
    if plans[0]['interval']!=meta['interval_seconds']:raise ValueError('Window mismatch')
    prompt=one(data/'valid/prompts.jsonl','example_id',case)
    # Check the exact archived prompt can be reconstructed from supplied Phase IV input.
    if any(prompt[k]!=make_prompt(inputs)[k] for k in ('system','user_text')):raise ValueError('Prepared inputs do not reproduce finalized prompt')
    x=copy.deepcopy(inputs)
    if fresh_evidence is not None:
        if meta['condition']!='original':raise ValueError('Fresh specialists mode requires original condition. Use exact VLM mode for the controlled corruption.')
        x.update(fresh_evidence);prompt=make_prompt(x)
    info=probe(source)
    if info['native_frames']!=inv['native_frames']:raise ValueError('Source recording frame count differs')
    # Inventory may contain an explicit source file digest. Do not imply it does if absent.
    source_digest=sha(source)
    for key in ('video_sha256','source_sha256'):
        if inv.get(key) and source_digest!=inv[key]:raise ValueError('Source video hash mismatch')
    seed_all(42 if checkpoint_name=='E3' else 46);model,proc,audit=load_model(m['revision'],m['config']['attention'],local_only,False,str(adapter),m['config'])
    if audit['trainable_parameters']!=0:raise ValueError('Adapter must be frozen')
    cap=1408;torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    with torch.inference_mode():
        batch,stats=encode(proc,prompt,plans,ExactFrames(source,info),vid,None,65536,cap)
        n=batch['input_ids'].shape[1]
        if fresh_evidence is None:
            cached=read(Path(assets)/'examples'/case/'evaluation_only'/('e3_case.json' if meta.get('epoch')==3 else 'e5_case.json'))
            if n!=cached['input_tokens'] or stats['visual_tokens']!=cached['visual_tokens']:raise ValueError('Archived input/visual token count mismatch')
        batch=to_cuda(batch);torch.cuda.synchronize();prep=time.monotonic()-t;t=time.monotonic();eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
        y=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=cap,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id);torch.cuda.synchronize();elapsed=time.monotonic()-t
        tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=cap else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    steps,corr,sv,cv,full=parse(raw,meta['interval_seconds']);peak=torch.cuda.max_memory_allocated();del model,batch,y;torch.cuda.empty_cache()
    pred=dict(example_id=case,checkpoint_step=step,checkpoint_name=checkpoint_name,interval=meta['interval_seconds'],raw_response=raw,generated_token_ids=tail,termination=term,generated_tokens=len(tail),input_tokens=n,visual_tokens=stats['visual_tokens'],generation_s=elapsed,prepare_s=prep,peak_allocated_bytes=peak,prediction=steps,predicted_corrections=corr,step_schema_valid=sv,correction_schema_valid=cv,schema_valid=full,source_sha256=source_digest,adapter_sha256=hashes['adapter_model.safetensors'],adapter_hashes=hashes,environment=audit['environment'],input_mode='verified finalized prompt' if fresh_evidence is None else 'fresh specialist evidence from precomputed features')
    return {'prediction':baseline({'input':x})},pred,x

def build_fresh_evidence(trainer,inputs,ms_json,af_json):
    """Original evidence builder; reference annotations are not consulted."""
    root,_=trainer_modules(trainer)
    from build_evidence import normalize_af,normalize_ms
    from core import evidence
    vocab=read(root/'reference/finebio_vocabulary_v1.json');crosswalk=vocab['crosswalk']
    components=crosswalk['fused_components_by_id']
    if len(components)!=244 or {x['id'] for x in components}!=set(range(244)):raise ValueError('Unexpected operation crosswalk')
    components={x['label']:x for x in components}
    if len(components)!=244:raise ValueError('Duplicate operation labels')
    ms=normalize_ms(read(ms_json),inputs['video_id']);af=normalize_af(read(af_json),components);s,e=inputs['interval'];out,_=evidence(ms,af,s,e,cap=96);return out
