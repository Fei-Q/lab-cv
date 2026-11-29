#!/usr/bin/env python3
"""Single GPU, one-example microbatches, globally token-normalized accumulation.
P0 is disposable; T0/M1 require released examples. No automatic GPU allocation.
"""
import argparse, collections, hashlib, json, math, os, random, tempfile, time
from pathlib import Path
import numpy as np
from data import Dataset, Collator, require, read_rows, digest
from modeling import load_model, seed_all, to_cuda, assistant_ce, normalize_grads
from build import dump, compact
HERE=Path(__file__).resolve().parent

def ids_from(path):
    x=json.loads(Path(path).read_text());require(isinstance(x,list) and all(isinstance(i,str) for i in x) and len(set(x))==len(x),'IDs must be unique JSON string array');return x

def check_stage(stage,ids,examples,cfg,allow_probe):
    s=cfg['stages'][stage];n=len(ids)
    require(n==s.get('examples',n) and s.get('min_examples',0)<=n<=s.get('max_examples',n),'stage example count mismatch')
    counts=collections.Counter(examples[i]['family'] for i in ids)
    require(set(counts)==set('ABCDEF'),'all six families required')
    if stage=='M1':require(counts=={'A':50,'B':75,'C':75,'D':75,'E':150,'F':75},'M1 provisional 500-example allocation differs; change config/plan explicitly')
    if stage!='P0' or not allow_probe:
        require(all(examples[i]['eligibility']['sft_ready'] and examples[i]['supervision']['status']!='review_required' for i in ids),'unreleased example')
    return dict(counts)

def order_for_epoch(ids,seed,epoch):
    z=list(ids);random.Random(f'{seed}:{epoch}').shuffle(z);return z

def chunks(xs,n):return [xs[i:i+n] for i in range(0,len(xs),n)]
def schedule(ids,cfg,stage):
    if stage=='P0':return [(0,[i],True) for i in ids]
    acc=cfg['accumulation'];result=[];ep=0;limit=cfg['stages'][stage].get('updates');epochs=cfg['stages'][stage].get('epochs')
    while (limit is None or len(result)<limit) and (epochs is None or ep<epochs):
        batches=chunks(order_for_epoch(ids,cfg['seed'],ep),acc)
        for j,b in enumerate(batches):
            if limit is not None and len(result)>=limit:break
            result.append((ep,b,j==len(batches)-1 or (limit is not None and len(result)+1==limit)))
        ep+=1
    return result

def fingerprint(a,cfg,ids):
    paths=[a.dataset/n for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')]+[a.vocab]+[HERE/n for n in ('train.py','modeling.py','data.py','render_examples.py')]
    return {'stage':a.stage,'revision':a.revision,'config':cfg,'ids':ids,'hashes':{str(p.name):digest(p.resolve()) for p in paths},'allow_unreleased_probe':a.allow_unreleased_probe}

def save_checkpoint(model,proc,opt,scheduler,out,step,manifest):
    import torch
    target=out/f'checkpoint-{step:05d}';require(not target.exists(),'checkpoint exists')
    with tempfile.TemporaryDirectory(dir=out,prefix='.checkpoint-') as td:
        p=Path(td)/'payload';p.mkdir();model.save_pretrained(p/'adapter',safe_serialization=True);proc.save_pretrained(p/'processor')
        torch.save({'step':step,'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},p/'trusted_local_state.pt')
        dump(p/'run_manifest.json',manifest);os.rename(p,target)
    return target

def restore_state(path,manifest,opt,scheduler):
    import torch
    require(json.loads((path/'run_manifest.json').read_text())==manifest,'resume manifest mismatch')
    # Trusted locally produced checkpoint only; never load a foreign pickle.
    z=torch.load(path/'trusted_local_state.pt',map_location='cpu',weights_only=False)
    opt.load_state_dict(z['optimizer']);scheduler.load_state_dict(z['scheduler']);random.setstate(z['python_rng']);np.random.set_state(z['numpy_rng']);torch.set_rng_state(z['torch_rng']);torch.cuda.set_rng_state_all(z['cuda_rng']);return z['step']

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['P0','T0','M1']);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--image-dir',type=Path,required=True);p.add_argument('--ids',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--config',type=Path,default=HERE/'train_config.json');p.add_argument('--resume',type=Path);p.add_argument('--local-files-only',action='store_true');p.add_argument('--allow-unreleased-probe',action='store_true',help='P0 only: disposable mechanical check, no training release or retained adapter');a=p.parse_args()
    cfg=json.loads(a.config.read_text());ids=ids_from(a.ids);require(not a.allow_unreleased_probe or a.stage=='P0','inspection override allowed only in P0');require(not a.resume or a.stage!='P0','P0 cannot resume');mode='inspect' if a.allow_unreleased_probe else 'train'
    ds=Dataset(a.dataset,a.vocab,a.video_dir,a.image_dir,mode=mode,split='train',ids=ids);counts=check_stage(a.stage,ids,ds.examples,cfg,a.allow_unreleased_probe);mf=fingerprint(a,cfg,ids);plan=schedule(ids,cfg,a.stage)
    # Fail before GPU load when source files missing.
    from data import safe_media
    for k in ids:
        r=ds.records[ds.examples[k]['record_id']];v=r['visual'];safe_media(a.video_dir if v['kind']=='video' else a.image_dir,v['source_file'])
        if not a.allow_unreleased_probe:
            require(r['evidence']['spatial']['status'] in ('available','empty') and r['evidence']['protocol']['status']=='available',f'{k}: incomplete specialist/protocol input')
            if v['kind']=='video':require(all(r['evidence'][name]['status'] in ('available','empty') for name in ('actionformer','mstcn')),f'{k}: missing temporal evidence')
            if ds.examples[k]['family']=='D':require(ds.examples[k]['supervision']['status']=='human_verified',f'{k}: verification supervision not reviewed')
    if not a.allow_unreleased_probe:
        from release_dataset import load_release
        require(load_release(a.dataset,'train',ids,a.revision,a.vocab)['max_tokens']==cfg['max_tokens'],'training token budget differs from release')
    if a.resume:require(json.loads((a.resume/'run_manifest.json').read_text())==mf,'resume manifest mismatch')
    require(not a.out.exists(),'new run output directory required (even for resume)');a.out.mkdir(parents=True);dump(a.out/'run_manifest.json',mf)
    import torch, bitsandbytes as bnb
    from transformers import get_cosine_schedule_with_warmup
    seed_all(cfg['seed']);model,proc,audit=load_model(a.revision,cfg['attention'],a.local_files_only,True,str(a.resume/'adapter') if a.resume else None,cfg);dump(a.out/'model_audit.json',audit)
    params=[v for v in model.parameters() if v.requires_grad];opt=bnb.optim.PagedAdamW8bit(params,lr=cfg['lr'],betas=(cfg['beta1'],cfg['beta2']),weight_decay=cfg['weight_decay']);scheduler=get_cosine_schedule_with_warmup(opt,0 if a.stage=='P0' else math.ceil(len(plan)*cfg['warmup_fraction']),len(plan));start=restore_state(a.resume,mf,opt,scheduler) if a.resume else 0;require(0<=start<len(plan),'invalid resume step')
    coll=Collator(proc,cfg['max_tokens'],mode='inspect' if a.allow_unreleased_probe else 'train');lookup={k:i for i,k in enumerate(ids)};first_changed=False
    with (a.out/'microbatches.jsonl').open('w') as log,(a.out/'updates.jsonl').open('w') as updates:
        for i,(ep,batch_ids,save) in enumerate(plan[start:],start+1):
            opt.zero_grad(set_to_none=True);total_n=0;total_loss=0.;begin=time.perf_counter()
            for k in batch_ids:
                torch.cuda.reset_peak_memory_stats();t=time.perf_counter();item=ds[lookup[k]];batch=to_cuda(coll([item]));torch.cuda.synchronize();t1=time.perf_counter();loss,n=assistant_ce(model,batch);require(torch.isfinite(loss).item(),'nonfinite loss');loss.backward();torch.cuda.synchronize();t2=time.perf_counter();val=float(loss.detach());total_n+=n;total_loss+=val
                row=dict(coll.last_report,step=i,epoch=ep+1,loss_sum=val,loss_mean=val/n,supervised_tokens=n,prepare_s=t1-t,forward_backward_s=t2-t1,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved());log.write(compact(row)+'\n');log.flush();print(k,i,len(plan),round(val/n,4),flush=True)
                del loss,batch,item
            normalize_grads(params,total_n);require(any(p.grad is not None and torch.count_nonzero(p.grad).item()>0 for p in params),'zero adapter gradient')
            norm=torch.nn.utils.clip_grad_norm_(params,cfg['grad_clip'],error_if_nonfinite=True)
            lr=opt.param_groups[0]['lr'];before=[p.detach().clone() for p in params] if not first_changed and lr>0 else None
            opt.step();scheduler.step();torch.cuda.synchronize()
            if before is not None:
                first_changed=any(not torch.equal(p,q) for p,q in zip(params,before));del before;require(first_changed,'optimizer did not change adapter')
            opt.zero_grad(set_to_none=True);row={'step':i,'epoch':ep+1,'loss_mean':total_loss/total_n,'supervised_tokens':total_n,'gradient_norm':float(norm),'lr':lr,'seconds':time.perf_counter()-begin};updates.write(compact(row)+'\n');updates.flush()
            if save and a.stage!='P0':save_checkpoint(model,proc,opt,scheduler,a.out,i,mf)
    # P0 round-trip test: temporary adapter, identical same-base deterministic logits on final example.
    require(first_changed,'no nonzero-learning-rate adapter update verified')
    if a.stage=='P0':
        import peft
        model.eval();item=ds[lookup[ids[-1]]];b=to_cuda(coll([item]));labels=b.pop('labels');pos=torch.where(labels[0,1:]!=-100)[0][-1:]
        with torch.no_grad():ref=model(**b,logits_to_keep=pos,use_cache=False).logits.float().cpu()
        with tempfile.TemporaryDirectory(dir=a.out) as td:
            model.save_pretrained(td,safe_serialization=True);base=model.unload();del model,opt,scheduler,params;torch.cuda.empty_cache();restored=peft.PeftModel.from_pretrained(base,td,is_trainable=False);restored.eval()
            with torch.no_grad():again=restored(**b,logits_to_keep=pos,use_cache=False).logits.float().cpu()
            require(torch.allclose(ref,again,atol=.02,rtol=.002),'adapter reload logits mismatch');dump(a.out/'reload_probe.json',{'max_abs_logit_difference':float((ref-again).abs().max()),'argmax_equal':bool(ref.argmax()==again.argmax()),'note':'same base, eval mode, final supervised-token predecessor logits; no adapter retained'})
    dump(a.out/'completed.json',{'stage':a.stage,'counts':counts,'updates':len(plan),'probe_only':a.stage=='P0','unreleased_probe':a.allow_unreleased_probe,'nonzero_lr_update_changed_weights':first_changed})
if __name__=='__main__':main()
