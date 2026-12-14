#!/usr/bin/env python3
"""Continue the immutable first epoch and two filtered epochs, preserving the optimizer."""
import argparse,collections,fcntl,gc,hashlib,importlib.metadata as md,json,math,os,random,shutil,signal,subprocess,tempfile,time,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
PATCH=Path(__file__).resolve().parent
ROOT=Path(os.getenv('TRAINER',str(Path.home()/'LabCV_Correction_Training_Run'))).resolve()
sys.path.insert(0,str(ROOT))
from continuation_plan import build_plan,make_groups,reset_schedule,FIRST,TOTAL,PRESENTATIONS,SCREENS,PER_EPOCH,PEAK,WARMUP
from execution_data import require,rows,sha,atomic,append,compact
from supervision import serialize_target
from native_train import plans_for,text_encoding,encode
from media_cache import FrameCache
from telemetry import Telemetry
DATA=ROOT/'data';BASE=Path(os.getenv('BASE','/mnt/disks/labcv'))
CFG=dict(seed=42,rank=16,alpha=32,lora_dropout=.05,lr=2e-5,beta1=.9,beta2=.999,weight_decay=.01,warmup_fraction=.05,grad_clip=1.,accumulation=8,attention='sdpa',max_tokens=65536,cap_floor=1024,cap_max=4096,checkpoints_every=5,screen_steps=[50,100,148])
STOP=False
ORIGINAL_RUNNER_SHA256="69e8ddfb983670a2207d735fc3064fb7b94e06f96263aec95b326411dd287aa3"

def compatible_manifest(original,current,snapshot):
    """Permit only the versioned performance runner/module and cache capacity. Keep original manifest."""
    require(original["code_hashes"]["run_training.py"]==ORIGINAL_RUNNER_SHA256,"Unexpected original runner revision")
    require(sha(snapshot/"run_training.py")==ORIGINAL_RUNNER_SHA256,"Original runner snapshot changed")
    expected=dict(current);expected["code_hashes"]=dict(current["code_hashes"],**{"run_training.py":ORIGINAL_RUNNER_SHA256});expected["cache_gib"]=original["cache_gib"];require("gpu_speed.py" not in original["code_hashes"] and "gpu_speed.py" in expected["code_hashes"],"Missing performance module or unexpected original manifest");expected["code_hashes"].pop("gpu_speed.py")
    require(expected==original,"Resume differs beyond authorized runner/cache changes")
    return original

def prepare_cpu(proc,r,cache,limit,cap=0,train=True):
    import torch
    started=time.monotonic()
    with torch.no_grad():
        b,meta=encode(proc,r["prompt"],r["plans"],cache,r["video_id"],r["supervision"] if train else None,limit,0 if train else cap)
    require(all(v.device.type=="cpu" for v in b.values()),"Prefetch must stay on CPU")
    return b,meta,time.monotonic()-started

def stop(*_):
    global STOP;STOP=True

def read(p):return json.loads(Path(p).read_text())
def index(p,key='example_id'):
    r=rows(p);d={x[key]:x for x in r};require(len(d)==len(r),f'Duplicate IDs: {p}');return d

def prepare_data():
    h=read(ROOT/'data_file_hashes.json')
    for name,digest in h.items():require(sha(ROOT/name)==digest,f'Finalized input hash mismatch: {name}')
    inventory=read(DATA/'recording_inventory.json');edits=index(DATA/'edit_manifests.jsonl','media_id');order=read(DATA/'train/epoch_order.json');screen=read(DATA/'valid/screen_ids.json');splits={};jobs=collections.defaultdict(set)
    for tag,sp,plan_file in [('train','train','video_plans.jsonl'),('valid','valid','video_plans.jsonl'),('screen','valid','oracle_52_video_plans.jsonl')]:
        folder=DATA/sp;pr=index(folder/'prompts.jsonl');tg=index(folder/'targets.jsonl');pl=index(folder/plan_file);sup=index(folder/'supervision.jsonl') if sp=='train' else {};ids=order if tag=='train' else screen if tag=='screen' else list(pl)
        require(len(ids)==len(set(ids)) and set(ids)==set(pl) and set(pl)<=set(pr)==set(tg),'Input alignment mismatch')
        if sp=='train':require(set(sup)==set(ids),'Supervision mismatch')
        d={}
        for i in ids:
            p=pl[i];vid=p['video_id'];require(inventory[vid]['split']==sp and edits[p['media_id']]['split']==sp,'Split mismatch');plans=plans_for(p,edits[p['media_id']],inventory[vid]);s=sup.get(i) or dict(example_id=i,**serialize_target(tg[i]));require({k:v for k,v in s.items() if k!='example_id'}==serialize_target(tg[i]),'Serialized target differs')
            d[i]=dict(id=i,video_id=vid,prompt=pr[i],target=tg[i],supervision=s,plans=plans)
            for v in plans:jobs[vid].update(f['source'] for f in v['frames'])
        splits[tag]=d
    require([len(splits[x]) for x in ('train','valid','screen')]==[1177,136,52],'Unexpected case counts');require(not {x['video_id'] for x in splits['train'].values()}&{x['video_id'] for x in splits['valid'].values()},'Recording leakage')
    return splits,inventory,jobs,h

def verify_source(source,inventory,jobs):
    mf=read(source/'manifest.json');require(sha(source/'manifest.json')==read(DATA/'source_manifest_sha256.json'),'Source P4 manifest changed');require(read(source/'completed.json')['updates']==100,'Source P4 not complete')
    snap=source/'dataset_snapshot';expected=read(DATA/'source_hashes.json')
    for n,h in expected.items():require(sha(snap/n)==h,f'Source snapshot changed: {n}')
    adapter=source/'checkpoints/step-00100/adapter';cp=adapter.parent;require(read(cp/'manifest.json')==mf,'E2 checkpoint manifest mismatch');ah={k.split('/',1)[1]:h for k,h in read(cp/'hashes.json').items() if k.startswith('adapter/')};require({'adapter_config.json','adapter_model.safetensors'}<=set(ah),'Missing E2 hashes')
    for n,h in ah.items():require(sha(adapter/n)==h,f'E2 adapter hash mismatch: {n}')
    ac=read(adapter/'adapter_config.json');require(ac['r']==CFG['rank'] and ac['lora_alpha']==CFG['alpha'] and abs(ac['lora_dropout']-CFG['lora_dropout'])<1e-9,'Adapter config mismatch')
    receipts={};dataset=Path(mf['dataset'])
    for vid in jobs:
        inv=inventory[vid];rp=f'frames/{inv["split"]}/{vid}/receipt.json';require(sha(dataset/rp)==mf['dataset_hashes'][rp],f'Source receipt changed: {vid}');r=read(dataset/rp);require(r['native_frame_count']==inv['native_frames'] and Path(inv['video']).is_file(),f'Missing source media or frame mismatch: {vid}');receipts[vid]=r
    xs=index(snap/'valid/inputs.jsonl');ys=index(snap/'valid/targets.jsonl');pr=index(snap/'provenance.jsonl');val={i:dict(id=i,input=x,target=ys[i]['target'],provenance=pr[i]) for i,x in xs.items()}
    require(len(val)==136,'Historical validation count changed')
    return mf,adapter,ah,receipts,val

def rank(m):return (m['step']['0.5']['f1'] or 0.,m['corrections']['enabled']['f1'] or 0.,m['objects']['f1'] or 0.,m['full_schema_valid'],m['eos'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=BASE/'phase4/runs/p4-correction-v1');p.add_argument('--source',type=Path,default=BASE/'phase4/runs/p4-v1');p.add_argument('--execute',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--budget-minutes',type=float);p.add_argument('--cache-gib',type=float,default=48);p.add_argument('--reserve-gib',type=float,default=8);p.add_argument('--remote',default='');p.add_argument('--feature-cache-gib',type=float,default=16);p.add_argument('--gpu-profile-only',action='store_true');p.add_argument('--reprofile',action='store_true');p.add_argument('--disable-gpu-optimizations',action='store_true');a=p.parse_args();require(0<=a.feature_cache_gib<=32,'Feature cache limit must be 0–32 GiB RAM');require(not (a.gpu_profile_only and a.disable_gpu_optimizations),'Conflicting profiling flags');out=a.out.resolve();source=a.source.resolve();require(out.is_relative_to((BASE/'phase4/runs').resolve()) and out!=(BASE/'phase4/runs').resolve() and not out.is_relative_to(source) and not source.is_relative_to(out),'Use a separate run directory');require(a.cache_gib>0 and a.reserve_gib>=2,'Invalid cache/reserve')
    data,inventory,jobs,hashes=prepare_data();ids=list(data['train']);plan=read(PATCH/'filtered_plan.json');require(plan==build_plan(ROOT),'Filtered plan does not match original data');groups,prefix=make_groups(ids,plan)
    require(sha(ROOT/'run_training.py')=='7de913600a4ed0683d097a5a62edc1da26b3d4de45994476e1242aa448cf533c','Expected installed GPU performance runner');require(sha(ROOT/'gpu_speed.py')=='f2beaaaac551f2b37c5050442a7308130c6ae720bac78a4e7759966563a2a73b','Unexpected GPU helper revision')
    print(json.dumps(dict(first_epoch=len(ids),additional_epochs=[990,990],excluded=187,updates=len(groups),presentations=prefix[-1],validation=len(data['valid']),screen=len(data['screen']),recordings=len(jobs),unique_source_frames=sum(map(len,jobs.values())),original_config=CFG,continuation=dict(peak_lr=PEAK,warmup_updates=WARMUP,screen_steps=SCREENS)),indent=2),flush=True)
    if not a.execute:return
    require(not a.reprofile and not a.gpu_profile_only and not a.disable_gpu_optimizations,'Use the existing measured GPU configuration without profiling changes')
    require(a.resume,'Continuation requires --resume')
    require(a.feature_cache_gib==16,'Keep the prior profile request at 16 GiB; selected cache is disabled')
    require(a.budget_minutes is not None and a.budget_minutes>0,'Set explicit positive --budget-minutes');signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);deadline=time.monotonic()+a.budget_minutes*60
    mf,adapter,ah,receipts,old_val=verify_source(source,inventory,jobs);versions={k:md.version(k) for k in mf['versions']};require(versions==mf['versions'],f'Environment differs: {versions}');require(mf['revision']=='b5de4d4fe33c25175f7c795d8926a4915d264377','Unexpected base revision')
    for i,r in data['valid'].items():require(r['target']['target']['steps']==old_val[i]['target']['steps'],'Reference steps differ from previous run')
    out.mkdir(parents=True,exist_ok=True);require(not (out/'PAUSE').exists(),'Remove PAUSE before launch');lock=BASE/'execution/.execution-gpu.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as g,(out/'worker.lock').open('a') as l:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(schema='p4-correction-native-v1',source_run=str(source),source_manifest_sha256=sha(source/'manifest.json'),revision=mf['revision'],adapter=str(adapter),adapter_hashes=ah,versions=versions,config=CFG,data_hashes=hashes,code_hashes={str(f.relative_to(ROOT)):sha(f) for f in sorted(ROOT.glob('*.py'))}|{'launch.sh':sha(ROOT/'launch.sh')},reference_hashes={str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'reference').glob('*.json'))},order=ids,screen_ids=list(data['screen']),full_valid_ids=list(data['valid']),remote=a.remote,cache_gib=a.cache_gib,reserve_gib=a.reserve_gib)
        mp=out/'manifest.json';require(not (out/'completed.json').exists(),'Run already completed; this patch is for extending the unfinished first epoch')
        require(not (out/'validation/full-overview-selected/metrics.json').exists() or (out/'continuation-v1.json').exists(),'Existing first-epoch full validation would conflict with final report')
        if mp.exists():
            require(a.resume,'Existing run requires --resume');original=read(mp);runtime_manifest=manifest;manifest=compatible_manifest(original,runtime_manifest,out/'code')
        else:
            raise RuntimeError('Continuation requires the existing first-epoch run')
        extension=dict(schema='p4-correction-continuation-v1',original_manifest_sha256=sha(mp),original_manifest=manifest,plan=plan,plan_sha256=sha(PATCH/'filtered_plan.json'),patch_hashes={name:sha(PATCH/name) for name in ('continue_training.py','continuation_plan.py','filtered_plan.json','launch.sh','run_monitor.py')},cache_gib=a.cache_gib,reserve_gib=a.reserve_gib,remote=a.remote,feature_cache_requested_gib=a.feature_cache_gib,selected_speed=dict(vision_batch=0,checkpoint_layers=36,feature_cache_gib=0),optimizer_policy='retain AdamW8bit state; original schedule to step 148; renew cosine at 149',generation_cap_policy='original all-1177 token audit, unchanged',screen_steps=SCREENS)
        ep=out/'continuation-v1.json';rev=out/'continuation-v1-source'
        if ep.exists():require(read(ep)==extension,'Continuation manifest differs; use identical launch flags and patch')
        else:
            require(not any(int(p.name.split('-')[-1])>FIRST for p in (out/'checkpoints').glob('step-*') if p.is_dir()),'Extended checkpoint without continuation manifest')
            rev.mkdir(exist_ok=True)
            for name in extension['patch_hashes']:shutil.copy2(PATCH/name,rev/name)
            atomic(ep,extension)
        for name,h in extension['patch_hashes'].items():require(sha(rev/name)==h,f'Continuation source snapshot differs: {name}')
        extension_sha=sha(ep)
        append(out/'runtime_changes.jsonl',dict(time=time.time(),continuation_manifest_sha256=extension_sha,revision='continuation-v1',target_updates=TOTAL,target_presentations=PRESENTATIONS,cache_gib=a.cache_gib))
        t=Telemetry(out,'correction-training',step=0,target_updates=TOTAL,presentations=0,target_presentations=PRESENTATIONS)
        def stopped():return STOP or (out/'PAUSE').exists() or time.monotonic()>=deadline
        def pause(step,reason):t.update(phase='paused',step=step,reason=reason)
        def backup(path,rel):
            if not a.remote:return None
            dest=a.remote.rstrip('/')+'/'+out.name+'/'+rel;t.update(phase='backup',operation='Uploading '+rel)
            try:
                subprocess.run(['rclone','copy',str(path),dest,'--immutable','--transfers','4','--checkers','4'],check=True,timeout=900);subprocess.run(['rclone','check',str(path),dest,'--one-way'],check=True,timeout=900);append(out/'backups.jsonl',dict(path=rel,destination=dest,status='verified',time=time.time()));return True
            except (OSError,subprocess.SubprocessError) as e:append(out/'backups.jsonl',dict(path=rel,destination=dest,status='failed',error=str(e)));return False
        try:
            import torch,numpy as np,bitsandbytes as bnb
            from transformers import AutoProcessor,get_cosine_schedule_with_warmup,StoppingCriteria,StoppingCriteriaList
            from modeling import MODEL,load_model,seed_all,to_cuda,assistant_ce,normalize_grads
            from correction_eval import case,aggregate_new
            from gpu_speed import GPUController
            from evaluate import baseline_cases
            cpdir=out/'checkpoints';cps=sorted(cpdir.glob('step-*'));ck=cps[-1] if cps else None;start=int(ck.name.split('-')[-1]) if ck else 0
            require(ck is not None,'No saved checkpoint; refusing to restart from E2')
            if ck:
                require(read(ck/'manifest.json')==(manifest if start<=FIRST else extension),'Checkpoint manifest mismatch')
                for name,digest in read(ck/'hashes.json').items():require(sha(ck/name)==digest,f'Checkpoint integrity failed: {name}')
            require(0<start<=TOTAL,'Invalid resume step');t.update(phase='starting',step=start,presentations=prefix[start],last_checkpoint=str(ck))
            for name in ('updates.jsonl','microbatches.jsonl'):
                path=out/name
                if path.exists():
                    good=[line for line in path.read_text().splitlines() if line.strip() and json.loads(line)['step']<=start];tmp=path.with_suffix('.tmp');tmp.write_text(''.join(x+'\n' for x in good));os.replace(tmp,path)
            committed=rows(out/'updates.jsonl');require([x['step'] for x in committed]==list(range(1,start+1)),'Committed update log is incomplete or nonconsecutive');require(all(x['presentations']==prefix[x['step']] for x in committed),'Committed presentation counters differ from plan')
            committed_micro=rows(out/'microbatches.jsonl');require([(x['step'],x['id']) for x in committed_micro]==[(step,i) for step,group in enumerate(groups[:start],1) for i in group],'Committed microbatch sequence differs from plan')
            # CPU tokenizer audit every record, no video decoding; reuse only when run manifest is unchanged.
            tokenfile=out/'token_preflight.json';t.update(phase='token_preflight',step=start,operation='Checking exact expanded tokenization and masks')
            if tokenfile.exists():tokenaudit=read(tokenfile)
            else:
                proc=AutoProcessor.from_pretrained(MODEL,revision=mf['revision'],local_files_only=True,trust_remote_code=False);require(proc.tokenizer.is_fast and (proc.video_processor.patch_size,proc.video_processor.temporal_patch_size,proc.video_processor.merge_size)==(16,2,2),'Unexpected processor/tokenizer')
                tokenaudit={};total=sum(map(len,data.values()));n=0
                for tag,d in data.items():
                    tokenaudit[tag]={}
                    for i,r in d.items():
                        if stopped():pause(start,'During CPU token preflight; resume reruns incomplete audit');return
                        _,_,_,meta=text_encoding(proc,r['prompt'],r['plans'],r['supervision']);require(meta['total_tokens']<=CFG['max_tokens'],f'{tag}/{i} exceeds context; no truncation')
                        tokenaudit[tag][i]={k:meta[k] for k in ('input_tokens','total_tokens','visual_tokens','target_tokens_with_eos','supervised_tokens','step_tokens','masked_tokens','correction_tokens')};n+=1
                        if n%25==0 or n==total:t.update(completed=n,total=total,current=i)
                atomic(tokenfile,tokenaudit);del proc;gc.collect()
            require(all(set(tokenaudit[k])==set(data[k]) for k in data),'Token audit coverage mismatch');max_target=max(x['target_tokens_with_eos'] for x in tokenaudit['train'].values());cap=max(CFG['cap_floor'],math.ceil(max_target/128)*128);require(cap<=CFG['cap_max'],f'Training target exceeds cap ceiling: {cap}');require(all(x['input_tokens']+cap<=CFG['max_tokens'] for k in ('screen','valid') for x in tokenaudit[k].values()),'Validation context plus generation ceiling exceeded')
            atomic(out/'token_summary.json',dict(generation_cap=cap,max_train_target=max_target,**{k:dict(cases=len(v),max_total_tokens=max(x['total_tokens'] for x in v.values()),max_visual_tokens=max(x['visual_tokens'] for x in v.values()),max_target_tokens=max(x['target_tokens_with_eos'] for x in v.values()),targets_over_cap=sum(x['target_tokens_with_eos']>cap for x in v.values())) for k,v in tokenaudit.items()}))
            if stopped():pause(start,'Before GPU load');return
            cache=FrameCache(out/'media_cache',inventory,jobs,receipts,a.cache_gib,a.reserve_gib)  # main thread owns telemetry; cache has a single CPU owner at any instant
            seed_all(CFG['seed']);t.update(phase='loading',operation='Loading E2 or latest local checkpoint',step=start);model,proc,audit=load_model(mf['revision'],CFG['attention'],True,True,str(ck/'adapter' if ck else adapter),CFG);atomic(out/'model_audit.json',audit)
            params=[p for p in model.parameters() if p.requires_grad];opt=bnb.optim.AdamW8bit(params,lr=CFG['lr'],betas=(CFG['beta1'],CFG['beta2']),weight_decay=CFG['weight_decay']);sched=get_cosine_schedule_with_warmup(opt,math.ceil(FIRST*CFG['warmup_fraction']),FIRST) if start<=FIRST else reset_schedule(opt,get_cosine_schedule_with_warmup)
            controller=None
            selected_speed=dict(vision_batch=0,checkpoint_layers=36,feature_cache_gib=0)
            def train_mode():
                if controller is not None:controller.train()
                model.train()
                for name,m in model.named_modules():
                    if name.endswith('.visual'):m.eval()
            if ck:
                s=torch.load(ck/'trusted_local_state.pt',map_location='cpu',weights_only=False);require(s['step']==start,'Optimizer checkpoint step mismatch');require(start<=FIRST or s.get('extension_sha256')==extension_sha,'Continuation optimizer state lineage mismatch');opt.load_state_dict(s['optimizer']);sched.load_state_dict(s['scheduler']);require(sched.last_epoch==(start if start<=FIRST else start-FIRST),'Scheduler progress mismatch');random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);del s
            def batch_for(r,train=True):
                b,meta=encode(proc,r['prompt'],r['plans'],cache,r['video_id'],r['supervision'] if train else None,CFG['max_tokens'],0 if train else cap);return to_cuda(b),meta
            if not ck:
                # Test context and visual-token extremes, and both partial-mask modes.
                q=tokenaudit['train'];smokes=list(dict.fromkeys([max(q,key=lambda i:q[i]['total_tokens']),max(q,key=lambda i:q[i]['visual_tokens']),max((i for i in q if data['train'][i]['supervision']['mode']=='partial_corrections'),key=lambda i:q[i]['masked_tokens']),max((i for i in q if data['train'][i]['supervision']['mode']=='steps_direct_loss_only'),key=lambda i:q[i]['masked_tokens'])]));results=[]
                for i in smokes:
                    if stopped():pause(start,'During GPU preflight');return
                    t.update(phase='gpu_preflight',current=i,operation='Real native-video forward/backward (no update)');train_mode();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();b,meta=batch_for(data['train'][i]);loss,n=assistant_ce(model,b);require(torch.isfinite(loss).item() and n==q[i]['supervised_tokens'],'Invalid smoke loss or mask count');loss.backward();require(any(p.grad is not None and torch.count_nonzero(p.grad).item()>0 for p in params),'No LoRA gradients');require(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in params),'Nonfinite smoke gradients');torch.cuda.synchronize();results.append(dict(id=i,loss=float(loss.detach())/n,supervised_tokens=n,total_tokens=meta['total_tokens'],visual_tokens=meta['visual_tokens'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()));opt.zero_grad(set_to_none=True);del b,loss;gc.collect();torch.cuda.empty_cache()
                seed_all(CFG['seed']);atomic(out/'smoke.json',dict(passed=True,cases=results,optimizer_steps=0))
            require(not a.reprofile and not a.gpu_profile_only,'Continuation does not rerun GPU profiling')
            profile=read(out/'gpu_optimization_profile.json');require(profile.get('complete') and profile['selected']==selected_speed and profile['implementation_sha256']==sha(ROOT/'gpu_speed.py'),'Unexpected saved GPU profile; refusing to silently change speed configuration')
            require(profile['gpu']==torch.cuda.get_device_name(0) and profile['torch']==torch.__version__,'GPU or torch differs from measured configuration')
            if not a.disable_gpu_optimizations:
                controller=GPUController(model);controller.configure(0,36)
            t.update(phase='gpu_speed_profile',step=start,operation='Reusing measured original GPU configuration and CPU prefetch',selected_speed=selected_speed)
            if a.preflight_only:pause(start,'Continuation preflight complete; no optimizer update');return
            if not (out/'validation/B0/metrics.json').exists():baseline_cases(list(old_val.values()),out/'validation/B0')
            def save(step):
                cpdir.mkdir(exist_ok=True);dest=cpdir/f'step-{step:05d}'
                if dest.exists():return dest
                t.update(phase='checkpoint',step=step,operation='Saving adapter and optimizer state')
                with tempfile.TemporaryDirectory(dir=cpdir,prefix='.partial-') as td:
                    p=Path(td)/'checkpoint';p.mkdir();model.save_pretrained(p/'adapter',safe_serialization=True);proc.save_pretrained(p/'processor');torch.save(dict(step=step,optimizer=opt.state_dict(),scheduler=sched.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),extension_sha256=extension_sha),p/'trusted_local_state.pt');atomic(p/'manifest.json',manifest if step<=FIRST else extension);atomic(p/'runtime_revision.json',dict(runner_sha256=sha(PATCH/'continue_training.py'),extension_sha256=extension_sha,cache_gib=a.cache_gib,prefetch=True,selected_speed=selected_speed,gpu_speed_sha256=sha(ROOT/'gpu_speed.py')));atomic(p/'hashes.json',{str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()});os.rename(p,dest)
                t.update(last_checkpoint=str(dest));return dest
            def evaluate(tag,pool,step):
                folder=out/'validation'/tag;mpath=folder/'metrics.json'
                if mpath.exists():return read(mpath)
                if controller is not None:controller.evaluation()
                model.eval();torch.cuda.empty_cache();cases=[];eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
                class Watch(StoppingCriteria):
                    def __init__(self,n):self.n=n;self.last=0
                    def __call__(self,input_ids,scores,**kw):
                        now=time.monotonic()
                        if now-self.last>5:t.update(generated_current=input_ids.shape[1]-self.n);self.last=now
                        return torch.full((input_ids.shape[0],),stopped(),dtype=torch.bool,device=input_ids.device)
                with torch.inference_mode():
                    for j,(i,r) in enumerate(pool.items(),1):
                        dest=folder/'cases'/f'{i}.json'
                        if dest.exists():cases.append(read(dest));continue
                        if stopped():return None
                        t.update(phase='validation',tag=tag,step=step,completed=j-1,total=len(pool),current=i,operation='Encoding native video');torch.cuda.reset_peak_memory_stats();begin=time.monotonic();b,meta=batch_for(r,False);n=b['input_ids'].shape[1];torch.cuda.synchronize();prep=time.monotonic()-begin;t.update(operation='Generating',input_tokens=n,visual_tokens=meta['visual_tokens']);begin=time.monotonic();y=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=cap,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([Watch(n)]));torch.cuda.synchronize();elapsed=time.monotonic()-begin;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=cap else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False);peak=torch.cuda.max_memory_allocated();del y,b
                        if term=='interrupted':atomic(folder/'interrupted'/f'{i}.json',dict(raw_response=raw,generated_token_ids=tail));return None
                        c=dict(example_id=i,interval=r['plans'][0]['interval'],raw_response=raw,termination=term,generated_token_ids=tail,generated_tokens=len(tail),generation_s=elapsed,prepare_s=prep,input_tokens=n,visual_tokens=meta['visual_tokens'],peak_allocated_bytes=peak,**case(raw,term,old_val[i],r['target']));atomic(dest,c);cases.append(c);t.update(completed=j,last_case=dict(id=i,termination=term,schema_valid=c['schema_valid'],generation_s=elapsed))
                met=aggregate_new(cases);atomic(mpath,met);t.update(metrics=met);return met
            def screen(step):
                cp=cpdir/f'step-{step:05d}';require(cp.is_dir(),'Missing screen checkpoint');m=evaluate(f'screen-step-{step:05d}',data['screen'],step)
                if m is None:return False
                rel='checkpoints/'+cp.name;verified={x['path'] for x in rows(out/'backups.jsonl') if x['status']=='verified'} if (out/'backups.jsonl').exists() else set()
                if a.remote and rel not in verified:backup(cp,rel)
                return True
            if start in SCREENS and not screen(start):pause(start,'Validation incomplete');return
            # One CPU owner, with lookahead across ordinary optimizer boundaries. Drain before
            # checkpoint/validation/exit so processor serialization and cache use never race.
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='labcv-cpu') as pool:
                future=None;future_id=None
                def submit(i):
                    return pool.submit(prepare_cpu,proc,data['train'][i],cache,CFG['max_tokens']),i
                def drain():
                    nonlocal future,future_id
                    if future is not None:
                        if not future.cancel():
                            try:future.result()
                            except Exception as e:append(out/'runtime_changes.jsonl',dict(time=time.time(),discarded_prefetch_error=repr(e),example=future_id))
                        future=None;future_id=None
                for step in range(start+1,TOTAL+1):
                    if stopped():
                        drain()
                        if step>1:save(step-1)
                        pause(step-1,'Before update');return
                    if step==FIRST+1:
                        sched=reset_schedule(opt,get_cosine_schedule_with_warmup)
                        append(out/'runtime_changes.jsonl',dict(time=time.time(),step=step,schedule='renewed',peak_lr=PEAK,warmup_updates=WARMUP,total_updates=2*PER_EPOCH,optimizer_state_preserved=True))
                    train_mode();opt.zero_grad(set_to_none=True);nt=0;total=0.;begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    group=groups[step-1]
                    if future is None:future,future_id=submit(group[0])
                    for j,i in enumerate(group,1):
                        require(future_id==i,'Prefetch order mismatch')
                        t.update(phase='training',step=step-1,active_step=step,micro=j,micro_total=len(group),presentations=prefix[step-1]+j-1,current=i,operation='Waiting for CPU-prefetched native video',selected_speed=selected_speed);b0=time.monotonic();cpu,meta,cpu_s=future.result();wait_s=time.monotonic()-b0
                        future=None;future_id=None
                        t.update(cache_gib=round(cache.usage()/1024**3,2),cache_hits=cache.hits,cache_misses=cache.misses,cache_evictions=cache.evictions)
                        if j<len(group):future,future_id=submit(group[j])
                        elif step<TOTAL and step%CFG['checkpoints_every']!=0 and step not in SCREENS and not stopped():future,future_id=submit(groups[step][0])
                        b0=time.monotonic();b=to_cuda(cpu);del cpu;torch.cuda.synchronize();transfer_s=time.monotonic()-b0;prep=wait_s+transfer_s
                        fc=controller.cache if controller is not None else None
                        if fc is not None:fc.begin(data['train'][i],(step-1-start)*8+j-1)
                        t.update(operation='Forward/backward (CPU prefetch concurrent)' if future is not None else 'Forward/backward',input_tokens=meta['total_tokens'],visual_tokens=meta['visual_tokens'],supervised_tokens=meta['supervised_tokens']);b0=time.monotonic()
                        try:
                            loss,n=assistant_ce(model,b);require(torch.isfinite(loss).item() and n==tokenaudit['train'][i]['supervised_tokens'],'Invalid loss/mask count');loss.backward();torch.cuda.synchronize()
                        finally:
                            if fc is not None:fc.end()
                        v=float(loss.detach());nt+=n;total+=v;elapsed=time.monotonic()-b0
                        extra=fc.stats() if fc is not None else dict(feature_cache_gib=0,feature_hits=0,feature_misses=0,feature_evictions=0,feature_hit_tokens=0)
                        append(out/'microbatches.jsonl',dict(step=step,id=i,loss=v/n,tokens=n,prepare_s=prep,cpu_prepare_s=cpu_s,prefetch_wait_s=wait_s,transfer_s=transfer_s,forward_backward_s=elapsed,visual_tokens=meta['visual_tokens'],input_tokens=meta['total_tokens'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),prefetch=True,gpu_speed_patch=True,vision_batch=selected_speed['vision_batch'],checkpoint_layers=selected_speed['checkpoint_layers'],**extra));t.update(**extra);del b,loss,fc
                    normalize_grads(params,nt);gn=torch.nn.utils.clip_grad_norm_(params,CFG['grad_clip'],error_if_nonfinite=True);lr=opt.param_groups[0]['lr'];opt.step();sched.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize();u=dict(step=step,presentations=prefix[step],loss=total/nt,tokens=nt,lr=lr,gradient_norm=float(gn),seconds=time.monotonic()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved());append(out/'updates.jsonl',u);t.update(**u,operation='Update complete')
                    if step%CFG['checkpoints_every']==0 or step in SCREENS or stopped():
                        drain();save(step)
                    if step in SCREENS and not screen(step):pause(step,'Validation incomplete');return
                    if stopped():
                        drain();save(step);pause(step,'Runtime budget or pause requested');return
                drain()
            screens={s:read(out/'validation'/f'screen-step-{s:05d}'/'metrics.json') for s in SCREENS};best=max(screens,key=lambda s:(rank(screens[s]),-s));selected=cpdir/f'step-{best:05d}'/'adapter';atomic(out/'selection.json',dict(best_step=best,best_checkpoint=str(selected),selection_rule='oracle inspection screen: step F1@0.5, enabled correction F1, object F1, full schema validity, EOS; earlier tie',screen_metrics=screens))
            if stopped():pause(TOTAL,'Before selected checkpoint full validation');return
            # Release training optimizer/model, then reload selected frozen adapter for full overview validation.
            if controller is not None:controller.close();controller=None
            del opt,sched,params,model,proc;gc.collect();torch.cuda.empty_cache();t.update(phase='loading',step=TOTAL,operation=f'Loading selected step {best} for full overview validation');model,proc,audit=load_model(mf['revision'],CFG['attention'],True,False,str(selected),CFG);require(audit['trainable_parameters']==0,'Selected adapter must be frozen');full=evaluate('full-overview-selected',data['valid'],TOTAL)
            if full is None:pause(TOTAL,'Full validation incomplete');return
            report=out/'report';report.mkdir(exist_ok=True)
            for name in ('manifest.json','model_audit.json','token_summary.json','token_preflight.json','smoke.json','selection.json','updates.jsonl','microbatches.jsonl','backups.jsonl','runtime_changes.jsonl','gpu_optimization_profile.json','gpu_optimization_unavailable.json','continuation-v1.json'):
                if (out/name).exists():shutil.copy2(out/name,report/name)
            for name in ('validation','inputs_snapshot','code','runtime_revisions','continuation-v1-source'):shutil.copytree(out/name,report/name,dirs_exist_ok=True)
            ok=backup(report,'report');atomic(out/'completed.json',dict(updates=TOTAL,presentations=PRESENTATIONS,best_step=best,best_checkpoint=str(selected),full_metrics=full,report=str(report),report_backup_verified=ok));t.update(phase='completed',step=TOTAL,presentations=PRESENTATIONS,best_step=best,report_backup_verified=ok)
        except BaseException as e:
            atomic(out/'error.json',dict(error=repr(e),traceback=traceback.format_exc(),state=t.state));t.update(phase='error',error=repr(e));raise
if __name__=='__main__':main()
