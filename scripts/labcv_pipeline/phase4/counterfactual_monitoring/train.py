#!/usr/bin/env python3
"""One unified execution-documentation LoRA; matched E3 and specialist baseline.
CPU preflight by default. No GPU work without --execute. Multi-epoch runs are explicit opt-in.
"""
import argparse, contextlib, fcntl, json, math, os, random, shutil, signal, subprocess, time, traceback, tempfile
from pathlib import Path
from execution_data import require,atomic,append,sha,compact,load_dataset,Encoder
from evaluate import parse,score,aggregate,baseline_cases,case_meta,project_legacy
from telemetry import Telemetry
from sampling import schedule as make_schedule, validation_screen, describe, group, DEFAULT_MIX
ROOT=Path(__file__).resolve().parent
BASE=Path('/mnt/disks/labcv')
REV='b5de4d4fe33c25175f7c795d8926a4915d264377'
CFG=dict(seed=42,rank=16,alpha=32,lora_dropout=.05,lr=5e-5,beta1=.9,beta2=.999,weight_decay=.01,warmup_fraction=.05,grad_clip=1.,accumulation=8,attention='sdpa',max_tokens=65536,cap=1024,max_cap=2048,planned_max_epochs=2)
STOP=False

def signal_stop(*_):
    global STOP;STOP=True

def read(p):return json.loads(p.read_text())
def rank(m):return (m['step']['0.5']['f1'] or 0.,m['objects']['f1'] or 0.,m['strict_valid'],m['eos'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=BASE/'phase4/datasets/phase4-v1');p.add_argument('--out',type=Path,default=BASE/'phase4/runs/p4-v1');p.add_argument('--remote',default='');p.add_argument('--budget-minutes',type=float);p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--epochs',type=int,choices=(1,2,3));p.add_argument('--examples-per-epoch',type=int);p.add_argument('--validation-bases',type=int);p.add_argument('--mix',type=float,nargs=4,default=list(DEFAULT_MIX));p.add_argument('--lr',type=float,default=5e-5);p.add_argument('--processor-cache',action='store_true');p.add_argument('--warm-start',type=Path,default=BASE/'execution/run-v2/checkpoints/step-00057/adapter');p.add_argument('--eval-adapter',type=Path);p.add_argument('--eval-only',action='store_true');p.add_argument('--text-only',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--stop-on-ordinary-drop',type=float,help='Optional absolute F1 decline threshold relative to E3, in [0,1]');a=p.parse_args()
    require(not a.eval_adapter or a.eval_only,'--eval-adapter requires --eval-only');require(not a.text_only or a.eval_only,'Text-only is evaluation only');require(not (a.eval_only and a.preflight_only),'Choose one mode');require(not a.resume or not (a.eval_only or a.preflight_only),'Resume is training only');require(a.lr>0,'Positive LR required');require(a.stop_on_ordinary_drop is None or 0<=a.stop_on_ordinary_drop<=1,'Invalid drop threshold')
    require(a.out.resolve().is_relative_to((BASE/'phase4/runs').resolve()),'Run output must be inside phase4/runs; prior run directories protected')
    data,hashes=load_dataset(a.dataset);full_valid=data['valid'];pool=describe(data['train']);valid_pool=describe(full_valid)
    requested=a.epochs or 2;CFG.update(planned_max_epochs=requested,lr=a.lr,examples_per_epoch=a.examples_per_epoch or len(group(data['train'])),validation_bases=a.validation_bases or min(8,len(group(full_valid))),mix=a.mix,stop_on_ordinary_drop=a.stop_on_ordinary_drop,processor_cache=a.processor_cache,text_only=a.text_only)
    data['valid']=validation_screen(full_valid,CFG['validation_bases'],CFG['seed']);plan=make_schedule(data['train'],CFG['examples_per_epoch'],requested,CFG['accumulation'],CFG['seed'],tuple(a.mix));per_epoch=len(plan)//requested;target_steps=len(plan)
    epoch_counts=[describe([data['train'][i] for ep,ids in plan if ep==e for i in ids]) for e in range(1,requested+1)]
    print(json.dumps(dict(train_pool=pool,valid_pool=valid_pool,epoch_counts=epoch_counts,validation_screen=describe(data['valid']),updates=target_steps,config=CFG),indent=2),flush=True)
    if not a.execute:return
    require(a.budget_minutes is not None and a.budget_minutes>0,'Explicit positive runtime budget required')
    require(a.validation_bases is not None,'Explicit validation base count required')
    if not (a.eval_only or a.preflight_only):require(a.epochs is not None and a.examples_per_epoch is not None,'Explicit epochs and examples per epoch required')
    adapter=a.eval_adapter if a.eval_only else a.warm_start
    if adapter:
        require((adapter/'adapter_config.json').is_file() and (adapter/'adapter_model.safetensors').is_file(),'Adapter weights/config unavailable')
        ac=read(adapter/'adapter_config.json');require(ac.get('r')==16 and ac.get('lora_alpha')==32 and abs(ac.get('lora_dropout',0)-.05)<1e-6,'Unexpected adapter configuration')
        adapter_hashes={f:sha(adapter/f) for f in ('adapter_config.json','adapter_model.safetensors')}
    else:adapter_hashes={}
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
    import torch,numpy as np,bitsandbytes as bnb,importlib.metadata as md
    from transformers import get_cosine_schedule_with_warmup,StoppingCriteria,StoppingCriteriaList
    from modeling import load_model,seed_all,to_cuda,assistant_ce,normalize_grads
    versions={k:md.version(k) for k in ('transformers','peft','torch','torchvision','bitsandbytes','accelerate')}
    require(versions=={'transformers':'4.57.3','peft':'0.18.0','torch':'2.8.0+cu128','torchvision':'0.23.0+cu128','bitsandbytes':'0.48.2','accelerate':'1.11.0'},f'Unexpected environment {versions}')
    a.out.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+a.budget_minutes*60
    mf={'schema':'phase4-run-v1','revision':REV,'config':CFG,'dataset':str(a.dataset.resolve()),'dataset_hashes':hashes,'versions':versions,'code_hashes':{f:sha(ROOT/f) for f in ('train.py','evaluate.py','execution_data.py','modeling.py','prompts.py','prepare.py','core.py','sampling.py','build_evidence.py','sample_frames.py','telemetry.py')},'remote':a.remote,'eval_adapter':str(a.eval_adapter.resolve()) if a.eval_adapter else None,'warm_start':str(adapter.resolve()) if adapter else None,'adapter_hashes':adapter_hashes,'mode':'preflight' if a.preflight_only else 'eval' if a.eval_only else 'training','epoch_sample_ids':[[data['train'][i]['id'] for ep,ids in plan if ep==e for i in ids] for e in range(1,requested+1)],'validation_ids':[r['id'] for r in data['valid']],'scope':'annotation-derived supervision; synthetic edits; no held-out test'}
    lockroot=BASE/'execution';lockroot.mkdir(parents=True,exist_ok=True)
    with (lockroot/'.execution-gpu.lock').open('a') as gpu,(a.out/'worker.lock').open('a') as lk:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (a.out/'PAUSE').exists(),'Remove PAUSE before running/resuming')
        mp=a.out/'manifest.json';completed=a.out/'completed.json'
        if mp.exists():
            require(a.resume and read(mp)==mf and not a.eval_only,'Existing run requires identical --resume configuration; standalone eval needs fresh --out')
        else:
            require(not a.resume,'No run to resume');atomic(mp,mf)
            code=a.out/'code';code.mkdir(exist_ok=True)
            for name in mf['code_hashes']:shutil.copy2(ROOT/name,code/name)
            for name in ('PLAN.md','TRAINING.md','launch.sh','monitor.py','launch_worker.py','prepare.sh'):shutil.copy2(ROOT/name,code/name)
            shutil.copytree(ROOT/'reference',code/'reference',dirs_exist_ok=True)
            for split in ('train','valid'):
                dest=a.out/'dataset_snapshot'/split;dest.mkdir(parents=True,exist_ok=True)
                for name in ('inputs.jsonl','targets.jsonl','prompts.jsonl'):shutil.copy2(a.dataset/split/name,dest/name)
            for name in ('summary.json','source_inventory.json','provenance.jsonl','edit_manifests.jsonl','base_windows.jsonl','config.json','diversity_report.json'):shutil.copy2(a.dataset/name,a.out/'dataset_snapshot'/name)
        require(not completed.exists(),'Run already completed; use a fresh run directory')
        telemetry=Telemetry(a.out,'training',step=0,target_updates=target_steps,epochs=requested,updates_per_epoch=per_epoch,examples_per_epoch=CFG['examples_per_epoch'],target_examples=sum(len(ids) for _,ids in plan),validation_total=len(data['valid']),checkpoint_interval=5,remote_enabled=bool(a.remote),mode=mf['mode']);state=telemetry.state
        def status(**kw):
            telemetry.update(**kw);print(compact({k:v for k,v in state.items() if k!='metrics'}),flush=True)
        def stopped():return STOP or (a.out/'PAUSE').exists() or time.monotonic()>=deadline
        def backup(path,rel):
            if not a.remote:return True
            dest=a.remote.rstrip('/')+'/'+a.out.name+'/'+rel;logs=a.out/'backup_logs';logs.mkdir(exist_ok=True);prefix=telemetry.state['session']+'-'+rel.replace('/','_')+'-'+str(time.time_ns());log=logs/(prefix+'-copy.jsonl');status(phase='backup',backup=f'uploading {rel}',backup_operation='copy',backup_log=str(log),backup_started=time.time(),backup_rel=rel)
            try:
                with log.open('a') as f:
                    subprocess.run(['rclone','copy',str(path),dest,'--immutable','--transfers','4','--checkers','4','--use-json-log','--stats','5s','--stats-log-level','NOTICE'],stdout=f,stderr=f,check=True,timeout=600)
                log=logs/(prefix+'-verify.jsonl');status(backup_operation='verify',backup=f'verifying {rel}',backup_log=str(log))
                with log.open('a') as f:
                    subprocess.run(['rclone','check',str(path),dest,'--one-way','--use-json-log','--stats','5s','--stats-log-level','NOTICE'],stdout=f,stderr=f,check=True,timeout=600)
                append(a.out/'backups.jsonl',{'path':rel,'destination':dest,'status':'verified','time':time.time()});status(backup=f'verified {rel}');return True
            except (OSError,subprocess.SubprocessError) as ex:
                append(a.out/'backups.jsonl',{'path':rel,'destination':dest,'status':'failed','error':str(ex),'time':time.time()});status(backup=f'FAILED {rel}');return False
        def save(step):
            parent=a.out/'checkpoints';parent.mkdir(exist_ok=True);path=parent/f'step-{step:05d}'
            if path.exists():return path
            status(phase='checkpoint',operation='saving adapter, optimizer and hashes',checkpoint_step=step)
            with tempfile.TemporaryDirectory(dir=parent,prefix='.partial-') as td:
                q=Path(td)/'checkpoint';q.mkdir();model.save_pretrained(q/'adapter',safe_serialization=True);proc.save_pretrained(q/'processor')
                torch.save({'step':step,'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},q/'trusted_local_state.pt')
                atomic(q/'manifest.json',mf);atomic(q/'hashes.json',{str(f.relative_to(q)):sha(f) for f in sorted(q.rglob('*')) if f.is_file()});os.rename(q,path)
            status(last_checkpoint=str(path),operation='checkpoint saved',checkpoint_saved_at=time.time());return path
        def evaluate(tag,disabled=False):
            model.eval();folder=a.out/'validation'/tag;cases=[];eos=enc.eos;status(phase='validation',tag=tag,validation_done=0,validation_total=len(data['valid']),operation='opening validation cases')
            class Watch(StoppingCriteria):
                def __init__(self,n):self.n=n;self.last=0
                def __call__(self,input_ids,scores,**kw):
                    now=time.monotonic()
                    if now-self.last>=5:
                        telemetry.beat(generated_current=input_ids.shape[1]-self.n);self.last=now
                    return torch.full((input_ids.shape[0],),stopped(),dtype=torch.bool,device=input_ids.device)
            ctx=model.disable_adapter() if disabled else contextlib.nullcontext()
            with ctx,torch.inference_mode():
                for j,row in enumerate(data['valid'],1):
                    dest=folder/'cases'/f"{row['id']}.json"
                    if dest.exists():cases.append(read(dest));status(validation_done=j,current=row['id'],condition=row['provenance']['condition'],view=row['provenance']['view'],operation='reusing completed case');continue
                    if stopped():return None
                    status(phase='validation',tag=tag,current=row['id'],condition=row['provenance']['condition'],view=row['provenance']['view'],validation_done=j-1,validation_total=len(data['valid']),generated_current=0,operation='media loading / preprocessing',input_tokens=None,visual_tokens=None,supervised_tokens=None)
                    t=time.monotonic();b=to_cuda(enc.encode(row,False));torch.cuda.synchronize();prep=time.monotonic()-t;n=b['input_ids'].shape[1];t=time.monotonic()
                    status(operation='generation',input_tokens=n,visual_tokens=0 if a.text_only else len(row['input']['frames'])*432);y=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=enc.cap,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([Watch(n)]));torch.cuda.synchronize();elapsed=time.monotonic()-t;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=enc.cap else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    if term=='interrupted':atomic(folder/'interrupted'/f"{row['id']}.json",{'raw_response':raw,'generated_token_ids':tail});return None
                    pred,strict=parse(raw,row['input']['interval']);case={'example_id':row['id'],'video_id':row['input']['video_id'],'interval':row['input']['interval'],'raw_response':raw,'schema_valid':strict,'generated_token_ids':tail,'generated_tokens':len(tail),'termination':term,'prediction':pred,'reference':row['target'],'score':score(pred,row['target']['steps'],strict,row,completed=ended),**case_meta(row),'difficulty':row['difficulty'],'generation_s':elapsed,'prepare_s':prep,'input_tokens':n};legacy=project_legacy(raw,row['input']['interval']);
                    if legacy is not None:case['legacy_projected_prediction']=legacy;case['legacy_projected_score']=score(legacy,row['target']['steps'],False,row)
                    atomic(dest,case);cases.append(case);del b,y
                    status(validation_done=j,last_case={'id':row['id'],'termination':term,'strict':strict,'tokens':len(tail),'seconds':round(elapsed,2)})
            met=aggregate(cases);atomic(folder/'metrics.json',met);status(tag=tag,metrics=met);return met
        try:
            ck=None;start=0
            if a.resume:
                cps=sorted((a.out/'checkpoints').glob('step-*'));ck=cps[-1] if cps else None
                if ck:
                    require(read(ck/'manifest.json')==mf,'Checkpoint manifest mismatch')
                    for n,h in read(ck/'hashes.json').items():require(sha(ck/n)==h,f'Checkpoint hash mismatch {n}')
                    start=int(ck.name.split('-')[-1]);require(start<=target_steps,'Resume target precedes checkpoint')
                    for log in ('updates.jsonl','microbatches.jsonl'):
                        path=a.out/log
                        if path.exists():
                            shutil.copy2(path,a.out/f'{log}.before-resume-{telemetry.state["session"]}');raw=path.read_text();lines=[];parts=raw.splitlines()
                            for j,line in enumerate(parts):
                                if not line.strip():continue
                                try:r=json.loads(line)
                                except ValueError:
                                    if j==len(parts)-1 and not raw.endswith('\n'):continue
                                    raise
                                if r['step']<=start:lines.append(line)
                            tmp=path.with_suffix('.resume.tmp');tmp.write_text(''.join(l+'\n' for l in lines));os.replace(tmp,path)
            seed_all(CFG['seed']);status(step=start,phase='loading');model,proc,audit=load_model(REV,CFG['attention'],True,not a.eval_only,str(ck/'adapter') if ck else str(adapter) if adapter else None,CFG);atomic(a.out/'model_audit.json',audit)
            cache=a.out/'processor_cache' if a.processor_cache else None
            status(phase='preprocessing',operation='tokenizing targets',completed=0,total=sum(map(len,data.values())));lens={};tokenized=0
            for sp,d in data.items():
                lens[sp]=[]
                for r in d:
                    lens[sp].append(len(proc.tokenizer.encode(compact(r['target']),add_special_tokens=False))+1);tokenized+=1
                    if tokenized%50==0 or tokenized==sum(map(len,data.values())):status(completed=tokenized,current=r['id'])
            target_lengths={r['id']:n for sp,d in data.items() for r,n in zip(d,lens[sp])}
            # Use training lengths only to set the shared generation ceiling.
            cap=max(CFG['cap'],math.ceil(max(lens['train'])/128)*128);require(cap<=CFG['max_cap'],f'Training target exceeds maximum cap: {cap}');enc=Encoder(proc,a.dataset,cache,cap,CFG['max_tokens'],text_only=a.text_only);atomic(a.out/'target_tokens.json',{'cap':cap,'train_max':max(lens['train']),'valid_max':max(lens['valid']),'valid_over_cap':sum(n>cap for n in lens['valid']),'train_total':sum(lens['train'])})
            if not (a.out/'validation/B0/metrics.json').exists():
                status(phase='baseline',tag='B0',operation='deterministic specialist evaluation');baseline_cases(data['valid'],a.out/'validation/B0',progress=lambda j,n,row: status(validation_done=j,validation_total=n,current=row['id'],condition=row['provenance']['condition']))
            if a.eval_only:
                met=evaluate('adapter' if a.eval_adapter else 'M0');status(phase='completed' if met else 'paused');return
            params=[p for p in model.parameters() if p.requires_grad];opt=bnb.optim.AdamW8bit(params,lr=CFG['lr'],betas=(CFG['beta1'],CFG['beta2']),weight_decay=CFG['weight_decay']);sched=get_cosine_schedule_with_warmup(opt,math.ceil(len(plan)*CFG['warmup_fraction']),len(plan))
            if ck:
                z=torch.load(ck/'trusted_local_state.pt',map_location='cpu',weights_only=False);require(z['step']==start,'Checkpoint step mismatch');opt.load_state_dict(z['optimizer']);sched.load_state_dict(z['scheduler']);random.setstate(z['python_rng']);np.random.set_state(z['numpy_rng']);torch.set_rng_state(z['torch_rng']);torch.cuda.set_rng_state_all(z['cuda_rng']);del z
            else:
                # Single real forward/backward smoke pass, no update. Restore seed for training.
                row=max(data['train'],key=lambda r:len(r['input']['frames']));status(phase='smoke',current=row['id'],condition=row['provenance']['condition'],view=row['provenance']['view']);model.train();
                for name,module in model.named_modules():
                    if name.endswith('.visual'):module.eval()
                torch.cuda.reset_peak_memory_stats();status(operation='media loading / preprocessing');b=to_cuda(enc.encode(row,True));status(operation='forward/backward',input_tokens=b['input_ids'].shape[1],visual_tokens=len(row['input']['frames'])*432);loss,n=assistant_ce(model,b);require(torch.isfinite(loss).item() and n>0,'Nonfinite smoke loss');loss.backward();require(any(p.grad is not None and torch.count_nonzero(p.grad).item()>0 for p in params),'No smoke gradients');opt.zero_grad(set_to_none=True);del b,loss;seed_all(CFG['seed']);atomic(a.out/'smoke.json',{'id':row['id'],'supervised_tokens':n,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'frames':len(row['input']['frames']),'passed':True})
            if a.preflight_only:status(phase='preflight_complete');return
            if not (a.out/'validation/E3/metrics.json').exists():
                require(start==0,'Baseline missing after updates');met=evaluate('E3')
                if met is None:status(phase='paused');return
            def finish_epoch(step):
                ep=step//per_epoch;cp=a.out/'checkpoints'/f'step-{step:05d}';require(cp.is_dir(),'Missing epoch checkpoint');rel='checkpoints/'+cp.name
                verified={r['path'] for r in [json.loads(l) for l in (a.out/'backups.jsonl').read_text().splitlines()] if r['status']=='verified'} if (a.out/'backups.jsonl').exists() else set()
                if rel not in verified:backup(cp,rel)
                tag=f'epoch-{ep:02d}';path=a.out/'validation'/tag/'metrics.json';met=read(path) if path.exists() else evaluate(tag)
                if met is None:return False
                status(phase='epoch_complete',step=step,epoch=ep,metrics=met)
                old=read(a.out/'validation/E3/metrics.json')['by_condition'].get('original',{}).get('step',{}).get('0.5',{}).get('f1');new=met['by_condition'].get('original',{}).get('step',{}).get('0.5',{}).get('f1')
                if a.stop_on_ordinary_drop is not None and old is not None and new is not None and old-new>a.stop_on_ordinary_drop:status(phase='ordinary_performance_guard',ordinary_e3=old,ordinary_current=new);return False
                return True
            if start and start%per_epoch==0:
                if not finish_epoch(start):status(phase='paused');return
            for step in range(start+1,target_steps+1):
                if stopped():
                    if step>1:save(step-1)
                    status(phase='paused');return
                ep,ids=plan[step-1];model.train()
                for name,module in model.named_modules():
                    if name.endswith('.visual'):module.eval()
                opt.zero_grad(set_to_none=True);nt=0;total=0.;begin=time.monotonic()
                for j,i in enumerate(ids,1):
                    row=data['train'][i];status(phase='training',step=step-1,active_step=step,epoch=ep,micro=j,micro_total=len(ids),current=row['id'],condition=row['provenance']['condition'],view=row['provenance']['view'],operation='media loading / preprocessing',input_tokens=None,visual_tokens=None,supervised_tokens=None);t=time.monotonic();b=to_cuda(enc.encode(row,True));torch.cuda.synchronize();prep=time.monotonic()-t;status(operation='forward',input_tokens=b['input_ids'].shape[1],visual_tokens=len(row['input']['frames'])*432,supervised_tokens=target_lengths[row['id']]);t=time.monotonic();loss,n=assistant_ce(model,b);require(torch.isfinite(loss).item() and n>0,'Nonfinite/empty loss');status(operation='backward');loss.backward();torch.cuda.synchronize();val=float(loss.detach());nt+=n;total+=val;append(a.out/'microbatches.jsonl',{'step':step,'epoch':ep,'id':row['id'],'loss':val/n,'tokens':n,'input_tokens':b['input_ids'].shape[1],'visual_tokens':len(row['input']['frames'])*432,'condition':row['provenance']['condition'],'prepare_s':prep,'forward_backward_s':time.monotonic()-t});del b,loss
                status(operation='optimizer update');normalize_grads(params,nt);gn=torch.nn.utils.clip_grad_norm_(params,CFG['grad_clip'],error_if_nonfinite=True);lr=opt.param_groups[0]['lr'];opt.step();sched.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize();append(a.out/'updates.jsonl',{'step':step,'epoch':ep,'loss':total/nt,'tokens':nt,'lr':lr,'gradient_norm':float(gn),'seconds':time.monotonic()-begin});status(step=step,loss=total/nt,lr=lr,gradient_norm=float(gn),update_tokens=nt,operation='update complete')
                if step%5==0 or step%per_epoch==0 or stopped():save(step)
                if step%per_epoch==0:
                    if not finish_epoch(step):status(phase='paused');return
                if stopped():status(phase='paused');return
            mets={ep:read(a.out/'validation'/f'epoch-{ep:02d}'/'metrics.json') for ep in range(1,target_steps//per_epoch+1)};best=max(mets,key=lambda ep:(rank(mets[ep]),-ep));base=read(a.out/'validation/E3/metrics.json');summary={'updates':target_steps,'best_epoch':best,'best_checkpoint':str(a.out/'checkpoints'/f'step-{best*per_epoch:05d}'/'adapter'),'B0':read(a.out/'validation/B0/metrics.json'),'E3':base,'epochs':mets,'improved_over_e3_by_selection_rule':rank(mets[best])>rank(base),'selection_rule':'step F1@0.5, object F1, strict valid count, EOS count, earlier epoch; descriptive lexical overlap not factual accuracy'};atomic(a.out/'selection.json',summary)
            status(phase='packaging',operation='assembling report');report=a.out/f'report-epoch-{target_steps//per_epoch}';report.mkdir(exist_ok=True)
            for name in ('manifest.json','model_audit.json','selection.json','target_tokens.json','smoke.json','updates.jsonl','microbatches.jsonl','backups.jsonl','events.jsonl'):
                if (a.out/name).exists():shutil.copy2(a.out/name,report/name)
            for name in ('validation','dataset_snapshot','code'):shutil.copytree(a.out/name,report/name,dirs_exist_ok=True)
            if (a.out/'backup_logs').exists():shutil.copytree(a.out/'backup_logs',report/'backup_logs',dirs_exist_ok=True)
            ok=backup(report,report.name);atomic(completed,{**summary,'report':str(report),'report_backup_verified':ok if a.remote else None});status(phase='completed',step=target_steps,selected_epoch=best,report_backup_verified=ok if a.remote else None)
        except BaseException as exc:
            atomic(a.out/'error.json',{'error':repr(exc),'traceback':traceback.format_exc(),'state':state});status(phase='error',error=repr(exc));raise
if __name__=='__main__':main()
