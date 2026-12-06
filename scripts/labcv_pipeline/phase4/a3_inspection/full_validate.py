#!/usr/bin/env python3
"""Full matched Phase IV validation. No optimizer or training. CPU plan by default."""
import argparse, collections, fcntl, gc, math, importlib.metadata as md, json, os, signal, time, traceback
from pathlib import Path
from execution_data import require, atomic, sha, rows, Encoder
from evaluate import parse, project_legacy, score, aggregate, baseline_cases, case_meta
from telemetry import Telemetry

ROOT=Path(__file__).resolve().parent
BASE=Path(os.getenv('BASE','/mnt/disks/labcv'))
TAGS=('E3','epoch-01','epoch-02')
STOP=False

def read(p):return json.loads(Path(p).read_text())
def stop(*_):
    global STOP
    STOP=True

def snapshot(source):
    """Validate the exact run's metadata, without reading any media or weights."""
    mf=read(source/'manifest.json');snap=source/'dataset_snapshot'
    require(sha(source/'manifest.json')==(ROOT/'source_manifest.sha256').read_text().strip(),'Wrong source run manifest')
    require(read(source/'completed.json')['updates']==100,'Source run is not the completed 100-update run')
    for name,h in mf['dataset_hashes'].items():
        if not name.startswith('frames/'):
            require(sha(snap/name)==h,f'Archived metadata changed: {name}')
    for name in ('execution_data.py','evaluate.py','modeling.py','prompts.py','core.py','build_evidence.py','sampling.py','prepare.py','sample_frames.py'):
        require(sha(ROOT/name)==mf['code_hashes'][name],f'Historical code mismatch: {name}')
    for name in ('protocols.json','finebio_vocabulary_v1.json'):
        require(sha(ROOT/'reference'/name)==sha(source/'code/reference'/name),f'Vocabulary/SOP mismatch: {name}')
    xs,ys,ps=[rows(snap/'valid'/f'{k}.jsonl') for k in ('inputs','targets','prompts')]
    prov={r['example_id']:r for r in rows(snap/'provenance.jsonl') if r['split']=='valid'}
    data=[];seen=set()
    for x,y,p in zip(xs,ys,ps):
        eid=x['example_id'];require(eid==y['example_id']==p['example_id'] and eid not in seen and x['split']=='valid','Invalid validation alignment');seen.add(eid)
        data.append(dict(id=eid,input=x,target=y['target'],prompt={k:p[k] for k in ('system','user_text')},difficulty=y.get('selection_difficulty',0),provenance=prov[eid]))
    require(len(xs)==len(ys)==len(ps)==len(data)==136 and seen==set(prov),'Unexpected validation count')
    require(len({r['provenance']['base_id'] for r in data})==45 and len({r['input']['video_id'] for r in data})==23,'Unexpected validation coverage')
    pairs=collections.Counter(r['provenance']['exact_evidence_pair'] for r in data if r['provenance'].get('exact_evidence_pair'))
    require(len(pairs)==12 and set(pairs.values())=={2},'Counterfactual pair coverage mismatch')
    require(len(mf['validation_ids'])==35 and set(mf['validation_ids'])<=seen,'Original screen mismatch')
    return mf,data

def verify_media(dataset,mf,data):
    require(read(dataset/'summary.json')['status']=='frames_materialized','Dataset media not complete')
    for name,h in mf['dataset_hashes'].items():
        if name.startswith('frames/train/'):continue
        require(sha(dataset/name)==h,f'Live dataset/receipt differs from source run: {name}')
    paths=set()
    for row in data:
        for f in row['input']['frames']:
            rel=f['path'];p=dataset/rel
            require(p.resolve().is_relative_to(dataset.resolve()) and p.is_file(),f'Missing/unsafe frame: {rel}');paths.add(rel)
    return len(paths)

def adapter_paths(source,mf):
    return {'E3':Path(mf['warm_start']), 'epoch-01':source/'checkpoints/step-00050/adapter','epoch-02':source/'checkpoints/step-00100/adapter'}

def adapter_checks(source,mf,paths):
    result={}
    for tag,path in paths.items():
        if tag=='E3':expected=mf['adapter_hashes']
        else:
            cp=path.parent;require(read(cp/'manifest.json')==mf,f'{tag} checkpoint manifest mismatch')
            expected={k.split('/',1)[1]:h for k,h in read(cp/'hashes.json').items() if k.startswith('adapter/')}
        require({'adapter_config.json','adapter_model.safetensors'}<=set(expected),f'{tag}: missing hashes')
        for k,h in expected.items():require(sha(path/k)==h,f'{tag}: adapter hash mismatch {k}')
        result[tag]=expected
    return result

def same_score(a,b):
    a=json.loads(json.dumps(a))
    return set(a)==set(b) and all(math.isclose(v,b[k],rel_tol=1e-12,abs_tol=1e-12) if isinstance(v,float) and isinstance(b[k],(int,float)) else v==b[k] for k,v in a.items())

def check_case(c,row):
    require(c['example_id']==row['id'] and c['reference']==row['target'] and c['interval']==row['input']['interval'],'Case/reference mismatch')
    require(all(c.get(k)==v for k,v in case_meta(row).items()),'Case provenance mismatch')
    require(c['termination'] in ('eos','generation_limit'),'Cannot reuse interrupted case')
    p,s=parse(c['raw_response'],row['input']['interval']);require(p==c['prediction'] and s==c['schema_valid'],'Case parse mismatch')
    # Recompute with the unchanged scorer; never trust saved aggregate metrics alone.
    require(same_score(score(p,row['target']['steps'],s,row,completed=c['termination']=='eos'),c['score']),'Case score mismatch')
    legacy=project_legacy(c['raw_response'],row['input']['interval'])
    if legacy is not None:require(c.get('legacy_projected_prediction')==legacy and same_score(score(legacy,row['target']['steps'],False,row,completed=True),c.get('legacy_projected_score',{})),'Legacy projection mismatch')
    return c

def screen_cases(source,mf,data):
    byid={r['id']:r for r in data};out={}
    for tag in TAGS:
        folder=source/'validation'/tag/'cases';files={p.stem:p for p in folder.glob('*.json')}
        require(set(files)==set(mf['validation_ids']),f'{tag}: incomplete original screen')
        out[tag]={eid:check_case(read(p),byid[eid]) for eid,p in files.items()}
    return out

def plan_info(data,screen,reuse):
    return {'records':len(data),'base_windows':len({r['provenance']['base_id'] for r in data}),'recordings':len({r['input']['video_id'] for r in data}),'conditions':dict(collections.Counter(r['provenance']['condition'] for r in data)),'exact_evidence_pairs':12,'reused_per_checkpoint':{tag:len(screen[tag]) if reuse else 0 for tag in TAGS},'new_generations':sum(len(data)-(len(screen[tag]) if reuse else 0) for tag in TAGS),'optimizer_updates':0}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=BASE/'phase4/runs/p4-v1');p.add_argument('--dataset',type=Path);p.add_argument('--out',type=Path,default=BASE/'phase4/runs/p4-full-validation');p.add_argument('--execute',action='store_true');p.add_argument('--budget-minutes',type=float);p.add_argument('--rerun-screen',action='store_true');p.add_argument('--remote',default='');a=p.parse_args()
    source=a.source.resolve();out=a.out.resolve();require(out.is_relative_to((BASE/'phase4/runs').resolve()) and out!=(BASE/'phase4/runs').resolve() and not out.is_relative_to(source) and not source.is_relative_to(out),'Use separate evaluation run directory')
    mf,data=snapshot(source);dataset=(a.dataset or Path(mf['dataset'])).resolve();require(not out.is_relative_to(dataset) and not dataset.is_relative_to(out),'Do not write into dataset')
    screen=screen_cases(source,mf,data);reuse=not a.rerun_screen;plan=plan_info(data,screen,reuse);print(json.dumps(plan,indent=2),flush=True)
    if not a.execute:
        print(json.dumps({'unique_frame_paths':verify_media(dataset,mf,data),'verified_adapters':list(adapter_checks(source,mf,adapter_paths(source,mf))), 'environment':{k:md.version(k) for k in mf['versions']}},indent=2),flush=True);require({k:md.version(k) for k in mf['versions']}==mf['versions'],'Pinned environment mismatch');return
    require(a.budget_minutes is not None and a.budget_minutes>0,'Positive explicit evaluation budget required')
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop);deadline=time.monotonic()+a.budget_minutes*60
    out.mkdir(parents=True,exist_ok=True);lockroot=BASE/'execution';lockroot.mkdir(parents=True,exist_ok=True)
    with (lockroot/'.execution-gpu.lock').open('a') as gpu,(out/'worker.lock').open('a') as lk:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (out/'PAUSE').exists(),'Remove PAUSE before resuming')
        if (out/'manifest.json').exists():
            old=read(out/'manifest.json');require(old.get('schema')=='phase4-full-validation-v1' and old.get('source_manifest_hash')==sha(source/'manifest.json'),'Refusing to modify another run')
        else:
            require(not any(p.name not in ('worker.lock','status.json','events.jsonl','error.json') for p in out.iterdir()),'Output is not an empty evaluation directory')
        t=Telemetry(out,'evaluation',mode='eval',validation_total=len(data),evaluation_tags=list(TAGS),evaluation_total=len(data)*len(TAGS));t.update(phase='preprocessing',operation='Verifying source dataset and checkpoint hashes')
        def stopped():return STOP or (out/'PAUSE').exists() or time.monotonic()>=deadline
        try:
            frames=verify_media(dataset,mf,data);paths=adapter_paths(source,mf);hashes=adapter_checks(source,mf,paths)
            versions={k:md.version(k) for k in mf['versions']};require(versions==mf['versions'],f'Pinned environment mismatch: {versions}')
            cap=read(source/'target_tokens.json')['cap'];require(cap==1024,'Unexpected source generation ceiling')
            manifest={'schema':'phase4-full-validation-v1','source_run':str(source),'source_manifest_hash':sha(source/'manifest.json'),'dataset':str(dataset),'dataset_hashes':mf['dataset_hashes'],'adapter_paths':{k:str(v) for k,v in paths.items()},'adapter_hashes':hashes,'versions':versions,'revision':mf['revision'],'config':{'cap':cap,'max_tokens':mf['config']['max_tokens'],'attention':mf['config']['attention'],'seed':mf['config']['seed']},'validation_ids':[r['id'] for r in data],'evaluation_tags':list(TAGS),'plan':plan,'reuse_screen':reuse,'screen_hashes':{tag:{eid:sha(source/'validation'/tag/'cases'/f'{eid}.json') for eid in screen[tag]} for tag in TAGS} if reuse else {},'code_hashes':{p.name:sha(p) for p in sorted(ROOT.glob('*.py'))},'remote':a.remote,'unique_frame_paths':frames,'scope':'full prepared development validation; no official test'}
            mp=out/'manifest.json'
            if mp.exists():require(read(mp)==manifest,'Resume manifest mismatch; use a fresh --out')
            else:atomic(mp,manifest)
            if (out/'completed.json').exists():t.update(phase='completed',operation='Already completed');return
            import shutil
            code=out/'code';code.mkdir(exist_ok=True)
            for p in ROOT.glob('*.py'):shutil.copy2(p,code/p.name)
            for p in ('launch.sh','source_manifest.sha256'):shutil.copy2(ROOT/p,code/p)
            shutil.copytree(ROOT/'reference',code/'reference',dirs_exist_ok=True)
            atomic(out/'validation_set.json', [{'id':r['id'],'video_id':r['input']['video_id'],'base_id':r['provenance']['base_id'],'condition':r['provenance']['condition'],'view':r['provenance']['view'],'in_original_screen':r['id'] in mf['validation_ids'],'exact_evidence_pair':r['provenance'].get('exact_evidence_pair')} for r in data])
            t.update(phase='baseline',tag='B0',operation='Deterministic full-pool scoring');baseline_cases(data,out/'validation/B0')
            # Copy and mark only source screen cases; independently generated cases remain untouched on resume.
            if reuse:
                for tag in TAGS:
                    for eid,c in screen[tag].items():
                        dest=out/'validation'/tag/'cases'/f'{eid}.json';record=dict(c,evaluation_origin='reused_training_screen')
                        if dest.exists():require(read(dest)==record,'Reused case differs on resume')
                        else:atomic(dest,record)
            byid={r['id']:r for r in data}
            import torch
            from transformers import StoppingCriteria,StoppingCriteriaList
            from modeling import load_model,seed_all,to_cuda
            for tag in TAGS:
                folder=out/'validation'/tag;cases={}
                for f in (folder/'cases').glob('*.json'):
                    require(f.stem in byid,'Unexpected case in resume output');cases[f.stem]=check_case(read(f),byid[f.stem])
                if len(cases)<len(data):
                    if stopped():t.update(phase='paused',operation='Budget or pause requested');return
                    t.update(phase='loading',tag=tag,operation='Loading frozen adapter',validation_done=len(cases));seed_all(mf['config']['seed'])
                    model,proc,audit=load_model(mf['revision'],mf['config']['attention'],True,False,str(paths[tag]),mf['config']);require(audit['trainable_parameters']==0,'Evaluation must have zero trainable parameters');atomic(folder/'model_audit.json',audit)
                    enc=Encoder(proc,dataset,None,cap,mf['config']['max_tokens']);eos=enc.eos
                    class Watch(StoppingCriteria):
                        def __init__(self,n):self.n=n;self.last=0
                        def __call__(self,input_ids,scores,**kw):
                            now=time.monotonic()
                            if now-self.last>=3:t.beat(generated_current=input_ids.shape[1]-self.n);self.last=now
                            return torch.full((input_ids.shape[0],),stopped(),dtype=torch.bool,device=input_ids.device)
                    with torch.inference_mode():
                        for row in data:
                            eid=row['id']
                            if eid in cases:continue
                            if stopped():t.update(phase='paused',operation='Budget or pause requested');return
                            t.update(phase='validation',tag=tag,current=eid,condition=row['provenance']['condition'],view=row['provenance']['view'],validation_done=len(cases),generated_current=0,operation='Encoding frames')
                            begin=time.monotonic();b=to_cuda(enc.encode(row,False));torch.cuda.synchronize();prep=time.monotonic()-begin;n=b['input_ids'].shape[1];begin=time.monotonic();t.update(operation='Generating',input_tokens=n,visual_tokens=432*len(row['input']['frames']))
                            y=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=cap,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([Watch(n)]));torch.cuda.synchronize();elapsed=time.monotonic()-begin;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=cap else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                            if term=='interrupted':
                                atomic(folder/'interrupted'/f'{eid}.json',dict(raw_response=raw,generated_token_ids=tail));require(stopped(),'Generation terminated unexpectedly');t.update(phase='paused',operation='Interrupted case will be retried');return
                            pred,strict=parse(raw,row['input']['interval']);case=dict(example_id=eid,video_id=row['input']['video_id'],interval=row['input']['interval'],raw_response=raw,schema_valid=strict,generated_token_ids=tail,generated_tokens=len(tail),termination=term,prediction=pred,reference=row['target'],score=score(pred,row['target']['steps'],strict,row,completed=ended),**{k:v for k,v in case_meta(row).items() if k!='video_id'},difficulty=row['difficulty'],generation_s=elapsed,prepare_s=prep,input_tokens=n,evaluation_origin='new_generation')
                            legacy=project_legacy(raw,row['input']['interval'])
                            if legacy is not None:case.update(legacy_projected_prediction=legacy,legacy_projected_score=score(legacy,row['target']['steps'],False,row))
                            atomic(folder/'cases'/f'{eid}.json',case);cases[eid]=case;del b,y
                            t.update(validation_done=len(cases),last_case=dict(id=eid,termination=term,strict=strict,tokens=len(tail),seconds=round(elapsed,2)),operation='Case saved')
                    del enc,model,proc;gc.collect();torch.cuda.empty_cache()
                require(set(cases)==set(byid),'Incomplete validation')
                atomic(folder/'metrics.json',aggregate([cases[r['id']] for r in data]));t.update(phase='validation_complete_checkpoint',tag=tag,operation='Metrics saved')
            metrics={tag:read(out/'validation'/tag/'metrics.json') for tag in ('B0',*TAGS)}
            summary={'plan':plan,'metrics':metrics,'generation_origins':{tag:dict(collections.Counter(read(f)['evaluation_origin'] for f in (out/'validation'/tag/'cases').glob('*.json'))) for tag in TAGS},'scope':'development validation, annotation-derived; reused cases are historical generations, not fresh reruns'}
            summary['previously_unevaluated_validation_subset']={tag:aggregate([read(out/'validation'/tag/'cases'/f'{r["id"]}.json') for r in data if r['id'] not in mf['validation_ids']]) for tag in ('B0',*TAGS)}
            atomic(out/'comparison.json',summary)
            if a.remote:
                import subprocess
                target=a.remote.rstrip('/')+'/'+out.name;t.update(phase='backup',operation='Uploading validation results')
                # Only immutable result payload; exclude volatile status and logs.
                try:
                    for name in ('manifest.json','comparison.json'):
                        subprocess.run(['rclone','copyto',str(out/name),target+'/'+name,'--immutable'],check=True,timeout=600)
                    subprocess.run(['rclone','copy',str(out/'validation'),target+'/validation','--immutable'],check=True,timeout=600)
                    subprocess.run(['rclone','check',str(out/'validation'),target+'/validation','--one-way'],check=True,timeout=600)
                    from execution_data import append
                    append(out/'backups.jsonl',dict(path='validation',destination=target+'/validation',status='verified',time=time.time()));summary['validation_backup_verified']=True
                except (OSError,subprocess.SubprocessError) as exc:
                    from execution_data import append
                    append(out/'backups.jsonl',dict(path='validation',destination=target+'/validation',status='failed',error=str(exc),time=time.time()));summary['validation_backup_verified']=False
            atomic(out/'completed.json',summary);t.update(phase='completed',operation='All validation metrics saved')
        except BaseException as exc:
            atomic(out/'error.json',dict(error=repr(exc),traceback=traceback.format_exc()));t.update(phase='error',error=repr(exc));raise
if __name__=='__main__':main()
