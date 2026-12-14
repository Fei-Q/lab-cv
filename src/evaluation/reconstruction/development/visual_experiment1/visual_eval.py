#!/usr/bin/env python3
"""Fixed 50-case native-video comparison. No training, no changes to source artifacts."""
import argparse, collections, fcntl, gc, importlib.metadata as md, json, math, os, shutil, signal, time, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from execution_data import require, atomic, sha, rows
from full_validate import snapshot, check_case, same_score, read
from evaluate import baseline, score, match, iou, parse, aggregate, case_meta
from telemetry import Telemetry
from visual_media import CONFIGS, FPS, frame_plan, probe, decode, make_jobs, load_rgb, native_prompt, expected_tokens, encode
ROOT=Path(__file__).resolve().parent; SUB=ROOT/'subset'; BASE=Path(os.getenv('BASE','/mnt/disks/labcv')); STOP=False

def stop(*_):
    global STOP; STOP=True

def data_check(source,check_runtime=True):
    mf,full=snapshot(source);ids=read(SUB/'case_ids.json');by={r['id']:r for r in full};require(len(ids)==len(set(ids))==50 and set(ids)<=set(by),'Wrong subset')
    data=[by[i] for i in ids];req={x['id']:x for x in read(SUB/'media_requests.json')};edits={x['media_id']:x for x in rows(SUB/'edit_manifests.jsonl')};require(len(req)==50 and len(edits)==38,'Wrong media subset')
    for f,k in [('inputs','input'),('targets','target'),('prompts','prompt'),('provenance','provenance')]:
        d={x['example_id']:x for x in rows(SUB/(f+'.jsonl'))};require(set(d)==set(ids),f'Subset {f} count mismatch')
        for r in data:
            q=d[r['id']];q=q['target'] if k=='target' else {k:q[k] for k in ('system','user_text')} if k=='prompt' else q
            require(q==r[k],f'Subset {f} mismatch {r["id"]}')
    original_edits={x['media_id']:x for x in rows(source/'dataset_snapshot/edit_manifests.jsonl')}
    for mid,m in edits.items():require(m==original_edits[mid],f'Edit metadata changed {mid}')
    baseline_cases={k:{} for k in ('B0','V0')}
    for r in data:
        i=r['id'];q=req[i];m=edits[q['media_id']];require(q['interval']==r['input']['interval']==m['window'] and q['media_id']==r['provenance']['media_id'] and q['video_id']==r['input']['video_id']==m['video_id'] and q['source_fps']==m['source_fps']==str(FPS),'Media/request mismatch')
        c=read(SUB/'baseline/B0'/f'{i}.json');pred=baseline(r);require(c['prediction']==pred and c['reference']==r['target'] and same_score(score(pred,r['target']['steps'],True,r),c['score']),'B0 mismatch');baseline_cases['B0'][i]=c
        baseline_cases['V0'][i]=dict(check_case(read(SUB/'baseline/epoch-02'/f'{i}.json'),r),visual_tokens=432*len(r['input']['frames']),frames=len(r['input']['frames']),width=768,height=576,configuration='V0')
    if not check_runtime:return mf,data,req,edits,baseline_cases,None,{}
    adapter=source/'checkpoints/step-00100/adapter';require(read(adapter.parent/'manifest.json')==mf,'Checkpoint manifest mismatch');hashes={k[8:]:v for k,v in read(adapter.parent/'hashes.json').items() if k.startswith('adapter/')};require({'adapter_config.json','adapter_model.safetensors'}<=set(hashes),'Missing adapter hashes')
    for k,h in hashes.items():require(sha(adapter/k)==h,'E2 adapter hash mismatch '+k)
    require({k:md.version(k) for k in mf['versions']}==mf['versions'],'Environment differs from historical run')
    return mf,data,req,edits,baseline_cases,adapter,hashes

def recovery_detail(c,row):
    """Separate local label absence from temporal corrections; no claim of direct visual discovery."""
    ref=[x for x in row['target']['steps'] if x['time'] is not None];pred=[x for x in c['prediction'] if x['time'] is not None];b=baseline(row);old={j for _,j in match(b,ref)};new={j:i for i,j in match(pred,ref)};global_labels={x['label'] for x in row['input']['global_step_candidates']};local_labels={x['step'] for x in b};eligible=c['score']['strict'] and c['termination'] in ('eos','not_applicable');groups=collections.defaultdict(lambda:[0,0]);details=[]
    for j,r in enumerate(ref):
        if j in old:continue
        label=r['step'];same=[x for x in b if x['step']==label];ov=max([iou(x,r) for x in same]+[0]);kind='absent_local_and_global_label' if label not in local_labels and label not in global_labels else 'absent_local_label_present_global' if label not in local_labels else 'same_label_overlaps_reference' if ov>0 else 'same_label_elsewhere_in_window';hit=bool(eligible and j in new);groups[kind][1]+=1;groups[kind][0]+=hit;details.append(dict(reference_index=j,label=label,time=r['time'],kind=kind,max_baseline_same_label_iou=ov,recovered=hit,prediction=pred[new[j]] if hit else None))
    return dict(counts=dict(groups),occurrences=details)

def metrics(cases,by):
    z=aggregate(cases);g=collections.defaultdict(lambda:[0,0]);
    for c in cases:
        for k,v in recovery_detail(c,by[c['example_id']])['counts'].items():g[k]=[a+b for a,b in zip(g[k],v)]
    z['recovery_by_baseline_label_evidence']={k:{'numerator':v[0],'denominator':v[1],'rate':v[0]/v[1] if v[1] else None} for k,v in sorted(g.items())};z['mean_prepare_s']=sum(c.get('prepare_s',0) for c in cases)/len(cases);z['mean_generation_s']=sum(c.get('generation_s',0) for c in cases)/len(cases);mem=[c['peak_allocated_bytes'] for c in cases if 'peak_allocated_bytes' in c];z['max_peak_allocated_bytes']=max(mem) if mem else None
    for key in ('visual_tokens','input_tokens','frames','peak_reserved_bytes'):
        values=[c[key] for c in cases if key in c];z['mean_'+key]=sum(values)/len(values) if values else None;z['max_'+key]=max(values) if values else None
    return z

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=BASE/'phase4/runs/p4-v1');p.add_argument('--out',type=Path,default=BASE/'phase4/runs/p4-visual-exp1');p.add_argument('--configs',nargs='+',choices=list(CONFIGS),default=list(CONFIGS));p.add_argument('--prepare',action='store_true',help='CPU media preparation only');p.add_argument('--preflight-only',action='store_true',help='One full generation on largest context per feasible config');p.add_argument('--execute',action='store_true');p.add_argument('--budget-minutes',type=float);p.add_argument('--workers',type=int,default=2);p.add_argument('--remote',default='');a=p.parse_args()
    require(sum([a.prepare,a.preflight_only,a.execute])<=1,'Choose one mode');require(1<=a.workers<=4,'workers must be 1–4');require(len(set(a.configs))==len(a.configs),'Duplicate configs');require(not (a.preflight_only or a.execute) or a.budget_minutes and a.budget_minutes>0,'Explicit positive GPU budget required');source=a.source.resolve();out=a.out.resolve();require(out.is_relative_to((BASE/'phase4/runs').resolve()) and out!=(BASE/'phase4/runs').resolve() and not out.is_relative_to(source) and not source.is_relative_to(out),'Use a separate run directory')
    mf,data,req,edits,old,adapter,hashes=data_check(source);by={r['id']:r for r in data};dataset=Path(mf['dataset']);cap=read(source/'target_tokens.json')['cap'];require(cap==1024,'Generation cap mismatch');limit=mf['config']['max_tokens'];require(limit==65536,'Context limit mismatch')
    # Probe original source and verify exact original frame cache receipts before decoding.
    recordings={};source_hashes={}
    for q in req.values():
        v=q['video_id'];path=Path(q['source_video']);require(path.resolve().is_relative_to((BASE/'media/valid').resolve()),'Unexpected source video location')
        if v in recordings:continue
        rp=f'frames/valid/{v}/receipt.json';require(sha(dataset/rp)==mf['dataset_hashes'][rp],'Historical source receipt changed');rec=read(dataset/rp);h=sha(path);require(h==rec['source_sha256'],f'Source MP4 differs from historical frames: {v}');source_hashes[v]=h
        info=probe(path);require(info['native_frames']==rec['native_frame_count'],f'Source frame count differs: {v}');recordings[v]=info;print(f'Source {len(recordings)}/23: {v} {info["width"]}x{info["height"]}, hash/PTS verified',flush=True)
    # CPU processor/tokenizer only. Exact total sequence length without allocating pixel tensors.
    from transformers import AutoProcessor
    from modeling import MODEL
    proc=AutoProcessor.from_pretrained(MODEL,revision=mf['revision'],local_files_only=True,trust_remote_code=False)
    require((proc.video_processor.patch_size,proc.video_processor.temporal_patch_size,proc.video_processor.merge_size)==(16,2,2),'Unexpected video geometry')
    plans={};
    for tag in a.configs:
        fps,w,h=CONFIGS[tag];plans[tag]={}
        for r in data:
            i=r['id'];q=req[i];m=edits[q['media_id']];info=recordings[q['video_id']];fr=frame_plan(m,fps);z=dict(fps=fps,width=w,height=h,frames=fr,timeline_frames=m['timeline'][-1]['output_end_frame']);require(max(x['source'] for x in fr)<info['native_frames'],'Invalid edited source frame');n,vis,_=expected_tokens(proc,native_prompt(r,proc),z);z.update(input_tokens=n,visual_tokens=vis)
            if tag=='V3' and (info['width']<w or info['height']<h):z['excluded']='source_resolution_below_requested'
            elif n+cap>limit:z['excluded']='context_limit'
            plans[tag][i]=z
    del proc;gc.collect();jobs=make_jobs(plans,req);counts={tag:sum(not p.get('excluded') for p in items.values()) for tag,items in plans.items()};common=[i for i in by if all(not plans[tag][i].get('excluded') for tag in plans)];plan={'new_generations':sum(counts.values()),'per_config':counts,'matched_all_configs':len(common),'excluded':{tag:{i:p['excluded'] for i,p in items.items() if p.get('excluded')} for tag,items in plans.items()},'source_resolution_counts':dict(collections.Counter(f'{r["width"]}x{r["height"]}' for r in recordings.values())),'unique_media_views':38,'raw_cache_bytes':sum(len(v)*k[1]*k[2]*3 for k,v in jobs.items()),'optimizer_updates':0,'max_input_tokens':{tag:max([p['input_tokens'] for p in items.values() if not p.get('excluded')]+[0]) for tag,items in plans.items()}}
    print(json.dumps(plan,indent=2),flush=True);require(all(counts.values()),'A configuration has no eligible cases. Review plan and explicitly choose --configs for a fresh run.')
    if not (a.prepare or a.preflight_only or a.execute):return
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop);deadline=time.monotonic()+a.budget_minutes*60 if a.budget_minutes else float('inf');stopped=lambda:STOP or (out/'PAUSE').exists() or time.monotonic()>=deadline
    out.mkdir(parents=True,exist_ok=True);lockroot=BASE/'execution';lockroot.mkdir(parents=True,exist_ok=True)
    with (out/'worker.lock').open('a') as lk,(lockroot/'.execution-gpu.lock').open('a') as gpu:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not a.prepare:fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (out/'PAUSE').exists(),'Remove PAUSE before resuming')
        manifest=dict(schema='phase4-visual-exp1-v1',source_manifest_hash=sha(source/'manifest.json'),revision=mf['revision'],adapter_hashes=hashes,versions=mf['versions'],config={'cap':cap,'max_tokens':limit,'attention':mf['config']['attention'],'seed':mf['config']['seed'],'visual_configs':{tag:CONFIGS[tag] for tag in a.configs}},evaluation_tags=a.configs,validation_ids=list(by),plan=plan,source_hashes=source_hashes,subset_hashes={str(f.relative_to(SUB)):sha(f) for f in sorted(SUB.rglob('*')) if f.is_file()},code_hashes={f.name:sha(f) for f in sorted(ROOT.glob('*.py'))},remote=a.remote)
        manifest=json.loads(json.dumps(manifest));mp=out/'manifest.json'
        if mp.exists():require(read(mp)==manifest,'Run manifest differs; choose a fresh --out')
        else:
            require(not any(f.name=='completed.json' or f.name=='validation' for f in out.iterdir()),'Refusing to overwrite other run');atomic(mp,manifest)
        if (out/'completed.json').exists():print('Already complete');return
        t=Telemetry(out,'evaluation',mode='eval',evaluation_tags=a.configs,evaluation_total=sum(counts.values()),validation_total=len(data));t.update(phase='preprocessing',operation='Saving plan and source metadata')
        try:
            atomic(out/'frame_plans.json',plans);atomic(out/'source_media.json',{v:{k:x for k,x in info.items() if k!='pts'} for v,info in recordings.items()});atomic(out/'subset_ids.json',list(by));cache=out/'media_cache';cache.mkdir(exist_ok=True)
            # Save code and fixed subset for reproducibility, excluding media cache from export.
            code=out/'code';code.mkdir(exist_ok=True)
            for f in ROOT.glob('*.py'):shutil.copy2(f,code/f.name)
            shutil.copytree(ROOT/'reference',code/'reference',dirs_exist_ok=True)
            for name in ('launch.sh','source_manifest.sha256','README.md'):shutil.copy2(ROOT/name,code/name)
            shutil.copytree(SUB,out/'subset',dirs_exist_ok=True)
            for tag,cases in old.items():
                for i,c in cases.items():atomic(out/'validation'/tag/'cases'/f'{i}.json',c)
                atomic(out/'validation'/tag/'metrics.json',metrics(list(cases.values()),by))
            def job(k,inds):
                v,w,h=k;q=next(q for q in req.values() if q['video_id']==v);return decode(Path(q['source_video']),recordings[v],inds,w,h,cache/f'{w}x{h}'/v,source_hashes[v])
            # Estimate uncached disk demand. Existing caches are verified by decode().
            need=sum(len(inds)*k[1]*k[2]*3 for k,inds in jobs.items() if not (cache/f'{k[1]}x{k[2]}'/k[0]/'receipt.json').exists());require(shutil.disk_usage(out).free>need+2*1024**3,'Insufficient disk for RGB cache')
            t.update(phase='preprocessing',operation='Exact source-frame decoding',completed=0,total=len(jobs));njob=0
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                fs={pool.submit(job,k,v):k for k,v in jobs.items()}
                for f in as_completed(fs):
                    receipt=f.result();v,w,h=fs[f];atomic(out/'media_receipts'/f'{w}x{h}'/f'{v}.json',receipt);njob+=1;t.update(completed=njob,total=len(jobs),operation='Decoded '+str(fs[f]))
            t.update(phase='preprocessing_complete',operation='All media cache receipts verified',completed=njob,total=len(jobs));
            if a.prepare:return
            if stopped():t.update(phase='paused',operation='Budget/pause before model load');return
            import torch
            from transformers import StoppingCriteria,StoppingCriteriaList
            from modeling import load_model,to_cuda,seed_all
            t.update(phase='loading',operation='Loading frozen E2');seed_all(mf['config']['seed']);model,proc,audit=load_model(mf['revision'],mf['config']['attention'],True,False,str(adapter),mf['config']);require(audit['trainable_parameters']==0,'Non-frozen adapter');atomic(out/'model_audit.json',audit);eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
            class Watch(StoppingCriteria):
                def __init__(self,n):self.n=n;self.last=0
                def __call__(self,input_ids,scores,**kw):
                    now=time.monotonic()
                    if now-self.last>=3:t.beat(generated_current=input_ids.shape[1]-self.n);self.last=now
                    return torch.full((input_ids.shape[0],),stopped(),dtype=torch.bool,device=input_ids.device)
            def run_case(tag,i):
                row=by[i];z=plans[tag][i];folder=out/'validation'/tag;dest=folder/'cases'/f'{i}.json'
                if dest.exists():
                    c=check_case(read(dest),row);require(c['configuration']==tag and c['input_tokens']==z['input_tokens'],'Resume configuration mismatch');return c
                if stopped():return None
                t.update(phase='validation',tag=tag,current=i,condition=row['provenance']['condition'],view=row['provenance']['view'],operation='Encoding native video',generated_current=0);start=time.monotonic();torch.cuda.reset_peak_memory_stats();rgb=load_rgb(cache,req[i]['video_id'],z);batch,meta=encode(proc,row,z,rgb,cap,limit);del rgb;b=to_cuda(batch);del batch;torch.cuda.synchronize();prep=time.monotonic()-start;n=b['input_ids'].shape[1];t.update(operation='Generating',input_tokens=n,visual_tokens=meta['visual_tokens']);start=time.monotonic()
                y=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=cap,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([Watch(n)]));torch.cuda.synchronize();gen=time.monotonic()-start;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=cap else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False);peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();del b,y
                if term=='interrupted':atomic(folder/'interrupted'/f'{i}.json',dict(raw_response=raw,generated_token_ids=tail));require(stopped(),'Unexpected interruption');return None
                pred,strict=parse(raw,row['input']['interval']);c=dict(example_id=i,interval=row['input']['interval'],raw_response=raw,schema_valid=strict,generated_token_ids=tail,generated_tokens=len(tail),termination=term,prediction=pred,reference=row['target'],score=score(pred,row['target']['steps'],strict,row,completed=ended),**case_meta(row),difficulty=row['difficulty'],generation_s=gen,prepare_s=prep,evaluation_origin='new_generation',configuration=tag,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,**meta)
                # Retain the scorer's legacy projection as diagnostic only if necessary.
                from evaluate import project_legacy
                legacy=project_legacy(raw,row['input']['interval'])
                if legacy is not None:c.update(legacy_projected_prediction=legacy,legacy_projected_score=score(legacy,row['target']['steps'],False,row))
                c['recovery_detail']=recovery_detail(c,row);atomic(dest,c);t.update(operation='Case saved',last_case=dict(id=i,termination=term,strict=strict,tokens=len(tail),seconds=round(gen,2)),validation_done=len(list((folder/'cases').glob('*.json'))));return c
            # Worst context per configuration, saved as real results; no short-generation approximation.
            with torch.inference_mode():
                smoke={}
                for tag,items in plans.items():
                    i=max((i for i,p in items.items() if not p.get('excluded')),key=lambda i:items[i]['input_tokens']);c=run_case(tag,i)
                    if c is None:t.update(phase='paused',operation='Preflight incomplete');return
                    smoke[tag]={k:c[k] for k in ('example_id','input_tokens','visual_tokens','video_grid_thw','frames','peak_allocated_bytes','peak_reserved_bytes','generation_s','termination','schema_valid')}
                atomic(out/'preflight.json',{'status':'passed','cases':smoke});print(json.dumps(smoke,indent=2),flush=True)
                if a.preflight_only:t.update(phase='paused',operation='GPU preflight passed; execute to continue');return
                for tag,items in plans.items():
                    cases=[]
                    for i in by:
                        if items[i].get('excluded'):continue
                        c=run_case(tag,i)
                        if c is None:t.update(phase='paused',operation='Budget/pause; resume same command');return
                        cases.append(c)
                    atomic(out/'validation'/tag/'metrics.json',metrics(cases,by));t.update(phase='validation_complete_checkpoint',tag=tag,operation='Metrics saved')
            del model,proc;gc.collect();torch.cuda.empty_cache()
            results={k:old[k] for k in old};results.update({tag:{f.stem:read(f) for f in (out/'validation'/tag/'cases').glob('*.json')} for tag in plans});require(all(len(results[tag])==counts[tag] for tag in plans),'Incomplete configuration')
            def compare(tags,ids):return {tag:metrics([results[tag][i] for i in ids],by) for tag in tags} if ids else {}
            comparison={'plan':plan,'all_available':{tag:metrics(list(cases.values()),by) for tag,cases in results.items()},'all_configs_matched_ids':common,'all_configs_matched':compare(list(results),common),'pairwise_vs_V0':{tag:{'ids':list(results[tag]),'metrics':compare(['B0','V0',tag],list(results[tag]))} for tag in plans},'native_pairwise':{f'{a}_vs_{b}':{'ids':[i for i in by if i in results[a] and i in results[b]],'metrics':compare([a,b],[i for i in by if i in results[a] and i in results[b]])} for j,a in enumerate(plans) for b in list(plans)[j+1:]},'scope':'annotation-derived development evaluation; image-trained adapter, historical V0; no training'};atomic(out/'comparison.json',comparison)
            if a.remote:
                t.update(phase='backup',operation='Uploading immutable results');target=a.remote.rstrip('/')+'/'+out.name
                import subprocess
                try:
                    subprocess.run(['rclone','copy',str(out),target,'--exclude','media_cache/**','--exclude','status.json','--exclude','events.jsonl','--exclude','*.lock','--exclude','error.json','--exclude','backups.jsonl','--immutable'],check=True,timeout=900)
                    subprocess.run(['rclone','check',str(out),target,'--exclude','media_cache/**','--exclude','status.json','--exclude','events.jsonl','--exclude','*.lock','--exclude','error.json','--exclude','backups.jsonl','--one-way'],check=True,timeout=900);comparison['backup_verified']=True
                except (OSError,subprocess.SubprocessError) as e:comparison['backup_verified']=False;comparison['backup_error']=str(e)
                from execution_data import append
                append(out/'backups.jsonl',dict(path='validation',destination=target,status='verified' if comparison['backup_verified'] else 'failed',time=time.time()))
            atomic(out/'completed.json',{'plan':plan,'backup_verified':comparison.get('backup_verified'),'optimizer_updates':0});t.update(phase='completed',operation='Experiment 1 results saved')
        except BaseException as e:
            atomic(out/'error.json',{'error':repr(e),'traceback':traceback.format_exc()});t.update(phase='error',error=repr(e));raise
if __name__=='__main__':main()
