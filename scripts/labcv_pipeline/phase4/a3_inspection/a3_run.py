#!/usr/bin/env python3
"""A3: evaluator-selected detailed native video. Frozen P4 E2; no training."""
import argparse, collections, fcntl, gc, importlib.metadata as md, json, os, shutil, signal, time, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from execution_data import require, atomic, sha, rows
from full_validate import snapshot, read, check_case, same_score, adapter_checks
from evaluate import baseline, score, parse, case_meta, project_legacy
from visual_eval import metrics, recovery_detail
from visual_media import FPS, frame_plan, probe, decode
from a3_media import prompt, token_plan, encode
from a3_score import target_results,target_summary
from telemetry import Telemetry
ROOT=Path(__file__).resolve().parent; INPUT=ROOT/'inputs'; BASE=Path(os.getenv('BASE','/mnt/disks/labcv')); STOP=False
CAP=1024; LIMIT=65536; DRAFT_RESERVE=1536

def stop(*_):
    global STOP;STOP=True

def local_data():
    ids=read(INPUT/'case_ids.json');plans={r['id']:r for r in rows(INPUT/'inspection_inputs.jsonl')};edits={r['media_id']:r for r in rows(INPUT/'edit_manifests.jsonl')};req={r['id']:r for r in read(INPUT/'media_requests.json')};targets=collections.defaultdict(list)
    for r in rows(INPUT/'targets_evaluator_only.jsonl'):targets[r['case_id']].append(r)
    fs=[{r['example_id']:r for r in rows(INPUT/name)} for name in ('inputs.jsonl','reference_targets_evaluator_only.jsonl','prompts.jsonl','provenance_evaluator_only.jsonl')]
    require(len(ids)==len(set(ids))==52 and all(set(ids)==set(x) for x in [plans,req,*fs]),'Case manifest mismatch')
    data={i:dict(id=i,input=fs[0][i],target=fs[1][i]['target'],prompt={k:fs[2][i][k] for k in ('system','user_text')},provenance=fs[3][i],difficulty=fs[1][i].get('selection_difficulty',0)) for i in ids}
    old={tag:{} for tag in ('B0','V0','V1','V2')}
    for i,r in data.items():
        q=req[i];p=plans[i];m=edits[q['media_id']];require(p['interval']==q['interval']==r['input']['interval']==m['window'] and p['video_id']==q['video_id']==r['input']['video_id']==m['video_id'] and p['media_id']==q['media_id']==r['provenance']['media_id'],'Media association mismatch')
        require(q['source_fps']==m['source_fps']==str(FPS),'Source FPS mismatch')
        p['overview']['interval']=p['interval'];timeline=m['timeline'][-1]['output_end_frame'];p['overview']['timeline_frames']=timeline
        require(p['overview']['frames']==frame_plan(m,4),'Overview changed')
        clips=[]
        for j,b in enumerate(p['inspection_passes'],1):
            require(b['pass_number']==j and b['clips'],'Bad pass index')
            for c in b['clips']:
                c['timeline_frames']=timeline;cm=dict(m,window=c['interval']);require(c['frames']==frame_plan(cm,c['fps']),'Inspection frame plan mismatch');require(c['width']==768 and c['height']==576 and c['fps'] in (12,16),'Unexpected inspection geometry');clips.append(c)
        for t in targets[i]:
            a,b=t['interval'];seg=sorted((max(a,c['interval'][0]),min(b,c['interval'][1])) for c in clips if max(a,c['interval'][0])<min(b,c['interval'][1]));end=a
            for l,h in seg:
                require(l<=end+1e-5,'Inspection target gap');end=max(end,h)
            require(end>=b-1e-5,'Inspection target not covered')
        for tag in old:
            f=INPUT/'baselines_evaluator_only'/tag/f'{i}.json'
            if not f.exists():require(tag in ('V1','V2') and i in ('P4_VALID_0003_02','P4_VALID_0010_03'),'Missing baseline');continue
            c=read(f)
            if tag=='B0':require(c['prediction']==baseline(r) and c['reference']==r['target'] and same_score(score(c['prediction'],r['target']['steps'],True,r),c['score']),'B0 mismatch')
            else:check_case(c,r)
            old[tag][i]=c
    return data,plans,req,edits,targets,old

def media_jobs(plans):
    jobs=collections.defaultdict(set)
    for p in plans.values():
        if not p['inspection_passes']:continue
        for v in [p['overview']]+[c for b in p['inspection_passes'] for c in b['clips']]:jobs[(p['video_id'],v['width'],v['height'])].update(x['source'] for x in v['frames'])
    return jobs

def selected_output(passes):
    # Preserve the last strictly valid, complete draft if a subsequent revision fails.
    good=[x for x in passes if x['schema_valid'] and x['termination']=='eos'];return good[-1] if good else passes[-1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=BASE/'phase4/runs/p4-v1');p.add_argument('--out',type=Path,default=BASE/'phase4/runs/p4-a3');p.add_argument('--prepare',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--budget-minutes',type=float);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    require(sum([a.prepare,a.preflight_only,a.execute])<=1,'Choose one mode');require(1<=a.workers<=4,'Workers must be 1–4');require(not(a.preflight_only or a.execute) or a.budget_minutes and a.budget_minutes>0,'Explicit positive GPU budget required')
    source=a.source.resolve();out=a.out.resolve();require(out.is_relative_to((BASE/'phase4/runs').resolve()) and out!=(BASE/'phase4/runs').resolve() and not out.is_relative_to(source) and not source.is_relative_to(out),'Separate run directory required')
    data,plans,req,edits,targets,old=local_data();mf,full=snapshot(source);by={r['id']:r for r in full};require(all(data[i]==by[i] for i in data),'Historical data mismatch')
    full_edits={m['media_id']:m for m in rows(source/'dataset_snapshot/edit_manifests.jsonl')};require(all(full_edits[k]==v for k,v in edits.items()),'Edit manifest mismatch')
    adapter=source/'checkpoints/step-00100/adapter';hashes=adapter_checks(source,mf,{'epoch-02':adapter})['epoch-02'];require({k:md.version(k) for k in mf['versions']}==mf['versions'],'Environment changed');require(mf['config']['max_tokens']==LIMIT and read(source/'target_tokens.json')['cap']==CAP,'Context/cap differs')
    dataset=Path(mf['dataset']);recordings={};source_hashes={};jobs=media_jobs(plans)
    for q in req.values():
        v=q['video_id'];path=Path(q['source_video']);require(path.resolve().is_relative_to((BASE/'media/valid').resolve()),'Unsafe source path')
        if v in recordings:continue
        rp=f'frames/valid/{v}/receipt.json';require(sha(dataset/rp)==mf['dataset_hashes'][rp],'Original source receipt changed');rec=read(dataset/rp);h=sha(path);require(h==rec['source_sha256'],'Source MP4 differs: '+v);info=probe(path);require(info['native_frames']==rec['native_frame_count'] and info['width']>=768 and info['height']>=576,'Source frame/resolution mismatch');recordings[v]=info;source_hashes[v]=h;print(f'Source {len(recordings)}/23: {v} verified',flush=True)
    for (v,w,h),inds in jobs.items():require(min(inds)>=0 and max(inds)<recordings[v]['native_frames'],'Frame index out of range')
    from transformers import AutoProcessor
    from modeling import MODEL
    proc=AutoProcessor.from_pretrained(MODEL,revision=mf['revision'],local_files_only=True,trust_remote_code=False)
    require((proc.video_processor.patch_size,proc.video_processor.temporal_patch_size,proc.video_processor.merge_size)==(16,2,2),'Video geometry changed')
    # Count exact tokens for every batch before decoding. Reserve for a previous 1024-token output.
    counts={}
    for i,p in plans.items():
        counts[i]=[]
        for b in p['inspection_passes']:
            n=token_plan(proc,prompt(proc,data[i],[p['overview']]+b['clips']),[p['overview']]+b['clips'])['input_tokens'];reserve=DRAFT_RESERVE if b['pass_number']>1 else 0
            require(n+reserve+CAP<=LIMIT,f'Context planning failed {i} pass {b["pass_number"]}: {n}+{reserve}+{CAP}');counts[i].append(n)
    del proc;gc.collect();total=sum(map(len,counts.values()));plan=dict(cases=len(data),new_generations=total,per_config={'A3':len(data)},passes=total,cases_with_inspection=sum(bool(x) for x in counts.values()),multi_pass_cases=sum(len(x)>1 for x in counts.values()),no_inspection_ids=[i for i,x in counts.items() if not x],raw_cache_bytes=sum(len(v)*k[1]*k[2]*3 for k,v in jobs.items()),max_input_tokens_without_draft=max(n for x in counts.values() for n in x),optimizer_updates=0)
    print(json.dumps(plan,indent=2),flush=True)
    if not(a.prepare or a.preflight_only or a.execute):return
    out.mkdir(parents=True,exist_ok=True);lock=open(out/'worker.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    manifest=dict(schema='a3-v1',source_manifest_hash=sha(source/'manifest.json'),revision=mf['revision'],adapter_hashes=hashes,versions=mf['versions'],evaluation_tags=['A3'],validation_ids=list(data),plan=plan,source_hashes=source_hashes,code_hashes={f.name:sha(f) for f in ROOT.glob('*.py')},input_hashes={str(f.relative_to(INPUT)):sha(f) for f in INPUT.rglob('*') if f.is_file()},draft_policy='first pass full reconstruction; subsequent passes revise last complete valid draft; failed revision does not replace valid draft')
    if (out/'manifest.json').exists():require(read(out/'manifest.json')==manifest,'Run manifest differs; use fresh output directory')
    else:atomic(out/'manifest.json',manifest)
    t=Telemetry(out,'a3',validation_total=len(data),pass_total=total,evaluation_tags=['A3']);t.update(phase='preprocessing',operation='Preparing exact RGB frames',completed=0,total=len(jobs));cache=out/'media_cache';cache.mkdir(exist_ok=True)
    try:
        atomic(out/'frame_plans.json',plans);atomic(out/'exact_token_plan.json',counts)
        code=out/'code';code.mkdir(exist_ok=True)
        for f in ROOT.glob('*.py'):shutil.copy2(f,code/f.name)
        shutil.copytree(ROOT/'reference',code/'reference',dirs_exist_ok=True)
        for f in ('launch.sh','README.md','source_manifest.sha256'):shutil.copy2(ROOT/f,code/f)
        shutil.copytree(INPUT,out/'inputs',dirs_exist_ok=True)
        need=sum(len(v)*k[1]*k[2]*3 for k,v in jobs.items() if not (cache/f'{k[1]}x{k[2]}'/k[0]/'receipt.json').exists());require(shutil.disk_usage(out).free>need+2*1024**3,'Insufficient cache disk space')
        def job(k,inds):
            v,w,h=k;q=next(q for q in req.values() if q['video_id']==v);return decode(Path(q['source_video']),recordings[v],inds,w,h,cache/f'{w}x{h}'/v,source_hashes[v])
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            fs={pool.submit(job,k,v):k for k,v in jobs.items()}
            for j,f in enumerate(as_completed(fs),1):
                v,w,h=fs[f];atomic(out/'media_receipts'/f'{w}x{h}'/f'{v}.json',f.result());t.update(completed=j,total=len(jobs),operation='Decoded '+v)
        if a.prepare or STOP:t.update(phase='paused',operation='Media prepared; no GPU work');return
        import torch
        from transformers import StoppingCriteria,StoppingCriteriaList
        from modeling import load_model,to_cuda,seed_all
        deadline=time.monotonic()+a.budget_minutes*60
        def stopped():return STOP or time.monotonic()>=deadline
        t.update(phase='loading',operation='Loading frozen P4 E2');seed_all(mf['config']['seed']);model,proc,audit=load_model(mf['revision'],mf['config']['attention'],True,False,str(adapter),mf['config']);require(audit['trainable_parameters']==0,'Adapter not frozen');atomic(out/'model_audit.json',audit);eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
        class Watch(StoppingCriteria):
            def __init__(self,n):self.n=n;self.last=0
            def __call__(self,input_ids,scores,**kw):
                now=time.monotonic()
                if now-self.last>=3:t.beat(generated_current=input_ids.shape[1]-self.n);self.last=now
                return torch.full((input_ids.shape[0],),stopped(),dtype=torch.bool,device=input_ids.device)
        def progress():
            return dict(pass_done=len(list((out/'passes').glob('*/*.json'))),pass_total=total,validation_done=len(list((out/'validation/A3/cases').glob('*.json'))),validation_total=len(data))
        def run_case(i):
            r=data[i];p=plans[i];dest=out/'validation/A3/cases'/f'{i}.json';previous=[]
            if dest.exists():
                c=check_case(read(dest),r);require(c['configuration']=='A3' and c['passes']==len(p['inspection_passes']),'Final case mismatch');return c
            if not p['inspection_passes']:
                c=dict(old['V1'][i],configuration='A3',evaluation_origin='reused_no_inspection',passes=0,successful_passes=0,failed_passes=0);atomic(dest,c);return c
            for b in p['inspection_passes']:
                k=b['pass_number'];f=out/'passes'/i/f'{k:03}.json';good=[x for x in previous if x['schema_valid'] and x['termination']=='eos'];draft=good[-1]['raw_response'] if good else None;draft_pass=good[-1]['pass_number'] if good else None
                if f.exists():
                    c=check_case(read(f),r);require(c['pass_number']==k and c['draft_pass']==draft_pass and c['clip_ids']==[v['clip_id'] for v in b['clips']],'Resume pass mismatch');previous.append(c);continue
                if stopped():return None
                t.update(phase='validation',tag='A3',current=i,pass_number=k,case_passes=len(p['inspection_passes']),operation='Encoding overview + inspection videos',generated_current=0,**progress());start=time.monotonic();torch.cuda.reset_peak_memory_stats();batch,meta=encode(proc,r,[p['overview']]+b['clips'],cache,p['video_id'],CAP,LIMIT,draft);batch=to_cuda(batch);torch.cuda.synchronize();prep=time.monotonic()-start;n=batch['input_ids'].shape[1];t.update(operation='Generating',input_tokens=n,visual_tokens=meta['visual_tokens']);start=time.monotonic()
                y=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=CAP,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([Watch(n)]));torch.cuda.synchronize();gen=time.monotonic()-start;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=CAP else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False);peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();del batch,y
                if term=='interrupted':atomic(out/'interrupted'/i/f'{k:03}.json',dict(raw_response=raw,generated_token_ids=tail));require(stopped(),'Unexpected generation interruption');return None
                pred,strict=parse(raw,r['input']['interval']);c=dict(example_id=i,interval=r['input']['interval'],raw_response=raw,schema_valid=strict,generated_token_ids=tail,generated_tokens=len(tail),termination=term,prediction=pred,reference=r['target'],score=score(pred,r['target']['steps'],strict,r,completed=ended),**case_meta(r),difficulty=r['difficulty'],generation_s=gen,prepare_s=prep,evaluation_origin='new_generation',configuration='A3',pass_number=k,draft_pass=draft_pass,clip_ids=[v['clip_id'] for v in b['clips']],clip_intervals=[v['interval'] for v in b['clips']],peak_allocated_bytes=peak,peak_reserved_bytes=reserved,**meta)
                legacy=project_legacy(raw,r['input']['interval'])
                if legacy is not None:c.update(legacy_projected_prediction=legacy,legacy_projected_score=score(legacy,r['target']['steps'],False,r))
                atomic(f,c);previous.append(c);t.update(operation='Pass saved',last_case=dict(id=i,pass_number=k,termination=term,strict=strict,seconds=round(gen,2)),**progress())
            chosen=selected_output(previous);valid=[x for x in previous if x['schema_valid'] and x['termination']=='eos'];c=dict(chosen,passes=len(previous),successful_passes=len(valid),failed_passes=len(previous)-len(valid),selected_pass=chosen['pass_number'],last_pass=previous[-1]['pass_number'],last_pass_valid=previous[-1]['schema_valid'] and previous[-1]['termination']=='eos',used_earlier_draft=chosen['pass_number']!=previous[-1]['pass_number'],generation_s=sum(x['generation_s'] for x in previous),prepare_s=sum(x['prepare_s'] for x in previous),generated_tokens=sum(x['generated_tokens'] for x in previous),peak_allocated_bytes=max(x['peak_allocated_bytes'] for x in previous),peak_reserved_bytes=max(x['peak_reserved_bytes'] for x in previous));c['recovery_detail']=recovery_detail(c,r);atomic(dest,c);t.update(operation='Case finalized',**progress());return c
        with torch.inference_mode():
            # Two representative worst cases: largest input, and largest multi-pass case (if distinct).
            hardest=max((i for i in counts if counts[i]),key=lambda i:max(counts[i]));multi=max((i for i in counts if len(counts[i])>1),key=lambda i:(len(counts[i]),max(counts[i])));smoke={}
            for i in dict.fromkeys([hardest,multi]):
                c=run_case(i)
                if c is None:t.update(phase='paused',operation='Preflight interrupted; resume same command',**progress());return
                smoke[i]={k:c[k] for k in ('passes','successful_passes','failed_passes','peak_allocated_bytes','peak_reserved_bytes','generation_s','schema_valid','termination')}
            atomic(out/'preflight.json',dict(status='processor_and_generation_passed',cases=smoke));print(json.dumps(smoke,indent=2),flush=True)
            if a.preflight_only:t.update(phase='paused',operation='GPU preflight complete; execute to continue',**progress());return
            results={}
            for i in data:
                c=run_case(i)
                if c is None:t.update(phase='paused',operation='Budget or signal; resume same command',**progress());return
                results[i]=c
        del model,proc;gc.collect();torch.cuda.empty_cache();methods=dict(old,A3=results)
        def report(ids,tags):
            return {tag:metrics([methods[tag][i] for i in ids],data) for tag in tags}
        allids=list(data);matched=list(old['V1']);require(len(matched)==50,'V1 comparison set mismatch');details={}
        for tag,cs in methods.items():
            rr=[]
            for i,c in cs.items():
                tr=target_results(data[i],c,targets[i]);
                if tag=='A3':
                    done=[read(f) for f in sorted((out/'passes'/i).glob('*.json'))];valid_ids={cid for q in done if q['schema_valid'] and q['termination']=='eos' for cid in q['clip_ids']};all_ids={cid for q in done for cid in q['clip_ids']}
                    for v,tg in zip(tr,targets[i]):
                        v['planned_clip_ids']=tg['clip_ids'];v['clips_supplied']=len(set(tg['clip_ids'])&all_ids);v['clips_in_valid_passes']=len(set(tg['clip_ids'])&valid_ids);v['all_target_clips_in_valid_passes']=set(tg['clip_ids'])<=valid_ids
                rr.extend(dict(case_id=i,**v) for v in tr)
            atomic(out/'target_scores'/f'{tag}.json',rr);details[tag]=target_summary(rr)
        atomic(out/'validation/A3/metrics.json',metrics(list(results.values()),data));comparison=dict(all_52=report(allids,['B0','V0','A3']),matched_50=report(matched,['B0','V0','V1','V2','A3']),added_cases={i:{tag:methods[tag][i]['score'] for tag in ('B0','V0','A3')} for i in allids if i not in matched},target_metrics_all_available=details,target_metrics_matched_50={tag:target_summary([d for i in matched for d in target_results(data[i],methods[tag][i],targets[i])]) for tag in methods},pass_summary=dict(planned=total,completed=sum(c['passes'] for c in results.values()),successful=sum(c['successful_passes'] for c in results.values()),failed=sum(c['failed_passes'] for c in results.values()),fallback_cases=sum(bool(c.get('used_earlier_draft')) for c in results.values()),reused_no_inspection=sum(c['passes']==0 for c in results.values())))
        atomic(out/'comparison.json',comparison);atomic(out/'completed.json',dict(cases=len(results),passes=total,optimizer_updates=0,backup_verified=None));t.update(phase='completed',operation='A3 results saved',**progress());print(json.dumps(comparison['pass_summary'],indent=2),flush=True)
    except BaseException as e:
        atomic(out/'error.json',dict(error=repr(e),traceback=traceback.format_exc()));t.update(phase='error',error=repr(e));raise
if __name__=='__main__':main()
