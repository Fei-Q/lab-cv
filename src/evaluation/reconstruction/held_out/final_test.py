#!/usr/bin/env python3
"""Read-only historical modules; separate test manifests and inference outputs. No training."""
import argparse, collections, gc, hashlib, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'frozen_config.json').read_text())

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def need(c,m):
    if not c: raise RuntimeError(m)
def load(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def windows(n,fps):
    # Three nonoverlapping time strata; center a 24-second window in each.
    result=[]
    for i in range(3):
        l=n*i//3;r=n*(i+1)//3;w=min(r-l,round(24*fps));s=l+(r-l-w)//2
        need(w>0,'Empty time stratum');result.append((s/fps,(s+w)/fps))
    return result

def init(a):
    for name,h in CFG['source_hashes'].items():need(sha(a.trainer/name)==h,f'Historical source mismatch: {name}')
    sys.path.insert(0,str(a.trainer))

def prepare(a):
    import core as c, prepare_corrections as pc
    from build_evidence import read_cache,normalize_af,normalize_ms
    from visual_media import probe
    from native_train import plans_for
    out=a.out;need(not out.exists(),f'Output exists: {out}; use a new directory or existing frozen inputs')
    db=load(a.metadata)['database'];tr={v for v,r in db.items() if r['subset']=='training'};va={v for v,r in db.items() if r['subset']=='validation'};te={v for v,r in db.items() if r['subset'] in ('test','testing')}
    need(len(tr)==161 and len(va)==30 and len(te)==35,'Official split counts mismatch');need(set(a.train_split.read_text().split())==tr,'Official train split mismatch');need(not {v.split('_')[0] for v in te}&{v.split('_')[0] for v in tr|va},'Participant leakage')
    vocab=load(a.trainer/'reference/finebio_vocabulary_v1.json');prot=load(a.trainer/'reference/protocols.json');comp={x['label']:x for x in vocab['crosswalk']['fused_components_by_id']}
    need(sha(a.specialists)==CFG['test_specialist_archive_sha256'],'Held-out specialist archive hash mismatch')
    af,ap=read_cache({},'actionformer',te,a.specialists,lambda raw,v:normalize_af(raw,comp));ms,mp=read_cache({},'mstcn',te,a.specialists,normalize_ms)
    def unique(root,name):
        found=list(root.rglob(name));need(len(found)==1,f'Expected one {name} in {root}; found {len(found)}');return found[0]
    inputs=[];refs=[];inv={};receipts={};coverage=[];failures=[]
    for k,v in enumerate(sorted(te)):
        print(f'Preparing {k+1}/35 {v}',flush=True);video=unique(a.videos,v+'.mp4');ann=unique(a.annotations,v+'.txt');n=int(db[v]['frame']);d=n/c.F
        need(abs(d-float(db[v]['duration']))<=.15,f'Metadata mismatch {v}');info=probe(video);need(info['native_frames']==n,f'Video frame count mismatch {v}')
        steps,acts,bg=c.read_annotations(ann,d,vocab['namespaces']);pid='protocol_'+v.split('_')[1];rec=dict(vid=v,n=n,duration=d,steps=steps,acts=acts,bg=bg)
        for name,rr in [('ms',ms[v]),('af',af[v])]:
            rec[name]=[dict(r,start_s=max(0,r['start_s']),end_s=min(d,r['end_s'])) for r in rr if min(d,r['end_s'])>max(0,r['start_s'])];need(all(math.isfinite(r[t]) for r in rec[name] for t in ('start_s','end_s','score_native')),f'Invalid evidence {v}')
        need(all(r['label'] in vocab['namespaces']['step'] for r in rec['ms']),f'Invalid step labels {v}')
        inv[v]={'split':'test','video':str(video.resolve()),'native_frames':n,'annotation_sha256':sha(ann),'cache_provenance':{'actionformer':ap[v],'mstcn':mp[v]}};receipts[v]={'source_sha256':sha(video),'native_frame_count':n};ww=windows(n,c.F);coverage.append({'video_id':v,'duration_s':d,'sampled_s':sum(e-s for s,e in ww),'windows':ww})
        for j,(s,e) in enumerate(ww):
            bid=f'P4_TEST_{k+1:02d}_{j+1:02d}';w={'s':c.sec(s),'e':c.sec(e)};v0=c.edit_view(rec,w,'original');seed=c.stable_seed(42,'test',v,j)
            def emit(view,ms0,af0,cond,suffix,corruption=None,pair=None):
                eid=bid+'_'+suffix;ev,_=c.evidence(ms0,af0,view['s'],view['e'],96);x=dict(example_id=eid,split='test',video_id=v,protocol=prot[pid],interval=[view['s'],view['e']],recording_duration_s=c.sec(view['duration']),**ev,spatial={'status':'unavailable','reason':'No spatial evidence supplied'})
                y,reference=c.targets(view);p=dict(base_id=bid,video_id=v,condition=cond,view=view['kind'],exact_evidence_pair=pair,edit_ref=view['edit_ref'],reference=reference,corruption=corruption,cut_frames=view['cut_frames'],evidence_origin='genuine_cached' if cond=='original' else 'modified_genuine' if view['kind']=='original' else 'simulated_remap')
                t,audit=pc.derive(x,{'target':y},p);m=dict(media_id=bid+'_'+view['kind'],video_id=v,split='test',window=x['interval'],timeline=view['tm'],source_fps=str(pc.FPS));plan=dict(example_id=eid,video_id=v,media_id=m['media_id'],overview=pc.video(m,x['interval'],4),clips=[])
                plans_for(plan,m,inv[v])
                inputs.append(dict(id=eid,video_id=v,prompt=pc.prompt(x),plan=plan,edit=m,input=x));refs.append(dict(id=eid,input=x,target=t,provenance=p,correction_target={'target':t,'correction_supervision_mask':[not z['weak'] for z in audit['corrections']]},audit=audit))
            emit(v0,v0['ms'],v0['af'],'original','original')
            if j!=1:continue
            change=c.corrupt(v0,prot[pid],list(comp.values()),seed,96)
            if change:emit(v0,*change[:2],'prediction_corruption','corrupt',change[2])
            else:failures.append({'base_id':bid,'condition':'prediction_corruption','reason':'no feasible perturbation'})
            kinds=['omit','repeat'] if k%2==0 else ['repeat','omit'];choice=None
            for kind in kinds:
                opts,_=c.eligible_edits(rec,w,kind)
                if opts:choice=random.Random(seed).choice(opts);break
            if choice is None:failures.append({'base_id':bid,'condition':'edited','reason':'no eligible edit'});continue
            ve=c.edit_view(rec,w,kind,choice);emit(ve,ve['ms'],ve['af'],'edited','edited')
            common=c.common_hypotheses(v0,ve,96)
            if common:
                cm,ca=common;need(c.evidence(cm,ca,v0['s'],v0['e'],96)[0]==c.evidence(cm,ca,ve['s'],ve['e'],96)[0],'Shared evidence differs');pair=bid+'_exact'
                emit(v0,cm,ca,'prediction_corruption','pair_original',{'operation':'shared_contrast_hypotheses'},pair)
                emit(ve,cm,ca,'combined','pair_edited',{'operation':'shared_contrast_hypotheses'},pair)
            else:failures.append({'base_id':bid,'condition':'exact_pair','reason':'no shared evidence payload'})
    need(len([x for x in refs if x['provenance']['condition']=='original'])==105,'Natural case count mismatch');need(len({x['id'] for x in inputs})==len(inputs),'Duplicate IDs')
    out.mkdir(parents=True);save(out/'inputs.json',inputs);save(out/'references_evaluator_only.json',refs);save(out/'inventory.json',inv);save(out/'media_receipts.json',receipts);save(out/'coverage.json',coverage);save(out/'challenge_ineligible.json',failures)
    files=['inputs.json','references_evaluator_only.json','inventory.json','media_receipts.json','coverage.json','challenge_ineligible.json'];save(out/'frozen_manifest.json',dict(policy='three centered <=24s windows per recording, challenge middle only, seed42, overview4fps',recordings=35,conditions=dict(collections.Counter(x['provenance']['condition'] for x in refs)),total=len(inputs),metadata_sha256=sha(a.metadata),specialists_sha256=sha(a.specialists),source_hashes=CFG['source_hashes'],natural_no_step_reference=sum(not r['target']['steps'] for r in refs if r['provenance']['condition']=='original'),config_sha256=sha(ROOT/'frozen_config.json'),runner_sha256=sha(__file__),files={f:sha(out/f) for f in files}));print(load(out/'frozen_manifest.json')['conditions'],flush=True)

def evaluate(a):
    import evaluate as ev, correction_eval as ce
    from native_train import plans_for,encode
    from media_cache import FrameCache
    mf=load(a.out/'frozen_manifest.json');need(mf['config_sha256']==sha(ROOT/'frozen_config.json') and mf['runner_sha256']==sha(__file__),'Frozen config/runner changed');need(all(sha(a.out/f)==h for f,h in mf['files'].items()),'Frozen inputs changed')
    xs=load(a.out/'inputs.json');rr={r['id']:r for r in load(a.out/'references_evaluator_only.json')};inv=load(a.out/'inventory.json');receipts=load(a.out/'media_receipts.json');need(set(rr)=={r['id'] for r in xs},'Reference mismatch')
    xs=[x for x in xs if a.scope=='all' or rr[x['id']]['provenance']['condition']=='original'];folder=a.out/'results'/a.scope/a.model;folder.mkdir(parents=True,exist_ok=True)
    runmeta=dict(frozen_sha256=sha(a.out/'frozen_manifest.json'),model=a.model,ids=[x['id'] for x in xs],cap=CFG['cap'],revision=CFG['revision'],adapter=CFG['adapters'].get(a.model))
    if (folder/'manifest.json').exists():need(load(folder/'manifest.json')==runmeta,'Resume manifest mismatch')
    else:save(folder/'manifest.json',runmeta)
    if a.model=='B0':
        ev.baseline_cases([rr[x['id']] for x in xs],folder);return
    import torch, importlib.metadata as md
    from modeling import load_model,seed_all,to_cuda
    for lib,ver in CFG['versions'].items():need(md.version(lib)==ver,f'Library mismatch {lib}')
    adapter=CFG['adapters'].get(a.model);path=None
    if adapter:
        path=Path(adapter['path']);need(all(sha(path/f)==h for f,h in adapter['hashes'].items()),'Adapter hash mismatch')
    seed_all(CFG['seed']);model,proc,audit=load_model(CFG['revision'],CFG['attention'],True,False,str(path) if path else None);need(audit['trainable_parameters']==0,'Expected frozen model');save(folder/'model_audit.json',audit)
    jobs=collections.defaultdict(set);plans={}
    # Cache union for both scopes to enable reuse between models.
    for x in load(a.out/'inputs.json'):
        pp=plans_for(x['plan'],x['edit'],inv[x['video_id']]);plans[x['id']]=pp
        for p in pp:jobs[x['video_id']].update(f['source'] for f in p['frames'])
    cache=FrameCache(a.out/'frame_cache',inv,jobs,receipts,a.cache_gib,8,progress=lambda **kw:print(kw,flush=True));eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>');cases=[]
    with torch.inference_mode():
        for j,x in enumerate(xs,1):
            i=x['id'];dest=folder/'cases'/f'{i}.json';print(f'{a.model} {j}/{len(xs)} {i}',flush=True)
            if dest.exists():cases.append(load(dest));continue
            # Reuse exact original cases when extending from natural to all.
            prior=a.out/'results'/'natural'/a.model/'cases'/f'{i}.json'
            if a.scope=='all' and prior.exists():
                pm=load(prior.parent.parent/'manifest.json');need(pm['frozen_sha256']==runmeta['frozen_sha256'] and pm['adapter']==runmeta['adapter'] and pm['cap']==runmeta['cap'],'Prior case manifest mismatch');z=load(prior);save(dest,z);cases.append(z);continue
            torch.cuda.reset_peak_memory_stats();start=time.monotonic();b,meta=encode(proc,x['prompt'],plans[i],cache,x['video_id'],limit=CFG['max_tokens'],cap=CFG['cap']);b=to_cuda(b);n=b['input_ids'].shape[1];torch.cuda.synchronize();prep=time.monotonic()-start;start=time.monotonic();y=model.generate(**b,do_sample=False,num_beams=1,max_new_tokens=CFG['cap'],use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id);torch.cuda.synchronize();elapsed=time.monotonic()-start;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);term='eos' if ended else 'generation_limit' if len(tail)>=CFG['cap'] else 'interrupted';raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False);z=dict(example_id=i,interval=x['input']['interval'],raw_response=raw,termination=term,generated_token_ids=tail,generated_tokens=len(tail),generation_s=elapsed,prepare_s=prep,input_tokens=n,visual_tokens=meta['visual_tokens'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),**ce.case(raw,term,rr[i],rr[i]['correction_target']));save(dest,z);cases.append(z);del b,y
    save(folder/'metrics.json',ce.aggregate_new(cases));save(folder/'metrics_by_condition.json',{k:ce.aggregate_new([z for z in cases if z['condition']==k]) for k in sorted({z['condition'] for z in cases})});print('Complete',folder,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','evaluate']);p.add_argument('--trainer',type=Path,default=Path.home()/'LabCV_Correction_Training_Run');p.add_argument('--out',type=Path,default=Path('/mnt/disks/labcv/phase4/final-test-v1'));p.add_argument('--metadata',type=Path,default=Path('/mnt/disks/labcv/source/annotations_verb.json'));p.add_argument('--train-split',type=Path,default=Path('/mnt/disks/labcv/source/train.split1.bundle.bin'));p.add_argument('--videos',type=Path,default=Path('/mnt/disks/labcv/media/test'));p.add_argument('--annotations',type=Path,default=Path('/mnt/disks/labcv/source/action_annotations_test'));p.add_argument('--specialists',type=Path,default=Path('/mnt/disks/labcv/source/specialists_test_v1.tar'));p.add_argument('--model',choices=['B0','M0','E0','E3','E5']);p.add_argument('--scope',choices=['natural','all'],default='natural');p.add_argument('--cache-gib',type=float,default=24);a=p.parse_args();a.trainer=a.trainer.resolve();a.out=a.out.resolve();need(not a.out.is_relative_to(a.trainer),'Output inside trainer');need(a.out.name.startswith('final-test-'),'Use dedicated final-test-* output directory');init(a)
    if a.stage=='prepare':prepare(a)
    else:need(a.model is not None,'Select model');evaluate(a)
if __name__=='__main__':main()
