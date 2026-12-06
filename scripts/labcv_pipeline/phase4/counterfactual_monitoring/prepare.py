#!/usr/bin/env python3
"""Phase IV inventory, deterministic base selection, augmentation and virtual media preparation."""
from __future__ import annotations
import argparse, collections, json, math, os, random, sys, time
from pathlib import Path
from build_evidence import load,dump,sha,index_files,find,read_cache,normalize_ms,normalize_af,overlap,sec
from sample_frames import materialize
from telemetry import Telemetry
from core import *
from prompts import render
ROOT=Path(__file__).resolve().parent
BASE=Path('/mnt/disks/labcv')
def atomic_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');dump(tmp,x);tmp.replace(p)
def jsonl(p,rows):
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(p)
def read_rows(p):
    with p.open() as f:return [json.loads(s) for s in f if s.strip()]
_telemetry=None
def heartbeat(out,stage,**kw):
    global _telemetry
    if _telemetry is None or _telemetry.out!=out:_telemetry=Telemetry(out,'preparation')
    _telemetry.update(stage=stage,**kw);print(stage,kw,flush=True)

def inventory(a,out):
    heartbeat(out,'inventory',operation='indexing source assets');source=a.source or a.base/'source';media=a.video_root or a.base/'media';ix=index_files(source)
    for r in (a.annotations_dir,a.cache_dir):
        if r and not r.is_relative_to(source):
            for k,ps in index_files(r).items():ix[k].extend(ps)
    def asset(name):return source/name if (source/name).is_file() else find(ix,name)
    md,ts=asset('annotations_verb.json'),asset('train.split1.bundle.bin'); db=load(md)['database'];train=set(ts.read_text().split());valid={v for v,r in db.items() if r['subset']=='validation'}
    if len(train)!=161 or len(valid)!=30 or train!={v for v,r in db.items() if r['subset']=='training'} or train&valid or {v.split('_')[0] for v in train}&{v.split('_')[0] for v in valid}:raise ValueError('Official FineBio split mismatch')
    vocab=load(ROOT/'reference/finebio_vocabulary_v1.json'); vp=source/'finebio_vocabulary_v1.json'
    if vp.exists() and load(vp)['namespaces']!=vocab['namespaces']:raise ValueError('Vocabulary mismatch')
    prot=load(ROOT/'reference/protocols.json');mp=source/'protocol_step_mapping.json'
    if mp.exists():
        p={r['protocol_id']:{'status':'available','protocol_id':r['protocol_id'],'name':r['name'],'steps':[{k:s[k] for k in ('step_id','native_label','description')} for s in r['steps']]} for r in load(mp)['protocols']}
        if p!=prot:raise ValueError('SOP mismatch')
    comp={x['label']:x for x in vocab['crosswalk']['fused_components_by_id']};records={};availability=[]
    for split,vs in [('train',train),('valid',valid)]:
        for v in sorted(vs):
            video=media/split/(v+'.mp4');ann=(a.annotations_dir or source/'action_annotations')/(v+'.txt'); flags=[]
            if not video.is_file():flags.append('missing_video')
            if not ann.is_file():
                try:ann=find(ix,v+'.txt',split)
                except FileNotFoundError:flags.append('missing_annotations')
            row={'vid':v,'split':split,'video':str(video),'annotation':str(ann),'missing':flags};availability.append(row)
            heartbeat(out,'inventory',operation='reading annotations and media availability',completed=len(availability),total=len(train)+len(valid),current=v)
            if flags:continue
            n=int(db[v]['frame']);duration=n/F
            if abs(duration-float(db[v]['duration']))>.15:raise ValueError(f'Metadata frame/duration mismatch {v}: {duration} vs {db[v]["duration"]}')
            steps,acts,bg=read_annotations(ann,duration,vocab['namespaces']);records[v]=dict(vid=v,split=split,protocol_id='protocol_'+v.split('_')[1],n=n,duration=duration,steps=steps,acts=acts,bg=bg,annotation=str(ann),annotation_sha256=sha(ann),video=str(video))
    heartbeat(out,'inventory',operation='reading specialist caches');vids=set(records);af,ap=read_cache(ix,'actionformer',vids,a.af,lambda raw,v:normalize_af(raw,comp),allow_missing=True);ms,mp=read_cache(ix,'mstcn',vids,a.ms,normalize_ms,allow_missing=True)
    for row in availability:
        v=row['vid']
        if v not in records:continue
        if v not in af:row['missing'].append('missing_actionformer')
        if v not in ms:row['missing'].append('missing_mstcn')
        if row['missing']:records.pop(v);continue
        rec=records[v];d=rec['duration']
        # Old normalizers already handle native format. Keep valid time bounds.
        for k,rows in [('ms',ms[v]),('af',af[v])]:
            rec[k]=[dict(r,start_s=max(0,r['start_s']),end_s=min(d,r['end_s'])) for r in rows if min(d,r['end_s'])>max(0,r['start_s'])]
            if any(not all(math.isfinite(r[x]) for x in ('start_s','end_s','score_native')) for r in rec[k]):raise ValueError(f'Non-finite evidence {v}')
        if any(r['label'] not in vocab['namespaces']['step'] for r in rec['ms']):raise ValueError(f'Bad MS vocabulary {v}')
        rec['cache_provenance']={'actionformer':ap[v],'mstcn':mp[v]}
    counts={split:{'official':sum(r['split']==split for r in availability),'eligible':sum(r['split']==split for r in records.values()),'missing':dict(collections.Counter(m for r in availability if r['split']==split for m in r['missing']))} for split in ('train','valid')}
    manifest=dict(version=VERSION,metadata_sha256=sha(md),split_sha256=sha(ts),vocab_sha256=sha(ROOT/'reference/finebio_vocabulary_v1.json'),sop_sha256=sha(ROOT/'reference/protocols.json'),counts=counts,availability=availability,recordings={v:{k:r[k] for k in ('split','n','duration','annotation','annotation_sha256','video','cache_provenance')} for v,r in records.items()})
    atomic_json(out/'source_inventory.json',manifest);heartbeat(out,'inventory_complete',counts=counts)
    return records,prot,comp,manifest

def prior_windows(a):
    old=a.previous or a.base/'execution/inputs-v1';p=collections.defaultdict(list)
    for split in ('train','valid'):
        f=old/split/'inputs.jsonl'
        if f.is_file():
            for r in read_rows(f):p[r['video_id']].append(r['interval'])
    return p

def audit_pool(pool,selected):
    def summarize(rows):
        return dict(windows=len(rows),recordings=len({r['vid'] for r in rows}),participants=len({r['vid'].split('_')[0] for r in rows}),protocols=dict(collections.Counter(r['protocol_id'] for r in rows)),step_occurrences=dict(sum((collections.Counter(r['labels']) for r in rows),collections.Counter())),feature_counts=dict(collections.Counter(f for r in rows for f in r['features'])),duration_seconds={'min':min((r['e']-r['s'] for r in rows),default=None),'max':max((r['e']-r['s'] for r in rows),default=None)},natural_disagreement=sum(bool(r['natural']['errors']) for r in rows),negative=sum(r['negative'] for r in rows),explicit_background=sum(r['explicit_bg'] for r in rows),per_recording=dict(collections.Counter(r['vid'] for r in rows)))
    return {'pool':summarize(pool),'selected':summarize(selected),'unverified_negative_excluded':sum(not r['eligible'] for r in pool)}

def build(a,out,records,prot,comp):
    prior=prior_windows(a); all_in=[];all_prov=[];all_edits=[];audit={};base_rows=[];summary={}
    for split,count in [('train',a.train_count),('valid',a.valid_count)]:
        pool=[]
        eligible_records=[r for r in records.values() if r['split']==split]
        for j,r in enumerate(eligible_records,1):
            pool+=proposals(r,prior[r['vid']],a.window_seconds,a.overlap_seconds);heartbeat(out,'window_inventory',split=split,completed=j,total=len(eligible_records),current=r['vid'],windows=len(pool))
        heartbeat(out,'selecting',split=split,operation='greedy diversity selection',windows=len(pool));chosen=select(pool,count,a.seed+(split=='valid'));audit[split]=audit_pool(pool,chosen)
        jsonl(out/f'{split}_candidate_windows.jsonl',pool)
        heartbeat(out,'selection_complete',split=split,eligible=sum(r['eligible'] for r in pool),selected=len(chosen))
        if not chosen:raise ValueError(f'No eligible {split} windows')
        if len(chosen)<count:print(f'WARNING: only {len(chosen)} sufficiently distinct {split} windows, requested {count}',flush=True)
        inputs=[];targs=[];prs=[];edit_counts=collections.Counter();rejects=collections.Counter();ops=collections.Counter();atomic_cap=[];eligible_counts=collections.Counter();variant_counts=collections.Counter()
        for i,w in enumerate(chosen,1):
            bid=f'P4_{split.upper()}_{i:04d}';rec=records[w['vid']];protocol=prot[w['protocol_id']];base_rows.append(dict(w,base_id=bid));seed=stable_seed(a.seed,split,w['vid'],w['s'],w['e']);rng=random.Random(seed);v0=edit_view(rec,w,'original');f0=frame_plan(v0,v0['ms'],v0['af'],a.frame_cap,a.overview_fps,a.dense_fps,a.dense_count,a.dense_seconds)
            def emit(view,frames,ms,af,condition,corruption=None,pair=None):
                eid=f'{bid}_{variant_counts[bid]+1:02d}';variant_counts[bid]+=1;ev,eligible=evidence(ms,af,view['s'],view['e'],a.atomic_cap);atomic_cap.append((eligible,len(ev['local']['atomic_candidates'])))
                fr=[dict(f,path=f'frames/{split}/{rec["vid"]}/{f["source_frame_index"]:07d}.png') for f in frames]
                x=dict(schema_version=VERSION,example_id=eid,split=split,video_id=rec['vid'],protocol=protocol,interval=[view['s'],view['e']],recording_duration_s=sec(view['duration']),**ev,frames=fr,spatial={'status':'unavailable','reason':'No spatial evidence supplied'})
                y,ref=targets(view);refs={'example_id':eid,'target':y,'supervision':'annotation_derived_not_visually_adjudicated','selection_difficulty':w['natural']['errors']}
                prov=dict(example_id=eid,base_id=bid,split=split,video_id=rec['vid'],condition=condition,view=view['kind'],media_id=bid+'_'+view['kind'],pair=pair,seed=seed,corruption=corruption,edit_ref=view['edit_ref'],cut_frames=view['cut_frames'],reference=ref,evidence_origin='genuine_cached' if condition=='original' else 'modified_genuine' if view['kind']=='original' else 'simulated_remap',candidate_source={'steps':ms,'atomic':[r for r in af if overlap(r,view['s'],view['e'])>0]},atomic_eligible=eligible,atomic_retained=len(ev['local']['atomic_candidates']),step_agreement=matched(view['steps'],ms,view['s'],view['e']),atomic_agreement=matched(view['acts'],af,view['s'],view['e'],.3,('verb','manipulated_object','affected_object')))
                inputs.append(x);targs.append(refs);prs.append(dict(example_id=eid,**render(x)));all_prov.append(prov);edit_counts[condition]+=1
                if corruption:ops[corruption['operation']]+=1
                return eid
            original_id=emit(v0,f0,v0['ms'],v0['af'],'original')
            c=corrupt(v0,protocol,list(comp.values()),stable_seed(seed,'original'),a.atomic_cap,OPS[(i-1)%len(OPS)])
            if c:emit(v0,f0,*c[:2],'prediction_corruption',c[2])
            # Select one edit per underlying window, alternating omission/repetition where eligible.
            choices={}
            for kind in ('omit','repeat'):
                candidates,reason=eligible_edits(rec,w,kind);choices[kind]=candidates;rejects.update(reason);eligible_counts[kind]+=len(candidates);eligible_counts[kind+'_windows']+=bool(candidates)
            kind=next((k for k in sorted(choices,key=lambda k:(edit_counts[k],k)) if choices[k]),None)
            all_edits.append(dict(media_id=bid+'_original',base_id=bid,video_id=rec['vid'],split=split,kind='original',timeline=v0['tm'],window=[v0['s'],v0['e']],source_fps=str(FPS)))
            if kind:
                choice=rng.choice(choices[kind]);ve=edit_view(rec,w,kind,choice);fe=frame_plan(ve,ve['ms'],ve['af'],a.frame_cap,a.overview_fps,a.dense_fps,a.dense_count,a.dense_seconds);edit_counts[kind]+=1
                ep=bid+'_contrast';r,aa,bb=choice
                if kind=='omit':
                    drop=focused_drop(v0,(aa/F,bb/F),a.atomic_cap)
                    if drop:emit(v0,f0,*drop[:2],'prediction_corruption',drop[2],ep)
                edited_id=emit(ve,fe,ve['ms'],ve['af'],'edited',pair=ep)
                # Reuse matching original hypotheses for edited omission if valid, including stale evidence.
                # Restrict to legal edited-recording bounds; exact visible equality is measured, not assumed.
                if kind=='omit':
                    m=[q for q in v0['ms'] if q['end_s']<=ve['duration']];af=[q for q in v0['af'] if q['end_s']<=ve['duration']]
                    if any(overlap(q,aa/F,bb/F)>0 and q['label']==r['label'] for q in m) and evidence(m,af,ve['s'],ve['e'],a.atomic_cap)[0]!=evidence(ve['ms'],ve['af'],ve['s'],ve['e'],a.atomic_cap)[0]:
                        ce=(m,af,dict(operation='stale_original_evidence',source_interval=[aa/F,bb/F]))
                    else:ce=corrupt(ve,protocol,list(comp.values()),stable_seed(seed,'edited'),a.atomic_cap)
                else:
                    ce=focused_drop(ve,(bb/F,(2*bb-aa)/F),a.atomic_cap) or corrupt(ve,protocol,list(comp.values()),stable_seed(seed,'edited'),a.atomic_cap,'merge')
                if ce:emit(ve,fe,*ce[:2],'combined',ce[2],ep)
                # Additional exact specialist-payload contrast, when attainable.
                # The full prompt still differs in window duration and timestamps of visual samples.
                common=common_hypotheses(v0,ve,a.atomic_cap)
                if common:
                    cm,ca=common;payload=evidence(cm,ca,v0['s'],v0['e'],a.atomic_cap)[0];pairid=bid+'_exact_evidence'
                    for vv,ff,cond,baseline_id in [(v0,f0,'prediction_corruption',original_id),(ve,fe,'combined',edited_id)]:
                        current=evidence(vv['ms'],vv['af'],vv['s'],vv['e'],a.atomic_cap)[0]
                        if current==payload:
                            next(p for p in all_prov if p['example_id']==baseline_id)['exact_evidence_pair']=pairid
                        else:
                            eid=emit(vv,ff,cm,ca,cond,dict(operation='shared_contrast_hypotheses',anchor='edited_remap' if kind=='omit' else 'original_cache'),ep)
                            all_prov[-1]['exact_evidence_pair']=pairid
                    edit_counts['exact_evidence_pairs']+=1
                all_edits.append(dict(media_id=bid+'_'+kind,base_id=bid,video_id=rec['vid'],split=split,kind=kind,timeline=ve['tm'],window=[ve['s'],ve['e']],source_fps=str(FPS),edited_reference_id=r['id'],edited_label=r['label'],cut_frames=[aa,bb],source_reference_interval=[r['start_s'],r['end_s']],supervision='synthetic_edited_execution_not_real_procedural_mistake'))
            heartbeat(out,'building',split=split,completed=i,total=len(chosen),current=bid,variants=len(inputs),conditions={k:edit_counts[k] for k in ('original','prediction_corruption','edited','combined')},edits={k:edit_counts[k] for k in ('omit','repeat')},edit_rejections=dict(rejects),transformed_windows=i,operation='virtual edits, timestamp transformations and targets')
        folder=out/split;folder.mkdir(exist_ok=True);jsonl(folder/'inputs.jsonl',inputs);jsonl(folder/'targets.jsonl',targs);jsonl(folder/'prompts.jsonl',prs)
        preview=[]
        for condition in ('original','prediction_corruption','edited','combined'):
            inds=[j for j,p in enumerate(all_prov[-len(inputs):]) if p['condition']==condition][:2]
            for j in inds:preview.append({'input':inputs[j],'target':targs[j]['target'],'provenance':all_prov[-len(inputs)+j]})
        dump(folder/'preview.json',preview);all_in.extend(inputs)
        summary[split]=dict(base_windows=len(chosen),variants=len(inputs),conditions={k:v for k,v in edit_counts.items() if k not in ('omit','repeat','exact_evidence_pairs')},edits={k:edit_counts[k] for k in ('omit','repeat')},exact_evidence_pairs=edit_counts['exact_evidence_pairs'],edit_eligibility=dict(eligible_counts),edit_rejection_counts=dict(rejects),corruption_counts=dict(ops),atomic_truncated=sum(x>y for x,y in atomic_cap),frame_requests=sum(len(x['frames']) for x in inputs),unique_source_frames=len({(x['video_id'],f['source_frame_index']) for x in inputs for f in x['frames']}),estimated_visual_tokens_max=max(len(x['frames'])*432 for x in inputs),variants_per_base=dict(variant_counts))
    jsonl(out/'base_windows.jsonl',base_rows);jsonl(out/'provenance.jsonl',all_prov);jsonl(out/'edit_manifests.jsonl',all_edits);atomic_json(out/'diversity_report.json',audit)
    atomic_json(out/'summary.json',dict(status='planned_frames',version=VERSION,counts=summary,media_representation='virtual timeline with timestamped images; no native video encoder',spatial='not supplied',flag_policy='unknown ordinary correctness; synthetic repetition only; omissions recorded as absent occurrence and provenance, no local missing flag',notes='Unverified annotation-negative windows excluded from supervised pool. Synthetic edited evidence is not fresh inference.'))
    heartbeat(out,'validating',operation='structural checks');validate(out,media=False,progress=lambda **kw:heartbeat(out,'validating',**kw));atomic_json(out/'build_complete.json',{'version':VERSION,'summary_sha256':sha(out/'summary.json')});return all_in

def validate(out,media=False,progress=None):
    """Small structural checks; fail before handing dataset to trainer."""
    prov={r['example_id']:r for r in read_rows(out/'provenance.jsonl')};maps={r['media_id']:r for r in read_rows(out/'edit_manifests.jsonl')};base={r['base_id']:r for r in read_rows(out/'base_windows.jsonl')};inventory=load(out/'source_inventory.json'); seen=set();split_people={};media_pairs={};media_targets={};receipts={};cfg=load(out/'config.json');all_inputs=[];exact_pairs=collections.defaultdict(list)
    for split in ('train','valid'):
        folder=out/split;xs,ys,ps=[read_rows(folder/f'{k}.jsonl') for k in ('inputs','targets','prompts')];assert len(xs)==len(ys)==len(ps)>0;split_people[split]=set()
        for j,(x,y,p) in enumerate(zip(xs,ys,ps),1):
            if progress and (j==1 or j%25==0 or j==len(xs)):progress(split=split,completed=j,total=len(xs),operation='media checks' if media else 'structural checks')
            eid=x['example_id'];assert eid==y['example_id']==p['example_id'] and eid not in seen;seen.add(eid);q=prov[eid];b=base[q['base_id']];mp=maps[q['media_id']];assert x['split']==q['split']==b['split']==mp['split']==split and x['video_id']==q['video_id']==mp['video_id']==b['vid'] and inventory['recordings'][x['video_id']]['split']==split;split_people[split].add(x['video_id'].split('_')[0]);assert render(x)=={k:p[k] for k in ('system','user_text')}
            s,e=x['interval'];d=x['recording_duration_s'];assert 0<=s<e<=d+1e-5;last=-1;frames=x['frames'];assert 0<len(frames)<=cfg['frame_cap'];assert all(f['time_s']>=s-1e-5 and f['time_s']<e+1e-5 for f in frames)
            for f in frames:
                k=f['output_frame_index'];assert k>last;last=k;seg=next(z for z in mp['timeline'] if z['output_start_frame']<=k<z['output_end_frame']);src=seg['source_start_frame']+k-seg['output_start_frame'];assert src==f['source_frame_index'] and abs(f['time_s']-k/F)<1e-5 and abs(f['source_time_s']-src/F)<1e-5
                if media:
                    path=out/f['path'];rp=path.parent/'receipt.json';assert path.resolve().is_relative_to(out.resolve()) and path.is_file()
                    if rp not in receipts:receipts[rp]=load(rp)
                    assert receipts[rp]['native_frame_count']==inventory['recordings'][x['video_id']]['n'] and abs(receipts[rp]['frames'][str(src)]['actual_time_s']-f['source_time_s'])<1e-5
            mid=q['media_id'];assert media_pairs.setdefault(mid,frames)==frames and media_targets.setdefault(mid,y['target'])==y['target']
            if q.get('exact_evidence_pair'):exact_pairs[q['exact_evidence_pair']].append((q['view'],x['global_step_candidates'],x['local'],y['target']))
            ev,_=evidence(q['candidate_source']['steps'],q['candidate_source']['atomic'],s,e,cfg['atomic_cap']);assert ev['global_step_candidates']==x['global_step_candidates'] and ev['local']==x['local']
            for r in x['global_step_candidates']+x['local']['atomic_candidates']:assert 0<=r['start_s']<r['end_s']<=d+1e-5
            last=-1
            for r in y['target']['steps']:
                assert set(r)=={'step','time','objects','desc','flag'} and s-1e-5<=r['time'][0]<r['time'][1]<=e+1e-5 and r['time'][0]>=last;last=r['time'][0]
            if not y['target']['steps']:assert b['explicit_bg'] or mp['kind']=='omit'
            all_inputs.append(x)
    assert not split_people['train']&split_people['valid'] and seen==set(prov)
    for pair,rows in exact_pairs.items():
        assert len(rows)==2 and rows[0][0]!=rows[1][0] and rows[0][1:3]==rows[1][1:3] and rows[0][3]!=rows[1][3],pair
    # Verify each transformed edited occurrence is missing or duplicated exactly.
    for m in maps.values():
        tm=m['timeline'];assert tm[0]['output_start_frame']==0 and all(x['output_end_frame']==y['output_start_frame'] for x,y in zip(tm,tm[1:]));assert all(z['source_end_frame']-z['source_start_frame']==z['output_end_frame']-z['output_start_frame']>0 for z in tm)
        if m['kind']=='original':continue
        q=next(p for p in prov.values() if p['media_id']==m['media_id']);matches=[r for r in q['reference'] if r['step'].get('source_id')==m['edited_reference_id']];assert len(matches)==(0 if m['kind']=='omit' else 2)
    return all_inputs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['inventory','build','frames','all','validate'],nargs='?',default='all');p.add_argument('--base',type=Path,default=BASE);p.add_argument('--source',type=Path);p.add_argument('--video-root',type=Path);p.add_argument('--annotations-dir',type=Path);p.add_argument('--cache-dir',type=Path);p.add_argument('--af',type=Path);p.add_argument('--ms',type=Path);p.add_argument('--previous',type=Path);p.add_argument('--out',type=Path);p.add_argument('--train-count',type=int,default=400);p.add_argument('--valid-count',type=int,default=45);p.add_argument('--seed',type=int,default=42);p.add_argument('--window-seconds',type=int,default=24);p.add_argument('--overlap-seconds',type=int,default=3);p.add_argument('--frame-cap',type=int,default=64);p.add_argument('--overview-fps',type=float,default=1);p.add_argument('--dense-fps',type=float,default=4);p.add_argument('--dense-count',type=int,default=2);p.add_argument('--dense-seconds',type=float,default=6);p.add_argument('--atomic-cap',type=int,default=96);p.add_argument('--workers',type=int,default=4);a=p.parse_args();out=a.out or a.base/'phase4/datasets/phase4-v1';out=out.resolve()
    if not (0<a.overlap_seconds<a.window_seconds<=30 and a.train_count>0 and a.valid_count>0 and 2<=a.frame_cap<=64 and a.atomic_cap>0 and a.overview_fps>0 and a.dense_fps>0 and 0<=a.dense_count<=2 and a.dense_seconds>0):p.error('Invalid configuration')
    # No writes in historical roots, even when caller supplies --out.
    if out.is_relative_to((a.base/'execution').resolve()) or out.is_relative_to((a.base/'source').resolve()) or out.is_relative_to((a.base/'media').resolve()):p.error('Output must be separate from historical source/execution/media')
    if a.stage in ('frames','validate') and not (out/'build_complete.json').is_file():p.error('Run build first')
    out.mkdir(parents=True,exist_ok=True);cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('stage','workers','out')};cfg['video_root']=str(a.video_root or a.base/'media')
    if (out/'config.json').exists():
        old=load(out/'config.json')
        if a.stage in ('all','build','inventory') and old!=cfg:raise ValueError('Existing output config differs; choose new --out')
        cfg=old
    else:atomic_json(out/'config.json',cfg)
    try:
        if a.stage=='validate':heartbeat(out,'validating',operation='structural checks');validate(out,load(out/'summary.json')['status']=='frames_materialized',progress=lambda **kw:heartbeat(out,'validating',**kw));heartbeat(out,'validation_complete');return
        if a.stage=='inventory' or (a.stage in ('all','build') and not (out/'build_complete.json').exists()):
            records,prot,comp,_=inventory(a,out)
            if a.stage=='inventory':
                prior=prior_windows(a);pools={split:[x for r in records.values() if r['split']==split for x in proposals(r,prior[r['vid']],a.window_seconds,a.overlap_seconds)] for split in ('train','valid')};atomic_json(out/'inventory_audit.json',{s:audit_pool(p,[]) for s,p in pools.items()});heartbeat(out,'inventory_only_complete',operation='inventory audit saved');return
            build(a,out,records,prot,comp)
        if a.stage in ('all','frames'):
            heartbeat(out,'validating',operation='pre-extraction structural checks');xs=validate(out,media=False,progress=lambda **kw:heartbeat(out,'validating',**kw));media=Path(cfg['video_root']);heartbeat(out,'extracting_frames',examples=len(xs));materialize(out,xs,{'train':media/'train','valid':media/'valid'},a.workers,{v:r['n'] for v,r in load(out/'source_inventory.json')['recordings'].items()},progress=lambda **kw:heartbeat(out,'extracting_frames',**kw));heartbeat(out,'validating',operation='media and timestamp checks');validate(out,media=True,progress=lambda **kw:heartbeat(out,'validating',**kw));summary=load(out/'summary.json');summary['status']='frames_materialized';atomic_json(out/'summary.json',summary);heartbeat(out,'complete',counts=summary['counts'])
        else:heartbeat(out,'build_complete',summary=str(out/'summary.json'))
    except Exception as ex:
        import traceback
        atomic_json(out/'error.json',{'error':repr(ex),'traceback':traceback.format_exc()});heartbeat(out,'failed',error=str(ex));raise
if __name__=='__main__':main()
