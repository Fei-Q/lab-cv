#!/usr/bin/env python3
"""v2.10 split-aware slot planning and dataset materialization. CPU only.
Keep original pilot builder intact; use its canonical record/target helpers.
Incomplete inputs remain explicit. No release, no substitution, no test labels.
"""
import argparse, collections, hashlib, json, math, random, re, tarfile, tempfile
from pathlib import Path
from types import SimpleNamespace
from jsonschema import Draft202012Validator
from build import (Builder, Dense, HERE, FPS, load, dump, jsonl, sha, sha_bytes, compact,
                   packet, spatial_records, read_rows, load_af, action_targets, step_targets,
                   step_links, overlap, intersect, project_interval, action_key, roles, tiou, norm_box, roundtime)
from data import require
from evaluate import validate_output

FAMILIES='ABCDEF'
DEFAULT_COUNTS=dict(zip(FAMILIES,(50,75,75,75,150,75)))

def ids_for(metadata,split):
    require(split in ('train','valid'),'development splits only')
    label,n=('training',161) if split=='train' else ('validation',30)
    ids=sorted(v for v,m in metadata['database'].items() if m['subset']==label)
    require(len(ids)==n and all(re.fullmatch(r'P\d{2}_\d{2}_\d{2}',v) for v in ids),'unexpected official split')
    return ids

def training_plan(metadata,coco,counts,seed=42,e_atomic_fraction=0.0):
    require(0<=e_atomic_fraction<=1,"invalid E atomic fraction")
    ids=ids_for(metadata,'train'); ids_set=set(ids)
    require(set(counts)==set(FAMILIES) and all(type(v)==int and v>=0 for v in counts.values()),'invalid family counts')
    ims=collections.defaultdict(list)
    for im in coco['images']:
        v=im['file_name'].rsplit('_',1)[0];require(v in ids_set,'non-training COCO image');ims[v].append(im['file_name'])
    rng=random.Random(seed);slots=[]
    # Spread examples over recordings/participants, approximate equal protocol coverage for focused tasks.
    # E uses uniform full 16s grid without replacement, preserving time-weighted coverage across recordings.
    for f in FAMILIES:
        n=counts[f];used=collections.Counter();participant=collections.Counter();protocol=collections.Counter();chosen=set()
        if f=='A':options=[(v,name) for v in sorted(ims) for name in sorted(ims[v])]
        elif f=='E':options=[(v,16*j) for v in ids for j in range(int(metadata['database'][v]['duration']//16))]
        elif f=='F':options=[(v,k) for v in ids for k in ['global']+[f'local:{i}' for i in range(max(1,math.ceil(n/len(ids))))]]
        else:options=[(v,i) for v in ids for i in range(max(1,math.ceil(n/len(ids))+1))]
        rng.shuffle(options);require(len(options)>=n,f'not enough unique slots for {f}')
        for i in range(n):
            if f=='E':j=i;v,param=options[j]  # uniform without replacement
            else:
                v,param=min((x for x in options if x not in chosen),key=lambda x:(used[x[0]],protocol[x[0].split('_')[1]],participant[x[0].split('_')[0]]))
            chosen.add((v,param));used[v]+=1;participant[v.split('_')[0]]+=1;protocol[v.split('_')[1]]+=1
            variant={'A':'image','B':'focused','C':'grounding','D':'candidate_reviewed','E':'atomic' if i<round(counts['E']*e_atomic_fraction) else 'joint','F':str(param).split(':')[0]}[f]
            s={'slot_id':f'T{f}{i+1:04d}','family':f,'variant':variant,'video_id':v,'seed':f'{seed}:{f}:{i}:{v}'}
            if f=='A':s['image_file']=param
            if f=='E':s.update(window_start_s=float(param),window_end_s=float(param+16))
            slots.append(s)
    return {'status':'sampling_plan_not_materialized','split':'train','seed':seed,'e_atomic_fraction':e_atomic_fraction,'counts':counts,'n_slots':len(slots),'slots':slots,'notes':['Provisional focused-family allocation prioritizes diversity across recordings, protocols and participants. E uniformly samples 16s windows; atomic-only fraction configurable, all joint by default. No annotation or model performance-based window selection for E.','Slots can be blocked by unavailable source, duplicate query or review; no silent replacements.']}

class Cache:
    """Directory layout or compressed native archive. Stage only approved member paths, bounded memory."""
    def __init__(self, root, archives, vids, staging):
        self.root=Path(root) if root else None;self.staging=Path(staging);self.refs={}
        allowed=set(vids)
        for model,path in archives.items():
            if not path:continue
            with tarfile.open(path,'r|*') as t:
                for m in t:
                    p=Path(m.name);parts=p.parts
                    if not m.isfile() or len(parts)<3 or parts[0]!=model or parts[1] not in allowed:continue
                    good=(model=='actionformer' and len(parts)==3 and parts[-1]=='candidates_all.json') or (model=='mstcn' and len(parts)==3 and parts[-1]=='segments_steps_only.json') or (model=='deformable_detr' and len(parts)==4 and parts[-1]=='prediction.json' and re.fullmatch(r'P\d{2}_\d{2}_\d{2}_\d+',parts[2]))
                    if not good:continue
                    dst=self.staging/p;require(not dst.exists(),'duplicate archive member');dst.parent.mkdir(parents=True,exist_ok=True)
                    raw=t.extractfile(m).read();dst.write_bytes(raw);self.refs[str(p)]={'archive':Path(path).name,'member':str(p),'sha256':sha_bytes(raw)}
    def get(self,model,v,name):
        key=f'{model}/{v}/{name}';paths=[self.staging/key]
        if self.root:paths.append(self.root/key)
        if self.root and model=='deformable_detr':paths.append(self.root/model/v/(Path(name).parent.name+'.json'))
        present=[p for p in paths if p.is_file()]
        if not present:return None,None
        hashes={sha(p) for p in present};require(len(hashes)==1,f'conflicting cache sources: {key}');p=present[0]
        return load(p), self.refs.get(key,{'file':str(p.relative_to(self.root)) if self.root and p.is_relative_to(self.root) else key,'sha256':next(iter(hashes))})

class Materializer(Builder):
    def __init__(self,a,plan,cache):
        self.a=a;self.cfg=load(a.config);self.e=self.cfg['evidence'];self.source=a.source;self.split=a.split;self.plan=plan;self.cache=cache
        self.metadata=load(a.source/'annotations_verb.json');self.db=self.metadata['database'];allowed=set(ids_for(self.metadata,self.split));self.vids=sorted({s['video_id'] for s in plan['slots']})
        require(set(self.vids)<=allowed,'slot outside intended split');require(len({s['slot_id'] for s in plan['slots']})==len(plan['slots']),'duplicate slot ID')
        train=set((a.source/'train.split1.bundle.bin').read_text().split());require(train==set(ids_for(self.metadata,'train')),'official training split mismatch')
        self.vocab=load(a.source/'finebio_vocabulary_v1.json');self.ns=self.vocab['namespaces'];self.classes=[k for k,v in sorted(self.ns['coco_category'].items(),key=lambda x:x[1])];self.components={c['label']:c for c in self.vocab['crosswalk']['fused_components_by_id']}
        self.protocol={p['protocol_id']:p for p in load(a.source/'protocol_step_mapping.json')['protocols']};self.anchor={x['file_name']:x for x in load(a.source/'finebio_timebase_audit_v1.json')['training_spatial_anchors']} if self.split=='train' else {}
        coco=load(a.coco);self.images=collections.defaultdict(list);self.boxes=collections.defaultdict(list);self.cat={c['id']:c['name'] for c in coco['categories']}
        require(self.cat=={v:k for k,v in self.ns['coco_category'].items()},'COCO vocabulary mismatch')
        for im in coco['images']:
            v=im['file_name'].rsplit('_',1)[0];require(v in allowed,'COCO wrong split');self.images[v].append(im)
        for b in coco['annotations']:self.boxes[b['image_id']].append(b)
        self.records={};self.examples=[];self.review=[];self.issues=[];self.sources={};self.counts=collections.Counter();self.slot_status=[];self.used=set()
    def start_recording(self,v):
        self.v=v;self.meta=self.db[v];self.duration=self.meta['duration'];p=self.a.annotations_dir/(v+'.txt');self.acts=[];self.steps=[];self.have_labels=p.is_file()
        self.sources[v]={'duration_s':self.duration,'duration_basis':'FineBio recording metadata (not decoded media duration)'};self.prot=self.protocol['protocol_'+v.split('_')[1]];self.smoke=None
        if self.have_labels:
            self.acts,self.steps,issues=read_rows(p,self.meta,self.ns);self.issues.extend({'video_id':v,**i} for i in issues);self.sources[v]['atomic_step_txt']={'file':p.name,'sha256':sha(p)}
        af,ar=self.cache.get('actionformer',v,'candidates_all.json');ms,mr=self.cache.get('mstcn',v,'segments_steps_only.json');self.af=[];self.ms=[]
        if af is not None:
            require(all(x.get('recording_id')==v for x in af),'wrong recording in AF cache');self.af=load_af(af,self.components);self.sources[v]['actionformer']=ar
        if ms is not None:
            require(ms['video_id']==v,'wrong recording in MS cache');self.ms=ms['segments'];self.sources[v]['mstcn']=mr
        self.dense=Dense(self.a.dense_root,v,self.classes,self.meta,split=self.split) if self.a.dense_root else None
        if self.dense and self.dense.det:self.sources[v]['dense']=self.dense.provenance()
        self.video=self.a.video_dir/(v+'.mp4');self.video_exists=self.video.is_file()
        if self.video_exists:
            h=sha(self.video);self.sources[v]['local_video_sha256']=h
            if self.dense and self.dense.det:require(h==self.dense.det[0]['source_video_sha256'],'dense video hash mismatch')
    def temporal(self,s,e,global_,query=None):
        # Superclass accesses provenance for present caches only; pending caches are never empty evidence.
        a=[x for x in self.af if overlap(x,s,e) and x['score_native']>=self.e['af_score_min']];a.sort(key=lambda x:(-x['score_native'],x['candidate_id']));cap=self.e['af_candidates_global_max'] if global_ else self.e['af_candidates_local_max'];a=a[:cap]
        if query and all(x['candidate_id']!=query['candidate_id'] for x in a):a=([query]+a)[:cap]
        from build import candidate_record
        a=[candidate_record(x,s) for x in sorted(a,key=lambda x:(x['start_s'],x['end_s'],x['candidate_id']))]
        m=[{'id':x['id'],'label':x['label'],'start_s':roundtime(x['start_s']-s),'end_s':roundtime(x['end_s']-s),'score_native':round(x['mean_softmax_score'],4)} for x in self.ms if overlap(x,s,e)]
        return tuple(packet('available' if rows else 'empty',rows,self.sources[self.v][k]) if k in self.sources[self.v] else packet('pending',reason=f'{k} cache not staged') for k,rows in [('actionformer',a),('mstcn',m)])
    def video_record(self,*args,**kwargs):
        r=super().video_record(*args,**kwargs);r['split']=self.split;return r
    def image_record(self,im):
        name=im['file_name'];anchor=self.anchor.get(name,{'status':'unresolved'});t=anchor.get('verified_time_s_cfr_grid');rid='I_'+Path(name).stem;path=self.a.image_dir/name
        sp,sr=self.cache.get('deformable_detr',self.v,f'{Path(name).stem}/prediction.json');spatial=packet('pending',reason='No exact-image detector cache')
        if sp is not None:
            require(sp['image_file']==name and sp['image_id']==im['id'] and sp['video_id']==self.v and sp['original_image_size']==[im['width'],im['height']] and sp.get('source_split',self.split)==self.split,'image cache identity mismatch')
            h=sp.get('input_image_sha256');sr={**sr,'input_image_sha256':h,'source_hash_status':'verified' if h else 'legacy_cache_no_input_hash'}
            if path.is_file() and h:require(sha(path)==h,'image hash mismatch')
            spatial=packet('available',[{'frame_id':'I0','time_s':0.,'detections':spatial_records(sp['predictions'],im['width'],im['height'],'I0',self.e,set())}],sr);spatial['tracking_status']='not_applicable'
        af,ms=self.temporal(t,t+1/float(FPS),False) if t is not None else (packet('unavailable',reason='JPEG-to-video alignment unresolved'),)*2
        r={'schema_version':self.cfg['schema_version'],'record_id':rid,'split':self.split,'video_id':self.v,'protocol_id':self.prot['protocol_id'],'window':{'start_s':t,'end_s':t,'duration_s':0},'visual':{'kind':'image','source_file':name,'local_source_available':path.is_file(),'config':self.cfg['visual']['A'],'anchor':{'status':anchor['status'],**({'source_frame_index':anchor['verified_zero_based_frame_index'],'time_s':t} if t is not None else {})}},'evidence':{'spatial':spatial,'actionformer':af,'mstcn':ms,'protocol':self.expected()},'provenance_ref':self.v};self.records[rid]=r;return r
    def add_slot(self,s,r,q,target,refs,derived=None,review=False):
        sig=sha_bytes(compact([r['record_id'],q]).encode());require(sig not in self.used,'duplicate visual/query slot');self.used.add(sig)
        e={'schema_version':self.cfg['schema_version'],'example_id':s['slot_id'],'split':self.split,'family':s['family'],'variant':s['variant'],'record_id':r['record_id'],'question':q,'requested_components':list(target),'target':target,'supervision':{'source_refs':refs,'status':'review_required' if review else 'annotation_grounded_not_visually_reviewed','derived':derived or []},'eligibility':{'sft_ready':False,'reasons':['release_pending']}}
        self.examples.append(e)
        if review:self.review.append({'example_id':e['example_id'],'record_id':r['record_id'],'type':'candidate_assessment' if s['family']=='D' else 'reference_observability','status':'pending_visual_review','proposed_target':target})
    def run_slot(self,s):
        f=s['family'];V=self.cfg['visual'];self.rng=random.Random(str(s['seed']));v=self.v
        if f=='A':
            ims=sorted(self.images[v],key=lambda x:x['file_name']);ims=[i for i in ims if i['file_name']==s['image_file']] if 'image_file' in s else ims
            if not ims:return 'no_annotated_image'
            im=self.rng.choice(ims);r=self.image_record(im);objs=[];objids={};refs=[];relations=[]
            for b in sorted(self.boxes[im['id']],key=lambda b:b['id']):
                if b.get('iscrowd'):continue
                x,y,w,h=b['bbox'];box=norm_box([x,y,x+w,y+h],im['width'],im['height'])
                if box is None:continue
                oid=f'O{len(objs)+1:03d}';objids[b['id']]=oid;objs.append({'id':oid,'class':self.cat[b['category_id']],'observations':[{'time_s':0.,'bbox':box}]});refs.append(f'{self.a.coco.name}:annotation:{b["id"]}')
            for hand in ('left','right'):
                for j,tr in enumerate(im[hand+'_triplets']):
                    (verb,hid),(man,mid),(aff,aid)=tr;row={'hand':hand+'_hand','verb':verb,'manipulated_object':man,'affected_object':aff or 'none'};links={k:objids[x] for k,x in [('actor',hid),('manipulated',mid),('affected',aid)] if x in objids}
                    if links:row['object_refs']=links
                    relations.append(row);refs.append(f'{self.a.coco.name}:image:{im["id"]}:{hand}_triplets:{j}')
            tar={'objects':objs};q='List annotated-vocabulary objects visible in this image, with independent normalized bounding boxes.'
            if relations:tar['scene']={'relationships':relations};q+=' Also describe hand-specific atomic relationships at this image instant, with object references where identifiable.'
            if not objs:return 'no_usable_spatial_labels'
            self.add_slot(s,r,q,tar,refs);return None
        if not self.have_labels:return 'native_action_step_annotations_not_staged'
        if f in 'BC':
            pool=[a for a in self.acts if 0<=a['start_s'] and a['end_s']<=self.duration and .25<=a['end_s']-a['start_s']<=3]
            if not pool:return 'no_eligible_atomic_query'
            counts=collections.Counter(a['verb'] for a in self.acts);a=self.rng.choices(pool,weights=[1/math.sqrt(counts[x['verb']]) for x in pool],k=1)[0]
            lo,hi=self.choose_window((a['start_s']+a['end_s'])/2,V[f]['seconds']);lo=max(0,min(lo,a['start_s']));hi=min(self.duration,lo+V[f]['seconds']);lo=max(0,hi-V[f]['seconds']);lo,hi=roundtime(lo),roundtime(hi)
            # Snap query window start to recording lattice to avoid invalid nearest PTS near boundary.
            lo=math.floor(lo*8)/8;hi=min(self.duration,lo+V[f]['seconds']);r=self.video_record(lo,hi,V[f])
            if f=='B':
                # Quantize query to 0.25s instead of leaking exact GT boundaries.
                q0=max(lo,math.floor(a['start_s']*4)/4);q1=min(hi,math.ceil(a['end_s']*4)/4);match=[x for x in self.acts if x['hand']==a['hand'] and overlap(x,q0,q1)]
                if not match:return 'no_recognition_overlap'
                tar={'actions':[{k:x[k] for k in ('hand','verb','manipulated_object','affected_object')} for x in match]};q=f"Identify {a['hand']} atomic operations overlapping {q0-lo:.3f}–{q1-lo:.3f} seconds; return all matching hand, verb and object roles without timestamps."
            else:
                match=[x for x in self.acts if action_key(x)==action_key(a) and overlap(x,lo,hi)];tar={'intervals':[project_interval(x,lo,hi) for x in match]};q='Find every occurrence of '+compact({k:a[k] for k in ('hand','verb','manipulated_object','affected_object')})+' in the window. Return clip-relative intervals with truncation flags.'
            self.add_slot(s,r,q,tar,[x['source_ref'] for x in match]);return None
        if f=='D':
            if 'actionformer' not in self.sources[v]:return 'actionformer_cache_not_staged'
            pool=[x for x in self.af if x['score_native']>=self.cfg['verification']['query_score_min'] and 0<=x['start_s']<x['end_s']<=self.duration and x['end_s']-x['start_s']<=4]
            if not pool:return 'no_eligible_candidate'
            good=[];other=[]
            for x in pool:
                m=[g for g in self.acts if roles(g)==roles(x) and tiou(g,x)>=self.cfg['verification']['retain_min_tiou']];(good if len(m)==1 else other).append((x,m))
            # Stratification is for review coverage, not classification or negative labels.
            want_good=int(re.search(r'\d+$',s['slot_id']).group())%2==1;options=(good if want_good else other) or (other if want_good else good);x,m=self.rng.choice(options)
            lo,hi=self.choose_window((x['start_s']+x['end_s'])/2,V['D']['seconds']);lo=max(0,min(lo,math.floor(x['start_s']*8)/8));lo=max(lo,math.ceil((x['end_s']-V['D']['seconds'])*8)/8);hi=min(self.duration,lo+V['D']['seconds']);r=self.video_record(lo,hi,V['D'],x)
            tar={'verification':([{'candidate_ref':x['candidate_id'],'assessment':'retain'}] if len(m)==1 else []),'actions':[]};q=f"Assess ActionFormer candidate {x['candidate_id']} for verb, object roles and temporal interval. Return one retain/revise/reject/unresolved assessment. For revise return the corrected action record with a corrected_action_ref; otherwise return no corrected actions. Do not infer hand from ActionFormer alone."
            self.add_slot(s,r,q,tar,[g['source_ref'] for g in m],derived=[{'review_stratum':'unique_reference_agreement' if len(m)==1 else 'other_candidate','status':'not_visual_truth'}],review=True);return None
        if f=='E':
            lo,hi=float(s['window_start_s']),float(s['window_end_s']);require(0<=lo<hi<=self.duration+1e-6,'fixed window outside recording');r=self.video_record(lo,hi,V['E']);acts,ar=action_targets(self.acts,lo,hi);target={'actions':acts};q='Reconstruct all FineBio-vocabulary atomic actions, including simultaneous actions and missed candidates. Use clip-relative intervals and truncation flags.';derived=['empty reference lists do not certify visual absence']
            if s['variant']=='joint':
                st,sr=step_targets(self.steps,lo,hi);step_links(acts,st);target['steps']=st;ar+=sr;q+=' Also reconstruct procedural steps and link actions by temporal overlap only.';derived.append('temporal links indicate interval overlap only')
            self.add_slot(s,r,q,target,ar,derived=derived,review=not acts);return None
        if f=='F':
            if not self.steps:return 'no_step_reference'
            if s['variant']=='global':lo,hi=0.,self.duration;vis=V['F_global']
            else:
                x=self.rng.choice(self.steps);lo,hi=self.choose_window((x['start_s']+x['end_s'])/2,V['F_local']['seconds']);vis=V['F_local']
            r=self.video_record(lo,hi,vis);st,refs=step_targets(self.steps,lo,hi);self.add_slot(s,r,'Identify actual procedural step occurrences in temporal order. Do not assume expected steps occurred. Return labels, clip-relative intervals and truncation flags, no atomic action list.',{'steps':st},refs);return None
        raise ValueError(f'unknown family {f}')
    def write(self):
        out=self.a.out;require(not out.exists(),'new output directory required');out.mkdir(parents=True)
        for v in self.vids:
            self.start_recording(v)
            for s in [x for x in self.plan['slots'] if x['video_id']==v]:
                try:reason=self.run_slot(s)
                except ValueError as ex:
                    if str(ex)!='duplicate visual/query slot':raise
                    reason='duplicate_visual_query'
                self.slot_status.append({**s,'status':'blocked' if reason else 'materialized_unreleased','reason':reason})
        records={e['record_id'] for e in self.examples};self.records={k:v for k,v in self.records.items() if k in records}
        for k,rows in [('evidence_record',self.records.values()),('example',self.examples),('output',[e['target'] for e in self.examples])]:
            validator=Draft202012Validator(load(HERE/f'schemas/{k}.schema.json'))
            for row in rows:validator.validate(row)
        for e in self.examples:
            require(e['record_id'] in self.records and set(e['requested_components'])==set(e['target']),'target projection mismatch');validate_output(e['target'],e,self.records[e['record_id']])
        jsonl(out/'evidence_records.jsonl',self.records.values());jsonl(out/'examples.jsonl',self.examples);jsonl(out/'review_queue.jsonl',self.review);jsonl(out/'slot_status.jsonl',self.slot_status);dump(out/'plan.json',self.plan)
        metadata_sources={n:sha(self.source/n) for n in ('train.split1.bundle.bin','annotations_verb.json','finebio_vocabulary_v1.json','protocol_step_mapping.json','finebio_timebase_audit_v1.json')};metadata_sources[self.a.coco.name]=sha(self.a.coco)
        dump(out/'source_manifest.json',{'split':self.split,'config':self.cfg,'config_sha256':sha(self.a.config),'metadata_sources':metadata_sources,'recordings':self.sources,'issues':self.issues})
        report={'status':'inspection_only','split':self.split,'slots':len(self.slot_status),'examples':len(self.examples),'by_family':dict(collections.Counter(e['family'] for e in self.examples)),'blocked':dict(collections.Counter(x['reason'] for x in self.slot_status if x['reason'])),'sft_ready':0,'spatial_status':dict(collections.Counter(self.records[e['record_id']]['evidence']['spatial']['status'] for e in self.examples)),'review_required':len(self.review)};dump(out/'report.json',report);print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--split',choices=['train','valid'],required=True);p.add_argument('--plan',type=Path);p.add_argument('--counts',type=Path);p.add_argument('--e-atomic-fraction',type=float,default=0.0);p.add_argument('--plan-only',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--config',type=Path,default=HERE/'config.json');p.add_argument('--coco',type=Path);p.add_argument('--annotations-dir',type=Path);p.add_argument('--video-dir',type=Path);p.add_argument('--image-dir',type=Path);p.add_argument('--cache-dir',type=Path);p.add_argument('--af',type=Path);p.add_argument('--ms',type=Path);p.add_argument('--sparse',type=Path);p.add_argument('--dense-root',type=Path);a=p.parse_args()
    for k in ('annotations_dir','video_dir','image_dir'):setattr(a,k,getattr(a,k) or a.source)
    a.coco=a.coco or a.source/f'v1_{a.split}_fpv.json';metadata=load(a.source/'annotations_verb.json')
    if a.plan:plan=load(a.plan)
    else:
        require(a.split=='train','validation requires the fixed plan');plan=training_plan(metadata,load(a.coco),load(a.counts) if a.counts else DEFAULT_COUNTS,a.seed,a.e_atomic_fraction)
    require(plan.get('split',a.split)==a.split,'plan split mismatch');allowed=set(ids_for(metadata,a.split));vids={s['video_id'] for s in plan['slots']};require(vids<=allowed,'wrong split in plan')
    if a.plan_only:require(not a.out.exists(),'refuse overwrite');dump(a.out,plan);return
    with tempfile.TemporaryDirectory(prefix='labcv_cache_') as td:Materializer(a,plan,Cache(a.cache_dir,{'actionformer':a.af,'mstcn':a.ms,'deformable_detr':a.sparse},vids,td)).write()
if __name__=='__main__':main()
