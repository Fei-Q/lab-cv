#!/usr/bin/env python3
"""Prepare one unified execution dataset from actual FineBio dev caches; no GPU/model imports."""
import argparse, collections, csv, json, math, random, sys
from pathlib import Path
from fractions import Fraction
from build_evidence import *
from sample_frames import FPS,W,H,plan,materialize
from prompts import render
ROOT=Path(__file__).resolve().parent
BASE=Path('/mnt/disks/labcv')
VER='labcv.execution.v1'


def read_labels(path,duration,vocab):
    acts=[];steps=[]
    with path.open(newline='') as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s,e=map(float,(r['start_sec'],r['end_sec']))
            if not (math.isfinite(s) and math.isfinite(e) and e>s):raise ValueError(f'Invalid annotation {path}:{i}')
            if e<=0 or s>=duration:continue
            row={'start_s':s,'end_s':e,'source_ref':f'{path.name}:line{i}'}
            if r['verb']:
                v,m,a=r['verb'],r['manipulated_object'],r['affected_object'] or 'none'
                if v not in vocab['verb'] or m not in vocab['coco_category'] or (a!='none' and a not in vocab['coco_category']):raise ValueError(f'Unknown annotation vocabulary {path}:{i}')
                acts.append({**row,'verb':v,'manipulated_object':m,'affected_object':a})
            elif r['task']:
                if r['task'] not in vocab['step']:raise ValueError(f'Unknown step label {path}:{i}')
                if r['task']!='background':steps.append({**row,'label':r['task']})
            else:raise ValueError(f'Unknown annotation row {path}:{i}')
    return ordered(acts),ordered(steps)

PAST={'take':'Picked up','put':'Placed','press':'Pressed','release':'Released','eject':'Ejected','open':'Opened','close':'Closed','insert':'Inserted','detach':'Detached','shake':'Shook'}
def desc(acts):
    # Concise summary of annotated operations; repeated atomic tuples are
    # collapsed only in the prose, not treated as absent in provenance.
    seen=set();unique=[]
    for a in acts:
        key=tuple(a[k] for k in ('verb','manipulated_object','affected_object'))
        if key not in seen:seen.add(key);unique.append(key)
    if not unique:return None
    if len(unique)>6:unique=[unique[round(i*(len(unique)-1)/5)] for i in range(6)]
    phrases=[]
    for v,m,a in unique:
        x=f'{PAST.get(v,v.capitalize())} {m.replace("_"," ")}'
        if a!='none':x+=f' (involving {a.replace("_"," ")})'
        phrases.append(x)
    return '; '.join(phrases)+'.'

def target(steps,acts,s,e):
    out=[];refs=[]
    for r in steps:
        if overlap(r,s,e)<=0:continue
        a,b=max(s,r['start_s']),min(e,r['end_s'])
        # Assign by majority of the action's visible duration, retaining ties.
        # This denotes temporal involvement, not a proven functional relation.
        relevant=[x for x in acts if overlap(x,a,b)>0 and overlap(x,a,b)+1e-9>=.5*overlap(x,s,e)]
        objects=sorted({x[k] for x in relevant for k in ('manipulated_object','affected_object') if x[k] not in ('none','left_hand','right_hand')})
        out.append({'s':r['label'],'t':[sec(a),sec(b)],'c':[r['start_s']<s,r['end_s']>e],'objects':objects if relevant else None,'execution':desc(relevant),'result':None})
        refs.append({'step':r.get('source_ref'),'operations':[x.get('source_ref') for x in relevant]})
    return {'steps':out},refs

def challenge(steps,ms,s,e):
    # Reference use ONLY for training/validation stratification, never model input.
    a=[r for r in steps if overlap(r,s,e)>.10];b=[r for r in ms if r['label']!='background' and overlap(r,s,e)>.10]
    def clipped(r):return {**r,'start_s':max(s,r['start_s']),'end_s':min(e,r['end_s'])}
    a,b=list(map(clipped,a)),list(map(clipped,b));pairs=sorted([(tiou(x,y),i,j) for i,x in enumerate(a) for j,y in enumerate(b) if x['label']==y['label']],reverse=True)
    ai=set();bj=set()
    for score,i,j in pairs:
        if score<.5 or i in ai or j in bj:continue
        ai.add(i);bj.add(j)
    return len(a)+len(b)-2*len(ai)

def spatial_cache(ix,vid,split,frames,classes,meta,root=None):
    import numpy as np
    candidates=([root/split/'detections'/vid/'receipt.json'] if root else [p for p in ix.get('receipt.json',[]) if p.parent.name==vid and p.parent.parent.name=='detections' and split in p.parts])
    p=next((p for p in candidates if p.is_file() and (p.parent/'data.npz').is_file()),None)
    if p is None:return {'status':'unavailable','reason':'No dense detection cache'},None
    r=load(p);f=p.parent/'data.npz';tb=r['timebase']
    if r['split']!=split or r['video_id']!=vid or tb['frame_count']!=meta['frame'] or Fraction(tb['fps'])!=FPS:raise ValueError(f'Dense receipt mismatch {p}')
    # Existing detector scores are uncalibrated. Select only nearest actual cache frames.
    with np.load(f,allow_pickle=False) as z:
        idx=z['source_frame_index'];off=z['frame_offsets'];scores=z['score_native'];cat=z['class_id'];bbox=z['bbox_xyxy_px'];pts=z['source_pts'];w,h=tb['image_wh'];snap=[]
        for n in frames:
            k=int(np.searchsorted(idx,n));k=min([i for i in (k-1,k) if 0<=i<len(idx)],key=lambda i:abs(int(idx[i])-n))
            if abs(int(idx[k])-n)>3:continue
            q=sorted([j for j in range(int(off[k]),int(off[k+1])) if scores[j]>=.3],key=lambda j:-float(scores[j]))[:16]
            records=[{'id':f'D{int(idx[k])}:{j-int(off[k])}','class':classes[int(cat[j])],'score_native':round(float(scores[j]),4),'bbox':[round(max(0,min(1000,float(x)*1000/d))) for x,d in zip(bbox[j],(w,h,w,h))]} for j in q]
            snap.append({'source_frame_index':int(idx[k]),'time_s':sec((int(pts[k])-tb['first_pts'])*Fraction(tb['time_base'])),'detections':records})
    # Nearby DETR timestamps are explicitly distinct from sampled image timestamps.
    return {'status':'available' if len(snap)==len(frames) else 'partial','snapshots':snap}, {'receipt':str(p),'data_sha256':r['data_sha256'],'source_video_sha256':r['source_video_sha256']}

def make_input(vid,split,protocol,ms,af,s,e,meta):
    local=local_evidence(ms,af,s,e);frames=plan(s,e,local['step_candidates'],local['atomic_candidates'],int(meta['frame']))
    for f in frames:f['path']=f"frames/{split}/{vid}/{f['source_frame_index']:07d}.png"
    return {'schema_version':VER,'split':split,'video_id':vid,'protocol':protocol,'recording_duration_s':sec(meta['duration']),'interval':[s,e],'global_step_candidates':ms,'local':local,'frames':frames,'spatial':{'status':'unavailable','reason':'Not materialized'}}

def choose(pool,total,hard_goal,seed):
    rng=random.Random(seed);groups=collections.defaultdict(list)
    for row in pool:groups[(bool(row['difficulty']),row['protocol_id'])].append(row)
    for g in groups.values():rng.shuffle(g)
    result=[];used=set();counts=collections.Counter();people=collections.Counter()
    def pick(hard,n):
        for _ in range(n):
            available=[(k,g) for k,g in groups.items() if k[0]==hard and g]
            if not available:break
            k,g=min(available,key=lambda t:(sum(x['protocol_id']==t[0][1] for x in result),t[0][1]))
            i=min(range(len(g)),key=lambda i:(counts[g[i]['vid']],people[g[i]['vid'].split('_')[0]],i))
            row=g.pop(i);key=(row['vid'],row['s'],row['e'])
            if key in used:raise ValueError('duplicate window')
            used.add(key);counts[row['vid']]+=1;people[row['vid'].split('_')[0]]+=1;result.append(row)
    pick(True,hard_goal);pick(False,total-len(result));pick(True,total-len(result))
    if len(result)<total:raise ValueError(f'Only {len(result)} eligible windows for {total} requested')
    rng.shuffle(result);return result

def jsonl(path,rows):
    with path.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--source',type=Path);p.add_argument('--annotations-dir',type=Path);p.add_argument('--cache-dir',type=Path);p.add_argument('--af',type=Path);p.add_argument('--ms',type=Path);p.add_argument('--dense-root',type=Path);p.add_argument('--video-root',type=Path);p.add_argument('--out',type=Path);p.add_argument('--train-count',type=int,default=150);p.add_argument('--valid-count',type=int,default=15);p.add_argument('--workers',type=int,default=4);p.add_argument('--extract-frames',action='store_true');a=p.parse_args()
    base=a.base;out=a.out or base/'execution/inputs-v1';source=a.source or base/'source';vr=a.video_root or base/'media';ix=index_files(base)
    for root in (a.source,a.annotations_dir,a.cache_dir,a.dense_root):
        if root is not None and root.is_dir() and not root.is_relative_to(base):
            for k,ps in index_files(root).items():ix[k].extend(ps)
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}; choose a new --out')
    def asset(name):return source/name if (source/name).is_file() else find(ix,name)
    metadata=asset('annotations_verb.json');splitfile=asset('train.split1.bundle.bin');db=load(metadata)['database'];vocab_path=asset('finebio_vocabulary_v1.json');vocab=load(vocab_path)
    if vocab['namespaces']!=load(ROOT/'reference/finebio_vocabulary_v1.json')['namespaces']:raise ValueError('Vocabulary differs from archived project vocabulary')
    train=set(splitfile.read_text().split());valid={v for v,r in db.items() if r['subset']=='validation'}
    if len(train)!=161 or len(valid)!=30 or train!={v for v,r in db.items() if r['subset']=='training'} or train&valid or {v.split('_')[0] for v in train}&{v.split('_')[0] for v in valid}:raise ValueError('Official FineBio split mismatch')
    prot=load(ROOT/'reference/protocols.json'); mapping=source/'protocol_step_mapping.json'
    if mapping.is_file():
        source_prot={r['protocol_id']:{'status':'available','protocol_id':r['protocol_id'],'name':r['name'],'steps':[{k:s[k] for k in ('step_id','native_label','description')} for s in r['steps']]} for r in load(mapping)['protocols']}
        if source_prot!=prot:raise ValueError('Expected protocol source differs from archived SOP')
    ids={};labels={};sources={};vids=set()
    for split,vs in [('train',train),('valid',valid)]:
        ids[split]=[]
        for v in sorted(vs):
            if not (vr/split/(v+'.mp4')).is_file():continue
            try:ann=(a.annotations_dir/(v+'.txt')) if a.annotations_dir and (a.annotations_dir/(v+'.txt')).is_file() else find(ix,v+'.txt',split)
            except FileNotFoundError:continue
            acts,steps=read_labels(ann,db[v]['duration'],vocab['namespaces']);
            if not steps:continue
            ids[split].append(v);vids.add(v);labels[v]=(acts,steps);sources[v]={'annotation_path':str(ann),'annotation_sha256':sha(ann)}
    if not ids['train'] or not ids['valid']:raise ValueError(f'No source recordings in one split: { {k:len(v) for k,v in ids.items()} }; inspect media and annotations paths')
    print('Eligible local recordings', {k:len(v) for k,v in ids.items()},flush=True)
    comp={c['label']:c for c in vocab['crosswalk']['fused_components_by_id']};classes=[k for k,v in sorted(vocab['namespaces']['coco_category'].items(),key=lambda x:x[1])]
    af,arp=read_cache(ix,'actionformer',vids,a.af,lambda raw,v:normalize_af(raw,comp));ms,mrp=read_cache(ix,'mstcn',vids,a.ms,normalize_ms)
    for v in vids:sources[v].update(actionformer=arp[v],mstcn=mrp[v])
    out.mkdir(parents=True);all_inputs=[];summary={};selected_manifest={};reports=[]
    for split,total,hard_goal in [('train',a.train_count,round(a.train_count/3)),('valid',a.valid_count,round(a.valid_count/3))]:
        pool=[]
        for v in ids[split]:
            acts,steps=labels[v];pid='protocol_'+v.split('_')[1]
            for s,e in windows(ms[v],af[v],db[v]['duration']):
                t,_=target(steps,acts,s,e)
                if len(t['steps'])>6:continue
                if not t['steps'] and not any(overlap(r,s,e)>.1 and r['label']!='background' for r in ms[v]):continue
                # Empty targets from annotation-negative regions are not proof of absence;
                # do not use them for training/validation until visually reviewed.
                if not t['steps']:continue
                pool.append({'vid':v,'s':s,'e':e,'protocol_id':pid,'difficulty':challenge(steps,ms[v],s,e)})
        chosen=choose(pool,total,hard_goal,42 if split=='train' else 43);rows=[];targs=[];rendered=[]
        for i,x in enumerate(chosen,1):
            v,s,e=x['vid'],x['s'],x['e'];eid=f'{split.upper()}_{i:03d}';inp=make_input(v,split,prot[x['protocol_id']],ms[v],af[v],s,e,db[v]);inp['example_id']=eid
            spatial,sp=spatial_cache(ix,v,split,[f['source_frame_index'] for f in inp['frames'][::max(1,math.ceil(len(inp['frames'])/8))]],classes,db[v],a.dense_root);inp['spatial']=spatial
            if sp:sources[v]['dense']=sp
            t,refs=target(labels[v][1],labels[v][0],s,e);rows.append(inp);targs.append({'example_id':eid,'target':t,'provenance':refs,'supervision':'annotation_derived_not_visually_adjudicated','result_supervision':'unavailable','selection_difficulty':x['difficulty']});rendered.append({'example_id':eid,**render(inp)})
        d=out/split;d.mkdir();jsonl(d/'inputs.jsonl',rows);jsonl(d/'targets.jsonl',targs);jsonl(d/'prompts.jsonl',rendered)
        # Human-readable inputs and targets, separate from training data selection.
        dump(d/'preview.json',[{'example_id':r['example_id'],'input':r,'target':t['target']} for r,t in zip(rows[:5],targs[:5])]);all_inputs+=rows
        summary[split]={'examples':len(rows),'recordings':len({r['video_id'] for r in rows}),'participants':len({r['video_id'].split('_')[0] for r in rows}),'protocols':dict(collections.Counter(r['protocol']['protocol_id'] for r in rows)),'challenge':sum(bool(t['selection_difficulty']) for t in targs),'frame_requests':sum(len(r['frames']) for r in rows),'step_targets':sum(len(t['target']['steps']) for t in targs),'spatial':dict(collections.Counter(r['spatial']['status'] for r in rows)),'local_source_recordings':len(ids[split]),'eligible_windows':len(pool)}
        print(split,summary[split],flush=True)
    dump(out/'source_manifest.json',{'schema_version':VER,'metadata_sha256':sha(metadata),'train_split_sha256':sha(splitfile),'vocabulary_sha256':sha(vocab_path),'protocols_sha256':sha(ROOT/'reference/protocols.json'),'recordings':{v:sources[v] for v in sorted({r['video_id'] for r in all_inputs})}})
    dump(out/'summary.json',{'status':'planned_frames','counts':summary,'config':{'train_count':a.train_count,'valid_count':a.valid_count,'frames':{'ordinary':16,'complex':32,'width':W,'height':H},'seed':42,'af_score_min':.2,'af_max':48,'detr_score_min':.3,'detr_max_per_snapshot':16,'timebase':'recording-relative seconds'}})
    if a.extract_frames:
        materialize(out,all_inputs,{'train':vr/'train','valid':vr/'valid'},a.workers)
        report=load(out/'summary.json');report['status']='frames_materialized';dump(out/'summary.json',report)
    print('Prepared:',out,flush=True)
if __name__=='__main__':main()
