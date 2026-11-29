"""Window-level evaluation, annotation agreement (not adjudicated hallucination rates).
Prediction JSONL: {example_id, raw_response}. B0 projections explicitly separate.
"""
import argparse, collections, json, math, re
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from data import SCHEMA, require, read_rows, index
from build import sha

ROLE=('hand','verb','manipulated_object','affected_object')
LEVELS={'verb':('verb',),'hand_verb':ROLE[:2],'hand_verb_manipulated':ROLE[:3],'complete':ROLE,'verb_manipulated_affected':ROLE[1:]}
THRESHOLDS=(.3,.5,.7)

def interval(x):return float(x['start_s']),float(x['end_s'])
def tiou(a,b):
    s,e=interval(a);u,v=interval(b);inter=max(0,min(e,v)-max(s,u));union=max(e,v)-min(s,u)
    return inter/union if union>0 else 0.
def biou(a,b):
    x,y,X,Y=a;u,v,U,V=b;i=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v));d=(X-x)*(Y-y)+(U-u)*(V-v)-i
    return i/d if d>0 else 0.
def match(p,g,compatible,similarity,threshold):
    """Lexicographic maximum cardinality then total IoU, deterministic SciPy assignment.
    A forbidden edge contributes zero; dummy nodes are unnecessary because unmatched
    endpoints can be paired by zero-weight edges and dropped.
    """
    if not p or not g:return []
    n,m=len(p),len(g);bonus=min(n,m)+1;weights=np.zeros((n,m));sim=np.zeros_like(weights)
    for i,a in enumerate(p):
        for j,b in enumerate(g):
            if compatible(a,b):
                z=similarity(a,b)
                if z>=threshold:weights[i,j]=bonus+z;sim[i,j]=z
    ii,jj=linear_sum_assignment(weights,maximize=True)
    return [(int(i),int(j),float(sim[i,j])) for i,j in zip(ii,jj) if weights[i,j]>0]
def counts(p,g,pairs):return {'tp':len(pairs),'pred':len(p),'ref':len(g)}
def prf(c):
    t,p,r=c['tp'],c['pred'],c['ref'];return dict(c,precision=t/p if p else None,recall=t/r if r else None,f1=2*t/(p+r) if p+r else None,unmatched=p-t,missed=r-t)
def equal_fields(fields):return lambda a,b:all(a.get(k)==b.get(k) for k in fields)
def one(a,b):return 1.

def parse(raw):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate JSON key '+k)
            d[k]=v
        return d
    def bad(x):raise ValueError('nonfinite JSON constant '+x)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)

def finite(x):
    if isinstance(x,float):return math.isfinite(x)
    if isinstance(x,dict):return all(finite(v) for v in x.values())
    if isinstance(x,list):return all(finite(v) for v in x)
    return True

def validate_output(out,e,r):
    SCHEMA.validate(out);require(finite(out),'nonfinite number');require(set(out)==set(e['requested_components']),'requested component mismatch')
    ids={k:set() for k in ('objects','actions','events','steps')};duration=r['window']['duration_s']
    for k in ids:
        rows=out.get(k,[]);values=[x['id'] for x in rows if 'id' in x];require(len(values)==len(set(values)),f'duplicate {k} ID');ids[k]=set(values)
    for k in ('actions','steps','events','intervals'):
        for x in out.get(k,[]):
            if k=='actions' and e['family']!='B':require('id' in x and 'start_s' in x,'timed action missing id/time')
            if 'start_s' in x or 'end_s' in x:
                s,t=interval(x);require(0<=s<t<=duration+1e-5,'invalid/out-of-window interval')
                if x.get('start_truncated'):require(s<=1e-5,'truncated start must equal window start')
                if x.get('end_truncated'):require(abs(t-duration)<=1e-5,'truncated end must equal window end')
    for o in out.get('objects',[]):
        for obs in o.get('observations',[]):
            require(0<=obs['time_s']<=duration+1e-5,'object time outside window')
            if 'bbox' in obs:
                x,y,X,Y=obs['bbox'];require(x<X and y<Y,'degenerate box')
    for x in out.get('actions',[])+out.get('scene',{}).get('relationships',[]):require(set(x.get('object_refs',{}).values())<=ids['objects'],'dangling object reference')
    for x in out.get('events',[])+out.get('steps',[]):
        require(set(x.get('action_refs',[]))<=ids['actions'] and set(x.get('event_refs',[]))<=ids['events'] and set(x.get('object_refs',[]))<=ids['objects'],'dangling event/step reference')
        require(all(l['action_ref'] in ids['actions'] for l in x.get('temporal_action_links',[])),'dangling overlap link')
        if 'expected_step_ref' in x:require(x['expected_step_ref'] in {s['step_id'] for s in r['evidence']['protocol'].get('steps',[])},'unknown expected step')
    cand={x['id'] for name in ('actionformer','mstcn') for x in r['evidence'][name].get('records',[])}|{d['id'] for f in r['evidence']['spatial'].get('records',[]) for d in f['detections']}
    dets={d['id'] for f in r['evidence']['spatial'].get('records',[]) for d in f['detections']};tracks={d['track_ref'] for f in r['evidence']['spatial'].get('records',[]) for d in f['detections'] if 'track_ref' in d}
    for o in out.get('objects',[]):
        for obs in o.get('observations',[]):
            if 'detection_ref' in obs:require(obs['detection_ref'] in dets,'unknown detection reference')
            if 'track_ref' in obs:require(obs['track_ref'] in tracks,'unknown track reference')
    seen=set()
    for x in out.get('verification',[]):
        require(x['candidate_ref'] in cand and x['candidate_ref'] not in seen,'unknown/duplicate verification candidate');seen.add(x['candidate_ref'])
        for field,kind in [('corrected_action_ref','actions'),('corrected_step_ref','steps'),('corrected_object_ref','objects')]:
            if field in x:require(x[field] in ids[kind],'dangling correction reference')

def box_rows(objects):
    return [{'id':o['id'],'class':o['class'],'time_s':b['time_s'],'bbox':b['bbox']} for o in objects for b in o.get('observations',[]) if 'bbox' in b]

def temporal_errors(p,g,pairs):
    # Conditional boundary error (matched only); missed events are separately reflected in recall.
    s=[];e=[];io=[]
    for i,j,z in pairs:
        a,b=p[i],g[j];io.append(z)
        if not b.get('start_truncated'):s.append(abs(a['start_s']-b['start_s']))
        if not b.get('end_truncated'):e.append(abs(a['end_s']-b['end_s']))
    return {'matched_ious':io,'start_abs_errors':s,'end_abs_errors':e}

def levenshtein(a,b):
    dp=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(dp[j]+1,new[-1]+1,dp[j-1]+(x!=y)))
        dp=new
    return dp[-1]
def sequence(rows):
    # Keep actual occurrences; coalesce adjacent equal-label touching segments only for conventional edit view.
    result=[];last_end=None
    for x in sorted(rows,key=lambda z:(z['start_s'],z['end_s'],z['label'])):
        if result and result[-1]==x['label'] and abs(x['start_s']-last_end)<=1e-5:last_end=max(last_end,x['end_s']);continue
        result.append(x['label']);last_end=x['end_s']
    return result

def step_accuracy(p,g):
    # Evaluate only reference-annotated time. A conflicting overlapping prediction is not correct.
    edges=sorted({t for x in p+g for t in interval(x)});good=total=ambiguous=0.
    for a,b in zip(edges,edges[1:]):
        mid=(a+b)/2;ref={x['label'] for x in g if x['start_s']<=mid<x['end_s']};pred={x['label'] for x in p if x['start_s']<=mid<x['end_s']}
        if len(ref)!=1:ambiguous+= (b-a) if len(ref)>1 else 0;continue
        total+=b-a;good+=(b-a)*(pred==ref)
    return {'correct_annotated_seconds':good,'annotated_seconds':total,'ambiguous_reference_seconds':ambiguous}

def score(out,e,r,b0=False):
    g=e['target'];metrics={};detail={}
    if 'actions' in g and 'actions' in out:
        p,t=out['actions'],g['actions'];timed=e['family']=='E';levels=LEVELS if not b0 else {k:v for k,v in LEVELS.items() if 'hand' not in v}
        for level,fields in levels.items():
            for th in THRESHOLDS if timed else (1.,):
                pairs=match(p,t,equal_fields(fields),tiou if timed else one,th);key=f'action/{level}'+(f'@{th:g}' if timed else '');metrics[key]=counts(p,t,pairs)
                if timed and th==.5 and level=='complete':
                    detail['action_boundaries']=temporal_errors(p,t,pairs)
                    # Only different-hand overlapping reference events are counted in this diagnostic.
                    overlap={j for j,x in enumerate(t) if any(j!=k and x['hand']!=y['hand'] and min(x['end_s'],y['end_s'])>max(x['start_s'],y['start_s']) for k,y in enumerate(t))}
                    detail['concurrent_ref']=len(overlap);detail['concurrent_matched']=len(overlap&{j for _,j,_ in pairs})
                    order_n=order_ok=0
                    for i,j,_ in pairs:
                        for k,l,_ in pairs:
                            if j!=l and t[j]['end_s']<=t[l]['start_s']:
                                order_n+=1;order_ok+=p[i]['end_s']<=p[k]['start_s']
                    detail.update(order_pairs=order_n,order_correct=order_ok)
    if 'intervals' in g and 'intervals' in out:
        p,t=out['intervals'],g['intervals']
        for th in THRESHOLDS:metrics[f'grounding@{th:g}']=counts(p,t,match(p,t,lambda a,b:True,tiou,th))
        detail['grounding_boundaries']=temporal_errors(p,t,match(p,t,lambda a,b:True,tiou,1e-12))
    objectmap={}
    if 'objects' in g and 'objects' in out:
        p,t=out['objects'],g['objects'];metrics['object/class']=counts(p,t,match(p,t,equal_fields(('class',)),one,1.))
        pb,gb=box_rows(p),box_rows(t)
        # Include a missing box as a missed GT; predicted objects without boxes are not localization claims.
        for th in (.5,.75):
            pairs=match(pb,gb,lambda a,b:a['class']==b['class'] and abs(a['time_s']-b['time_s'])<=1e-5,lambda a,b:biou(a['bbox'],b['bbox']),th);metrics[f'object/box@{th:g}']=counts(pb,gb,pairs)
            if th==.5:objectmap={pb[i]['id']:gb[j]['id'] for i,j,_ in pairs}
    if 'scene' in g and 'scene' in out and 'relationships' in g['scene']:
        p,t=out['scene'].get('relationships',[]),g['scene']['relationships'];metrics['relationship/semantic']=counts(p,t,match(p,t,equal_fields(ROLE),one,1.))
        linked=[x for x in t if x.get('object_refs')];linkedp=[x for x in p if x.get('object_refs')]
        def grounded(a,b):return equal_fields(ROLE)(a,b) and all(objectmap.get(a.get('object_refs',{}).get(k))==v for k,v in b['object_refs'].items())
        metrics['relationship/grounded@0.5']=counts(linkedp,linked,match(linkedp,linked,grounded,one,1.))
    if 'steps' in g and 'steps' in out:
        p,t=out['steps'],g['steps']
        for th in (.1,.25,.5,.75):metrics[f'step/segment@{th:g}']=counts(p,t,match(p,t,equal_fields(('label',)),tiou,th))
        a,b=sequence(p),sequence(t);den=max(len(a),len(b));detail['step_edit']=1-levenshtein(a,b)/den if den else None;detail['step_accuracy']=step_accuracy(p,t)
    if 'verification' in g and 'verification' in out:
        if e['supervision']['status']=='human_verified':
            p={x['candidate_ref']:x['assessment'] for x in out['verification']};t={x['candidate_ref']:x['assessment'] for x in g['verification']};detail['verification_confusion']=[{'ref':v,'pred':p.get(k,'missing')} for k,v in t.items()];detail['extra_verification_refs']=len(set(p)-set(t))
        else:detail['verification_excluded']='not human verified'
    return {'metrics':metrics,'detail':detail}

def b0_project(e,r):
    # Compare only shared capabilities. Never use reference targets to choose candidates.
    ev=r['evidence'];duration=r['window']['duration_s'];out={}
    def clip(x):
        a,b=interval(x);s=max(0,a);t=min(duration,b)
        return dict(start_s=s,end_s=t,start_truncated=a<0,end_truncated=b>duration) if s<t else None
    if e['family']=='E' and ev['actionformer']['status']=='available':
        out['actions']=[dict(id=x['id'],**{k:x[k] for k in ROLE[1:]},**z) for x in ev['actionformer']['records'] if (z:=clip(x))]
    if 'steps' in e['requested_components'] and ev['mstcn']['status']=='available':out['steps']=[dict(id=x['id'],label=x['label'],**z) for x in ev['mstcn']['records'] if (z:=clip(x))]
    if e['family']=='A' and ev['spatial']['status']=='available':out['objects']=[{'id':d['id'],'class':d['class'],'observations':[{'time_s':f['time_s'],'bbox':d['bbox']}]} for f in ev['spatial']['records'] for d in f['detections']]
    return out

def evaluate(dataset,predictions=None,mode='predictions',split='valid',ids=None):
    dataset=Path(dataset);es=[e for e in read_rows(dataset/'examples.jsonl') if e['split']==split];
    if ids is not None:
        require(len(ids)==len(set(ids)) and set(ids)<={e['example_id'] for e in es},'invalid selected evaluation IDs');es=[e for e in es if e['example_id'] in set(ids)]
    require(es,'no examples for requested split');require(split in ('train','valid'),'test evaluation not enabled in this development tool');rs=index(read_rows(dataset/'evidence_records.jsonl'),'record_id');ps=index(read_rows(predictions),'example_id') if predictions else {};require(set(ps)<={e['example_id'] for e in es},'unexpected predictions outside selected split');rows=[]
    for e in es:
        eid=e['example_id'];r=rs[e['record_id']];require(r['split']==e['split'],'record split mismatch');validate_output(e['target'],e,r)
        parsed=valid=False;error=None
        if mode=='b0':out=b0_project(e,r);parsed=valid=None
        else:
            try:
                raw=ps[eid]['raw_response'];out=parse(raw);parsed=True;validate_output(out,e,r);valid=True
            except Exception as ex:
                error=str(ex).splitlines()[0][:500];out={k:({} if k=='scene' else []) for k in e['requested_components']}
        rows.append(dict(example_id=eid,video_id=r['video_id'],family=e['family'],variant=e['variant'],parsed=parsed,valid=valid,error=error,supported_components=list(out),**score(out,e,r,mode=='b0')))
    def aggregate(rr):
        pool=collections.defaultdict(collections.Counter);n=collections.Counter()
        for row in rr:
            for key,c in row['metrics'].items():pool[key].update(c);n[key]+=1
        d={key:dict(prf(c),n_examples=n[key]) for key,c in sorted(pool.items())}
        stats={}
        for kind in ('action_boundaries','grounding_boundaries'):
            for field in ('matched_ious','start_abs_errors','end_abs_errors'):
                vals=[v for row in rr for v in row['detail'].get(kind,{}).get(field,[])];stats[f'{kind}/{field}']={'n':len(vals),'mean':float(np.mean(vals)) if vals else None}
        for field in ('order','concurrent'):
            num=sum(x['detail'].get('order_correct' if field=='order' else 'concurrent_matched',0) for x in rr);den=sum(x['detail'].get('order_pairs' if field=='order' else 'concurrent_ref',0) for x in rr);stats[field]={'numerator':num,'denominator':den,'rate':num/den if den else None}
        acc=collections.Counter();ed=[];conf=collections.Counter()
        for x in rr:
            acc.update(x['detail'].get('step_accuracy',{}));z=x['detail'].get('step_edit')
            if z is not None:ed.append(z)
            for c in x['detail'].get('verification_confusion',[]):conf[(c['ref'],c['pred'])]+=1
        stats['step_annotated_time_accuracy']=dict(acc,accuracy=acc['correct_annotated_seconds']/acc['annotated_seconds'] if acc['annotated_seconds'] else None);stats['step_edit']={'n':len(ed),'mean':float(np.mean(ed)) if ed else None}
        labels=['retain','revise','reject','unresolved'];class_stats={}
        for l in labels:
            tp=conf[l,l];ref=sum(v for (a,b),v in conf.items() if a==l);pred=sum(v for (a,b),v in conf.items() if b==l);class_stats[l]=prf({'tp':tp,'pred':pred,'ref':ref})
        vals=[v['f1'] for v in class_stats.values() if v['ref']>0];stats['verification']={'confusion':[{'ref':a,'pred':b,'count':v} for (a,b),v in sorted(conf.items())],'class':class_stats,'macro_f1_reference_present':float(np.mean(vals)) if vals else None}
        return {'metrics':d,'diagnostics':stats}
    return {'dataset_hashes':{n:sha(dataset/n) for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')},'mode':mode,'split':split,'n_examples':len(rows),'n_recordings':len({r['video_id'] for r in rows}),'parsed':sum(r['parsed'] is True for r in rows) if mode!='b0' else None,'valid':sum(r['valid'] is True for r in rows) if mode!='b0' else None,'all':aggregate(rows),'by_family':{f:aggregate([r for r in rows if r['family']==f]) for f in sorted({r['family'] for r in rows})},'rows':rows,'caution':'Window-level reference agreement only. B0 uses filtered prompt candidates, not full native benchmark. Train pilot is not validation. Unmatched is not hallucination.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--predictions',type=Path);p.add_argument('--mode',choices=['predictions','b0'],default='predictions');p.add_argument('--split',choices=['train','valid'],default='valid');p.add_argument('--out',type=Path,required=True);p.add_argument('--ids',type=Path);p.add_argument('--inspection',action='store_true',help='allow unreleased diagnostic evaluation; not primary validation');a=p.parse_args();require(a.mode=='b0' or a.predictions is not None,'predictions required');ids=json.loads(a.ids.read_text()) if a.ids else None
    if a.split=='valid' and not a.inspection:
        from release_dataset import load_release
        load_release(a.dataset,a.split,ids or [e['example_id'] for e in read_rows(a.dataset/'examples.jsonl') if e['split']==a.split])
    report=evaluate(a.dataset,a.predictions,a.mode,a.split,ids);report['scope']='inspection' if a.inspection or a.split=='train' else 'released_validation';a.out.parent.mkdir(parents=True,exist_ok=True);require(not a.out.exists(),'refuse overwrite');a.out.write_text(json.dumps(report,indent=2,allow_nan=False));print(f"Evaluated {report['n_examples']} examples; mode={a.mode}, valid={report['valid']}")
