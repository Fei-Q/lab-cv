"""Deterministic, reference-independent extraction; annotation-agreement diagnostics.
No model calls, no changes to targets or raw predictions. Strict scoring is separate.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

VERSION = 'labcv-composite-v1'
WEIGHTS = {'actions': .35, 'temporal': .25, 'procedure': .20, 'objects_relationships': .10, 'compliance': .10}
ACTION_KEYS = ('hand', 'verb', 'manipulated_object', 'affected_object')
ACTION_LEVELS = {'verb': ('verb',), 'hand_verb': ('hand', 'verb'), 'hand_verb_manipulated': ('hand', 'verb', 'manipulated_object'), 'verb_manipulated_affected': ('verb','manipulated_object','affected_object'), 'complete': ACTION_KEYS}
COMPONENTS = ('objects', 'relationships', 'actions', 'intervals', 'steps', 'verification')
# Fixed lexical taxonomy, not tuned to the reference labels of any example.
OBJECT_GROUPS = {f'{color}_{kind}': kind for color in ('blue','red','yellow','white','black','green') for kind in ('pipette','tip','tip_rack')}
OBJECT_GROUPS.update({'8_channel_pipette':'pipette','8_channel_tip_rack':'tip_rack','8_channel_tip':'tip'})


def require(ok, message):
    if not ok: raise ValueError(message)


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def index(rows, key):
    d = {}
    for row in rows:
        require(row[key] not in d, f'duplicate {key}: {row[key]}'); d[row[key]] = row
    return d


def finite(x):
    return isinstance(x, (int,float)) and not isinstance(x,bool) and math.isfinite(x)


def norm(s):
    return re.sub(r'[\s-]+','_',s.strip().lower()) if isinstance(s,str) and s.strip() else None


def parse_array_prefix(s, pos):
    out=[]; decoder=json.JSONDecoder()
    while pos < len(s):
        while pos<len(s) and s[pos].isspace(): pos+=1
        if pos==len(s) or s[pos]==']': break
        try: item,end=decoder.raw_decode(s,pos)
        except ValueError: break
        out.append(item); pos=end
        while pos<len(s) and s[pos].isspace(): pos+=1
        if pos==len(s) or s[pos]!=',': break
        pos+=1
    return out


def parse_response(raw):
    # Strip only outer code fences; do not extract arbitrary prose or guess incomplete values.
    s=raw.strip()
    s=re.sub(r'^```(?:json)?\s*','',s,flags=re.I)
    s=re.sub(r'\s*```$','',s)
    try: return json.loads(s), 'json'
    except ValueError:
        if s.startswith('['): return parse_array_prefix(s,1),'prefix_array'
        if s.startswith('{'):
            # Scan structural keys outside strings; recover only complete array items.
            # First explicit occurrence wins, rather than selecting the best against targets.
            found={}; decoder=json.JSONDecoder(); i=0
            while i<len(s):
                if s[i]!='"': i+=1; continue
                try: key,j=decoder.raw_decode(s,i)
                except ValueError: break
                tail=re.match(r'\s*:\s*\[',s[j:])
                if key in COMPONENTS and tail and key not in found:
                    found[key]=parse_array_prefix(s,j+tail.end())
                i=j
            if found:return found,'prefix_components'
            # Explicit four-string tuple with braces, no inferred values.
            if re.fullmatch(r'\{\s*"[^"\\]*"\s*,\s*"[^"\\]*"\s*,\s*"[^"\\]*"\s*,\s*"[^"\\]*"\s*\}',s):
                return [json.loads('['+s[1:-1]+']')],'tuple'
        return None,'unrecoverable'


def action(x):
    if isinstance(x,list) and len(x)==4 and norm(x[0]) in ('left_hand','right_hand') and all(isinstance(v,str) for v in x):
        x=dict(zip(ACTION_KEYS,x))
    if not isinstance(x,dict):return None
    y=dict(x)
    if 'affected_object' not in y and norm(y.get('affected_object_absence'))=='none':y['affected_object']='none'
    # Single hand-key and no explicit verb: interpret as verb only if manipulated_object is explicit.
    hands=[h for h in ('left_hand','right_hand') if isinstance(y.get(h),str)]
    if 'hand' not in y and len(hands)==1:
        y['hand']=hands[0]
        if 'verb' not in y and isinstance(y.get('manipulated_object'),str):y['verb']=y[hands[0]]
    if not norm(y.get('verb')):return None
    return y


def recover(raw, requested, step_vocab=()):
    """Only requested components and explicit records; no reference annotations passed in."""
    value,mode=parse_response(raw); requested=set(requested)
    if 'scene' in requested:requested.add('relationships')
    fields={}; source={}; unknown={}
    if isinstance(value,dict):
        for c in COMPONENTS:
            if c not in requested:continue
            v=value.get(c)
            if c=='relationships' and isinstance(value.get('scene'),dict):v=value['scene'].get(c,v)
            if isinstance(v,list):fields[c]=v;source[c]='named_array'
            elif isinstance(v,dict):fields[c]=[v];source[c]='named_single'
        if 'actions' in requested and 'actions' not in fields and action(value):fields['actions']=[value];source['actions']='root_action'
    elif isinstance(value,list):
        if len(requested & set(COMPONENTS))==1:
            c=next(iter(requested & set(COMPONENTS)));fields[c]=value;source[c]='root_array'
        else:
            # Split multi-component root arrays by explicit fields only.
            for item in value:
                if not isinstance(item,dict):continue
                c='actions' if 'verb' in item else 'steps' if 'label' in item or norm(item.get('id')) in step_vocab else 'objects' if 'class' in item else None
                if c in requested:fields.setdefault(c,[]).append(item);source[c]='root_array_typed'
    for c,arr in fields.items():
        if c=='intervals' and len(arr)==2 and all(finite(v) for v in arr):arr=[dict(start_s=arr[0],end_s=arr[1])]
        out=[]
        for x in arr:
            if c in ('actions','relationships'): y=action(x)
            elif c=='steps' and isinstance(x,dict):
                y=dict(x)
                if 'label' not in y and norm(y.get('id')) in step_vocab:y['label']=y['id']
                if not norm(y.get('label')):y=None
            elif c=='objects' and isinstance(x,dict) and norm(x.get('class')):y=x
            elif c=='intervals' and isinstance(x,dict) and finite(x.get('start_s')) and finite(x.get('end_s')):y=x
            elif c=='verification' and isinstance(x,dict) and norm(x.get('assessment')):y=x
            else:y=None
            if y is not None:out.append(y)
        # Keep duplicates and invalid records as false-positive slots, not silent deletion.
        unknown[c]=len(arr)-len(out);fields[c]=out
    return fields,source,unknown,mode


def eq(a,b,keys,coarse=False):
    for k in keys:
        x,y=norm(a.get(k)),norm(b.get(k))
        if coarse and k in ('manipulated_object','affected_object','class'):
            x,y=OBJECT_GROUPS.get(x,x),OBJECT_GROUPS.get(y,y)
        if x is None or y is None or x!=y:return False
    return True


def interval(a):
    x,y=a.get('start_s'),a.get('end_s')
    return (x,y) if finite(x) and finite(y) and 0<=x<y else None


def tiou(a,b):
    p,g=interval(a),interval(b)
    if p is None or g is None:return 0.
    x,y=p;u,v=g
    return max(0,min(y,v)-max(x,u))/(max(y,v)-min(x,u))


def bbox(a):
    v=a.get('observations')
    if not isinstance(v,list) or not v or not isinstance(v[0],dict):return None
    v=v[0].get('bbox')
    if not isinstance(v,list) or len(v)!=4 or not all(finite(x) for x in v):return None
    x,y,z,w=v
    return v if 0<=x<z<=1000 and 0<=y<w<=1000 else None


def biou(a,b):
    p,g=bbox(a),bbox(b)
    if p is None or g is None:return 0.
    x,y,z,w=p;u,v,q,r=g
    i=max(0,min(z,q)-max(x,u))*max(0,min(w,r)-max(y,v))
    return i/((z-x)*(w-y)+(q-u)*(r-v)-i)


def match(p,g,quality):
    # Fractional credit with one-to-one matching; priority to maximum total quality.
    if not p or not g:return 0.,[]
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    a=np.asarray([[float(quality(x,y)) for y in g] for x in p]);i,j=linear_sum_assignment(-a)
    pairs=[(p[x],g[y],float(a[x,y])) for x,y in zip(i,j) if a[x,y]>0]
    return sum(v for _,_,v in pairs),pairs


def counts(tp,pred,ref):
    return {'tp':tp,'pred':pred,'ref':ref,'precision':tp/pred if pred else None,'recall':tp/ref if ref else None,'f1':2*tp/(pred+ref) if pred+ref else None}


def report(dataset,predictions,strict,step_vocab=(),ids=None):
    dataset=Path(dataset); examples=index(read_rows(dataset/'examples.jsonl'),'example_id'); raw=index(read_rows(predictions),'example_id')
    strict_rows=index(strict['rows'],'example_id'); ids=list(strict_rows) if ids is None else list(ids)
    require(len(ids)==len(set(ids)) and set(ids)==set(raw)==set(strict_rows),'prediction, strict report and evaluation IDs differ')
    require(all(i in examples and examples[i]['split']==strict['split'] for i in ids),'wrong split or ID')
    hashes={n:hashlib.sha256((dataset/n).read_bytes()).hexdigest() for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')}
    require(strict['dataset_hashes']==hashes,'strict report targets differ')
    totals=defaultdict(lambda:[0.,0,0]); rows=[]; coverage=Counter(); availability=Counter(); generation=defaultdict(list)
    for i in ids:
        e=examples[i];fam=e['family'];rr=raw[i];g=e['target'];p,source,unknown,mode=recover(rr['raw_response'],e['requested_components'],step_vocab)
        row={'example_id':i,'family':fam,'parse_mode':mode,'recovery_sources':source,'uninterpretable_items':unknown,'metrics':{},'strict_valid':strict_rows[i]['valid'],'termination':rr.get('termination')}
        row['duplicate_records']={c:len(xs)-len({json.dumps({k:v for k,v in x.items() if k!='id'},sort_keys=True) for x in xs}) for c,xs in p.items()}
        for k in ('generated_tokens','prepare_s','generation_s','peak_allocated_bytes','peak_reserved_bytes'):
            if finite(rr.get(k)):generation[k].append(rr[k])
        generation['generation_limit'].append(rr.get('termination')=='generation_limit')
        for c in source:coverage[f'{fam}/{c}']+=1
        # D has no visual-truth reference in inspection; retain raw assessments and report coverage, not accuracy.
        if fam=='D':
            row['verification_assessments']=[x.get('assessment') for x in p.get('verification',[])];row['reference_status']=e['supervision']['status']
            if e['supervision']['status']=='human_verified' and g.get('verification'):
                a=p.get('verification',[]); ref=g['verification']; tp,_=match(a,ref,lambda x,y:eq(x,y,('candidate_ref','assessment')))
                row['metrics']['verification/assessment']=counts(tp,len(a)+unknown.get('verification',0),len(ref))
            rows.append(row);continue
        def add(c,name,fn,reference):
            a=p.get(c,[]);n=len(a)+unknown.get(c,0);tp,pairs=match(a,reference,fn)
            key=f'{fam}/{name}'; val=totals[key];val[0]+=tp;val[1]+=n;val[2]+=len(reference)
            row['metrics'][name]=counts(tp,n,len(reference))
            return pairs
        for c in ('objects','relationships','actions','intervals','steps'):
            ref=g.get('scene',{}).get('relationships') if c=='relationships' else g.get(c)
            if ref is None:continue
            availability[f'{fam}/{c}']+=1
            if c in ('actions','relationships'):
                for name,keys in ACTION_LEVELS.items():
                    add(c,f'{c}/{name}',lambda a,b,ks=keys:eq(a,b,ks),ref)
                    if c=='actions' and fam=='E':
                        for t in (.3,.5,.7):add(c,f'{c}/{name}@{t}',lambda a,b,ks=keys,t=t:eq(a,b,ks) and tiou(a,b)>=t,ref)
                add(c,f'{c}/coarse_objects',lambda a,b:eq(a,b,ACTION_KEYS,True),ref)
                if c=='actions' and fam=='E':
                    pairs=add(c,'actions/complete_soft_tiou',lambda a,b:tiou(a,b) if eq(a,b,ACTION_KEYS) else 0,ref)
                    row['action_boundary_errors']=[{'start_abs_s':abs(a['start_s']-b['start_s']),'end_abs_s':abs(a['end_s']-b['end_s']),'tiou':v} for a,b,v in pairs]
            elif c=='objects':
                add(c,'objects/class',lambda a,b:eq(a,b,('class',)),ref)
                add(c,'objects/coarse_class',lambda a,b:eq(a,b,('class',),True),ref)
                for t in (.5,.75):add(c,f'objects/box@{t}',lambda a,b,t=t:eq(a,b,('class',)) and biou(a,b)>=t,ref)
            elif c=='intervals':
                for t in (.3,.5,.7):add(c,f'intervals/tiou@{t}',lambda a,b,t=t:tiou(a,b)>=t,ref)
                pairs=add(c,'intervals/soft_tiou',tiou,ref)
                row['grounding_boundary_errors']=[{'start_abs_s':abs(a['start_s']-b['start_s']),'end_abs_s':abs(a['end_s']-b['end_s']),'tiou':v} for a,b,v in pairs]
            else:
                add(c,'steps/label',lambda a,b:eq(a,b,('label',)),ref)
                for t in (.1,.25,.5,.75):add(c,f'steps/segment@{t}',lambda a,b,t=t:eq(a,b,('label',)) and tiou(a,b)>=t,ref)
                add(c,'steps/soft_tiou',lambda a,b:tiou(a,b) if eq(a,b,('label',)) else 0,ref)
        rows.append(row)
    metrics={k:counts(*v) for k,v in sorted(totals.items())}
    # Equal family weight within each capability, no weighting by video length or number of objects.
    def avg(keys):
        vals=[metrics[k]['f1'] for k in keys if k in metrics and metrics[k]['ref']>0]
        return sum(vals)/len(vals) if vals else None
    def mean(vals):
        vals=[v for v in vals if v is not None];return sum(vals)/len(vals) if vals else None
    scored_ids=[i for i in ids if examples[i]['family']!='D']
    compliance=mean([sum(bool(strict_rows[i][k]) for i in scored_ids)/len(scored_ids) for k in ('parsed','valid')]) if scored_ids else None
    dimensions={
        'actions':mean([avg([f'{f}/actions/{k}' for k in ('verb','hand_verb','hand_verb_manipulated','complete','coarse_objects')]) for f in ('B','E')]),
        'temporal':mean([avg(['C/intervals/soft_tiou','C/intervals/tiou@0.5']),avg(['E/actions/verb@0.5','E/actions/complete@0.5','E/actions/complete_soft_tiou'])]),
        'procedure':mean([avg([f'{f}/steps/label',f'{f}/steps/soft_tiou',f'{f}/steps/segment@0.5']) for f in ('E','F')]),
        'objects_relationships':avg(['A/objects/class','A/objects/box@0.5','A/relationships/complete']),
        'compliance':compliance}
    # Refuse to silently renormalize weights if a capability has no reference support.
    required=['B/actions/verb','E/actions/verb','C/intervals/tiou@0.5','E/steps/label','F/steps/label','A/objects/class']
    score=sum(WEIGHTS[k]*v for k,v in dimensions.items()) if all(v is not None for v in dimensions.values()) and all(k in metrics and metrics[k]['ref']>0 for k in required) else None
    return {'version':VERSION,'scope':strict.get('scope','annotation_agreement'),'dataset_hashes':hashes,'response_sha256':hashlib.sha256(Path(predictions).read_bytes()).hexdigest(),'strict_valid':strict['valid'],'strict_parsed':strict['parsed'],'compliance_n_examples':len(scored_ids),'n_examples':len(ids),'weights':WEIGHTS,'dimensions':dimensions,'composite_score':score,'metrics':metrics,'recovery_coverage':dict(coverage),'reference_component_examples':dict(availability),'generation':{k:{'n':len(v),'sum':sum(v),'mean':sum(v)/len(v)} for k,v in generation.items() if v},'rows':rows,'caution':'Post-hoc annotation agreement, not independent visual truth. Missing/unrecoverable records receive no TP; duplicates count as predictions; no D contribution to selection. No free-text judge or reference-guided repairs.'}


def vocabulary(path):
    if path is None:return set()
    return {norm(k) for k in json.loads(Path(path).read_text())['namespaces']['step']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--strict',type=Path,required=True);p.add_argument('--vocab',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=report(a.dataset,a.predictions,json.loads(a.strict.read_text()),vocabulary(a.vocab))
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'composite_score':result['composite_score'],'dimensions':result['dimensions']}))

if __name__=='__main__':main()
