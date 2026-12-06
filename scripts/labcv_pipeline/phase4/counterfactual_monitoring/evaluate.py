"""Phase IV occurrence-level scoring. Annotation agreement, not verified visual truth."""
import collections,json,math,re
from pathlib import Path
from execution_data import atomic
from core import PAST
VOCAB=json.loads((Path(__file__).parent/'reference/finebio_vocabulary_v1.json').read_text())['namespaces']
FIELDS={'step','time','objects','desc','flag'}
def iou(a,b):
    if a['time'] is None or b['time'] is None:return 0.
    x,y=a['time'];u,v=b['time'];i=max(0,min(y,v)-max(x,u));return i/(max(y,v)-min(x,u)) if i else 0.
def match(pred,ref,threshold=.5):
    # Polynomial-time cardinality-first, IoU-second assignment. Dummy rows/columns allow unmatched events.
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    n,m=len(pred),len(ref)
    if not n or not m:return []
    w=np.zeros((n+m,n+m));w[:n,:m]=-1;bonus=min(n,m)+1
    for i,a in enumerate(pred):
        for j,b in enumerate(ref):
            z=iou(a,b)
            if a['step']==b['step'] and z>=threshold:w[i,j]=bonus+z
    u,v=linear_sum_assignment(w,maximize=True)
    return [(int(i),int(j)) for i,j in zip(u,v) if i<n and j<m and w[i,j]>0]
def valid_step(x,interval):
    if not isinstance(x,dict) or set(x)!=FIELDS:return False
    if not isinstance(x['step'],str) or x['step'] not in VOCAB['step'] or x['step']=='background':return False
    t,o=x['time'],x['objects']
    if t is None:
        return o is None and x['desc'] is None and isinstance(x['flag'],str) and x['flag'].strip().lower().startswith(('missing','uncertain','not observed'))
    if not isinstance(t,list) or len(t)!=2 or not all(type(v) in (int,float) and math.isfinite(v) for v in t) or not interval[0]-1e-4<=t[0]<t[1]<=interval[1]+1e-4:return False
    if o is not None and (not isinstance(o,list) or not all(isinstance(v,str) and v in VOCAB['coco_category'] and v not in ('left_hand','right_hand','none') for v in o) or len(o)!=len(set(o))):return False
    return all(x[k] is None or isinstance(x[k],str) for k in ('desc','flag'))
def parse(raw,interval):
    try:obj=json.loads(raw)
    except (ValueError,TypeError):return [],False
    if not isinstance(obj,dict) or not isinstance(obj.get('steps'),list):return [],False
    a=obj['steps'];good=[x for x in a if valid_step(x,interval)];timed=[x for x in good if x['time'] is not None]
    return good,set(obj)=={'steps'} and len(good)==len(a) and all(x['time'][0]<=y['time'][0] for x,y in zip(timed,timed[1:]))
def project_legacy(raw,interval):
    """Diagnostic only. Never converts old schema to strict-valid new output."""
    try:obj=json.loads(raw)
    except (ValueError,TypeError):return None
    if not isinstance(obj,dict) or not isinstance(obj.get('steps'),list) or not any(isinstance(x,dict) and 's' in x for x in obj['steps']):return None
    good=[]
    for x in obj['steps']:
        if not isinstance(x,dict) or not {'s','t','objects','execution'}<=x.keys():continue
        p=dict(step=x['s'],time=x['t'],objects=x['objects'],desc=x['execution'],flag=None)
        if valid_step(p,interval):good.append(p)
    return good

def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=q
    return d[-1]
def words(s):return collections.Counter(re.findall(r'\w+', (s or '').lower()))
def counts(p,r):return [sum((p&r).values()),sum(p.values()),sum(r.values())]
def baseline(row):
    x=row['input'];s,e=x['interval'];out=[]
    for a in x['local']['step_candidates']:
        lo,hi=max(s,a['start_s']),min(e,a['end_s'])
        if hi<=lo or a['label']=='background':continue
        def ov(b,l,h):return max(0,min(h,b['end_s'])-max(l,b['start_s']))
        acts=[b for b in x['local']['atomic_candidates'] if ov(b,lo,hi)>0 and ov(b,lo,hi)+1e-9>=.5*ov(b,s,e)]
        objects=sorted({b[k] for b in acts for k in ('manipulated_object','affected_object') if b[k] not in ('none','left_hand','right_hand')})
        phrases=[]
        for (v,m,z),n in collections.Counter((b['verb'],b['manipulated_object'],b['affected_object']) for b in acts).items():
            p=f'{PAST.get(v,v.capitalize())} {m.replace("_"," ")}'
            if z!='none':p+=f' (involving {z.replace("_"," ")})'
            if n>1:p+=f' ({n} predicted operations)'
            phrases.append(p)
        out.append(dict(step=a['label'],time=[lo,hi],objects=objects if acts else None,desc='; '.join(phrases)+'.' if phrases else None,flag=None))
    return sorted(out,key=lambda x:x['time'])
def score(pred,ref,strict=True,row=None,completed=True):
    missing=[x for x in pred if x['time'] is None];pred=[x for x in pred if x['time'] is not None];ref=[x for x in ref if x['time'] is not None]
    pairs=match(pred,ref);pm={i for i,j in pairs};rm={j for i,j in pairs};b0=baseline(row) if row else [];bp=match(b0,ref);br={j for i,j in bp};bad=[x for i,x in enumerate(b0) if i not in {i for i,j in bp}];extra=[x for i,x in enumerate(pred) if i not in pm]
    # Do not reward malformed/unfinished output for rejecting false positives.
    eligible=strict and completed
    reject=len(bad)-len(match(extra,bad)) if eligible else 0
    z=dict(strict=strict,n_pred=len(pred),n_ref=len(ref),matches={str(t):len(match(pred,ref,t)) for t in (.3,.5,.7)},seq_edits=edit([x['step'] for x in pred],[x['step'] for x in ref]),seq_den=max(len(pred),len(ref)),object_counts=[0,0,0],description_counts=[0,0,0],boundary_abs_sum=0.,boundary_n=0,matched_iou_sum=sum(iou(pred[i],ref[j]) for i,j in pairs),pairs=pairs,local_null_time_predictions=len(missing),non_null_flags=sum(x['flag'] is not None for x in pred),recovery=[len(rm-br),len(ref)-len(br)],damage=[len(br-rm),len(br)],rejection=[reject,len(bad)],new_unmatched_predictions=len(extra)-len(match(extra,bad)),repeat_flag=[0,0],repeat_flag_false_positives=0)
    if not eligible:z['recovery'][0]=0
    clip=[q['window_clipped'] for q in row['provenance']['reference']] if row else [[False,False]]*len(ref)
    for i,j in pairs:
        a,b=pred[i],ref[j]
        for k,fn in [('objects',lambda x:collections.Counter(x or [])),('desc',words)]:
            if b[k] is not None:
                dest='object_counts' if k=='objects' else 'description_counts';z[dest]=[u+v for u,v in zip(z[dest],counts(fn(a[k]),fn(b[k])))]
        for k in (0,1):
            if not clip[j][k]:z['boundary_abs_sum']+=abs(a['time'][k]-b['time'][k]);z['boundary_n']+=1
        if b['flag']=='repeat':z['repeat_flag'][0]+=bool(eligible and a['flag'] and 'repeat' in a['flag'].lower())
    z['repeat_flag'][1]=sum(b['flag']=='repeat' for b in ref)
    z['repeat_flag_false_positives']=sum(bool(a['flag'] and 'repeat' in a['flag'].lower()) and not any(i==k and ref[j]['flag']=='repeat' for k,j in pairs) for i,a in enumerate(pred))
    for j,b in enumerate(ref):
        if j not in rm:z['object_counts'][2]+=len(b['objects'] or []);z['description_counts'][2]+=sum(words(b['desc']).values())
    for i,a in enumerate(pred):
        if i not in pm:z['object_counts'][1]+=len(a['objects'] or []);z['description_counts'][1]+=sum(words(a['desc']).values())
    return z

def f1(m,p,r):return dict(precision=m/p if p else None,recall=m/r if r else None,f1=2*m/(p+r) if p+r else None,matches=m,predictions=p,references=r)
def rate(n,d):return dict(numerator=n,denominator=d,rate=n/d if d else None)
def case_meta(row):
    p=row['provenance'];return {k:p.get(k) for k in ('base_id','video_id','condition','view','exact_evidence_pair','edit_ref')}
def aggregate_core(cases):
    ss=[x['score'] for x in cases];summ=lambda k:sum(x[k] for x in ss);p=summ('n_pred');r=summ('n_ref');n=len(ss)
    return dict(n=n,strict_valid=summ('strict'),eos=sum(x.get('termination')=='eos' for x in cases),cap=sum(x.get('termination')=='generation_limit' for x in cases),step={str(t):f1(sum(x['matches'][str(t)] for x in ss),p,r) for t in (.3,.5,.7)},sequence_accuracy=1-summ('seq_edits')/max(1,summ('seq_den')),objects=f1(*[sum(x['object_counts'][i] for x in ss) for i in range(3)]),description_token_overlap=f1(*[sum(x['description_counts'][i] for x in ss) for i in range(3)]),matched_boundary_mae_s=summ('boundary_abs_sum')/summ('boundary_n') if summ('boundary_n') else None,miss_inclusive_mean_iou=summ('matched_iou_sum')/r if r else None,**{k:rate(*[sum(x[k][i] for x in ss) for i in range(2)]) for k in ('recovery','damage','rejection','repeat_flag')},local_null_time_predictions=summ('local_null_time_predictions'),repeat_flag_false_positives=summ('repeat_flag_false_positives'),new_unmatched_predictions=summ('new_unmatched_predictions'),generated_tokens=sum(x.get('generated_tokens',0) for x in cases),generation_s=sum(x.get('generation_s',0) for x in cases))
def aggregate(cases):
    z=aggregate_core(cases);z['by_condition']={k:aggregate_core([x for x in cases if x['condition']==k]) for k in sorted({x['condition'] for x in cases})};z['by_view']={k:aggregate_core([x for x in cases if x['view']==k]) for k in sorted({x['view'] for x in cases})}
    groups=collections.defaultdict(list)
    for x in cases:
        if x.get('exact_evidence_pair'):groups[x['exact_evidence_pair']].append(x)
    correct=0;total=0;omit=[0,0];repeat=[0,0]
    for q in groups.values():
        if len(q)!=2:continue
        a,b=sorted(q,key=lambda x:x['view']!='original');total+=1
        ok=all(x['score']['strict'] and x.get('termination') in ('eos','not_applicable') and x['score']['seq_edits']==0 for x in q);correct+=ok
        g=omit if b['view']=='omit' else repeat;g[0]+=ok;g[1]+=1
    z['exact_pair_both_sequences_correct']=rate(correct,total);z['exact_pair_omission']=rate(*omit);z['exact_pair_repetition']=rate(*repeat)
    projected=[dict(x,score=x.get('legacy_projected_score',x['score'])) for x in cases]
    if any('legacy_projected_score' in x for x in cases):z['legacy_projection_diagnostic']=aggregate_core(projected)
    return z

def baseline_cases(data,out,progress=None):
    cases=[]
    for row in data:
        pred=baseline(row);case=dict(example_id=row['id'],prediction=pred,reference=row['target'],score=score(pred,row['target']['steps'],True,row),termination='not_applicable',**case_meta(row));atomic(out/'cases'/f"{row['id']}.json",case);cases.append(case)
        if progress:progress(len(cases),len(data),row)
    met=aggregate(cases);atomic(out/'metrics.json',met);return met
