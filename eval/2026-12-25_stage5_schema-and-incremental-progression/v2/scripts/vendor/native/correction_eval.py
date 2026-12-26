"""Annotation agreement, with separate step and correction schema validity."""
import collections,json,math
from evaluate import valid_step,match,score,aggregate,case_meta,words,counts,f1,VOCAB,iou,baseline
from scipy.optimize import linear_sum_assignment
import numpy as np

OPS={'insert','remove','modify','merge','split'}
def valid_occ(x,interval):
    return isinstance(x,dict) and set(x)=={'step','time'} and isinstance(x['step'],str) and x['step'] in VOCAB['step'] and x['step']!='background' and isinstance(x['time'],list) and len(x['time'])==2 and all(type(v) in (int,float) and math.isfinite(v) for v in x['time']) and interval[0]-1e-4<=x['time'][0]<x['time'][1]<=interval[1]+1e-4

def valid_correction(x,interval):
    if not isinstance(x,dict) or set(x)!={'op','from','to','evidence'} or not isinstance(x['op'],str) or x['op'] not in OPS:return False
    if not all(isinstance(x[k],list) and all(valid_occ(v,interval) for v in x[k]) for k in ('from','to')) or not isinstance(x['evidence'],list) or not all(isinstance(v,str) and v.strip() for v in x['evidence']):return False
    a,b=len(x['from']),len(x['to']);op=x['op']
    return {'insert':a==0 and b==1,'remove':a==1 and b==0,'modify':a==b==1 and x['from']!=x['to'],'merge':a>=2 and b==1,'split':a==1 and b>=2}[op]

def parse(raw,interval):
    try:o=json.loads(raw)
    except (ValueError,TypeError):return [],[],False,False,False
    if not isinstance(o,dict):return [],[],False,False,False
    steps=o.get('steps');cor=o.get('corrections')
    good=[s for s in steps if valid_step(s,interval)] if isinstance(steps,list) else [];timed=[x for x in good if x['time'] is not None]
    sv=isinstance(steps,list) and len(good)==len(steps) and all(a['time'][0]<=b['time'][0] for a,b in zip(timed,timed[1:]))
    cc=[c for c in cor if valid_correction(c,interval)] if isinstance(cor,list) else []
    cv=isinstance(cor,list) and len(cc)==len(cor)
    return good,cc,sv,cv,sv and cv and set(o)=={'steps','corrections'}

def corr_matches(p,r,threshold=.5):
    if not p or not r:return []
    n,m=len(p),len(r);w=np.zeros((n+m,n+m));w[:n,:m]=-1;bonus=min(n,m)+1
    for i,a in enumerate(p):
        for j,b in enumerate(r):
            if a['op']!=b['op']:continue
            z=[]
            for k in ('from','to'):
                if len(a[k])!=len(b[k]):break
                pairs=match(a[k],b[k],threshold)
                if len(pairs)!=len(a[k]):break
                z.extend(iou(a[k][u],b[k][v]) for u,v in pairs)
            else:w[i,j]=bonus+sum(z)/max(1,len(z))
    u,v=linear_sum_assignment(w,maximize=True)
    return [(int(i),int(j)) for i,j in zip(u,v) if i<n and j<m and w[i,j]>0]

def consistency(c,steps,row):
    # Check occurrence membership globally; tolerate temporal differences in generated endpoints.
    f=[x for q in c for x in q['from']];t=[x for q in c for x in q['to']];b=baseline(row);s=[x for x in steps if x['time'] is not None]
    fm=match(f,b);tm=match(t,s)
    remaining=[x for j,x in enumerate(b) if j not in {k for _,k in fm}];unclaimed=[x for j,x in enumerate(s) if j not in {k for _,k in tm}]
    # Unchanged occurrences may differ slightly under the data's timing tolerance.
    rest=match(remaining,unclaimed,.7)
    return dict(from_matched=len(fm),from_count=len(f),to_matched=len(tm),to_count=len(t),remaining_matched=len(rest),remaining_candidates=len(remaining),unclaimed_steps=len(unclaimed),consistent=len(fm)==len(f) and len(tm)==len(t) and len(rest)==len(remaining)==len(unclaimed))

def case(raw,termination,row,target):
    interval=row['input']['interval'];p,c,sv,cv,full=parse(raw,interval);done=termination=='eos';r=target['target']['corrections'];mask=target['correction_supervision_mask'];enabled=[x for x,m in zip(r,mask) if m];weak=[x for x,m in zip(r,mask) if not m]
    pairs=corr_matches(c,r) if cv and done else [];support=corr_matches(c,enabled) if cv and done else [];other=[i for i in range(len(c)) if i not in {i for i,j in support}];weakpairs=corr_matches([c[i] for i in other],weak) if cv and done else []
    ec=[0,0,0]
    for i,j in support:
        x=counts(words(' '.join(c[i]['evidence'])),words(' '.join(enabled[j]['evidence'])));ec=[a+b for a,b in zip(ec,x)]
    byop={op:[sum(c[i]['op']==op for i,j in support),sum(x['op']==op for x in c)-sum(c[other[i]]['op']==op for i,j in weakpairs),sum(x['op']==op for x in enabled)] for op in sorted(OPS)}
    return dict(prediction=p,predicted_corrections=c,step_schema_valid=sv,correction_schema_valid=cv,schema_valid=full,score=score(p,target['target']['steps'],sv,row,completed=done),correction_score=dict(all=[len(pairs),len(c),len(r)],enabled=[len(support),len(c)-len(weakpairs),len(enabled)],ambiguous_matches=len(weakpairs),evidence_overlap=ec,by_operation=byop,consistency=consistency(c,p,row) if full and done else None),reference=target['target'],**case_meta(row))

def aggregate_new(cases):
    m=aggregate(cases);cs=[x['correction_score'] for x in cases];m['full_schema_valid']=sum(x['schema_valid'] for x in cases);m['correction_schema_valid']=sum(x['correction_schema_valid'] for x in cases)
    m['corrections']={k:f1(*[sum(x[k][i] for x in cs) for i in range(3)]) for k in ('all','enabled','evidence_overlap')};m['corrections']['by_operation']={op:f1(*[sum(x['by_operation'][op][i] for x in cs) for i in range(3)]) for op in sorted(OPS)};m['corrections']['ambiguous_matches']=sum(x['ambiguous_matches'] for x in cs);m['corrections']['consistent_complete_outputs']=sum(bool(x['consistency'] and x['consistency']['consistent']) for x in cs);return m
