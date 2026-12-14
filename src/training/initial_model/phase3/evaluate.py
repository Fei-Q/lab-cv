"""CPU scoring for step-level execution, including a specialist-only assembly baseline."""
import collections, functools, json, math, re
from pathlib import Path
from execution_data import atomic
from build_dataset import desc
VOCAB=json.loads((Path(__file__).parent/'reference/finebio_vocabulary_v1.json').read_text())['namespaces']

def iou(a,b):
    x,y=a['t'];u,v=b['t'];i=max(0,min(y,v)-max(x,u));return i/(max(y,v)-min(x,u)) if i else 0.
def match(pred,ref,threshold=.5):
    # Reference windows contain at most six steps. Exact maximum-cardinality, then IoU.
    @functools.lru_cache(None)
    def f(i,mask):
        if i==len(pred):return (0,0.,())
        best=f(i+1,mask)
        for j,g in enumerate(ref):
            z=iou(pred[i],g)
            if mask>>j&1 or pred[i]['s']!=g['s'] or z<threshold:continue
            n,v,p=f(i+1,mask|1<<j);candidate=(n+1,v+z,((i,j),)+p)
            if candidate[:2]>best[:2]:best=candidate
        return best
    return list(f(0,0)[2])
def valid_step(x,interval):
    if not isinstance(x,dict) or not {'s','t','c','objects','execution','result'}<=x.keys() or set(x)-{'s','t','c','objects','execution','result','flags'}:return False
    if not isinstance(x['s'],str) or x['s'] not in VOCAB['step'] or x['s']=='background':return False
    t=x['t'];c=x['c'];o=x['objects']
    if not isinstance(t,list) or len(t)!=2 or not all(type(v) in (float,int) and math.isfinite(v) for v in t):return False
    if not interval[0]-1e-4<=t[0]<t[1]<=interval[1]+1e-4:return False
    if not isinstance(c,list) or len(c)!=2 or any(type(v)!=bool for v in c):return False
    if o is not None and (not isinstance(o,list) or not all(isinstance(v,str) and v in VOCAB['coco_category'] and v not in ('left_hand','right_hand','none') for v in o) or len(o)!=len(set(o))):return False
    return all(x[k] is None or isinstance(x[k],str) for k in ('execution','result')) and ('flags' not in x or isinstance(x['flags'],list))
def parse(raw,interval):
    try:obj=json.loads(raw)
    except (ValueError,TypeError):return [],False
    if not isinstance(obj,dict) or not isinstance(obj.get('steps'),list):return [],False
    arr=obj['steps'];good=[x for x in arr if valid_step(x,interval)]
    strict=set(obj)=={'steps'} and len(good)==len(arr) and all(a['t'][0]<=b['t'][0] for a,b in zip(good,good[1:]))
    return good,strict

def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=q
    return d[-1]
def words(x):return collections.Counter(re.findall(r'\w+', (x or '').lower()))
def counts(p,r):return [sum((p&r).values()),sum(p.values()),sum(r.values())]
def score(pred,ref,strict=True):
    out={'strict':strict,'n_pred':len(pred),'n_ref':len(ref),'matches':{str(t):len(match(pred,ref,t)) for t in (.3,.5,.7)},'seq_edits':edit([x['s'] for x in pred],[x['s'] for x in ref]),'seq_den':max(len(pred),len(ref)), 'object_counts':[0,0,0],'description_counts':[0,0,0],'boundary_abs_sum':0.,'boundary_n':0,'matched_iou_sum':0.,'unknown_result_predictions':sum(x['result'] is not None for x in pred)}
    pairs=match(pred,ref);out['pairs']=pairs;out['matched_iou_sum']=sum(iou(pred[i],ref[j]) for i,j in pairs)
    for i,j in pairs:
        a,b=pred[i],ref[j]
        if b['objects'] is not None:
            z=counts(collections.Counter(a['objects'] or []),collections.Counter(b['objects']));out['object_counts']=[x+y for x,y in zip(out['object_counts'],z)]
        if b['execution'] is not None:
            z=counts(words(a['execution']),words(b['execution']));out['description_counts']=[x+y for x,y in zip(out['description_counts'],z)]
        for k in (0,1):
            if not b['c'][k]:out['boundary_abs_sum']+=abs(a['t'][k]-b['t'][k]);out['boundary_n']+=1
    # Penalize known missed reference steps; do not count unknown reference fields as negatives.
    for j,b in enumerate(ref):
        if j not in {v for u,v in pairs}:
            if b['objects'] is not None:out['object_counts'][2]+=len(b['objects'])
            if b['execution'] is not None:out['description_counts'][2]+=sum(words(b['execution']).values())
    for i,a in enumerate(pred):
        if i not in {u for u,v in pairs}:out['object_counts'][1]+=len(a['objects'] or []);out['description_counts'][1]+=sum(words(a['execution']).values())
    return out

def f1(m,p,r):return {'precision':m/p if p else 0.,'recall':m/r if r else 0.,'f1':2*m/(p+r) if p+r else 0.,'matches':m,'predictions':p,'references':r}
def aggregate(cases):
    ss=[x['score'] for x in cases];n=len(ss);p=sum(x['n_pred'] for x in ss);r=sum(x['n_ref'] for x in ss)
    summ=lambda k:sum(x[k] for x in ss)
    return {'n':n,'strict_valid':summ('strict'),'eos':sum(x.get('termination')=='eos' for x in cases),'cap':sum(x.get('termination')=='generation_limit' for x in cases),'step':{str(t):f1(sum(x['matches'][str(t)] for x in ss),p,r) for t in (.3,.5,.7)},'sequence_accuracy':1-summ('seq_edits')/max(1,summ('seq_den')),'objects':f1(*[sum(x['object_counts'][i] for x in ss) for i in range(3)]),'description_token_overlap':f1(*[sum(x['description_counts'][i] for x in ss) for i in range(3)]),'matched_boundary_mae_s':summ('boundary_abs_sum')/summ('boundary_n') if summ('boundary_n') else None,'miss_inclusive_mean_iou':summ('matched_iou_sum')/r if r else None,'non_null_unadjudicated_results':summ('unknown_result_predictions'),'generated_tokens':sum(x.get('generated_tokens',0) for x in cases),'generation_s':sum(x.get('generation_s',0.) for x in cases)}
def baseline(row):
    x=row['input'];s,e=x['interval'];out=[]
    for a in x['local']['step_candidates']:
        if a['label']=='background':continue
        lo,hi=max(s,a['start_s']),min(e,a['end_s'])
        if hi<=lo:continue
        def ov(b,l,h):return max(0,min(h,b['end_s'])-max(l,b['start_s']))
        acts=[b for b in x['local']['atomic_candidates'] if ov(b,lo,hi)>0 and ov(b,lo,hi)+1e-9>=.5*ov(b,s,e)]
        objects=sorted({b[k] for b in acts for k in ('manipulated_object','affected_object') if b[k] not in ('none','left_hand','right_hand')})
        out.append({'s':a['label'],'t':[lo,hi],'c':[a['start_s']<s,a['end_s']>e],'objects':objects if acts else None,'execution':desc(acts),'result':None})
    return sorted(out,key=lambda x:x['t'])
def baseline_cases(data,out):
    cases=[]
    for row in data:
        pred=baseline(row);case={'example_id':row['id'],'prediction':pred,'reference':row['target'],'score':score(pred,row['target']['steps']),'termination':'not_applicable','difficulty':row['difficulty']};case['score']=score(pred,row['target']['steps'],True);atomic(out/'cases'/f"{row['id']}.json",case);cases.append(case)
    atomic(out/'metrics.json',aggregate(cases));return aggregate(cases)
