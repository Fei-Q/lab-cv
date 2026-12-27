"""Focused tasks from existing weak/coarse references, no unseen event inference."""
from common import *
from collections import Counter, defaultdict
import random

TASKS=('object','action','interaction','temporal')
VIEWS=('T1','T2','T5','FPV')
# Do not create fine-motor or hidden-state questions from annotation-only evidence.
OBJECT=re.compile(r'^(?:Pick up|Put down|Shake|Open|Close) (.+)$',re.I)
REL=re.compile(r'^(?:Attach|Detach|Insert|Withdraw|Remove|Place) .+ (?:to|from|into|in|on) .+$',re.I)
UNCERTAIN=re.compile(r'\b(?:plunger|aspirate|dispense|eject|spin column|hand|hands)\b',re.I)
GENERIC=re.compile(r'\b(?:manipulate|position|move|reach|near|another|object)\b',re.I)

def candidates(x):
    result=defaultdict(list)
    target=x['target']; counts=Counter(d.casefold().strip() for _,d in target)
    for i,((a,b),desc) in enumerate(target):
        if b-a<.5 or UNCERTAIN.search(desc):continue
        center=round((a+b)/2,2)
        other=[j for j,((s,e),_) in enumerate(target) if j!=i and s<=center<=e]
        unique=not other
        obj=OBJECT.fullmatch(desc)
        questions={}
        # An object query has one clear annotated manipulated item at the timestamp.
        if unique and obj and not GENERIC.search(desc):
            questions['object']=(f'At {center:.2f} seconds, what object is being manipulated? Give a concise object name.',obj[1])
        if unique and not GENERIC.search(desc):
            questions['action']=(f'Describe the visible action around {center:.2f} seconds. Include the manipulated object.',desc)
        if unique and REL.fullmatch(desc) and not GENERIC.search(desc):
            questions['interaction']=(f'At {center:.2f} seconds, describe the interaction between the relevant objects, including their roles.',desc)
        # Avoid ambiguous repeated event descriptions.
        if counts[desc.casefold().strip()]==1 and not GENERIC.search(desc) and a>0.001 and b<x['duration']-.001:
            questions['temporal']=(f'When does this event occur: {desc}? Return its start and end seconds as a JSON array [start,end].',[a,b])
        for task,(q,ans) in questions.items():
            suffix=' Return only a JSON string, no markdown.' if task!='temporal' else ' No markdown.'
            prompt='Inspect the video. Answer from visible evidence only. Do not infer hidden liquid transfer, protocol, or outcome. '+q+suffix
            result[task].append(dict(task=task,prompt=prompt,answer=ans,event_index=i,reference_event=target[i],query_time=center if task!='temporal' else None))
    return result

def allocate(data,quotas,seed,prefer_reviewed=False):
    """Deterministic bipartite matching: unique cases, exact task/view quotas."""
    rng=random.Random(seed); byid={x['id']:x for x in data};need(len(byid)==len(data),'Duplicate case IDs')
    pool={i:candidates(x) for i,x in byid.items()}
    slots=[]
    for view in VIEWS:
        for task in TASKS:
            n=quotas[view][task]
            options=[i for i,x in byid.items() if x['view']==view and task in pool[i]]
            rng.shuffle(options)
            # Round-robin protocol/duration buckets before matching.
            buckets=defaultdict(list)
            for i in options:buckets[(byid[i]['protocol'],byid[i]['duration'])].append(i)
            keys=list(buckets);rng.shuffle(keys);options=[]
            while any(buckets.values()):
                for k in keys:
                    if buckets[k]:options.append(buckets[k].pop())
            if prefer_reviewed:options.sort(key=lambda i:byid[i]["label_status"]=="weak_annotation_unverified")
            slots.extend([(view,task,options[:]) for _ in range(n)])
    rng.shuffle(slots);slots.sort(key=lambda s:len(s[2]))
    owner={}
    def visit(k,seen):
        for i in slots[k][2]:
            if i in seen:continue
            seen.add(i)
            if i not in owner or visit(owner[i],seen):
                owner[i]=k;return True
        return False
    for k in range(len(slots)):
        need(visit(k,set()),f'Insufficient eligible examples for quota {slots[k][:2]}; no silent fallback')
    result={};bins=Counter();phrases=Counter()
    for i,k in owner.items():
        task=slots[k][1]
        # Spread event midpoints across clip-relative quartiles and prefer underused descriptions.
        def bucket(q):
            a,b=q['reference_event'][0];return min(3,int(4*(a+b)/2/byid[i]['duration']))
        q=min(pool[i][task],key=lambda q:(bins[task,bucket(q)],phrases[task,q['reference_event'][1]],rng.random()))
        bins[task,bucket(q)]+=1;phrases[task,q['reference_event'][1]]+=1;result[i]=q
    return result

def train_quota():
    return {v:{t:25 for t in TASKS} for v in VIEWS}

def valid_quota():
    # 15 per camera and 15 per task, 60 total.
    return {v:{t:3 if i==j else 4 for j,t in enumerate(TASKS)} for i,v in enumerate(VIEWS)}

def focused_case(x,q):
    return dict(x,source_id=x['id'],id=x['id']+'__'+q['task'],focus=q)

def validate_answer(raw,x):
    try:p=json.loads(raw)
    except (ValueError,TypeError):return None,False
    t=x['focus']['task']
    if t=='temporal':
        valid=isinstance(p,list) and len(p)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in p) and 0<=p[0]<p[1]<=x['duration']+1e-6
    else:valid=isinstance(p,str) and bool(p.strip())
    return (p if valid else None),bool(valid)
