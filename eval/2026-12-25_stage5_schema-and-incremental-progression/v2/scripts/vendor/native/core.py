"""Phase IV deterministic dataset operations. No model or GPU imports."""
from __future__ import annotations
import collections, csv, hashlib, json, math, random
from fractions import Fraction
from build_evidence import overlap, ordered, tiou, sec, normalize_ms, normalize_af
from sample_frames import FPS
F=float(FPS)
VERSION='labcv.phase4.v1'

def stable_seed(seed,*keys):
    return int.from_bytes(hashlib.sha256(json.dumps([seed,*keys],sort_keys=True).encode()).digest()[:8],'big')
def read_annotations(path,duration,vocab):
    steps,acts,bg=[],[],[]
    with open(path,newline='') as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s,e=float(r['start_sec']),float(r['end_sec'])
            if not (math.isfinite(s) and math.isfinite(e) and e>s): raise ValueError(f'Bad annotation {path}:{i}')
            s,e=max(0,s),min(duration,e)
            if e<=s: continue
            row=dict(id=f'R{i}',source_ref=f'{path.name}:line{i}',start_s=s,end_s=e)
            if r['verb']:
                v,m,a=r['verb'],r['manipulated_object'],r['affected_object'] or 'none'
                if v not in vocab['verb'] or m not in vocab['coco_category'] or (a!='none' and a not in vocab['coco_category']): raise ValueError(f'Bad atomic vocabulary {path}:{i}')
                acts.append(dict(row,verb=v,manipulated_object=m,affected_object=a,hand_side=r.get('hand_side')))
            elif r['task'] in vocab['step']:
                (bg if r['task']=='background' else steps).append(dict(row,label=r['task']))
            else: raise ValueError(f'Bad task annotation {path}:{i}')
    return ordered(steps),ordered(acts),ordered(bg)

def clip(r,s,e): return dict(r,start_s=max(s,r['start_s']),end_s=min(e,r['end_s']))
def matched(ref,pred,s,e,threshold=.5,keys=('label',)):
    a=[clip(r,s,e) for r in ref if overlap(r,s,e)>.1]; b=[clip(r,s,e) for r in pred if overlap(r,s,e)>.1 and r.get('label')!='background']
    edges=[(tiou(x,y),i,j) for i,x in enumerate(a) for j,y in enumerate(b) if all(x.get(k)==y.get(k) for k in keys)]
    # Maximum cardinality matching; prefer higher IoU locally. Diagnostic, not final scorer.
    adj=collections.defaultdict(list)
    for q,i,j in sorted(edges,reverse=True):
        if q>=threshold: adj[i].append(j)
    owner={}
    def visit(i,seen):
        for j in adj[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen): owner[j]=i;return True
        return False
    for i in range(len(a)): visit(i,set())
    return {'reference':len(a),'predicted':len(b),'matched':len(owner),'errors':len(a)+len(b)-2*len(owner)}

def union_coverage(rows,s,e):
    end=s;total=0.
    for r in ordered(rows):
        a,b=max(s,r['start_s'],end),min(e,r['end_s'])
        if b>a:total+=b-a;end=b
    return total

def proposals(rec,previous=(),length=24,overlap_s=3):
    d=rec['duration']; wins={}
    def add(s,e,origin):
        s,e=sec(max(0,min(s,d))),sec(max(0,min(e,d)))
        if e-s>=min(15,d)-1e-5: wins.setdefault((s,e),origin)
    for s,e in previous:
        if 15<=e-s<=30: add(s,e,'phase3')
    for s in range(0,math.ceil(d),length-overlap_s): add(min(s,max(0,d-length)),min(d,s+length),'uniform')
    for r in rec['steps']+rec['ms']:
        if r.get('label')=='background':continue
        a,b=r['start_s'],r['end_s']; span=b-a
        if span<=26:
            w=max(length,min(30,span+4));s=max(0,min((a+b-w)/2,max(0,d-w)));add(s,s+w,'event_center')
        else:
            # Long occurrence: cover beginning, middle and end without unbounded inputs.
            for center in (a+length/2,(a+b)/2,b-length/2):
                s=max(0,min(center-length/2,max(0,d-length)));add(s,s+length,'long_event')
    out=[]
    for (s,e),origin in sorted(wins.items()):
        rs=[r for r in rec['steps'] if overlap(r,s,e)>.1]; acts=[a for a in rec['acts'] if overlap(a,s,e)>0]
        labels=collections.Counter(r['label'] for r in rs); d0=matched(rec['steps'],rec['ms'],s,e)
        negative=not any(overlap(r,s,e)>0 for r in rec['steps'])
        explicit_bg=negative and not acts and union_coverage(rec['bg'],s,e)>=.99*(e-s)
        feats={f'label:{k}' for k in labels}|{f'protocol:{rec["protocol_id"]}',f'person:{rec["vid"].split("_")[0]}',f'count:{min(len(rs),5)}',f'challenge:{bool(d0["errors"])}',f'repeat:{any(n>1 for n in labels.values())}',f'origin:{origin}',f'background:{negative}'}
        feats|={f'length:{min(3,int((r["end_s"]-r["start_s"])/5))}' for r in rs}
        feats|={f'transition:{a["label"]}>{b["label"]}' for a,b in zip(rs,rs[1:])}
        feats|={f'atomic:{a["verb"]}' for a in acts}
        feats.add(f'atomic_density:{min(4,int(len(acts)/8))}')
        # Simultaneous/overlapping labels are an ambiguity proxy, not visual judgment.
        feats.add(f'concurrent:{any(overlap(a,b["start_s"],b["end_s"])>0 for a,b in zip(acts,acts[1:]))}')
        out.append(dict(vid=rec['vid'],split=rec['split'],protocol_id=rec['protocol_id'],s=s,e=e,origin=origin,features=sorted(feats),labels=dict(labels),natural=d0,negative=negative,explicit_bg=explicit_bg,eligible=not negative or explicit_bg))
    return out

def select(pool,count,seed):
    rng=random.Random(seed); p=[x for x in pool if x['eligible']]; rng.shuffle(p)
    freq=collections.Counter(f for x in p for f in x['features']); used=collections.Counter(); vids=collections.Counter(); people=collections.Counter(); protocols=collections.Counter(); chosen=[]; per=collections.defaultdict(list)
    while p and len(chosen)<count:
        def score(x):
            v=x['vid']; s,e=x['s'],x['e']; redundancy=max((max(0,min(e,b)-max(s,a))/min(e-s,b-a) for a,b in per[v]),default=0)
            if redundancy>.65:return -1e9
            diversity=sum(1/(1+used[f])**.6 / max(1,freq[f])**.15 for f in x['features'])
            return (15 if not vids[v] else 0)+diversity+(.35 if x['origin']=='phase3' else 0)+(.5 if x['natural']['errors'] else 0)-3*redundancy-1.1*vids[v]-.04*people[v.split('_')[0]]-.04*protocols[x['protocol_id']]
        i=max(range(len(p)),key=lambda i:score(p[i]))
        if score(p[i])< -1e8:break
        x=p.pop(i);chosen.append(x);v=x['vid'];vids[v]+=1;people[v.split('_')[0]]+=1;protocols[x['protocol_id']]+=1;used.update(x['features']);per[v].append((x['s'],x['e']))
    return chosen

# Exact virtual media: frame-aligned segments of a verified 30000/1001 CFR recording.
def timeline(n,kind='original',a=None,b=None):
    parts=[(0,n)] if kind=='original' else [(0,a),(b,n)] if kind=='omit' else [(0,a),(a,b),(a,b),(b,n)] if kind=='repeat' else None
    if parts is None or (kind!='original' and not 0<=a<b<=n): raise ValueError('Invalid edit')
    out=[];o=0
    for x,y in parts:
        if y>x:out.append(dict(segment=len(out),source_start_frame=x,source_end_frame=y,output_start_frame=o,output_end_frame=o+y-x));o+=y-x
    return out

def transform(rows,tm):
    out=[]
    for r in rows:
        fragments=[]
        for seg in tm:
            a,b=seg['source_start_frame']/F,seg['source_end_frame']/F;o=seg['output_start_frame']/F
            x,y=max(a,r['start_s']),min(b,r['end_s'])
            if y-x<=1e-8:continue
            q=dict(r,start_s=o+x-a,end_s=o+y-a,source_id=r['id'],source_interval=[x,y],segments=[seg['segment']],cut_clipped=[x>r['start_s']+1e-8,y<r['end_s']-1e-8])
            if fragments and abs(fragments[-1]['source_interval'][1]-x)<1e-8 and abs(fragments[-1]['end_s']-q['start_s'])<1e-8:
                z=fragments[-1];z['end_s']=q['end_s'];z['source_interval'][1]=y;z['segments']+=q['segments'];z['cut_clipped'][1]=q['cut_clipped'][1]
            else:fragments.append(q)
        for i,q in enumerate(fragments):q['id']=f'{r["id"]}@{i}';out.append(q)
    return ordered(out)

def eligible_edits(rec,w,kind):
    out=[]; reasons=collections.Counter();s,e=w['s'],w['e']
    for r in rec['steps']:
        if not overlap(r,s,e):continue
        a,b=math.floor(r['start_s']*F+1e-8),math.ceil(r['end_s']*F-1e-8);x,y=a/F,b/F;length=y-x
        if x<s+2 or y>e-2: reasons['incomplete_or_insufficient_context']+=1;continue
        if length<1.5 or (kind=='omit' and e-s-length<10) or (kind=='repeat' and e-s+length>40):reasons['duration']+=1;continue
        if any(q['id']!=r['id'] and overlap(q,x,y)>1e-6 for q in rec['steps']):reasons['other_step_overlap']+=1;continue
        if any(q['start_s']<t-1e-6 and q['end_s']>t+1e-6 for q in rec['acts'] for t in (x,y)):reasons['atomic_cut']+=1;continue
        if not any(overlap(q,x,y)>0 for q in rec['acts']):reasons['no_atomic_support']+=1;continue
        out.append((r,a,b))
    return out,reasons

def edit_view(rec,w,kind,choice=None):
    if kind=='original':tm=timeline(rec['n']);delta=0
    else:
        r,a,b=choice;tm=timeline(rec['n'],kind,a,b);delta=(b-a)/F*(1 if kind=='repeat' else -1)
    return dict(kind=kind,tm=tm,s=w['s'],e=sec(w['e']+delta),duration=tm[-1]['output_end_frame']/F,n=tm[-1]['output_end_frame'],steps=transform(rec['steps'],tm),acts=transform(rec['acts'],tm),ms=transform(rec['ms'],tm),af=transform(rec['af'],tm),edit_ref=choice[0]['id'] if choice else None,cut_frames=list(choice[1:]) if choice else None)

PAST={'take':'Picked up','put':'Placed','press':'Pressed','release':'Released','eject':'Ejected','open':'Opened','close':'Closed','insert':'Inserted','detach':'Detached','shake':'Shook'}
def targets(view):
    s,e=view['s'],view['e'];out=[];meta=[]
    for r in view['steps']:
        if overlap(r,s,e)<=0:continue
        a,b=max(s,r['start_s']),min(e,r['end_s']);t=[sec(a),sec(b)]
        if t[1]<=t[0]:continue
        relevant=[x for x in view['acts'] if overlap(x,a,b)>0 and overlap(x,a,b)+1e-9>=.5*overlap(x,s,e)]
        objs=sorted({x[k] for x in relevant for k in ('manipulated_object','affected_object') if x[k] not in ('none','left_hand','right_hand')})
        counts=collections.Counter((x['verb'],x['manipulated_object'],x['affected_object']) for x in relevant)
        phrases=[]
        for (v,m,z),n in counts.items():
            phrase=f'{PAST.get(v,v.capitalize())} {m.replace("_"," ")}'
            if z!='none':phrase+=f' (involving {z.replace("_"," ")})'
            if n>1:phrase+=f' ({n} annotated operations)'
            phrases.append(phrase)
        flag='repeat' if view['kind']=='repeat' and r.get('source_id')==view['edit_ref'] and r['id'].endswith('@1') else None
        out.append({'step':r['label'],'time':t,'objects':objs if relevant else None,'desc':'; '.join(phrases)+'.' if phrases else None,'flag':flag})
        meta.append({'step':r,'operations':relevant,'window_clipped':[r['start_s']<s,r['end_s']>e]})
    return {'steps':out},meta

def visible_row(r,keys):return {k:r[k] for k in keys}
STEP_KEYS=('id','label','start_s','end_s','score_native');ACT_KEYS=('id','verb','manipulated_object','affected_object','start_s','end_s','score_native')
def evidence(ms,af,s,e,cap=96):
    # IDs are reindexed after changes; raw source identities only in provenance.
    m=[dict(visible_row(r,STEP_KEYS),id=f'S{i+1}') for i,r in enumerate(ordered(ms)) if r['label']!='background']
    aa=[r for r in ordered(af) if overlap(r,s,e)>0];bins=collections.defaultdict(list)
    for r in aa:bins[min(7,max(0,int(8*(max(s,r['start_s'])-s)/(e-s))))].append(r)
    for b in bins.values():b.sort(key=lambda r:-r['score_native'])
    keep=[]
    while len(keep)<cap and any(bins.values()):
        for k in sorted(bins):
            if bins[k] and len(keep)<cap:keep.append(bins[k].pop(0))
    a=[dict(visible_row(r,ACT_KEYS),id=f'A{i+1}') for i,r in enumerate(ordered(keep))];local=[r for r in m if overlap(r,s,e)>0]
    groups=[dict(step_candidate_id=r['id'],action_ids=[x['id'] for x in a if overlap(x,r['start_s'],r['end_s'])>0]) for r in local];assigned={i for g in groups for i in g['action_ids']}
    return {'global_step_candidates':m,'local':{'step_candidates':local,'atomic_candidates':a,'groups':groups,'unassigned_action_ids':[x['id'] for x in a if x['id'] not in assigned]}},len(aa)

def frame_plan(view,ms,af,cap=64,overview=1,dense_fps=4,dense_count=2,dense_seconds=6):
    s,e=view['s'],view['e'];lo=max(0,math.ceil(s*F-1e-7));hi=min(view['n']-1,math.ceil(e*F-1e-7)-1)
    if hi<lo:raise ValueError('No frame in window')
    def idx(t):return max(lo,min(hi,round(t*F)))
    # Independent uniform full-window coverage, endpoints included.
    n=min(cap,max(2,math.ceil((e-s)*overview)+1));frames={idx(s+(e-s)*i/(n-1)) for i in range(n)};overview_set=set(frames)
    local=[r for r in ms if overlap(r,s,e)>0 and r['label']!='background'];unassigned=[x for x in af if overlap(x,s,e)>0 and not any(overlap(x,r['start_s'],r['end_s'])>0 for r in local)]
    anchors=[((x['start_s']+x['end_s'])/2,3+x['score_native']) for x in unassigned]+[(t,2) for r in local for t in (r['start_s'],r['end_s']) if s<t<e]
    cursor=s
    for r in ordered(local):
        if r['start_s']-cursor>1:anchors.append(((cursor+r['start_s'])/2,2.5))
        cursor=max(cursor,r['end_s'])
    if e-cursor>1:anchors.append(((cursor+e)/2,2.5))
    if not anchors:anchors=[((s+e)/2,1)]
    chosen=[]
    for t,_ in sorted(anchors,key=lambda x:(-x[1],x[0])):
        if len(chosen)>=dense_count:break
        if any(abs(t-c)<dense_seconds/2 for c in chosen):continue
        chosen.append(t)
    # Round robin across inspection regions, prioritize the overview when capped.
    queues=[]
    for t in chosen:
        a=max(s,t-dense_seconds/2);b=min(e,t+dense_seconds/2)
        queues.append([idx(a+i/dense_fps) for i in range(math.ceil((b-a)*dense_fps))])
    # Allocate evenly over each dense interval rather than truncating the tail.
    for q in queues:
        if len(q)>max(1,(cap-len(overview_set))//max(1,len(queues))):
            k=max(1,(cap-len(overview_set))//max(1,len(queues)));q[:]=[q[round(i*(len(q)-1)/max(1,k-1))] for i in range(k)]
    while len(frames)<cap and any(queues):
        for q in queues:
            if q and len(frames)<cap:frames.add(q.pop(0))
    out=[]
    for i,k in enumerate(sorted(frames)):
        seg=next(z for z in view['tm'] if z['output_start_frame']<=k<z['output_end_frame']);source=seg['source_start_frame']+k-seg['output_start_frame']
        out.append(dict(id=f'F{i+1:02}',output_frame_index=k,source_frame_index=source,time_s=sec(k/F),source_time_s=sec(source/F),sampling='overview' if k in overview_set else 'dense'))
    return out

OPS=['delete','insert','substitute','boundary','split','merge','atomic_omit','atomic_shift','object_substitute']
def corrupt(view,protocol,components,seed,cap=96,preferred=None):
    rng=random.Random(seed);s,e,d=view['s'],view['e'],view['duration'];ms0,af0=view['ms'],view['af'];base,_=evidence(ms0,af0,s,e,cap)
    local=[r for r in ms0 if overlap(r,s,e)>.5 and r['label']!='background'];actions=[r for r in af0 if overlap(r,s,e)>.1];allowed=sorted({r['native_label'] for r in protocol['steps']});tuples=[tuple(x[k] for k in ('verb','manipulated_object','affected_object')) for x in components]
    opts=OPS.copy();rng.shuffle(opts)
    if preferred:opts=[preferred]+[o for o in opts if o!=preferred]
    def patch(r,**kw):return dict(r,**kw)
    for op in opts:
        ms=[dict(r) for r in ms0];af=[dict(r) for r in af0];details={}
        if op in ('delete','insert','substitute','boundary','split','merge') and not local:continue
        if op.startswith('atomic') or op=='object_substitute':
            if not actions:continue
            r=rng.choice(actions);details={'before':[r]};af=[x for x in af if x['id']!=r['id']]
            if op=='atomic_shift':
                length=r['end_s']-r['start_s'];a=min(d-length,max(0,r['start_s']+rng.choice([-1,1])*min(3,max(1,length))))
                if a<0 or abs(a-r['start_s'])<.2:continue
                af.append(patch(r,start_s=a,end_s=a+length))
            elif op=='object_substitute':
                v,m,z=(r[k] for k in ('verb','manipulated_object','affected_object'));alts=[t for t in tuples if t[0]==v and ((t[1]!=m)+(t[2]!=z)==1)]
                if not alts:continue
                _,m1,z1=rng.choice(alts);af.append(patch(r,manipulated_object=m1,affected_object=z1))
        else:
            # Prefer correct candidates for destructive errors, using reference only for selection.
            correct=[r for r in local if any(q['label']==r['label'] and tiou(clip(q,s,e),clip(r,s,e))>=.5 for q in view['steps'] if overlap(q,s,e)>0)]
            r=rng.choice(correct or local);details={'before':[r]};ms=[x for x in ms if x['id']!=r['id']]
            if op=='delete':
                # Remove strongly associated atomic predictions as well for a complementary evidence condition.
                removed=[a for a in af if overlap(a,r['start_s'],r['end_s'])>=.8*(a['end_s']-a['start_s'])];af=[a for a in af if a not in removed];details['removed_atomic']=removed
            elif op=='insert':
                ms.append(r);span=min(3,max(.75,(r['end_s']-r['start_s'])/2));a=min(e-span,max(s,r['end_s']));alt=[x for x in allowed if x!=r['label']]
                if a<0 or not alt:continue
                ms.append(patch(r,id=r['id']+'+extra',label=rng.choice(alt),start_s=a,end_s=a+span))
            elif op=='substitute':
                alt=[x for x in allowed if x!=r['label']]
                if not alt:continue
                ms.append(patch(r,label=rng.choice(alt)))
            elif op=='boundary':
                span=r['end_s']-r['start_s'];shift=rng.choice([-1,1])*min(5,max(1,span*.35));a=max(0,min(d-span,r['start_s']+shift))
                if abs(a-r['start_s'])<.2:continue
                ms.append(patch(r,start_s=a,end_s=a+span))
            elif op=='split':
                if r['end_s']-r['start_s']<1.5:continue
                mid=(r['start_s']+r['end_s'])/2;ms.extend([patch(r,id=r['id']+'+1',end_s=mid),patch(r,id=r['id']+'+2',start_s=mid)])
            elif op=='merge':
                pairs=[(a,b) for a,b in zip(ordered(local),ordered(local)[1:]) if a['label']==b['label'] and b['start_s']-a['end_s']<=3]
                if not pairs:continue
                a,b=rng.choice(pairs);ms=[x for x in ms0 if x['id'] not in (a['id'],b['id'])];ms.append(patch(a,id=a['id']+'+merged',end_s=max(a['end_s'],b['end_s']),score_native=(a['score_native']+b['score_native'])/2));details={'before':[a,b]}
        new,_=evidence(ms,af,s,e,cap)
        if new==base:continue
        # Require some retained specialist evidence and actual visible corruption.
        if not new['local']['step_candidates'] and not new['local']['atomic_candidates']:continue
        return ordered(ms),ordered(af),dict(operation=op,seed=seed,**details,after_step_ids=[r['id'] for r in ms],after_atomic_ids=[r['id'] for r in af],step_before=matched(view['steps'],ms0,s,e),step_after=matched(view['steps'],ms,s,e),atomic_before=matched(view['acts'],af0,s,e,.3,('verb','manipulated_object','affected_object')),atomic_after=matched(view['acts'],af,s,e,.3,('verb','manipulated_object','affected_object')))
    return None

def focused_drop(view,source_interval,cap):
    a,b=source_interval; s,e=view['s'],view['e']; ms=[r for r in view['ms'] if overlap(r,a,b)<.5*(r['end_s']-r['start_s'])];af=[r for r in view['af'] if overlap(r,a,b)<.8*(r['end_s']-r['start_s'])]
    before,_=evidence(view['ms'],view['af'],s,e,cap);after,_=evidence(ms,af,s,e,cap)
    if before==after or not (after['local']['step_candidates'] or after['local']['atomic_candidates']):return None
    return ms,af,{'operation':'focused_occurrence_drop','interval':[a,b],'removed_step_ids':sorted({r['id'] for r in view['ms']}-{r['id'] for r in ms}),'removed_atomic_ids':sorted({r['id'] for r in view['af']}-{r['id'] for r in af})}

def common_hypotheses(original,edited,cap):
    """Build a controlled *simulated* candidate payload visible identically in both views.

    For omission use remapped edited hypotheses (B absent where possible); for
    repetition use original hypotheses (one B where possible). Retain candidates
    whose window membership is identical, with timestamps legal in both recordings.
    Does not assert equality of duration, frames, or the full prompt.
    """
    anchor=edited if edited['kind']=='omit' else original
    a,b=original['s'],original['e'];c,d=edited['s'],edited['e'];limit=min(original['duration'],edited['duration'])
    def common(r):return 0<=r['start_s']<r['end_s']<=limit and bool(overlap(r,a,b))==bool(overlap(r,c,d))
    ms=[r for r in anchor['ms'] if common(r)];af=[r for r in anchor['af'] if common(r) and overlap(r,a,b)>0]
    x,_=evidence(ms,af,a,b,cap);y,_=evidence(ms,af,c,d,cap)
    # Different window sizes can change temporal-bin ranking under the cap.
    if x!=y:
        # Keep a deterministic subset below cap so binning cannot change the set.
        af=ordered(sorted(af,key=lambda r:(-r['score_native'],r['id']))[:cap]);x,_=evidence(ms,af,a,b,cap);y,_=evidence(ms,af,c,d,cap)
    if x!=y or not (x['local']['step_candidates'] or x['local']['atomic_candidates']):return None
    return ms,af
