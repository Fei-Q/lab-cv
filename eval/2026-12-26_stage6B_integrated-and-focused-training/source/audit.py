"""CPU audit and deterministic sampling from official split metadata."""
import argparse, collections as C, csv, random, statistics, sys
from common import *
VOC=read(HERE/'reference/finebio_vocabulary_v1.json')['namespaces']
def resolve_asset(root,name,expected,override=None):
    paths=[Path(override)] if override else list((root/'source').rglob(name))
    if not paths and not override:paths=list(root.rglob(name))
    good=[p for p in sorted(paths) if p.is_file() and sha(p)==expected]
    need(good,f'Missing checksum-matched {name}. Candidates: {paths[:10]}. Supply explicit path.')
    return good[0]
def labels(p,d):
    a=[];bg=[]
    with p.open() as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s,e=float(r['start_sec']),float(r['end_sec'])
            need(math.isfinite(s) and math.isfinite(e) and e>s,f'Bad times {p}:{i}')
            if e<=0 or s>=d:continue
            v=r.get('verb','').strip();m=r.get('manipulated_object','').strip();o=r.get('affected_object','').strip() or 'none'
            if v:
                need(v in VOC['verb'] and m in VOC['coco_category'] and (o=='none' or o in VOC['coco_category']),f'Unknown tuple {p}:{i}: {v,m,o}')
                a.append(dict(s=max(0,s),e=min(d,e),verb=v,object=m,affected=o,hand=r.get('hand_side',''),line=i))
            else:
                need(r.get('task') in VOC['step'],f'Unexpected row {p}:{i}')
                if r['task']=='background':bg.append([max(0,s),min(d,e)])
    return sorted(a,key=lambda z:(z['s'],z['e'],z['line'])),bg
def obj(x):
    return x.replace('8_channel','8-channel').replace('8_tube_stripes','8-tube strip').replace('micro_tube','microcentrifuge_tube').replace('50ml','50 mL').replace('15ml','15 mL').replace('_',' ')
def phrase(a):
    v,m,o=a['verb'],a['object'],a['affected'];x,y=obj(m),obj(o)
    pip=m.endswith('_pipette'); tip=o.endswith('_tip'); hands={'left_hand','right_hand'}
    flags=[]
    if v=='insert' and pip and tip:return f'Attach {y} to {x}',flags
    if v=='eject' and pip and tip:return f'Eject {y} from {x}',flags
    if v=='detach' and (pip and tip or m.endswith('_tip') and o.endswith('_pipette')):
        return (f'Detach {y} from {x}' if pip else f'Detach {x} from {y}'),flags
    if v in ('press','release') and pip:
        return f'{v.capitalize()} {x} plunger',['fine_motion_visibility']
    if v=='take':
        if o=='none':return f'Pick up {x}',flags
        if o in hands:return f'Take {x} from {y}',['hand_role']
        if any(t in o for t in ('rack','centrifuge','mixer','machine')) or m.endswith('_lid'):
            return f'Remove {x} from {y}',flags
        return f'Pick up {x}',['affected_relation_omitted']
    if v=='put':
        if o=='none':return f'Put down {x}',flags
        if o in hands:return f'Pass {x} to {y}',['hand_role']
        if m.endswith('_lid'):return f'Place {x} on {y}',flags
        if any(t in o for t in ('rack','centrifuge','mixer','machine','trash_can')):return f'Place {x} in {y}',flags
        return f'Place {x}',['affected_relation_omitted']
    if v=='insert':
        if o=='none':return f'Insert {x}',['missing_relation']
        return f'Insert {x} into {y}',flags
    if v=='detach':
        if o=='none':return f'Detach {x}',['missing_relation']
        return (f'Withdraw {x} from {y}' if pip else f'Detach {x} from {y}'),flags
    if v in ('open','close','shake','press','release','eject'):
        if o!='none':flags.append('affected_relation_omitted')
        return f'{v.capitalize()} {x}',flags
    raise RuntimeError(v)
def conversion(acts,s,e):
    out=[];provenance=[]
    for a in acts:
        l,h=max(s,a['s']),min(e,a['e'])
        if h<=l:continue
        desc,flags=phrase(a);t=[round(l-s,3),round(h-s,3)]
        if t[1]<=t[0]:continue
        if l>a['s'] or h<a['e']:flags=flags+['boundary_clipped']
        out.append([t,desc]);provenance.append(dict(annotation=a,flags=flags))
    order=sorted(range(len(out)),key=lambda i:(out[i][0],i))
    return [out[i] for i in order],[provenance[i] for i in order]
def union(bg,s,e):
    total=0;end=s
    for l,h in sorted(bg):
        l,h=max(s,l,end),min(e,h)
        if h>l:total+=h-l;end=h
    return total
def index_media(root,split,ids):
    out=C.defaultdict(list);unmatched=[]
    for family,folder in [('fpv',root/'media'/split),('tpv',root/'finebio-tpv'/split)]:
        if not folder.is_dir():continue
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower()!='.mp4' or any(x.startswith('.') or x=='__MACOSX' for x in p.relative_to(folder).parts):continue
            hits=set(x.upper() for x in ID_RE.findall(p.name))
            if len(hits)!=1 or not hits<=ids:unmatched.append(str(p));continue
            vid=next(iter(hits));view='FPV'
            if family=='tpv':
                match=re.search(r'(?:^|[_-])(T[1-5])(?=\.|[_-]|$)',p.name,re.I)
                if not match:unmatched.append(str(p));continue
                view=match.group(1).upper()
                if view not in CFG['camera_ids']:continue
            out[vid,view].append(p)
    return out,unmatched
def candidate_windows(vid,acts,bg,d,seed):
    rng=random.Random(seed+int(digest(vid)[:8],16));wins={}
    # Variable-length full recording coverage, sampled without centering on events.
    for length in CFG['durations']:
        if d<length:continue
        starts=[0.,max(0,d-length)]
        x=rng.uniform(0,length)
        while x+length<=d:starts.append(x);x+=length
        for s in starts:
            s=round(s,3);e=round(min(d,s+length),3)
            if e>s:wins[s,e]='uniform'
    # Rare-event opportunity with randomized placement, no fixed central boundary.
    vv=C.Counter(a['verb'] for a in acts)
    for a in acts:
        if vv[a['verb']]>3:continue
        length=rng.choice(CFG['durations']);length=min(length,d)
        s=max(0,min(d-length,(a['s']+a['e'])/2-rng.uniform(.1,.9)*length))
        s,e=round(s,3),round(min(d,s+length),3)
        if e>s:wins.setdefault((s,e),'rare')
    out=[]
    for (s,e),origin in sorted(wins.items()):
        target,prov=conversion(acts,s,e)
        if not target:
            # Unannotated is not proof of absence. Only reviewed negatives may enter training.
            kind='explicit_background' if union(bg,s,e)>=.98*(e-s) else 'annotation_empty'
        else:kind='positive'
        features={a['annotation']['verb'] for a in prov}
        out.append(dict(vid=vid,protocol=vid.split('_')[1],window=[s,e],duration=round(e-s,3),origin=origin,kind=kind,
                        verbs=sorted(features),target=target,provenance=prov,window_id=f'{vid}_{round(s*1000)}_{round(e*1000)}'))
    return out
def choose(pool,n,seed,allow_empty=False):
    rng=random.Random(seed);p=[x for x in pool if allow_empty or x['target']];rng.shuffle(p)
    counts=C.Counter();per=C.defaultdict(list);selected=[]
    # balance protocol, participant, recording, verbs, duration, and rare origins
    while p and len(selected)<n:
        def rank(x):
            s,e=x['window'];v=x['vid']
            ov=max((max(0,min(e,b)-max(s,a))/min(e-s,b-a) for a,b in per[v]),default=0)
            if ov>.65:return -1e9
            return 9/(1+counts['v',v])+4/(1+counts['p',x['protocol']])+2/(1+counts['person',v.split('_')[0]])+2/(1+counts['dur',round(x['duration'])])+sum(1.4/(1+counts['verb',z])**.5 for z in x['verbs'])+(.4 if x['origin']=='uniform' else 0)-3*ov
        i=max(range(len(p)),key=lambda j:rank(p[j]))
        if rank(p[i])<-1e8:break
        x=p.pop(i);selected.append(x);v=x['vid'];per[v].append(x['window'])
        for k in [('v',v),('p',x['protocol']),('person',v.split('_')[0]),('dur',round(x['duration']))]+[('verb',z) for z in x['verbs']]:counts[k]+=1
    return selected
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,default=Path(CFG['root']));p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--metadata');p.add_argument('--train-split');p.add_argument('--annotations',type=Path);a=p.parse_args()
    root,run=a.root.resolve(),a.run.resolve();need(not (run/'plan.json').exists(),'Frozen plan exists; use a new run')
    md=resolve_asset(root,'annotations_verb.json',CFG['metadata_sha256'],a.metadata);sp=resolve_asset(root,'train.split1.bundle.bin',CFG['train_split_sha256'],a.train_split)
    db=read(md)['database'];ids={k:{v for v,r in db.items() if r['subset'] in vals} for k,vals in [('train',{'training'}),('valid',{'validation'}),('test',{'test','testing'})]}
    need([len(ids[k]) for k in ('train','valid','test')]==[161,30,35] and set(sp.read_text().split())==ids['train'],'Official split mismatch')
    need(not ids['train']&ids['valid'] and not ids['train']&ids['test'] and not ids['valid']&ids['test'],'Overlapping splits')
    need(not {v.split('_')[0] for v in ids['test']}&{v.split('_')[0] for v in ids['train']|ids['valid']},'Held-out participant leakage')
    ann=a.annotations or root/'source/action_annotations';need(ann.is_dir(),str(ann));ann_index=C.defaultdict(list)
    for q in ann.rglob('*.txt'):ann_index[q.stem].append(q)
    result={};media={};issues=[];ann_receipts={};counts={}
    for split in ('train','valid'):
        index,unmatched=index_media(root,split,ids[split]);issues.extend(dict(split=split,path=q,reason='unmatched_media') for q in unmatched)
        pool=[];verbc=C.Counter();tuples=C.Counter();durations=[];records=0
        for vid in sorted(ids[split]):
            aps=ann_index[vid]
            if not aps:issues.append(dict(split=split,vid=vid,reason='annotation_missing'));continue
            hashes={sha(q) for q in aps}
            if len(hashes)!=1:issues.append(dict(split=split,vid=vid,reason='annotation_ambiguous'));continue
            ap=sorted(aps)[0];d=float(db[vid]['duration']);acts,bg=labels(ap,d);ann_receipts[vid]=dict(path=str(ap.resolve()),sha256=sha(ap),duration=d,split=split)
            views={}
            for v in ['FPV',*CFG['camera_ids']]:
                paths=index.get((vid,v),[])
                if len(paths)!=1:
                    issues.append(dict(split=split,vid=vid,view=v,reason='missing_or_duplicate_media',paths=list(map(str,paths))));continue
                try:z=probe(paths[0])
                except Exception as ex:issues.append(dict(split=split,vid=vid,view=v,reason='probe_failed',detail=str(ex)));continue
                # Exploratory identity sync, not frame-verified; exclude duration/start mismatches.
                if abs(z['duration']-d)>max(.5,.005*d) or abs(z['start'])>.15:
                    issues.append(dict(split=split,vid=vid,view=v,reason='timebase_mismatch',metadata_duration=d,probe=z));continue
                views[v]=dict(**stat_receipt(paths[0]),**z,offset_s=0,rate=1,sync='identity_unverified' if v!='FPV' else 'annotation_native')
            media[vid]=views
            if not any(v!='FPV' for v in views):continue
            records+=1;verbc.update(x['verb'] for x in acts);tuples.update('|'.join(x[k] for k in ('verb','object','affected')) for x in acts);durations.extend(x['e']-x['s'] for x in acts)
            ww=candidate_windows(vid,acts,bg,min(d,min(x['duration'] for x in views.values())),CFG['seed'])
            for x in ww:x['split']=split
            pool.extend(ww)
        result[split]=pool
        counts[split]=dict(official_trials=len(ids[split]),tpv_available_trials=records,windows=len(pool),positive=sum(bool(x['target']) for x in pool),empty=sum(not x['target'] for x in pool),verbs=dict(verbc),tuples=dict(tuples),median_operation_s=statistics.median(durations) if durations else None,protocols=dict(C.Counter(x['protocol'] for x in pool)))
    run.mkdir(parents=True,exist_ok=True)
    write(run/'audit.json',dict(metadata=dict(path=str(md),sha256=sha(md)),train_split=dict(path=str(sp),sha256=sha(sp)),splits={k:sorted(v) for k,v in ids.items()},counts=counts,issues=issues,annotations=ann_receipts,media=media,sync_policy='Identity timebase assumed only when source durations agree; no frame-level synchronization verified. Review before training.'))
    for split,pool in result.items():write_rows(run/f'{split}_candidates.jsonl',pool)
    print(json.dumps({k:{x:y for x,y in v.items() if x not in ('tuples','verbs')} for k,v in counts.items()},indent=2))
    print(f'Audit receipts: {run}/audit.json; candidates: {len(result["train"])} train, {len(result["valid"])} valid. No GPU used.')
if __name__=='__main__':main()
