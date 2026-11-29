#!/usr/bin/env python3
"""Freeze a 74-slot validation sampling PLAN, not fabricated supervised examples.
Uses only official validation recording IDs/durations. E windows preselected independently of labels or specialist success.
A/B/C/D/F query/window materialization requires corresponding source annotations/caches.
"""
import argparse, collections, json, math, random
from pathlib import Path
from build import dump, sha
from data import require

def plan(metadata,seed=42):
    db={v:x for v,x in metadata['database'].items() if x['subset']=='validation'}
    require(len(db)==30,'expected official 30 validation recordings')
    rng=random.Random(seed);groups=collections.defaultdict(list)
    for v in sorted(db):groups[v.split('_')[1]].append(v)
    require(set(groups)=={f'{i:02d}' for i in range(1,8)},'missing protocols')
    # Choose one per protocol, then add three different recordings, favor participant diversity.
    base=[];participants=collections.Counter()
    for prot,vs in sorted(groups.items()):
        rng.shuffle(vs);v=min(vs,key=lambda v:participants[v.split('_')[0]]);base.append(v);participants[v.split('_')[0]]+=1
    remainder=sorted(set(db)-set(base));rng.shuffle(remainder)
    while len(base)<10:
        v=min(remainder,key=lambda v:(participants[v.split('_')[0]],sum(x.split('_')[1]==v.split('_')[1] for x in base)));base.append(v);participants[v.split('_')[0]]+=1;remainder.remove(v)
    rows=[]
    for f in 'ABCDF':
        for i,v in enumerate(base):
            rows.append({'slot_id':f'{f}{i+1:02d}','family':f,'video_id':v,'protocol_id':'protocol_'+v.split('_')[1],'participant':v.split('_')[0],'selection':'source_query_pending','variant':{'A':'image','B':'focused','C':'grounding','D':'candidate_reviewed','F':'global' if i%2==0 else 'local'}[f],'seed':f'{seed}:{f}:{v}'})
    # 24 uniform 16-second windows across protocols, not selected by GT. No overlapping within recording.
    for prot,vs in sorted(groups.items()):
        n=4 if int(prot)<=3 else 3
        candidates=[(v,j) for v in vs for j in range(int(db[v]['duration']//16))];rng.shuffle(candidates);seen=set()
        for i in range(n):
            v,j=min(candidates,key=lambda t:t[0] in seen);candidates.remove((v,j));seen.add(v)
            rows.append({'slot_id':f'E{sum(x["family"]=="E" for x in rows)+1:02d}','family':'E','variant':'joint','video_id':v,'protocol_id':'protocol_'+prot,'participant':v.split('_')[0],'window_start_s':16*j,'window_end_s':16*(j+1),'selection':'uniform_nonoverlapping_grid_stratified','seed':seed})
    require(len(rows)==74 and len({x['slot_id'] for x in rows})==74,'plan count mismatch')
    return {'status':'sampling_plan_not_materialized','seed':seed,'n_slots':len(rows),'counts':dict(collections.Counter(x['family'] for x in rows)),'n_recordings':len({x['video_id'] for x in rows}),'participants':sorted({x['participant'] for x in rows}),'slots':rows,'notes':['A/B/C/D/F selection requires original annotations or real candidates; confirm feasibility and log substitutions before evaluating models.','E windows fixed by recording duration only; no challenge-set selection yet.','D requires human-reviewed targets.','Only validation, no test labels used.']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args();require(not a.out.exists(),'refuse overwrite');z=plan(json.loads(a.metadata.read_text()),a.seed);z['metadata_sha256']=sha(a.metadata);dump(a.out,z);print(z['counts'],z['n_recordings'],z['participants'])
