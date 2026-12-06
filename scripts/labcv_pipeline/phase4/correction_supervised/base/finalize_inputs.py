#!/usr/bin/env python3
"""Rebuild training-input overlay from the original dataset package and audit patch.
Run in a fresh copy of LabCV_Correction_Data with provenance/visual_audit populated.
No GPU, no video decoding, no changes to source snapshot or validation.
"""
import argparse, collections as C, csv, hashlib, math, random
from pathlib import Path
import prepare_corrections as pc
from supervision import serialize_target

def indexed(path):
    rr=pc.rows(path); d={r['example_id']:r for r in rr}; assert len(rr)==len(d), path; return d

def reliability(r):
    m=r['correction_supervision_mask']
    return 'no_corrections' if not m else 'all_supported' if all(m) else 'mixed' if any(m) else 'flagged_only'

# Highest priority supported correction within each case. Priority is used for
# interleaving and optional later replay ranking, not for increasing exposures.
P={'insert':6,'modify_label':6,'split':5,'merge':4,'remove':3,'modify_time':1}

def schedule(records, prev):
    rng=random.Random(42); groups=C.defaultdict(list); meta={}
    for r in records:
        i=r['id']; t=r['row']; subtype=max((P[a['subtype']] for a in r['audit']['corrections'] if not a['weak']), default=0)
        tier=reliability(t); unseen=prev[i]==0
        meta[i]={'example_id':i,'base_id':r['provenance']['base_id'],'recording':r['input']['video_id'],'condition':r['provenance']['condition'],'reliability':tier,'highest_supported_priority':subtype,'previous_presentations':prev[i],'supported_corrections':sum(t['correction_supervision_mask']),'flagged_corrections':len(t['correction_supervision_mask'])-sum(t['correction_supervision_mask']),'visual_audit_promotions':sum('visual_audit' in a for a in r['audit']['corrections'])}
        groups[(tier,subtype,unseen)].append(i)
    for g in groups.values(): rng.shuffle(g)
    totals={k:len(v) for k,v in groups.items()}; used=C.Counter(); n=len(records); order=[]; recent=[]
    rank={'all_supported':3,'mixed':2,'no_corrections':1,'flagged_only':0}
    # Weighted fair interleave: each stratum's representation follows its full-pass
    # proportion. Tie-break by reliability, priority and unseen status. Avoid
    # adjacent recordings/base windows when alternatives exist.
    for j in range(n):
        keys=sorted((k for k,v in groups.items() if v),key=lambda k:(((j+1)*totals[k]/n-used[k]),rank[k[0]],k[1],k[2]),reverse=True)
        choice=None
        for mode in (2,1,0):
            for k in keys:
                for ix,i in enumerate(groups[k]):
                    z=meta[i]
                    if mode>=1 and recent and z['base_id']==meta[recent[-1]]['base_id']:continue
                    if mode==2 and any(z['recording']==meta[h]['recording'] for h in recent[-2:]):continue
                    choice=k,ix,i;break
                if choice:break
            if choice:break
        assert choice; k,ix,i=choice; groups[k].pop(ix);used[k]+=1;order.append(i);recent.append(i)
    assert len(order)==n==len(set(order)); assert used==C.Counter(totals)
    for j,i in enumerate(order):meta[i]['position']=j+1;meta[i]['optimizer_group']=j//8+1
    # Ranking for later use only. Does not authorize or schedule additional training.
    replay=sorted(order,key=lambda i:(rank[meta[i]['reliability']],meta[i]['highest_supported_priority'],meta[i]['visual_audit_promotions'],meta[i]['supported_corrections']),reverse=True)
    replay=[i for i in replay if meta[i]['supported_corrections']]
    return order,meta,replay

def main():
    a=argparse.ArgumentParser();a.add_argument('--snapshot',type=Path,required=True);a.add_argument('--manifest',type=Path,required=True);a.add_argument('--root',type=Path,default=Path(__file__).parent);args=a.parse_args();root=args.root;d=root/'data';s=args.snapshot;patch_dir=root/'provenance'/'visual_audit';patch_summary=pc.read(patch_dir/'summary.json');train=d/'train';valid=d/'valid'
    assert pc.sha(train/'targets.jsonl')==patch_summary['original_targets_sha256'],'Requires unpatched original target file'
    mf=pc.read(args.manifest);assert pc.sha(args.manifest)==pc.read(d/'source_manifest_sha256.json');assert all(pc.sha(s/f)==h==mf['dataset_hashes'][f] for f,h in pc.read(d/'source_hashes.json').items())
    untouched={str(p.relative_to(root)):pc.sha(p) for p in valid.iterdir() if p.is_file()}; prompts_hash=pc.sha(train/'prompts.jsonl')
    ts=indexed(train/'targets.jsonl');aud=indexed(train/'correction_audit_evaluator_only.jsonl');pr=indexed(train/'prompts.jsonl');xx=indexed(s/'train'/'inputs.jsonl');prov=indexed(s/'provenance.jsonl');edits={r['media_id']:r for r in pc.rows(d/'edit_manifests.jsonl')};inventory=pc.read(s/'source_inventory.json')['recordings'];before_plans=indexed(train/'video_plans_evaluator_only.jsonl')
    assert set(ts)==set(aud)==set(pr)==set(xx) and len(ts)==1177
    patch=pc.rows(patch_dir/'mask_patch.jsonl');assert len(patch)==29==len({(p['example_id'],p['correction_index']) for p in patch})
    for p in patch:
        i=p['example_id'];k=p['correction_index'];t=ts[i];z=aud[i]['corrections'][k];assert t['target']['corrections'][k]==p['expected_proposal'] and t['correction_supervision_mask'][k] is p['expected_mask'] is False and p['new_mask'] is True and z['weak']
        t['correction_supervision_mask'][k]=True;z['weak']=False;z['original_weak']=True;z['visual_audit']={q:p[q] for q in ('clip_id','reason','review_method')}
    for i,r in aud.items():r['weak_count']=sum(c['weak'] for c in r['corrections']);assert ts[i]['correction_supervision_mask']==[not z['weak'] for z in r['corrections']]
    # Keep exact target serialization verified against audited overlay before replacing in NEW package.
    pc.jl(train/'targets.jsonl',ts.values());assert pc.sha(train/'targets.jsonl')==patch_summary['new_targets_sha256']
    pc.jl(train/'correction_audit_evaluator_only.jsonl',aud.values())
    rr=[]
    for i,x in xx.items():
        q=prov[i];m=edits[q['media_id']];assert x['split']==q['split']==m['split']==inventory[x['video_id']]['split']=='train';assert x['interval']==m['window']
        rr.append(dict(id=i,input=x,provenance=q,media_id=q['media_id'],target=ts[i]['target'],audit=aud[i],prompt={k:pr[i][k] for k in ('system','user_text')},row=ts[i]))
    # Prefer corroborated corrections when a case has multiple plausible clip options.
    original=pc.choose_options
    def choose(r,m):
        result=original(r,m)
        for z in result:
            if z['category']=='error' and 'visual_audit' in r['audit']['corrections'][z['target_index']]:z['priority']+=2
        return result
    pc.choose_options=choose
    try: plans=pc.select_plans(rr,edits,'train')
    finally:pc.choose_options=original
    stats,per=pc.summary(rr,plans,edits,inventory)
    def clean(z):return {k:z[k] for k in ('interval','fps','width','height','frame_count','visual_tokens','frame_plan_sha256')}
    pc.jl(train/'video_plans_evaluator_only.jsonl',plans.values());pc.jl(train/'video_plans.jsonl',[dict(example_id=i,video_id=p['video_id'],media_id=p['media_id'],overview=clean(p['overview']),clips=[clean(v) for v in p['clips']]) for i,p in plans.items()])
    prev=C.Counter(i for ep in mf['epoch_sample_ids'] for i in ep);order,meta,replay=schedule(rr,prev);pc.save(train/'epoch_order.json',order);pc.save(train/'optional_replay_priority.json',replay)
    pc.jl(train/'supervision.jsonl',[dict(example_id=i,**serialize_target(ts[i])) for i in order])
    with (train/'training_order.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(meta[order[0]]));w.writeheader();w.writerows(meta[i] for i in order)
    for z in per:
        i=z['example_id'];z.update({k:meta[i][k] for k in ('position','reliability','supported_corrections','highest_supported_priority','previous_presentations','visual_audit_promotions')})
    with (train/'case_audit.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    partitions=[]
    for a,b in ((0,400),(400,800),(800,1177)):
        ids=order[a:b];partitions.append(dict(start=a+1,end=b,examples=len(ids),reliability=dict(C.Counter(meta[i]['reliability'] for i in ids)),previously_unseen=sum(meta[i]['previous_presentations']==0 for i in ids),recordings=len({meta[i]['recording'] for i in ids}),supported_by_subtype=dict(C.Counter(z['subtype'] for i in ids for z in aud[i]['corrections'] if not z['weak'])),detailed_cases=sum(bool(plans[i]['clips']) for i in ids)))
    assert pc.sha(train/'prompts.jsonl')==prompts_hash and all(pc.sha(root/f)==h for f,h in untouched.items())
    promotions=[(i,k) for i,r in aud.items() for k,z in enumerate(r['corrections']) if 'visual_audit' in z]
    cov=[]
    for i,k in promotions:
        z=aud[i]['corrections'][k];t=z['interval'];q=plans[i];n=pc.union_length([[max(t[0],v['interval'][0]),min(t[1],v['interval'][1])] for v in q['clips'] if pc.ov(t,v['interval'])>0]);cov.append(dict(example_id=i,correction_index=k,covered_seconds=n,target_seconds=pc.length(t),direct_target_clip=any(v['category']=='error' and v['target_index']==k for v in q['clips']),plan_reason=q['reason']))
    pc.jl(train/'promotion_inspection_audit.jsonl',cov)
    final=dict(examples=len(rr),reliability=dict(C.Counter(reliability(t) for t in ts.values())),enabled_corrections=sum(sum(t['correction_supervision_mask']) for t in ts.values()),flagged_corrections=sum(len(t['correction_supervision_mask'])-sum(t['correction_supervision_mask']) for t in ts.values()),promotions=len(promotions),promoted_with_any_inspection=sum(c['covered_seconds']>0 for c in cov),promoted_with_full_inspection=sum(c['covered_seconds']>=c['target_seconds']-1e-6 for c in cov),promoted_with_direct_target_clip=sum(c['direct_target_clip'] for c in cov),promoted_pair_overview_only=sum(c['plan_reason']=='shared_evidence_pair_overview_only' for c in cov),changed_clip_plans=sum(plans[i]['clips']!=before_plans[i]['clips'] for i in plans),previously_unseen=sum(prev[i]==0 for i in order),previously_seen=sum(prev[i]>0 for i in order),planned_updates=math.ceil(len(order)/8),adjacent_same_base=sum(meta[a]['base_id']==meta[b]['base_id'] for a,b in zip(order,order[1:])),adjacent_same_recording=sum(meta[a]['recording']==meta[b]['recording'] for a,b in zip(order,order[1:])),partitions=partitions,optional_replay_candidates=len(replay),validation_files_unchanged=untouched,source_target_sha256=patch_summary['original_targets_sha256'],patched_target_sha256=pc.sha(train/'targets.jsonl'),prompt_sha256=prompts_hash,train_plan_stats=stats)
    pc.save(d/'training_input_summary.json',final)
    all_summary=pc.read(d/'summary.json');all_summary['train']=stats;all_summary['prior_exposure']['order']='proportionally interleaved reliability, correction priority and prior exposure; all IDs exactly once';pc.save(d/'summary.json',all_summary)
    print(pc.dump({k:v for k,v in final.items() if k not in ('train_plan_stats','validation_files_unchanged')}));print(pc.dump(stats))
if __name__=='__main__':main()
