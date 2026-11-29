#!/usr/bin/env python3
"""Propose A-only substitutions using annotation availability, never model scores.
The original plan remains authoritative until explicit approval of the revision.
"""
import argparse, collections, copy
from pathlib import Path
from build import load, dump, sha
from data import require
from materialize_dataset import ids_for
from release_dataset import hash_record,validate_primary_plan

def propose(plan,coco,metadata):
    valid=set(ids_for(metadata,'valid'));p=copy.deepcopy(plan);images=collections.Counter(x['file_name'].rsplit('_',1)[0] for x in coco['images']);require(set(images)<=valid,'wrong-split COCO')
    a=[s for s in p['slots'] if s['family']=='A'];used={s['video_id'] for s in a if images[s['video_id']]};participants=collections.Counter(v.split('_')[0] for v in used);edits=[]
    for s in a:
        old=s['video_id']
        if images[old]:continue
        protocol=old.split('_')[1];options=[v for v in sorted(images) if v.split('_')[1]==protocol and v not in used];require(options,'no unused same-protocol replacement')
        v=min(options,key=lambda v:(v.split('_')[0]!=old.split('_')[0],participants[v.split('_')[0]],v));used.add(v);participants[v.split('_')[0]]+=1
        s.update(video_id=v,participant=v.split('_')[0],protocol_id='protocol_'+protocol,selection='proposed_same_protocol_annotated_image_replacement',seed=f'{p["seed"]}:A:{v}')
        edits.append({'slot_id':s['slot_id'],'old_video_id':old,'new_video_id':v,'reason':'original recording has zero COCO FPV images; replacement same protocol, annotation availability only'})
    require([s for s in p['slots'] if s['family']!='A']==[s for s in plan['slots'] if s['family']!='A'],'non-A slots changed')
    p.update(status='proposed_image_slot_repair_not_approved',substitutions=edits,n_recordings=len({s['video_id'] for s in p['slots']}),participants=sorted({s['video_id'].split('_')[0] for s in p['slots']}));return p
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--coco',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--approved-by');p.add_argument('--approval-note');a=p.parse_args();require(not a.out.exists(),'refuse overwrite');x=propose(load(a.plan),load(a.coco),load(a.metadata));x['original_plan_sha256']=sha(a.plan)
    if a.approved_by or a.approval_note:
        require(a.approved_by and a.approval_note,'explicit approver and note required');x['status']='approved_image_slot_repair';x['approval']={'approved_by':a.approved_by,'note':a.approval_note,'original_plan_sha256':sha(a.plan),'slots_sha256':hash_record(x['slots'])};validate_primary_plan(x)
    dump(a.out,x);print(x['substitutions'])
