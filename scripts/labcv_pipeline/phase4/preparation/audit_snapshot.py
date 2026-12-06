"""Read archived Phase III JSONL without media; output summary and non-training candidate-only previews."""
import argparse, collections, json, statistics
from pathlib import Path
from core import *
from prepare import read_rows
from prompts import render
from build_evidence import dump,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('snapshot',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);summary={};previews=[];comp=json.loads((Path(__file__).parent/'reference/finebio_vocabulary_v1.json').read_text())['crosswalk']['fused_components_by_id']
    for split in ('train','valid'):
        xs=read_rows(a.snapshot/split/'inputs.jsonl');ys=read_rows(a.snapshot/split/'targets.jsonl');counts=collections.Counter();dur=[];cap=[];clipped=0;reps=0;total=0;changed=collections.Counter();eligible=0
        for x,y in zip(xs,ys):
            assert x['example_id']==y['example_id'];s,e=x['interval'];dur.append(e-s);rr=y['target']['steps'];counts.update(r['s'] for r in rr);total+=len(rr);clipped+=sum(any(r['c']) for r in rr);reps+=len({r['s'] for r in rr})<len(rr);cap.append(x['local']['atomic_candidates_eligible']>x['local']['atomic_candidates_retained']);refs=[dict(id=f'R{i}',label=r['s'],start_s=r['t'][0],end_s=r['t'][1]) for i,r in enumerate(rr)]
            view=dict(s=s,e=e,duration=x['recording_duration_s'],steps=refs,acts=[],ms=x['global_step_candidates'],af=x['local']['atomic_candidates']);c=corrupt(view,x['protocol'],comp,stable_seed(42,split,x['example_id']),96,OPS[(len(dur)-1)%len(OPS)])
            if not c:continue
            eligible+=1;changed[c[2]['operation']]+=1
            if len([z for z in previews if z['split']==split])<9:
                original,_=evidence(view['ms'],view['af'],s,e);modified,_=evidence(*c[:2],s,e)
                target={'steps':[dict(step=r['s'],time=r['t'],objects=r['objects'],desc=r['execution'],flag=None) for r in rr]};previews.append(dict(split=split,example_id=x['example_id'],status='archived_metadata_only_not_training_ready',original=original,corrupted=modified,legacy_target_projection=target,legacy_frame_requests=x['frames'],corruption=c[2]['operation'],reference_limitations='Native atomic annotations and footage absent; projected descriptions retain old deduplication. Corruption uses already capped archived atomic candidates.'))
        summary[split]=dict(windows=len(xs),recordings=len({x['video_id'] for x in xs}),participants=len({x['video_id'].split('_')[0] for x in xs}),protocols=dict(collections.Counter(x['protocol']['protocol_id'] for x in xs)),labels=dict(counts),step_occurrences=total,clipped_occurrences=clipped,repeated_label_windows=reps,median_duration_s=statistics.median(dur),over_30_s=sum(d>30 for d in dur),within_15_30_s=sum(15<=d<=30 for d in dur),truncated_atomic_windows=sum(cap),candidate_only_corruption_available=eligible,corruption_types=dict(changed),source_jsonl_sha256={k:sha(a.snapshot/split/k) for k in ('inputs.jsonl','targets.jsonl')})
    dump(a.out/'archive_audit.json',{'status':'metadata_only','counts':summary});dump(a.out/'archive_corruption_preview.json',previews);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
