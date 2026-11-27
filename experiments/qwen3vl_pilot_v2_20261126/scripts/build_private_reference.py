"""Derive official reference and label-free selection from a deterministic reconstruction.
Run on CPU only. Private official annotations MUST NOT be included with inference inputs.
"""
import json,hashlib,csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]
source=json.loads((R/'private_reference/reconstructed_shortlist_45.json').read_text())
demos=json.loads((R/'private_reference/reconstructed_demos.json').read_text())
public=[];private=[]
for c in source:
    path=f"selected_clips/{c['case_id']}__{c['video_id']}__{c['start_s']}s.mp4"
    public.append(dict(case_id=c['case_id'],source_split='valid',video_id=c['video_id'],participant=c['participant'],protocol=c['protocol'],start_s=c['start_s'],end_s=c['end_s'],clip_file=path,fps=8,expected_frames=24,expected_height=448))
    private.append(dict(case_id=c['case_id'],source_split='valid',video_id=c['video_id'],reference_source='FineBio_original_unadjudicated',reference_version='pilot_20261126_official_v1',reference_class=('annotation_empty_diagnostic' if c['n_events']==0 else 'annotated_positive'),events=[{'verb':e['verb'],'hand':e['hand'],'manipulated':e['manipulated'],'affected':e['affected'],'start_s':round(e['start']-c['start_s'],4),'end_s':round(e['end']-c['start_s'],4),'partial':e['partial'],'source_row':e['source_row'],'visible_fraction':e['visible_fraction']} for e in c['events']],reference_limitations=['Unannotated does not mean absent','Some annotated events might be unobservable at 8FPS','Human reviewed ground truth pending']))
assert len(public)==45 and len(private)==45
refdir=R/'private_reference'
(R/'manifests/selected_45_label_free.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in public))
(refdir/'official_reference_45.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in private))
with (refdir/'review_status_45.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['case_id','overall_visual_status','annotated_event_visibility','unannotated_events','source_rate_examined','reviewer','review_notes','reviewed_reference_file'])
    for x in public:w.writerow([x['case_id'],'not_adjudicated','not_adjudicated','unknown','no','','',''])
(R/'manifests/demonstrations_label_free.jsonl').write_text(''.join(json.dumps(dict(case_id=x['case_id'],source_split='train',video_id=x['video_id'],start_s=x['start_s'],end_s=x['end_s'],clip_file=f"demonstration_clips/{x['case_id']}__{x['video_id']}__{x['start_s']}s.mp4",fps=8,expected_frames=24,expected_height=448))+'\n' for x in demos))
(refdir/'demo_original_annotations.json').write_text(json.dumps(demos,indent=2)+'\n')
print('cases:',len(public),'official reference events:',sum(len(x['events']) for x in private),'partial:',sum(e['partial'] for x in private for e in x['events']))