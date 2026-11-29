#!/usr/bin/env python3
"""Create draft model-facing input projections (no target annotations, no Qwen processing)."""
import argparse,json
from pathlib import Path
from build import SYSTEM,compact,jsonl,load,sha

def read_jsonl(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def render(record,example,vocabulary):
    fields=example['requested_components'];rules=[]
    if 'objects' in fields:rules.append('objects: list of {id,class,observations:[{time_s,bbox}]}; image time is 0. Use output-local IDs.')
    if 'scene' in fields:rules.append('scene: {relationships:[{hand,verb,manipulated_object,affected_object,object_refs:{actor,manipulated,affected}}]}; omit unresolved instance refs.')
    if 'actions' in fields:
        base='actions: list of {hand,verb,manipulated_object,affected_object'
        rules.append(base+('}.' if example['family']=='B' else ',id,start_s,end_s,start_truncated,end_truncated}. Use unique IDs within the output.'))
    if 'intervals' in fields:rules.append('intervals: list of {start_s,end_s,start_truncated,end_truncated}.')
    if 'steps' in fields:rules.append('steps: list of {id,label,start_s,end_s,start_truncated,end_truncated}.'+(' Include temporal_action_links:[{action_ref,overlap_fraction}] for overlapping actions only.' if 'actions' in fields else ''))
    if 'verification' in fields:rules.append('verification: list of {candidate_ref,assessment}; assessment is retain, revise, reject or unresolved. A revise assessment must reference the corrected action when actions are requested; otherwise return no correction records.')
    # Labels are independent vocabulary, not window-specific reference answers.
    sections=[example['question'],'OUTPUT CONTRACT: only '+', '.join(fields)+'. '+' '.join(rules),
              'VOCABULARY: '+compact(vocabulary)]
    visual=record['visual'];window=record['window'];sections.append('VISUAL SCOPE: '+compact({'kind':visual['kind'],'duration_s':window['duration_s'],'config':visual['config'],'time_coordinate':'clip-relative seconds'}))
    if visual['kind']=='video':
        # Draft cannot claim that nominal plans or missing media have been decoded.
        ts=[round(f['actual_time_s']-window['start_s'],6) for f in visual['frames'] if 'actual_time_s' in f]
        sections.append('Verified cache frame timestamps (clip-relative seconds): '+compact(ts))
        if len(ts)!=len(visual['frames']):sections.append('Other frame timestamps await decoded-PTS verification; this input is a draft, not a complete visual observation.')
    ev=record['evidence']
    for name in ('spatial','actionformer','mstcn'):
        p=ev[name];model={'status':p['status']}
        if 'reason' in p:model['reason']=p['reason']
        if 'tracking_status' in p:model['tracking_status']=p['tracking_status']
        if 'records' in p:
            # Do not pass source annotation IDs, paths, source hashes, or global source frame indices.
            if name=='spatial':model['records']=[{k:v for k,v in s.items() if k in ('frame_id','time_s','detections')} for s in p['records']]
            else:model['records']=p['records']
        sections.append(name.upper()+' UNVERIFIED CANDIDATES: '+compact(model))
    sections.append('EXPECTED PROTOCOL (not observed execution): '+compact(ev['protocol']))
    return {'example_id':example['example_id'],'record_id':record['record_id'],'system':SYSTEM,'user_text':'\n\n'.join(sections),'visual_ref':{'kind':visual['kind'],'source_file':visual['source_file'],'record_id':record['record_id']},'status':'draft_not_sft_ready'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);a=p.parse_args();r={x['record_id']:x for x in read_jsonl(a.dataset/'evidence_records.jsonl')};ex=read_jsonl(a.dataset/'examples.jsonl');ns=load(a.vocab)['namespaces'];voc={'hands':['left_hand','right_hand'],'verbs':list(ns['verb']),'objects':list(ns['coco_category']),'affected_object_absence':'none','step_labels':[k for k in ns['step'] if k!='background']};rows=[render(r[e['record_id']],e,voc) for e in ex];jsonl(a.dataset/'prompt_views.jsonl',rows);print(f'Rendered {len(rows)} draft prompt views; target tokens are stored separately.')
if __name__=='__main__':main()
