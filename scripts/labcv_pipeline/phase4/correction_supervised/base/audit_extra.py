#!/usr/bin/env python3
"""Additional corpus diagnostics, with provenance kept outside model prompts."""
import argparse,collections as C,csv,json
from pathlib import Path
from prepare_corrections import rows,read,save,ov,union_length,length,dump

def main():
    a=argparse.ArgumentParser();a.add_argument('--snapshot',type=Path,required=True);a.add_argument('--data',type=Path,required=True);args=a.parse_args();src=args.snapshot;dst=args.data
    prov={r['example_id']:r for r in rows(src/'provenance.jsonl')};out={};example_samples=[]
    for split in ('train','valid'):
        ins={r['example_id']:r for r in rows(src/split/'inputs.jsonl')};ts={r['example_id']:r for r in rows(dst/split/'targets.jsonl')};aa=rows(dst/split/'correction_audit_evaluator_only.jsonl');pp={r['example_id']:r for r in rows(dst/split/'video_plans_evaluator_only.jsonl')}
        cc=C.defaultdict(C.Counter);weak=C.Counter();insert=C.defaultdict(C.Counter);unique=C.defaultdict(set);coverage=C.defaultdict(C.Counter);source_occurrences=C.defaultdict(set);missing_rows=[];seen_example_types=set();typed={};subtypes=C.defaultdict(C.Counter);modes=C.Counter();synthetic=C.defaultdict(C.Counter)
        for r in aa:
            i=r['example_id'];p=prov[i];x=ins[i];t=ts[i];plan=pp[i];loc={q['label'] for q in x['local']['step_candidates']};glob={q['label'] for q in x['global_step_candidates']};condition=p['condition'];cc[condition]['cases']+=1;cc[condition]['with_clips']+=bool(plan['clips']);cc[condition]['error_clips']+=sum(c['category']=='error' for c in plan['clips']);cc[condition]['confirmation_clips']+=sum(c['category']=='confirm' for c in plan['clips']);modes['cases_with_error_clip']+=any(c['category']=='error' for c in plan['clips']);modes['mixed_clip_cases']+=len({c['category'] for c in plan['clips']})>1;modes['confirmation_only_cases']+=bool(plan['clips']) and all(c['category']=='confirm' for c in plan['clips']);modes['weak_only_cases']+=bool(r['corrections']) and all(c['weak'] for c in r['corrections']);modes['corrections_all_nonweak']+=bool(r['corrections']) and not r['weak_count'];modes['empty_corrections']+=not r['corrections'];modes['mixed_reliability_cases']+=0<r['weak_count']<len(r['corrections'])
            for k,(c,z) in enumerate(zip(t['target']['corrections'],r['corrections'])):
                cat=z['subtype'];cc[condition][c['op']]+=1;subtypes[cat]['all']+=1;subtypes[cat]['weak']+=z['weak'];subtypes[cat]['with_evidence']+=bool(c['evidence']);
                if z['weak']:weak[z['reason']]+=1
                s,e=z['interval'];covered=union_length([[max(s,v['interval'][0]),min(e,v['interval'][1])] for v in plan['clips'] if ov([s,e],v['interval'])>0]);coverage[cat]['all']+=1;coverage[cat]['any']+=covered>0;coverage[cat]['full']+=covered>=e-s-1e-6
                if not z['weak']:coverage[cat]['eligible']+=1;coverage[cat]['eligible_any']+=covered>0;coverage[cat]['eligible_full']+=covered>=e-s-1e-6
                op=(p['corruption'] or {}).get('operation','none');synthetic[op][c['op']]+=1;synthetic[op]['weak']+=z['weak']
                for j in z['to_indices']:
                    q=p['reference'][j]['step'];source_occurrences[cat].add((p['video_id'],q['source_id']))
                if c['op']=='insert':
                    b=c['to'][0];lab=b['step'];kind='present_local' if lab in loc else 'present_global_only' if lab in glob else 'absent_both';insert[kind]['all']+=1;insert[kind]['weak']+=z['weak'];insert[kind]['any_inspection']+=covered>0;insert[kind]['full_inspection']+=covered>=e-s-1e-6;insert[kind]['nonweak_any_inspection']+=(not z['weak'] and covered>0);insert[kind]['nonweak_full_inspection']+=(not z['weak'] and covered>=e-s-1e-6);q=p['reference'][z['to_indices'][0]]['step'];unique[kind].add((p['video_id'],q['source_id']));missing_rows.append(dict(example_id=i,condition=condition,video_id=p['video_id'],label=lab,start=b['time'][0],end=b['time'][1],source_ref=q['source_ref'],availability=kind,weak=z['weak'],inspection_coverage=covered/(e-s),evidence='; '.join(c['evidence'])))
                if split=='train' and not z['weak'] and c['evidence'] and c['op'] not in seen_example_types:
                    seen_example_types.add(c['op']);example_samples.append(dict(example_id=i,condition=condition,correction=c,source_annotations=z['evidence_provenance'],clip_intervals=[v['interval'] for v in plan['clips']]))
        for k,v in unique.items():insert[k]['unique_source_occurrences']=len(v)
        out[split]=dict(by_condition={k:dict(v) for k,v in cc.items()},subtype_audit={k:dict(v) for k,v in subtypes.items()},insert_availability={k:dict(v) for k,v in insert.items()},unique_reference_source_occurrences_by_subtype={k:len(v) for k,v in source_occurrences.items()},weak_reasons=dict(weak),inspection_coverage_by_subtype={k:dict(v) for k,v in coverage.items()},case_reliability_and_modes=dict(modes),correction_counts_by_existing_corruption={k:dict(v) for k,v in synthetic.items()})
        with (dst/split/'insertion_audit.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(missing_rows[0]));w.writeheader();w.writerows(missing_rows)
    save(dst/'additional_audit.json',out);save(dst/'example_corrections.json',example_samples);print(json.dumps(out['train']['insert_availability'],indent=2));print(out['train']['case_reliability_and_modes']);print(out['train']['inspection_coverage_by_subtype'])
if __name__=='__main__':main()
