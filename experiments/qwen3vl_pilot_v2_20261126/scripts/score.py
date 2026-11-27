#!/usr/bin/env python3
"""CPU-only exploratory evaluator; original FineBio labels are not complete visual truth.

Scores complete-annotation positive cases separately from partial and annotation-empty
windows. Any unmatched prediction is an UNREVIEWED prediction, not a hallucination.
"""
import argparse,json,collections,statistics,csv
from pathlib import Path
from pilot_common import read_jsonl,write_json,parse_generated,validate_model_json,VERBS
try:
    from scipy.optimize import linear_sum_assignment
except ImportError as exc:
    raise RuntimeError('CPU scorer requires scipy; install requirements_cpu.txt') from exc

def normalize(x):
    if x is None:return None
    if not isinstance(x,str):return str(x)
    return '_'.join(x.lower().replace('-','_').replace(' ','_').split('_')).strip('_')

def object_family(x):
    x=normalize(x)
    if not x:return 'unidentified'
    if 'pipette' in x and 'tip' in x:return 'pipette_tip'
    if 'tip' in x:return 'pipette_tip'
    if 'pipette' in x:return 'pipette'
    if 'rack' in x:return 'rack'
    if 'tube' in x or 'vial' in x:return 'tube'
    if 'well' in x or 'plate' in x:return 'plate'
    if 'lid' in x or 'cap' in x:return 'lid'
    return x

def compare(a,b,level):
    # Reference/prediction ordering is irrelevant; one-to-one matching only.
    if normalize(a.get('verb')) != normalize(b.get('verb')):return False
    if level=='verb':return True
    if normalize(a.get('hand'))!=normalize(b.get('hand')):return False
    if level=='hand_verb':return True
    return all(normalize(a.get(k))==normalize(b.get(k)) for k in ('manipulated','affected'))

def assign(gts,preds,level):
    """Maximum-cardinality exact/hand-verb/verb matches, returns (gt_i,pred_j)."""
    if not gts or not preds:return []
    weights=[[int(compare(g,p,level)) for p in preds] for g in gts]
    import numpy as np
    ri,ci=linear_sum_assignment(np.asarray(weights),maximize=True)
    return [(int(i),int(j)) for i,j in zip(ri,ci) if weights[i][j]]

def f1_counts(TP,FP,FN):
    precision=TP/(TP+FP) if TP+FP else None
    recall=TP/(TP+FN) if TP+FN else None
    f1=(2*TP/(2*TP+FP+FN)) if (2*TP+FP+FN)>0 else None
    return dict(tp=TP,fp=FP,fn=FN,precision=precision,recall=recall,f1=f1)

def evaluate(predictions,refs):
    ref={r['case_id']:r for r in refs}
    pred={r['case_id']:r for r in predictions}
    if len(pred)!=len(predictions):raise ValueError('Duplicate case IDs in prediction file')
    if not pred.keys() <= ref.keys():raise ValueError('Unknown evaluation case IDs')
    if len(set(r.get('condition') for r in predictions))!=1:raise ValueError('One condition per result file required')
    condition=predictions[0]['condition'] if predictions else None
    per_case=[];reviews=[]
    stats={k:collections.Counter() for k in ('exact','hand_verb','verb')}
    clean_stats={k:collections.Counter() for k in ('exact','hand_verb','verb')}
    for cid,r in ref.items():
        # Intention-to-evaluate: missing cases count as empty predictions, not dropped.
        p=pred.get(cid, {'status':'missing_output','condition':condition,'parsed':None})
        parsed=p.get('parsed')
        if parsed is None and p.get('decoded_clean'):
            parsed=parse_generated(p['decoded_clean'],condition)['parsed']
        errs=validate_model_json(parsed,condition) if parsed is not None else ['no parsed output']
        valid=(parsed is not None and not errs and p.get('status')=='ok')
        ops=parsed['operations'] if valid else []
        full=[e for e in r['events'] if not e['partial']]
        partial=[e for e in r['events'] if e['partial']]
        annotated=r['reference_class']=='annotated_positive'
        clean=annotated and not partial
        item=dict(case_id=cid,condition=condition,video_id=r['video_id'],reference_class=r['reference_class'],
                  n_complete=len(full),n_partial=len(partial),n_predicted=len(ops),model_status=p.get('status'),
                  output_valid=valid,unmatched_prediction_count=None,strict_primary_eligible=clean)
        for level in ('exact','hand_verb','verb'):
            matches=assign(full,ops,level)
            used_pred={j for i,j in matches}
            # Separate partial-reference shielding of additional predicted events. This does
            # NOT prove partial visibility; report as sensitivity only.
            extra=[(j,x) for j,x in enumerate(ops) if j not in used_pred]
            partial_matches=assign(partial,[x for j,x in extra],level)
            shielded={extra[j][0] for _,j in partial_matches}
            tp=len(matches);fn=len(full)-tp
            raw_fp=len(ops)-tp;shield_fp=len(ops)-tp-len(shielded)
            cnt=f1_counts(tp,raw_fp,fn)
            item[level]=dict(**cnt,partial_shielded=len(shielded),fp_with_partial_shield=shield_fp)
            if annotated:
                stats[level].update(tp=tp,fp=raw_fp,fn=fn,partially_matched=len(shielded))
                if clean:clean_stats[level].update(tp=tp,fp=raw_fp,fn=fn)
            if level=='hand_verb':
                # Details for object family conditional on a correct hand+verb assignment.
                obj_metrics=collections.Counter()
                for i,j in matches:
                    for k in ('manipulated','affected'):
                        ga,pb=normalize(full[i].get(k)),normalize(ops[j].get(k))
                        if ga==pb:obj_metrics[k+'_exact']+=1
                        elif ga and pb and object_family(ga)==object_family(pb):obj_metrics[k+'_parent_only']+=1
                        else:obj_metrics[k+'_different_or_missing']+=1
                item['object_conditioned_on_hand_verb']=dict(obj_metrics)
        if annotated and valid:
            matched=assign(full,ops,'verb')
            used={j for i,j in matched}
            for j,o in enumerate(ops):
                if j not in used:
                    reviews.append(dict(case_id=cid,condition=condition,review_kind='unmatched_atomic_prediction',record_index=j,content=json.dumps(o,sort_keys=True),visual_support='unreviewed',notes=''))
        if valid:
            if condition=='B0':
                for k,v in enumerate(parsed['observations']):reviews.append(dict(case_id=cid,condition=condition,review_kind='observation',record_index=k,content=json.dumps(v),visual_support='unreviewed',notes=''))
            if condition=='C0':
                for k,v in enumerate(parsed['relations']):reviews.append(dict(case_id=cid,condition=condition,review_kind='graph_relation',record_index=k,content=json.dumps(v),visual_support='unreviewed',notes=''))
            for k,v in enumerate(parsed['other_visible_actions']):reviews.append(dict(case_id=cid,condition=condition,review_kind='other_visible_activity',record_index=k,content=json.dumps(v),visual_support='unreviewed',notes=''))
        per_case.append(item)
    completed=len(pred)
    section={k:f1_counts(v['tp'],v['fp'],v['fn']) for k,v in stats.items()}
    primary={k:f1_counts(v['tp'],v['fp'],v['fn']) for k,v in clean_stats.items()}
    missing=sorted(set(ref)-set(pred))
    output=dict(condition=condition,reference='original_FineBio_unadjudicated',cases_expected=len(ref),cases_present=completed,missing_case_ids=missing,
       n_clean_positive_cases=sum(x['strict_primary_eligible'] for x in per_case),
       n_partial_reference_cases=sum(x['n_partial']>0 for x in per_case),
       n_diagnostic_annotation_empty=sum(x['reference_class']=='annotation_empty_diagnostic' for x in per_case),
       output_valid=sum(x['output_valid'] for x in per_case),
       n_missing_outputs=sum(x['model_status']=='missing_output' for x in per_case),
       output_truncated=sum(x['model_status']=='truncated' for x in per_case),
       official_strict_complete_positive=primary,
       missing_outputs_count_as_empty_predictions=True,
       official_all_annotated_positive_with_partials_excluded_from_recall=section,
       diagnostic_note='All scores measure agreement with source annotations, not verified complete visual truth. Unmatched predictions are NOT automatically hallucinations. No score for annotation-empty diagnostic cases.',
       condition_median_wall_seconds=statistics.median(x['wall_seconds'] for x in predictions if isinstance(x.get('wall_seconds'),(int,float))) if any(isinstance(x.get('wall_seconds'),(int,float)) for x in predictions) else None,
       condition_total_generation_tokens=sum(x.get('generated_tokens') or 0 for x in predictions),
       per_case=per_case)
    return output,reviews

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',required=True)
    ap.add_argument('--reference',required=True,help='PRIVATE official_reference_45.jsonl; CPU evaluator only')
    ap.add_argument('--output',required=True,help='JSON summary path')
    ap.add_argument('--review-queue',help='CSV human-review queue to prevent unannotated events from being called false positives')
    a=ap.parse_args()
    refs=list(read_jsonl(a.reference));pred=list(read_jsonl(a.predictions))
    if not pred:raise ValueError('Predictions empty')
    report,reviews=evaluate(pred,refs)
    write_json(a.output,report)
    if a.review_queue:
        with open(a.review_queue,'w',newline='',encoding='utf8') as f:
            fields=['case_id','condition','review_kind','record_index','content','visual_support','notes']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(reviews)
    print(json.dumps({k:v for k,v in report.items() if k!='per_case'},indent=2))
if __name__=='__main__':main()