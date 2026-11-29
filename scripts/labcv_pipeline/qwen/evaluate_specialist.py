#!/usr/bin/env python3
"""Window-level specialist coverage/recovery and verified candidate correction.
No new model inference. The B0 baseline is the exact filtered prompt evidence,
not native ActionFormer mAP. Reference agreement is not proof of visual truth.
"""
import argparse
import collections
import json
from pathlib import Path
from jsonschema import ValidationError

from build import sha
from data import index, read_rows, require
from evaluate import ROLE, b0_project, equal_fields, match, parse, tiou, validate_output
from release_dataset import verified_candidate

SHARED = ROLE[1:]


def rate(n, d):
    return {'numerator': n, 'denominator': d, 'rate': n / d if d else None}


def coverage_row(ref, baseline, prediction=None, threshold=.5):
    """One-to-one matching on the handless shared projection, clipped window intervals.
    Reference indices, not candidate IDs, define coverage. Ambiguous edges are
    reported because assignment may change which occurrence receives credit.
    """
    def assigned(rows):
        compatible = equal_fields(SHARED)
        pairs = match(rows, ref, compatible, tiou, threshold)
        edges = [(i, j) for i, a in enumerate(rows) for j, b in enumerate(ref)
                 if compatible(a, b) and tiou(a, b) >= threshold]
        pc = collections.Counter(i for i, _ in edges)
        rc = collections.Counter(j for _, j in edges)
        ambiguous = {j for i, j in edges if pc[i] > 1 or rc[j] > 1}
        return {j for _, j, _ in pairs}, ambiguous
    b, ba = assigned(baseline)
    all_ids = set(range(len(ref)))
    missing = all_ids - b
    result = {'reference_events': len(ref), 'baseline_candidates': len(baseline),
              'baseline_matched': len(b), 'baseline_missed': len(missing),
              'baseline_unmatched_candidates': len(baseline)-len(b),
              'baseline_ambiguous_reference_events': len(ba),
              'baseline_missed_ref_ids': [ref[j]['id'] for j in sorted(missing)]}
    if prediction is not None:
        p, pa = assigned(prediction)
        stable = all_ids - ba - pa
        result.update(model_events=len(prediction), model_matched=len(p),
                      recovered=len(p & missing), retained=len(p & b),
                      lost=len(b-p), model_unmatched_events=len(prediction)-len(p),
                      model_ambiguous_reference_events=len(pa),
                      stable_missed=len(missing & stable),
                      stable_recovered=len(p & missing & stable),
                      recovered_ref_ids=[ref[j]['id'] for j in sorted(p & missing)],
                      lost_ref_ids=[ref[j]['id'] for j in sorted(b-p)])
    return result


def candidate_row(e, r, prediction, threshold=.5):
    """Only adjudicated D targets qualify. Exact queried-candidate response and
    linked correction are required; classification alone cannot earn correction credit.
    """
    if e['supervision']['status'] != 'human_verified':
        return {'eligible': False, 'reason': 'not_human_verified'}
    ref = e['target']
    verified_candidate(e, r, ref)
    gt = ref['verification'][0]
    result = {'eligible': True, 'candidate_ref': gt['candidate_ref'],
              'reference_assessment': gt['assessment'], 'predicted_assessment': 'missing_or_invalid',
              'response_contract_valid': False, 'assessment_correct': False,
              'correction_correct': False, 'decision_and_content_correct': False}
    if prediction is None:
        return result
    try:
        verified_candidate(e, r, prediction)
        q = prediction['verification'][0]
        require(not any(k in q for k in ('corrected_step_ref', 'corrected_object_ref')), 'D correction must be an action')
    except (ValueError, KeyError, IndexError, TypeError):
        return result
    result.update(response_contract_valid=True, predicted_assessment=q['assessment'],
                  assessment_correct=q['assessment']==gt['assessment'])
    if gt['assessment']=='revise' and q['assessment']=='revise':
        a, b = prediction['actions'][0], ref['actions'][0]
        fields = tuple(k for k in ROLE if b.get(k) not in (None, 'unknown'))
        result.update(correction_fields=list(fields), correction_tiou=tiou(a,b),
                      correction_correct=bool(fields) and equal_fields(fields)(a,b) and tiou(a,b)>=threshold)
    result['decision_and_content_correct'] = result['assessment_correct'] and (gt['assessment']!='revise' or result['correction_correct'])
    return result


def summarize_coverage(rows, has_predictions):
    def total(k): return sum(r.get(k,0) for r in rows)
    result = {'n_windows':len(rows), 'baseline_reference_coverage':rate(total('baseline_matched'),total('reference_events')),
              'baseline_missed':total('baseline_missed'), 'baseline_candidates':total('baseline_candidates'),
              'baseline_unmatched_candidates':total('baseline_unmatched_candidates'),
              'baseline_ambiguous_reference_events':total('baseline_ambiguous_reference_events')}
    if has_predictions:
        result.update(recovery=rate(total('recovered'),total('baseline_missed')),
                      retention=rate(total('retained'),total('baseline_matched')),
                      loss=rate(total('lost'),total('baseline_matched')),
                      stable_recovery=rate(total('stable_recovered'),total('stable_missed')),
                      model_reference_coverage=rate(total('model_matched'),total('reference_events')),
                      model_unmatched_events=total('model_unmatched_events'),
                      model_ambiguous_reference_events=total('model_ambiguous_reference_events'))
    return result


def summarize_candidates(rows):
    eligible=[r for r in rows if r['eligible']]
    def subset(*labels): return [r for r in eligible if r['reference_assessment'] in labels]
    def correct(rows): return rate(sum(r['decision_and_content_correct'] for r in rows),len(rows))
    return {'n_reviewed':len(eligible), 'n_excluded':len(rows)-len(eligible),
            'retained_correct':correct(subset('retain')), 'revised_correct':correct(subset('revise')),
            'rejected_correct':correct(subset('reject')), 'corrected_or_rejected_wrong':correct(subset('revise','reject')),
            'unresolved_correct':correct(subset('unresolved')), 'decision_and_content':correct(eligible),
            'incorrect_decision_on_retain':rate(sum(not r['decision_and_content_correct'] for r in subset('retain')),len(subset('retain'))),
            'erroneous_revise_or_reject_on_retain':rate(sum(r['predicted_assessment'] in ('revise','reject') for r in subset('retain')),len(subset('retain'))),
            'invalid_or_missing':sum(not r['response_contract_valid'] for r in eligible)}


def run(dataset, predictions=None, split='valid', inspection=False, threshold=.5):
    require(0 < threshold <= 1, 'invalid tIoU threshold')
    require(split in ('train','valid'), 'development splits only')
    dataset=Path(dataset)
    es=[e for e in read_rows(dataset/'examples.jsonl') if e['split']==split]
    require(bool(es),'empty split');index(es,'example_id')
    if not inspection:
        from release_dataset import load_release
        load_release(dataset,split,[e['example_id'] for e in es])
    rs=index(read_rows(dataset/'evidence_records.jsonl'),'record_id')
    ps=index(read_rows(predictions),'example_id') if predictions is not None else {}
    require(set(ps)<={e['example_id'] for e in es},'prediction outside selected split')
    recovery=[];correction=[];excluded=collections.Counter()
    for e in es:
        if e['family'] not in ('D','E'): continue
        r=rs[e['record_id']];require(r['split']==split,'wrong record split')
        validate_output(e['target'],e,r)
        pred=None
        if predictions is not None:
            try:
                out=parse(ps[e['example_id']]['raw_response']);validate_output(out,e,r);pred=out
            except (ValueError, KeyError, TypeError, IndexError, OverflowError, ValidationError): pass
        common={'example_id':e['example_id'],'video_id':r['video_id'],'reference_status':e['supervision']['status'],
                'prediction_valid':pred is not None if predictions is not None else None}
        if e['family']=='E':
            base=b0_project(e,r)
            if 'actions' not in base:
                excluded['E_missing_baseline']+=1;continue
            model=(pred or {}).get('actions',[]) if predictions is not None else None
            recovery.append(dict(common,**coverage_row(e['target']['actions'],base['actions'],model,threshold)))
        elif predictions is not None:
            correction.append(dict(common,**candidate_row(e,r,pred,threshold)))
    scopes={'all':recovery}
    for status in sorted({r['reference_status'] for r in recovery}):
        scopes[status]=[r for r in recovery if r['reference_status']==status]
    return {'split':split,'scope':'inspection' if inspection else 'released','tiou':threshold,
            'dataset_hashes':{n:sha(dataset/n) for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')},
            'predictions_sha256':sha(predictions) if predictions is not None else None,
            'coverage_by_reference_status':{k:summarize_coverage(v,predictions is not None) for k,v in scopes.items()},
            'candidate_correction':summarize_candidates(correction) if predictions is not None else None,
            'excluded':dict(excluded),'recovery_rows':recovery,'candidate_rows':correction,
            'limitations':['Handless shared projection, not full atomic operation recognition.',
                           'Reference recovery is assignment-dependent annotation/review agreement, not proof of visual completeness.',
                           'Unmatched outputs are not hallucinations. Incorrect decisions on retain include missing/invalid responses; not all are introduced false events.',
                           'Window-level counts can repeat physical events across overlapping windows. No recording-level claim.',
                           'Only human-verified D targets enter correction denominators. No synthetic correctness labels.']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--predictions',type=Path);p.add_argument('--split',choices=['train','valid'],default='valid');p.add_argument('--inspection',action='store_true');p.add_argument('--tiou',type=float,default=.5);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists(),'refuse overwrite');report=run(a.dataset,a.predictions,a.split,a.inspection,a.tiou);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'coverage':report['coverage_by_reference_status'],'candidate_correction':report['candidate_correction'],'excluded':report['excluded']},indent=2))
