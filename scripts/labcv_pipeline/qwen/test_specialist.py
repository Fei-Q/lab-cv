"""Regression tests. All reviewed-candidate examples below are synthetic fixtures."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from evaluate_specialist import coverage_row, candidate_row, summarize_candidates, summarize_coverage, run
from data import read_rows


def event(id,start,end,verb='take',hand='right_hand'):
    return dict(id=id,start_s=start,end_s=end,verb=verb,hand=hand,manipulated_object='blue_pipette',affected_object='none',start_truncated=False,end_truncated=False)


def verification_fixture(assessment):
    q={'candidate_ref':'af_001','assessment':assessment}
    ref={'verification':[q],'actions':[]}
    if assessment=='revise':
        q['corrected_action_ref']='a1';ref['actions']=[event('a1',1,2)]
    e={'family':'D','question':'Assess ActionFormer candidate af_001.', 'supervision':{'status':'human_verified'}, 'target':ref}
    r={'evidence':{'actionformer':{'records':[{'id':'af_001'}]}}}
    return e,r


class SpecialistTests(unittest.TestCase):
    def test_recovered_lost_retained(self):
        g=[event('r1',0,1),event('r2',2,3),event('r3',4,5)]
        b=[event('b1',0,1),event('b2',2,3),event('b3',6,7)]
        for x in b: del x['hand']
        p=[event('p1',0,1,hand='left_hand'),event('p3',4,5)]
        r=coverage_row(g,b,p);self.assertEqual((r['recovered'],r['retained'],r['lost']),(1,1,1));self.assertEqual(r['baseline_unmatched_candidates'],1);self.assertEqual(r['recovered_ref_ids'],['r3']);self.assertEqual(r['stable_recovered'],1)
    def test_ambiguous_same_time_two_hands(self):
        g=[event('r1',0,1),event('r2',0,1,hand='left_hand')]
        b=[event('b1',0,1)];p=[event('p1',0,1),event('p2',0,1,hand='left_hand')]
        r=coverage_row(g,b,p);self.assertEqual(r['baseline_matched'],1);self.assertEqual(r['recovered'],1);self.assertEqual(r['baseline_ambiguous_reference_events'],2);self.assertEqual(r['stable_missed'],0)
    def test_baseline_only_and_zero_denominator(self):
        r=coverage_row([],[]);self.assertNotIn('recovered',r);self.assertIsNone(summarize_coverage([r],False)['baseline_reference_coverage']['rate']);self.assertNotIn('recovery',summarize_coverage([r],False))
    def test_wrong_revision_content(self):
        e,r=verification_fixture('revise');pred=json.loads(json.dumps(e['target']));pred['actions'][0]['verb']='put';q=candidate_row(e,r,pred);self.assertTrue(q['assessment_correct']);self.assertFalse(q['decision_and_content_correct']);self.assertFalse(q['correction_correct']);self.assertTrue(candidate_row(e,r,e['target'])['decision_and_content_correct'])
    def test_bad_candidate_contract(self):
        e,r=verification_fixture('retain');wrong={'verification':[{'candidate_ref':'other','assessment':'retain'}],'actions':[]};self.assertFalse(candidate_row(e,r,wrong)['response_contract_valid']);self.assertFalse(candidate_row(e,r,None)['decision_and_content_correct']);bad=json.loads(json.dumps(e['target']));bad['actions']=[event('a1',0,1)];self.assertFalse(candidate_row(e,r,bad)['response_contract_valid'])
    def test_excludes_unreviewed_and_reports_wrong_decision(self):
        e,r=verification_fixture('retain');pred={'verification':[{'candidate_ref':'af_001','assessment':'reject'}],'actions':[]};a=candidate_row(e,r,pred);e['supervision']['status']='review_required';b=candidate_row(e,r,pred);z=summarize_candidates([a,b]);self.assertEqual(z['n_reviewed'],1);self.assertEqual(z['n_excluded'],1);self.assertEqual(z['erroneous_revise_or_reject_on_retain']['rate'],1)
    def test_reject_and_unresolved_separate(self):
        rows=[]
        for label in ('reject','unresolved'):
            e,r=verification_fixture(label);rows.append(candidate_row(e,r,e['target']))
        z=summarize_candidates(rows);self.assertEqual(z['corrected_or_rejected_wrong']['denominator'],1);self.assertEqual(z['unresolved_correct']['rate'],1)
    @unittest.skipUnless(os.environ.get('LABCV_VALID_FULL_DRAFT'),'optional real draft integration fixture')
    def test_actual_draft_oracle_and_missing(self):
        d=Path(os.environ['LABCV_VALID_FULL_DRAFT']);es=read_rows(d/'examples.jsonl');base=run(d,inspection=True);self.assertEqual(base['coverage_by_reference_status']['all']['n_windows'],24);self.assertIsNone(base['candidate_correction'])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'oracle.jsonl';p.write_text(''.join(json.dumps({'example_id':e['example_id'],'raw_response':json.dumps(e['target'])})+'\n' for e in es));z=run(d,p,inspection=True);a=z['coverage_by_reference_status']['all'];self.assertEqual(a['recovery']['rate'],1);self.assertEqual(a['retention']['rate'],1);self.assertEqual(z['candidate_correction']['n_reviewed'],0);self.assertEqual(z['candidate_correction']['n_excluded'],10)
            p.write_text('');z=run(d,p,inspection=True);a=z['coverage_by_reference_status']['all'];self.assertEqual(a['recovery']['rate'],0);self.assertEqual(a['loss']['rate'],1)
        with self.assertRaises(ValueError):run(d,inspection=False)


if __name__=='__main__': unittest.main(verbosity=2)
