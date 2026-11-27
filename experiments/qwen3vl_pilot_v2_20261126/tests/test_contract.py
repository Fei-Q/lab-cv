import json,sys,tempfile,subprocess,zipfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from pilot_common import validate_model_json,parse_generated,build_prompt,read_jsonl
from score import evaluate,assign
from stage_inputs import run as stage_run,check_package

class OutputContractTests(unittest.TestCase):
    def setUp(self):
        self.op={'verb':'take','hand':'right','manipulated':'pipette','affected':None}
    def test_all_formats_accept_empty(self):
        examples={
            'A0':{'operations':[],'other_visible_actions':[]},
            'B0':{'observations':[],'operations':[],'other_visible_actions':[]},
            'C0':{'entities':[],'relations':[],'operations':[],'other_visible_actions':[]}}
        for condition,obj in examples.items():
            self.assertEqual(validate_model_json(obj,condition),[])
            self.assertTrue(parse_generated(json.dumps(obj),condition)['strict_json'])
    def test_graph_id_integrity(self):
        x={'entities':[{'id':'right_hand','type':'hand','description':'right hand'}],
           'relations':[{'source':'right_hand','relation':'holds','target':'missing_pipette','start_s':0.,'end_s':2.,'certainty':'visible'}],
           'operations':[self.op],'other_visible_actions':[]}
        self.assertTrue(any('target' in z for z in validate_model_json(x,'C0')))
    def test_format_independent_semantics(self):
        a={'operations':[self.op],'other_visible_actions':[]}
        b={'observations':[],'operations':[self.op],'other_visible_actions':[]}
        c={'entities':[],'relations':[],'operations':[self.op],'other_visible_actions':[]}
        self.assertTrue(all(not validate_model_json(x,k) for k,x in zip(('A0','B0','C0'),(a,b,c))))
    def test_invalid_hand_and_extra_field(self):
        x={'operations':[dict(self.op,hand='both')],'other_visible_actions':[]}
        self.assertTrue(validate_model_json(x,'A0'))
        y={'operations':[dict(self.op,certainty='visible')],'other_visible_actions':[]}
        self.assertTrue(validate_model_json(y,'A0'))
    def test_json_wrappers_not_silently_strict(self):
        a={'operations':[],'other_visible_actions':[]}
        r=parse_generated('```json\n'+json.dumps(a)+'\n```','A0')
        self.assertFalse(r['strict_json']);self.assertFalse(r['schema_errors'])
    def test_prompts_distinct_and_no_val_labels(self):
        ps=[build_prompt(ROOT,k) for k in ('A0','B0','C0')]
        self.assertEqual(len(set(ps)),3)
        for p in ps:self.assertNotIn('P05_01_',p)

class MatchingTests(unittest.TestCase):
    def test_one_to_one_preserves_duplicate_error(self):
        x={'verb':'take','hand':'left','manipulated':'tube','affected':None}
        self.assertEqual(len(assign([x],[x,x],'exact')),1)
    def test_hierarchical_diagnostics_separate_exact(self):
        x={'verb':'take','hand':'left','manipulated':'yellow_pipette','affected':None}
        y=dict(x,manipulated='pipette')
        self.assertEqual(len(assign([x],[y],'hand_verb')),1)
        self.assertEqual(len(assign([x],[y],'exact')),0)
    def test_ambiguous_reference_not_scored_as_negative(self):
        refs=[{'case_id':'VC_X','video_id':'P05_01_01','reference_class':'annotation_empty_diagnostic','events':[]}]
        preds=[{'case_id':'VC_X','condition':'A0','status':'ok','parsed':{'operations':[{'verb':'take','hand':'left','manipulated':'tube','affected':None}],'other_visible_actions':[]}}]
        report,q=evaluate(preds,refs)
        self.assertEqual(report['n_diagnostic_annotation_empty'],1)
        self.assertEqual(report['official_all_annotated_positive_with_partials_excluded_from_recall']['exact']['fp'],0)
    def test_missing_output_counts_as_failed_case(self):
        refs=[{'case_id':'VC_A','video_id':'P05_01_01','reference_class':'annotated_positive',
               'events':[{'verb':'take','hand':'left','manipulated':'tube','affected':None,'partial':False}]},
              {'case_id':'VC_B','video_id':'P05_01_02','reference_class':'annotated_positive',
               'events':[{'verb':'put','hand':'right','manipulated':'pipette','affected':None,'partial':False}]}]
        pred=[{'case_id':'VC_A','condition':'A0','status':'ok',
               'parsed':{'operations':[{'verb':'take','hand':'left','manipulated':'tube','affected':None}],
                         'other_visible_actions':[]}}]
        report,_=evaluate(pred,refs)
        self.assertEqual(report['cases_expected'],2)
        self.assertEqual(report['cases_present'],1)
        self.assertEqual(report['n_missing_outputs'],1)
        self.assertEqual(report['official_strict_complete_positive']['exact']['fn'],1)
        self.assertAlmostEqual(report['official_strict_complete_positive']['exact']['f1'],2/3)

    def test_partial_reference_not_in_recall(self):
        refs=[{'case_id':'VC_X','video_id':'P05_01_01','reference_class':'annotated_positive','events':[{'verb':'take','hand':'left','manipulated':'tube','affected':None,'partial':True}]}]
        preds=[{'case_id':'VC_X','condition':'A0','status':'ok','parsed':{'operations':[],'other_visible_actions':[]}}]
        report,q=evaluate(preds,refs)
        self.assertEqual(report['official_all_annotated_positive_with_partials_excluded_from_recall']['exact']['fn'],0)

class StageTests(unittest.TestCase):
    def test_stager_never_copies_private_reference(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);src=td/'review.zip';mov=td/'temp.mp4'
            p=subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=c=black:s=640x448:r=8:d=3','-frames:v','24','-an','-c:v','libx264','-preset','ultrafast','-y',str(mov)],capture_output=True,text=True)
            if p.returncode:raise RuntimeError(p.stderr)
            rel='selected_clips/TEST_001__P05_01_01__1.0s.mp4'
            with zipfile.ZipFile(src,'w') as z:
                z.write(mov,rel)
                z.writestr('manifests/secret_eval_labels.jsonl','{"verbs":["take"]}\n')
            man=td/'case_manifest.jsonl'
            man.write_text(json.dumps({'case_id':'TEST_001','source_split':'valid','video_id':'P05_01_01','participant':'P05','protocol':'01','start_s':1.0,'end_s':4.0,'clip_file':rel,'fps':8,'expected_frames':24,'expected_height':448})+'\n')
            from argparse import Namespace
            output=td/'staged'
            stage_run(Namespace(source=src,manifest=man,output=output,archive=str(td/'gcp_inputs.tar.gz'),require_45=False))
            self.assertEqual(check_package(output)['frames'],24)
            self.assertFalse(any('secret' in p.name or 'label' in p.name for p in output.rglob('*')))
            self.assertTrue((td/'gcp_inputs.tar.gz').exists())

if __name__=='__main__':unittest.main()