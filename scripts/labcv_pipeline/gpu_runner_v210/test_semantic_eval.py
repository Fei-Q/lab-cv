import hashlib,json,tempfile,unittest,os,zipfile
from pathlib import Path
from labcv_semantic_eval import recover,eq,match,tiou,report,WEIGHTS,VERSION,vocabulary
from labcv_training_control import Plateau,composite_score
from labcv_overlay import make_overlay

ACTION={'hand':'right_hand','verb':'press','manipulated_object':'yellow_pipette','affected_object':'none'}
class SemanticTests(unittest.TestCase):
    def test_recover_wrong_wrapper_and_truncation(self):
        p,_,_,_=recover(json.dumps([ACTION]),['actions']);self.assertEqual(p['actions'],[ACTION])
        p,_,_,_=recover('{"actions":['+json.dumps(ACTION)+',{"hand":', ['actions']);self.assertEqual(p['actions'],[ACTION])
    def test_recover_explicit_aliases(self):
        p,_,_,_=recover('{"right_hand":"press","manipulated_object":"yellow_pipette","affected_object_absence":"none"}',['actions']);self.assertTrue(eq(p['actions'][0],ACTION,tuple(ACTION)))
        p,_,_,_=recover('[{"id":"step_1"},{"id":"spindown"}]',['steps'],{'spindown'});self.assertEqual(p['steps'][0]['label'],'spindown');self.assertEqual(len(p['steps']),1)
    def test_no_guessing_missing_role_or_time(self):
        p,_,_,_=recover('{"actions":[{"verb":"press"}]}',['actions']);self.assertTrue(eq(p['actions'][0],ACTION,('verb',)));self.assertFalse(eq(p['actions'][0],ACTION,tuple(ACTION)))
        self.assertEqual(tiou(p['actions'][0],dict(start_s=1,end_s=2)),0)
        p,_,u,_=recover('[0,1,2,3]',['intervals']);self.assertEqual(p['intervals'],[]);self.assertEqual(u['intervals'],4)
    def test_invalid_and_duplicates(self):
        p,_,u,_=recover(json.dumps([ACTION,ACTION,{}]),['actions']);self.assertEqual(u['actions'],1);self.assertEqual(len(p['actions']),2);self.assertEqual(match(p['actions'],[ACTION],lambda a,b:eq(a,b,tuple(ACTION)))[0],1)
        self.assertEqual(tiou({'start_s':False,'end_s':2},{'start_s':0,'end_s':2}),0)
        self.assertTrue(eq(ACTION,dict(ACTION,manipulated_object='blue_pipette'),tuple(ACTION),True));self.assertFalse(eq(ACTION,dict(ACTION,manipulated_object='blue_pipette'),tuple(ACTION)))
    def test_composite_patience_ignores_strict_zero(self):
        p=Plateau(5,metric=VERSION)
        for ep in range(1,9):self.assertFalse(p.update(ep,54*ep,ep/20,f'ckpt{ep}'))
        self.assertEqual(p.best['epoch'],8);self.assertEqual(p.state()['metric'],VERSION)
        self.assertEqual(Plateau(5,history=p.history,metric=VERSION).state(),p.state())
        self.assertEqual(composite_score({'composite_score':.3,'version':VERSION,'weights':WEIGHTS}),.3)
    def test_real_baselines_and_coverage(self):
        root=Path('/mnt/data');archive=root/'valid74_inspection.zip';vocab=root/'finebio_vocabulary_v1.json'
        if not all(p.exists() for p in [archive,vocab,root/'B1_responses.jsonl',root/'B2_responses.jsonl']):self.skipTest('Archived pilot data unavailable')
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(archive) as z:z.extractall(td)
            d=Path(td)/'valid74';scores=[]
            for b in ('B1','B2'):
                strict=json.loads((root/f'{b}_metrics.json').read_text());r=report(d,root/f'{b}_responses.jsonl',strict,vocabulary(vocab));scores.append(composite_score(r));self.assertEqual(r['n_examples'],74);self.assertEqual(r['compliance_n_examples'],64);self.assertEqual(r['strict_valid'],strict['valid']);self.assertEqual(len(r['rows']),74);self.assertTrue(all(x['metrics']=={} for x in r['rows'] if x['family']=='D'));self.assertEqual(r['metrics']['E/actions/complete@0.5']['ref'],336);self.assertGreater(r['metrics']['F/steps/label']['ref'],0)
                json.dumps(r,allow_nan=False)
            self.assertGreater(scores[1],scores[0]);self.assertGreater(scores[0],0)
    @unittest.skipUnless(os.getenv('LABCV_PINNED_QWEN'),'Pinned source unavailable')
    def test_full_overlay_copies_evaluator(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'source';src.mkdir()
            for n in ('train.py','data.py','infer.py','modeling.py'):shutil.copyfile(Path(os.environ['LABCV_PINNED_QWEN'])/n,src/n)
            dst=make_overlay(src,Path(td)/'dest');self.assertTrue((dst/'labcv_semantic_eval.py').exists());self.assertIn('labcv_semantic_eval.py',(dst/'train.py').read_text())
if __name__=='__main__':unittest.main()
