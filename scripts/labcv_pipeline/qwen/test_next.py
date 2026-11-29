import json, os, tempfile, unittest
from pathlib import Path
from data import Dataset, assistant_labels, require, read_rows
from evaluate import match, tiou, biou, evaluate, parse, validate_output, score, step_accuracy
HERE=Path(__file__).resolve().parent
PILOT=Path(os.environ.get('LABCV_PILOT',HERE.parent/'labcv_dataset_v3_pilot/pilot_final'))
SOURCE=Path(os.environ.get('LABCV_SOURCE',HERE.parent))
class Tests(unittest.TestCase):
    def test_label_mask(self):
        import torch
        p=torch.tensor([[1,2,3,4]])
        x,y=assistant_labels(p,[6,7],8)
        self.assertEqual(x.tolist(),[[1,2,3,4,6,7,8]]);self.assertEqual(y.tolist(),[[-100]*4+[6,7,8]])
        with self.assertRaises(ValueError):assistant_labels(p,[8],8)
    def test_match_cardinality(self):
        pairs=match([0,1],[0,1],lambda a,b:(a,b)!=(1,1),lambda a,b:1 if (a,b)==(0,0) else .5,.5)
        self.assertEqual({(i,j) for i,j,_ in pairs},{(0,1),(1,0)})
    def test_iou(self):
        self.assertAlmostEqual(tiou({'start_s':1,'end_s':3},{'start_s':2,'end_s':4}),1/3)
        self.assertAlmostEqual(biou([0,0,10,10],[5,0,15,10]),1/3)
    def test_strict_parse(self):
        for raw in ['{"a":1,"a":2}','{"a":NaN}','```json\n{}\n```']:
            with self.assertRaises(ValueError):parse(raw)
    def test_annotation_accuracy(self):
        p=[{'label':'A','start_s':0,'end_s':1},{'label':'B','start_s':.5,'end_s':1}];g=[{'label':'A','start_s':0,'end_s':1}]
        self.assertEqual(step_accuracy(p,g)['correct_annotated_seconds'],.5)
    def test_gate(self):
        with self.assertRaisesRegex(ValueError,'not released'):
            Dataset(PILOT,SOURCE/'finebio_vocabulary_v1.json',SOURCE,SOURCE,'train',ids=['P02_01_02_A_image'])
    def test_oracle_and_bad_predictions(self):
        es=read_rows(PILOT/'examples.jsonl')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'pred.jsonl';p.write_text('\n'.join(json.dumps({'example_id':e['example_id'],'raw_response':json.dumps(e['target'])}) for e in es))
            r=evaluate(PILOT,p,split='train');self.assertEqual(r['valid'],len(es));self.assertTrue(all(v['f1']==1 for v in r['all']['metrics'].values() if v['f1'] is not None))
            self.assertEqual(r['all']['diagnostics']['verification']['confusion'],[])
            p.write_text('');r=evaluate(PILOT,p,split='train');self.assertEqual(r['valid'],0);self.assertEqual(r['all']['metrics']['action/complete@0.5']['recall'],0)
    def test_b0_capabilities(self):
        r=evaluate(PILOT,mode='b0',split='train');self.assertNotIn('action/complete@0.5',r['all']['metrics']);self.assertIn('action/verb_manipulated_affected@0.5',r['all']['metrics'])
    def test_real_media(self):
        ds=Dataset(PILOT,SOURCE/'finebio_vocabulary_v1.json',SOURCE,SOURCE,ids=['P02_01_02_A_image','P02_01_02_B_focused','P02_01_02_E_joint'])
        for i,frames in enumerate([1,31,64]):
            x=ds[i];m=x['media'];self.assertEqual(m['frame_count'],frames)
            if i:self.assertEqual(x['pixels'].shape,(frames+frames%2,576,768,3));self.assertEqual(len(m['source_pts']),frames);self.assertIn('Verified decoded frame timestamps',x['prompt']['user_text'])
            else:self.assertEqual(x['pixels'].shape,(960,1280,3))
            # Ensure renderer ignores target contents, not just that targets happen to differ.
            from render_examples import render
            e=ds.examples[x['example_id']];record=ds.records[e['record_id']];old=render(record,e,ds.vocab);alter=dict(e,target={'untrusted':'MARKER_TARGET_ONLY'});self.assertEqual(old,render(record,alter,ds.vocab))
if __name__=='__main__':unittest.main(verbosity=2)
