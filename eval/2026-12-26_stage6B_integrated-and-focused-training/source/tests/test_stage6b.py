import unittest,tempfile,sys
from pathlib import Path
from common import *
from focus import *
from overnight import stage_defs,train_complete,complete_eval
from compare import focused_eval,focus_summary

class Stage6B(unittest.TestCase):
    def sample(self,view,i):
        return dict(id=f'{view}-{i}',view=view,protocol=str(i%7),duration=12.,label_status='weak_annotation_unverified',target=[[[0,1],'Pick up pipette'],[[2,3],'Insert pipette tip into tube'],[[4,5],'Put down pipette']])
    def test_quota(self):
        data=[self.sample(v,i) for v in VIEWS for i in range(130)]
        a=allocate(data,train_quota(),43)
        self.assertEqual(len(a),400)
        for v in VIEWS:
            self.assertEqual(Counter(q['task'] for i,q in a.items() if i.startswith(v+'-')),Counter(train_quota()[v]))
        self.assertEqual(a,allocate(data,train_quota(),43))
    def test_visibility_and_overlap(self):
        x=self.sample('T1',0);x['target']=[[[0,2],'Press pipette plunger'],[[0,2],'Open tube'],[[3,4],'Pick up pipette'],[[5,6],'Pick up pipette']]
        c=candidates(x)
        self.assertTrue(all(q['event_index']!=0 for y in c.values() for q in y))
        self.assertTrue(all(q['event_index']!=1 for t,y in c.items() if t!='temporal' for q in y))
        self.assertTrue(all(q['event_index'] not in [2,3] for q in c['temporal']))
    def test_answer(self):
        x=self.sample('T1',1);q=candidates(x)['temporal'][0];x=focused_case(x,q)
        self.assertEqual(validate_answer('[0,1]',x),([0,1],True));self.assertEqual(validate_answer('[1,0]',x),(None,False))
        self.assertEqual(validate_answer('[0,true]',x),(None,False))
        q=candidates(self.sample('T1',1))['object'][0];x=focused_case(self.sample('T1',1),q)
        self.assertEqual(validate_answer('"pipette"',x),('pipette',True));self.assertEqual(validate_answer('pipette',x),(None,False))
    def test_metrics(self):
        x=self.sample('T1',1);x=focused_case(x,candidates(x)['temporal'][0])
        y=dict(pred=x['focus']['answer'],strict_valid=True,seconds=1,output_tokens=4)
        self.assertEqual(focus_summary([focused_eval(x,y)])['temporal_mean_iou'],1)
        y.update(pred=None,strict_valid=False)
        self.assertEqual(focus_summary([focused_eval(x,y)])['temporal_iou_ge_05'],0)
    def test_queue_paths(self):
        s=stage_defs(Path('/a'),Path('/b'),False)
        self.assertEqual(sum(x['total'] for x in s if x['kind']=='eval'),780)
        self.assertEqual(sum(x['total'] for x in s if x['kind']=='train' and x.get('branch')),200)
        s=stage_defs(Path('/a'),Path('/b'),True);self.assertEqual(sum(x['total'] for x in s if x['kind']=='eval'),900)
    def test_eval_complete(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'eval.jsonl';r=d/'ref.jsonl';write_rows(r,[dict(id='a'),dict(id='b')])
            write_rows(p,[dict(id='a',fingerprint='x')]);self.assertFalse(complete_eval(p,r))
            write_rows(p,[dict(id='a',fingerprint='x'),dict(id='b',fingerprint='x')]);self.assertTrue(complete_eval(p,r))
            write_rows(p,[dict(id='a',fingerprint='x'),dict(id='a',fingerprint='x')]);self.assertFalse(complete_eval(p,r))
if __name__=='__main__':unittest.main()
