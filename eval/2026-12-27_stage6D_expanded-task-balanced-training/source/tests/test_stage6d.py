import unittest, tempfile
from pathlib import Path
from common import *
from build import merged, coverage, marginal, make_window, statistics
from focus import candidates, allocate, focused_case, validate_answer, TASKS, VIEWS
from run_queue import jobs, train_complete
from compare import complete_eval,focused_eval,focus_summary

class Stage6D(unittest.TestCase):
    def sample(self,v,i):
        return dict(id=f'{v}-{i}',view=v,protocol=str(i%7),duration=12.,label_status='weak_annotation_unverified',target=[[[1,2],'Pick up pipette'],[[3,4],'Insert pipette tip into tube'],[[6,7],'Put down pipette']])
    def test_coverage(self):
        self.assertEqual(merged([[0,4],[2,6],[8,9]]),[[0,6],[8,9]])
        self.assertEqual(coverage([[0,4],[2,6],[8,9]]),7)
        self.assertEqual(marginal([4,10],[[0,6],[8,9]]),3)
    def test_focus(self):
        x=self.sample('T1',0);x['target'].append([[10,12],'Open tube'])
        self.assertTrue(all(q['reference_event'][0][1]<12 for q in candidates(x)['temporal']))
        data=[self.sample(v,i) for v in VIEWS for i in range(20)]
        q=allocate(data,{v:{t:4 for t in TASKS} for v in VIEWS},44)
        self.assertEqual(len(q),64)
        self.assertEqual(q,allocate(data,{v:{t:4 for t in TASKS} for v in VIEWS},44))
    def test_loss_concept(self):
        # Two examples, token means 2 and 4, counts 100 and 5. Equal-example mean=3.
        sums=[200,20];counts=[100,5]
        self.assertEqual(sum(s/n for s,n in zip(sums,counts))/2,3)
        self.assertNotEqual(sum(sums)/sum(counts),3)
    def test_queue(self):
        s=jobs(Path('/test'),450)
        self.assertEqual([x['step'] for x in s if x['kind']=='eval'][::2],[113,225,338,450])
        self.assertEqual(sum(x['total'] for x in s if x['kind']=='eval'),720)
    def test_metrics(self):
        x=self.sample('T1',0);x=focused_case(x,candidates(x)['temporal'][0])
        y=dict(pred=x['focus']['answer'],strict_valid=True,seconds=1,output_tokens=4)
        self.assertEqual(focus_summary([focused_eval(x,y)])['temporal_mean_iou'],1)
    def test_window(self):
        acts=[dict(s=1,e=2,verb='take',object='blue_pipette',affected='none',hand='right',line=1)]
        w=make_window('P01_01_01',acts,0,6,'gap')
        self.assertEqual(w['target'],[[[1,2],'Pick up blue pipette']])
        self.assertEqual(w['window_id'],'P01_01_01_0_6000')
    def test_eval_complete(self):
        with tempfile.TemporaryDirectory() as p:
            p=Path(p);write_rows(p/'a',[{'id':'a','fingerprint':'x'}]);write_rows(p/'r',[{'id':'a'}])
            self.assertTrue(complete_eval(p/'a',p/'r'))
            write_rows(p/'a',[]);self.assertFalse(complete_eval(p/'a',p/'r'))
if __name__=='__main__':unittest.main()
