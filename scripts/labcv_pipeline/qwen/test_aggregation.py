import json, os, tempfile, unittest
from pathlib import Path
from aggregate_recording import merge, project, aggregate, union_intervals, gaps
from evaluate import tiou

def row(i,local,s,t,w=(0,8),hand='right_hand',start_truncated=False,end_truncated=False,verb='press'):
    x=dict(id=local,hand=hand,verb=verb,manipulated_object='blue_pipette',affected_object='none',start_s=s-w[0],end_s=t-w[0],start_truncated=start_truncated,end_truncated=end_truncated)
    return project(x,{'example_id':i,'family':'E','variant':'joint'},{'record_id':'r'+i,'window':dict(start_s=w[0],end_s=w[1],duration_s=w[1]-w[0])})

class AggregationTests(unittest.TestCase):
    def m(self,rows):return merge(rows,'actions','predictions')
    def test_offset_and_merge(self):
        a=row('a','a1',3,5);b=row('b','a1',3.1,5.1,(2,10));r=self.m([a,b]);self.assertEqual(r['merged_count'],1);self.assertEqual(len(r['events'][0]['sources']),2);self.assertEqual(r['events'][0]['start_s'],3)
        self.assertEqual(r,self.m([b,a]))
    def test_boundary(self):
        a=row('a','a1',3,5,(0,5),end_truncated=True);b=row('b','a1',4,6,(4,10),start_truncated=True);r=self.m([a,b]);self.assertEqual(r['merged_count'],1);self.assertEqual(r['events'][0]['end_s'],5);self.assertTrue(r['events'][0]['end_truncated'])
    def test_same_window_and_other_hand(self):
        a=row('a','a1',3,5);b=row('a','a2',3,5);c=row('b','a1',3,5,(2,10),hand='left_hand');self.assertEqual(self.m([a,b,c])['output_count'],3)
    def test_no_merge_adjacent_and_unknown(self):
        a=row('a','a1',3,4,(0,4));b=row('b','a1',4,5,(4,8));c=row('c','a1',3,4,hand='unknown');d=row('d','a1',3,4,(1,6),hand='unknown');self.assertEqual(self.m([a,b,c,d])['output_count'],4)
    def test_ambiguous(self):
        r=self.m([row('a','a1',3,5),row('a','a2',3.1,5.1),row('b','a1',3,5,(2,10))]);self.assertEqual(r['output_count'],3);self.assertEqual(len(r['ambiguous_links']),2)
    def test_no_transitive_merge(self):
        r=self.m([row('a','a1',2,4),row('b','a1',2.6,4.6,(1,9)),row('c','a1',3.2,5.2,(2,10))]);self.assertEqual(r['output_count'],2)
    def test_coverage(self):
        a=union_intervals([[1,5],[3,6],[8,9]]);self.assertEqual(a,[[1,6],[8,9]]);self.assertEqual(gaps(a,10),[[0,1],[6,8],[9,10]])
    @unittest.skipUnless(os.getenv('LABCV_VALID_FULL_DRAFT'),'real draft not supplied')
    def test_real_draft_and_missing_prediction(self):
        p=Path(os.environ['LABCV_VALID_FULL_DRAFT']);r=aggregate(p,'valid','b0',inspection=True);self.assertEqual(len(r['window_status']),34);self.assertEqual(sum(v['streams'].get('actions',{}).get('input_count',0) for v in r['recordings']),858)
        with tempfile.TemporaryDirectory() as td:
            q=Path(td)/'missing.jsonl';q.write_text('');z=aggregate(p,'valid','predictions',q,True);self.assertTrue(all(not x['valid'] for x in z['window_status']));self.assertTrue(all(not s['successful_intervals'] for v in z['recordings'] for s in v['streams'].values()))
        self.assertTrue(any('global_steps' in v['streams'] for v in r['recordings']))

if __name__=='__main__':unittest.main(verbosity=2)
