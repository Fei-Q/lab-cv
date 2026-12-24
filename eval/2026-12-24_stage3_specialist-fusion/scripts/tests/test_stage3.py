import collections as C, json, pathlib, sqlite3,tempfile,unittest
from data import *
from analyze_specialists import candidate_metrics, relation
from prepare_fusion import plan,atomic_prompt
from score import *
from run_fusion import connect,bind,completed,smoke
from prepare_visual_audit import select
from report import report
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=Dataset()
    def test_coverage_and_reference(self):
        d=self.d;self.assertEqual((len(d.ids),len(d.events),len(d.seq),len(d.pred)),(30,60,30,2880));self.assertEqual(sum(d.reference(c,'affected_object') is not None for c in d.events),28)
    def test_half_open_and_ranking(self):
        a=dict(candidate_id='a',start_s=0,end_s=1,score_native=.9,label_native='x')
        b=dict(candidate_id='b',start_s=1,end_s=2,score_native=.5,label_native='y')
        c=dict(candidate_id='c',start_s=0,end_s=2,score_native=.1,label_native='y')
        self.assertEqual(ranked([a,b,c],1,.2),[b]);self.assertEqual(tiou(0,2,1,3),1/3)
        z=candidate_metrics([a,c],lambda r:r['label_native']=='y',{'s':0,'e':2},[1,3,5,10]);self.assertEqual((z['top1'],z['top3'],z['available_localized_0.5']),(0,1,1))
        self.assertEqual(candidate_metrics([],lambda x:True,{'s':0,'e':1},[1,3,5,10])['coverage'],0)
    def test_no_tuple_recombination(self):
        a=dict(candidate_id='a',start_s=0,end_s=1,score_native=.9,label_native='x',verb='take',manipulated_object='wrong')
        b=dict(candidate_id='b',start_s=0,end_s=1,score_native=.8,label_native='y',verb='wrong',manipulated_object='tube')
        z=candidate_metrics([a,b],lambda x:x['verb']=='take' and x['manipulated_object']=='tube',{'s':0,'e':1},[1,3,5,10]);self.assertEqual(z['available'],0)
    def test_parse(self):
        ns=self.d.ns
        good='{"verb":"take","manipulated_object":"blue pipette","affected_object":"none","hand_side":"unknown"}'
        st,v,fs=parse_atomic(good,ns);self.assertEqual(st,'valid');self.assertEqual(v['manipulated_object'],'blue_pipette');self.assertEqual(fs['hand_side'],'abstain')
        self.assertEqual(parse_atomic('{"verb":"foo"}',ns)[0],'partial');self.assertEqual(parse_atomic('{"verb":"take","verb":"put"}',ns)[0],'unparsed')
        self.assertEqual(parse_step(' U ',{'A':'x'}),('abstain',None));self.assertEqual(parse_step('B',{'A':'x'}),('unparsed',None))
    def test_plan_frozen_and_no_labels_in_atomic_video_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td);j,r=plan(self.d,p);self.assertEqual(len(j),346)
            self.assertEqual(len(smoke(j)),8)
            self.assertEqual(len({x['prompt'] for x in j if x['condition']=='video'}),1)
            self.assertTrue(all('target' not in x and 'answer' not in x and 'options' not in x for x in j))
            by={x['id']:x for x in j};ref={x['id']:x for x in r}
            for x in j:
                if x['condition']=='cross':
                    self.assertNotEqual(x['clip'],x['evidence_case'])
                    self.assertEqual(x['prompt'],by[f'atomic/{x["evidence_case"]}/fusion']['prompt'])
                    self.assertEqual(ref[x['id']]['target'],{k:self.d.event_gt(x['clip'])[k] for k in FIELDS})
            before=sha(p/'jobs.json');plan(self.d,p);self.assertEqual(before,sha(p/'jobs.json'))
    def test_resume_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            d=connect(pathlib.Path(td)/'x.sqlite');bind(d,{'config':'A'})
            d.execute('INSERT INTO records VALUES (?,?,?,?,?)',('m','a','ok',1,'{}'));d.execute('INSERT INTO records VALUES (?,?,?,?,?)',('m','b','error',1,'{}'));d.commit()
            self.assertEqual(completed(d,'m'),{'a'});bind(d,{'config':'A'})
            with self.assertRaises(ValueError):bind(d,{'config':'B'})
            d.close()
    def test_report_synthetic(self):
        with tempfile.TemporaryDirectory() as td:
            run=pathlib.Path(td);jobs,refs=plan(self.d,run/'plan');rr={x['id']:x for x in refs}
            db=connect(run/'full/results.sqlite')
            for j in jobs:
                r=rr[j['id']]
                raw=json.dumps(r['target']) if j['task']=='atomic' else r['answer']
                db.execute('INSERT INTO records VALUES (?,?,?,?,?)',('labcv_m0',j['id'],'ok',.1,json.dumps({'raw_response':raw,'job':j,'output_tokens':5})))
            db.commit();db.close();report(run,run/'report')
            res=read(run/'report/summary.json');self.assertEqual(res['recorded'],346)
            self.assertEqual(next(x for x in res['metrics'] if x['task']=='atomic' and x['condition']=='fusion')['joint_vm_mean'],1)
    def test_audit_selection(self):
        p=HERE/'local_validation/cpu'
        if not p.exists():self.skipTest('Local full CPU outputs not bundled')
        a=select(self.d,p);self.assertEqual(len(a),16);self.assertEqual(len({x['case'] for x in a}),16);self.assertEqual(a,select(self.d,p))
if __name__=='__main__':unittest.main()
