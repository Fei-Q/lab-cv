import json,tempfile,unittest,subprocess,shutil
from pathlib import Path
from common import *
from audit import labels,phrase,conversion,candidate_windows,choose,index_media
from prepare import vf,make_clip,create_case,finalize,select
from label_cleanup import refine_case
from report import match,evaluate_case
class Stage6(unittest.TestCase):
    def event(self,v='insert',m='blue_pipette',o='blue_tip',s=1,e=3):
        return dict(verb=v,object=m,affected=o,s=s,e=e,hand='right',line=2)
    def test_schema(self):
        for a in [[],[[[0,1],"Pick up pipette"],[[.5,2],"Open tube"]]]:self.assertTrue(valid_events(a,2))
        for a in [None,{},[[[1,0],"bad"]],[[[0,True],"bad"]],[[[0,3],"bad"]],[[[1,2],"b"],[[0,1],"a"]]]:self.assertFalse(valid_events(a,2))
    def test_conservative(self):
        self.assertEqual(phrase(self.event())[0],'Attach blue tip to blue pipette')
        self.assertEqual(phrase(self.event('release','blue_pipette','none'))[0],'Release blue pipette plunger')
        self.assertNotIn('aspirate',phrase(self.event('release','blue_pipette','none'))[0].lower())
        self.assertEqual(phrase(self.event('detach','blue_pipette','micro_tube'))[0],'Withdraw blue pipette from microcentrifuge tube')
    def test_conversion(self):
        a=self.event();b=dict(a,s=4,e=5,line=3)
        x,p=conversion([a,b],2,4.5)
        self.assertEqual(x,[[[0,1],'Attach blue tip to blue pipette'],[[2,2.5],'Attach blue tip to blue pipette']])
        self.assertTrue(all('boundary_clipped' in q['flags'] for q in p))
    def test_label_cleanup(self):
        acts=[self.event('insert','blue_pipette','micro_tube',0,1),
              self.event('insert','blue_pipette','micro_tube',0,1),
              self.event('press','blue_pipette','none',1,2),
              self.event('take','micro_tube','left_hand',2,3),
              dict(self.event('put','micro_tube','right_hand',2,3),hand='left'),
              self.event('insert','blue_pipette','micro_tube',4,5)]
        target,prov=conversion(acts,0,5)
        x=dict(id='x',view='T1',duration=5,target=target,provenance=prov)
        y=refine_case(x)
        self.assertEqual(len(y['target']),3)
        self.assertEqual(y['target'][0][1],'Insert blue pipette tip into microcentrifuge tube')
        self.assertEqual(y['target'][1][1],'Transfer microcentrifuge tube from left hand to right hand')
        self.assertEqual(y['raw_annotation_target'],target)
        self.assertEqual(y['provenance'],prov)
        self.assertEqual(len(refine_case(dict(x,view='FPV'))['target']),4)
        self.assertEqual(x['target'],target)
    def test_coarse_review_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            write(d/'audit.json',{})
            write_rows(d/'review_cases.jsonl',[dict(id='x',duration=2)])
            p=d/'r.json';write(p,[dict(id='x',decision='coarse_reviewed',events=[[[0,1],'Pick up tube']],notes='approximate')])
            with self.assertRaisesRegex(RuntimeError,'explicit --accept-coarse-review'):
                finalize(d,[p],True)
    def test_read(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'P01_01_01.txt';p.write_text('start_sec,end_sec,verb,manipulated_object,affected_object,hand_side,task\n1,2,take,blue_pipette,,right,\n0,1,,,,,background\n')
            a,b=labels(p,3);self.assertEqual(a[0]['affected'],'none');self.assertEqual(b,[[0,1]])
    def test_sampling(self):
        w=candidate_windows('P01_01_01',[self.event(s=3,e=8)],[[0,3]],30,42)
        self.assertEqual(w,candidate_windows('P01_01_01',[self.event(s=3,e=8)],[[0,3]],30,42))
        self.assertTrue(all(x['target'] for x in choose(w,10,42)))
        self.assertTrue(any(not x['target'] for x in w))
    def test_matching(self):
        ref=[[[0,2],'Pick up pipette'],[[3,4],'Pick up pipette']]
        pred=[[[0,2],'pick up pipette'],[[0,2],'pick up pipette']]
        self.assertEqual(len(match(pred,ref,{},.5)),1)
        self.assertEqual(len(match(pred,ref,{})),2)
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);f=d/'finebio-tpv/train';f.mkdir(parents=True)
            for name in ('P01_01_01_T1.mp4','._P01_01_01_T1.mp4','P02_01_01_T2.mp4','P01_01_01_T3.mp4'):(f/name).touch()
            a,b=index_media(d,'train',{'P01_01_01'});self.assertEqual(len(a['P01_01_01','T1']),1);self.assertEqual(len(b),1)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg required')
    def test_media(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'original.mp4';q=Path(t)/'clip.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=352x240:rate=30','-t','4','-c:v','libx264','-threads','1',str(p)],check=True)
            m=stat_receipt(p)|probe(p);x=dict(id='test',media=m,window=[.4,2.9],duration=2.5)
            make_clip(x,q);z=probe(q);self.assertAlmostEqual(z['duration'],2.5,delta=.25);self.assertEqual(z['width']%32,0);self.assertEqual(z['height']%32,0)
    def test_select_finalize_integration(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);media=d/'mock.mp4';media.write_bytes(b'fixture')
            ann=d/'ann.txt';ann.write_text('fixture')
            source=stat_receipt(media)|dict(width=352,height=240,duration=80,fps='30/1',start=0,offset_s=0,rate=1,sync='identity_unverified')
            audit=dict(media={},annotations={},splits={'train':[],'valid':[],'test':[]})
            for split,person in [('train',1),('valid',2)]:
                pool=[]
                for protocol in range(1,8):
                    vid=f'P{person:02d}_{protocol:02d}_01';audit['splits'][split].append(vid)
                    audit['media'][vid]={'T1':source,'FPV':source}
                    audit['annotations'][vid]=dict(path=str(ann),sha256=sha(ann),duration=80,split=split)
                    for pos in (0,20,40):
                        row=dict(vid=vid,protocol=f'{protocol:02d}',window=[pos,pos+6],duration=6,origin='uniform',kind='positive',verbs=['take'],target=[[[0,1],'Pick up pipette']],provenance=[],window_id=f'{vid}_{pos}',split=split)
                        pool.append(row)
                write_rows(d/f'{split}_candidates.jsonl',pool)
            write(d/'audit.json',audit)
            select(d,21,21)
            cases=rows(d/'review_cases.jsonl');rev=d/'reviews.json'
            write(rev,[dict(id=x['id'],decision='reviewed',events=x['target'],notes='fixture') for x in cases])
            finalize(d,[rev],True)
            plan=load_plan(d,sha(d/'plan.json'))
            self.assertEqual(plan['schema'],CFG['version'])
            self.assertFalse({x['vid'] for x in rows(d/'train.jsonl')}&{x['vid'] for x in rows(d/'valid.jsonl')})
    def test_source_plan(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'train.jsonl';write_rows(p,[{'a':1}]);write(d/'plan.json',dict(code_hash=code_hash(),files={p.name:sha(p)}));load_plan(d,sha(d/'plan.json'));p.write_text('bad')
            with self.assertRaises(RuntimeError):load_plan(d)
if __name__=='__main__':unittest.main()
