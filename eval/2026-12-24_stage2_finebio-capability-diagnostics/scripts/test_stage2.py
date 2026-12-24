"""Synthetic CPU checks only. No FineBio data, no GPU/models."""
import csv, json, subprocess, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import prepare as p
import run
import report
class Checks(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(run.parse('Answer: B.',{'A':'take','B':'put'}),('valid','B'))
        self.assertEqual(run.parse('U',{'A':'take'}),('abstain',None))
        self.assertEqual(run.parse('C',{'A':'take'}),('unparsed',None))
        self.assertEqual(run.parse('A maybe B',{'A':'take','B':'put'}),('unparsed',None))
    def test_choices(self):
        a=p.choices('take',['take','put','open','close','press'],'x','put')
        self.assertEqual(a,p.choices('take',['put','take','open','close','press'],'x','put'))
        self.assertIn('take',a.values());self.assertIn('put',a.values());self.assertEqual(len(a),4)
    def test_select(self):
        a=lambda s,e,v,m,l:dict(s=s,e=e,verb=v,manipulated_object=m,affected_object='micro_tube',hand_side='left',line=l)
        rec=dict(duration=30,protocol='protocol_01',acts=[a(5,7,'take','blue_pipette',1),a(10,12,'put','blue_pipette',2),a(17,19,'open','micro_tube',3)],steps=[dict(s=0,e=30,label='pipetting',line=5)])
        self.assertEqual(len(p.event_candidates(rec)),3);self.assertTrue(p.sequence_candidates(rec))
        # Positive-duration overlap at midpoint makes a target ambiguous.
        rec['acts'].insert(1,a(5.5,6.5,'open','micro_tube',4))
        self.assertEqual(len(p.event_candidates(rec)),2)
    def test_media_panel_and_reporting(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'test.mp4'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','testsrc2=size=160x120:rate=30','-t','30','-c:v','libx264','-threads','2',str(src)],check=True)
            meta=root/'meta.json';meta.write_text('{}');split=root/'split.txt';split.write_text('')
            def rec(v):
                acts=[dict(s=s,e=s+2,verb=verb,manipulated_object=m,affected_object='micro_tube',hand_side=h,line=i) for i,(s,verb,m,h) in enumerate([(5,'take','blue_pipette','left'),(10,'put','yellow_pipette','right'),(17,'open','micro_tube','left')],1)]
                return dict(video=str(src),annotation=str(split),annotation_sha256=p.sha(split),duration=30,protocol='protocol_01',acts=acts,steps=[dict(s=0,e=30,label='pipetting',line=5)])
            records={'P01_01_01':rec('a'),'P02_01_01':rec('b')}
            out=root/'panel';args=SimpleNamespace(out=out,videos=root/'media',annotations=root/'ann',metadata=meta,train_split=split,views=None,coco_json=None,image_root=None)
            with patch('prepare.inventory',return_value=records):p.plan(args)
            j,r,clips=p.panel(out);self.assertEqual(len(j),len(r));self.assertTrue(any(x['condition']=='swap' for x in j));self.assertTrue(any(x['condition']=='oracle_actions' for x in j))
            for x in j:
                self.assertNotIn('target',x);self.assertNotIn('answer',x)
            p.materialize(out);p.validate(out)
            # Actual FFmpeg matched-view construction with verified synthetic common timeline.
            v=dict(kind='view_both',source=str(src),tpv=str(src),start=3,tpv_start=3,duration=3)
            d=p.make_clip(v,root/'pair.mp4');self.assertEqual((d['width'],d['height']),(1024,576))
            d=p.make_clip(dict(v,kind='view_tpv'),root/'tpv.mp4');self.assertEqual((d['width'],d['height']),(1024,576))
            # Marked object from official-style source image.
            jpg=root/'frame.jpg';subprocess.run(['ffmpeg','-v','error','-i',str(src),'-frames:v','1','-threads','1',str(jpg)],check=True)
            d=p.make_clip(dict(kind='object',source=str(jpg),bbox=[10,10,50,50],width=160,height=120,duration=2),root/'marked.mp4');self.assertAlmostEqual(d['duration'],2,delta=.3)
            rr=root/'run';db=run.db_open(rr/'full/results.sqlite')
            for x in r:
                raw=x['answer'] or 'Visible action description.'
                db.execute('INSERT INTO records VALUES (?,?,?,?,?)',('synthetic',x['id'],'ok',1,json.dumps({'raw_response':raw,'output_tokens':1})))
            db.commit();db.close()
            export=root/'export';report.analyze(SimpleNamespace(panel=out,run=rr,preflight=False,quiet=True,export=export))
            sums=p.read(export/'summary.json');self.assertTrue(all(x['complete'] for x in sums));self.assertTrue(all(x['accuracy_all_expected']==1 for x in sums if x['task']!='describe'))
            sw=[x for x in p.read(export/'matched_controls.json') if x['condition']=='swap'];self.assertTrue(sw);self.assertTrue(all(x['desired_original_to_donor']==x['expected_pairs'] for x in sw))
            # Files are immutable, and changed reference bytes fail validation.
            (out/'references.json').write_text('[]')
            with self.assertRaises(ValueError):p.validate(out)
if __name__=='__main__':unittest.main()
