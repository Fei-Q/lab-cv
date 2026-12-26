import json, pathlib, tempfile, unittest, sys, zipfile, sqlite3, subprocess, shutil, contextlib, io
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import util,extract,inventory,prepare_views,build_panel,run,report
class Tests(unittest.TestCase):
    def test_inputs(self):
        clips,native=util.verify_inputs();self.assertEqual(len(clips),90);self.assertEqual(len(native),90)
    def test_extract_crc_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);z=p/'videos_tpv_valid.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr('nested/a.mp4',b'abc')
            with patch('extract.check_space'):
                extract.extract(p,'valid')
                self.assertEqual((p/'valid/nested/a.mp4').read_bytes(),b'abc');self.assertTrue(z.exists())
                with self.assertRaises(RuntimeError):extract.extract(p,'valid')
    def test_zip_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)
            with zipfile.ZipFile(p/'videos_tpv_valid.zip','w') as f:f.writestr('../bad',b'x')
            with self.assertRaises(RuntimeError):extract.extract(p,'valid')
    def test_plan_budget_report(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=pathlib.Path(d);clips,native=util.verify_inputs()
            util.write(p/'media_manifest.json',{f'{k}/{v}':{} for k in clips for v in util.CFG['views']});util.write(p/'source_manifest.json',{})
            build_panel.build(p,util.CFG['views'],'front_left',[20,10]);plan=util.read(p/'plan.json')
            self.assertEqual(len(plan['jobs']),480);self.assertEqual(len(plan['full_subset']),30)
            for j in plan['jobs']:
                expected=(12 if j['task']=='atomic' else 64)//2*(448//32)**2
                self.assertEqual(j['expected_visual_tokens'],expected*(2 if j['arm']=='dual_full' else 1))
            self.assertEqual(len(run.phase_jobs(plan,'preflight')),24)
            db=run.connect(p/'full/results.sqlite');j=plan['jobs'][0]
            db.execute('INSERT INTO records VALUES(?,?,?,?,?)',('labcv_m0',j['id'],'ok',2,json.dumps({'raw_response':'{}','visual_tokens':j['expected_visual_tokens'],'seconds':2})));db.commit();db.close()
            report.report(p);s=util.read(p/'report/summary.json');self.assertEqual(s['expected_jobs'],960);self.assertEqual(s['completed_jobs'],1)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'needs ffmpeg')
    def test_real_video_transform(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=pathlib.Path(d);fpv=p/'fpv';fpv.mkdir();tpv=p/'tpv';(tpv/'valid').mkdir(parents=True);r=p/'run';r.mkdir()
            src=fpv/'E001.mp4'
            prepare_views.runff(['-f','lavfi','-i','testsrc2=size=320x240:rate=30','-t','3','-c:v','libx264','-threads','1',src])
            other=tpv/'valid/P01_01_01_overhead.mp4'
            prepare_views.runff(['-f','lavfi','-i','testsrc2=size=640x360:rate=30','-t','5','-c:v','libx264','-threads','1',other])
            clips={'E001':{'start':1.,'duration':3.,'video_id':'P01_01_01','source':str(src)}}
            util.csvwrite(r/'mapping.csv',[dict(recording='P01_01_01',view='overhead',relative_path='valid/'+other.name,offset_s=.1,rate=1,sync_verified='yes',sync_note='synthetic')])
            original_read=prepare_views.read
            def fake_read(x):
                if pathlib.Path(x).name=='media_receipts.json':return {'E001':dict(bytes=src.stat().st_size,sha256=util.sha(src),duration=3)}
                return original_read(x)
            with patch('prepare_views.verify_inputs',return_value=(clips,{})),patch('prepare_views.read',side_effect=fake_read),patch('prepare_views.check_space'):
                prepare_views.prepare(tpv,r,fpv,['overhead'])
            m=util.read(r/'media_manifest.json');self.assertEqual(len(m),2)
            for x in m.values():self.assertEqual((x['width'],x['height'],int(x['frames'])),(448,448,12))
            self.assertAlmostEqual(m['E001/overhead']['source_start_s'],1.1)
if __name__=='__main__':unittest.main()
