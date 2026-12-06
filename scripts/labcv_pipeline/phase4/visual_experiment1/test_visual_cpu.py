import json, math, subprocess, tempfile, unittest, shutil, os
from pathlib import Path
import numpy as np
from visual_media import frame_plan, probe, decode, load_rgb, expected_tokens, FPS, CONFIGS, make_jobs
from visual_eval import data_check, metrics
from execution_data import sha
ROOT=Path(__file__).resolve().parent

def timeline(kind):
    segments={'original':[(0,60,0,60)],'omit':[(0,20,0,20),(30,60,20,50)],'repeat':[(0,30,0,30),(20,60,30,70)]}[kind]
    return {'timeline':[dict(source_start_frame=a,source_end_frame=b,output_start_frame=c,output_end_frame=d) for a,b,c,d in segments],'window':[0,segments[-1][3]/float(FPS)]}

class Tests(unittest.TestCase):
    def test_timeline(self):
        for kind in ('original','omit','repeat'):
            m=timeline(kind); p=frame_plan(m,12); self.assertTrue(all(0<=x['time_s']<m['window'][1] for x in p));self.assertEqual(p[0]['source'],0)
            for x in p:
                self.assertEqual(x['source'],x['output']+(10 if kind=='omit' and x['output']>=20 else -10 if kind=='repeat' and x['output']>=30 else 0))
            if kind=='repeat':self.assertTrue(any(b['source']<a['source'] for a,b in zip(p,p[1:])))
    def test_real_subset_frame_plans(self):
        rs=json.loads((ROOT/'subset/media_requests.json').read_text());edits={x['media_id']:x for x in map(json.loads,(ROOT/'subset/edit_manifests.jsonl').read_text().splitlines())};self.assertEqual(len(edits),38)
        for q in rs:
            m=edits[q['media_id']]
            for fps,w,h in CONFIGS.values():
                p=frame_plan(m,fps); self.assertTrue(all(m['window'][0]-1e-6<=x['time_s']<m['window'][1]+1e-6 for x in p)); self.assertLessEqual(max(abs((b['time_s']-a['time_s'])-1/fps) for a,b in zip(p,p[1:])),2/float(FPS)+1e-6);self.assertTrue(all(abs(x['time_s']-(m['window'][0]+j/fps))<=1/float(FPS)+1e-6 for j,x in enumerate(p)))
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg unavailable')
    def test_decode_and_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=128x96:rate=30000/1001','-frames:v','60','-c:v','libx264','-threads','1','-y',str(p)],check=True)
            info=probe(p);self.assertEqual(info['native_frames'],60);m=timeline('repeat');fr=frame_plan(m,12);r=decode(p,info,[x['source'] for x in fr],128,96,d/'128x96'/'test',sha(p));self.assertEqual(r['pts'],[info['pts'][i] for i in r['indices']]);self.assertEqual(r,decode(p,info,[x['source'] for x in fr],128,96,d/'128x96'/'test',sha(p)));q=load_rgb(d,'test',{'width':128,'height':96,'frames':fr});self.assertEqual(q.shape,(len(fr),96,128,3));
            for i,x in enumerate(fr):
                for j,y in enumerate(fr[:i]):
                    if x['source']==y['source']:np.testing.assert_array_equal(q[i],q[j])
    @unittest.skipUnless(os.getenv('ARCHIVED_SOURCE'),'Set ARCHIVED_SOURCE for archive regression')
    def test_archived_predictions(self):
        _,data,req,edits,old,_,_=data_check(Path(os.environ['ARCHIVED_SOURCE']),False);by={r['id']:r for r in data};self.assertEqual(len(data),50);b=metrics(list(old['B0'].values()),by);v=metrics(list(old['V0'].values()),by);self.assertEqual(b['step']['0.5']['matches'],113);self.assertEqual(b['recovery']['denominator'],71);self.assertEqual(v['recovery']['numerator'],3);self.assertEqual(v['recovery_by_baseline_label_evidence']['absent_local_label_present_global']['numerator'],1)
if __name__=='__main__':unittest.main(verbosity=2)
