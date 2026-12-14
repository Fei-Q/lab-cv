"""CPU-only contract tests; mocks do not establish model/GPU compatibility."""
import tempfile, unittest, subprocess
from common import *
import numpy as np
import torch
from temporal import mstcn_one,af_one

class Tests(unittest.TestCase):
    def test_manifest(self):
        r,i=select('full');s,j=select('smoke');self.assertEqual((len(r),len(i),len(s),len(j)),(161,950,3,3));self.assertEqual(len({x['video_id'] for x in r}),161);self.assertEqual(len({x['file_name'] for x in i}),950)
        self.assertEqual(len((BASE/'assets_full.txt').read_text().splitlines()),1277);self.assertEqual(len((BASE/'assets_smoke.txt').read_text().splitlines()),14)
        self.assertTrue(all(set(x)=={'video_id','fps','duration_s','frame_count','timebase_source'} for x in r));self.assertTrue(all(x['timebase_frame_origin_uncertain'] for x in i))
    def test_checkout_generated_artifacts(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            def git(*args):
                return subprocess.run(['git','-C',str(p),*args],check=True,capture_output=True)
            git('init','-q')
            files=['atomic_operation_detection/actionformer2/libs/utils/build/test.so',
                   'atomic_operation_detection/actionformer2/libs/utils/build/csrc/test.o',
                   'libs/__pycache__/module.cpython-310.pyc','libs/module.py']
            for name in files:
                f=p/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b'original')
            git('add','.')
            git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixture')
            for name in files[:3]:(p/name).write_bytes(b'generated')
            self.assertEqual(set(verify_finebio_checkout(p)),set(files[:3]))
            (p/files[3]).write_bytes(b'modified source')
            self.assertRaisesRegex(RuntimeError,'libs/module.py',verify_finebio_checkout,p)
            git('restore',files[3]);(p/'atomic_operation_detection/actionformer2/libs/utils/build/source.py').write_text('source')
            git('add','atomic_operation_detection/actionformer2/libs/utils/build/source.py')
            self.assertRaisesRegex(RuntimeError,'source.py',verify_finebio_checkout,p)
    def test_feature_header(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);r={'video_id':'X','frame_count':9};p=feature_path(d,'actionformer',r);p.parent.mkdir(parents=True);np.save(p,np.zeros((3,2048),np.float32));self.assertEqual(feature(d,'actionformer',r)[1].shape,(3,2048));np.save(p,np.zeros((2,2048),np.float32));self.assertRaises(ValueError,feature,d,'actionformer',r)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);self.assertFalse(resume(p,'X','h','f',['a.json']));atomic_json(p/'a.json',{'ok':True});receipt(p,'X','h','f',['a.json'],1);self.assertTrue(resume(p,'X','h','f',['a.json']));self.assertRaises(RuntimeError,resume,p,'X','h','other',['a.json']);(p/'a.json').write_text('corrupt');self.assertRaises(RuntimeError,resume,p,'X','h','f',['a.json'])
    def test_step_exports(self):
        def fake(x):
            logits=torch.zeros(5,1,33,4);logits[-1,0,3,:2]=10;logits[-1,0,32,2:]=10;return logits
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);r={'video_id':'X','fps':'30000/1001','duration_s':4*1001/30000};m={i:str(i) for i in range(33)};stats=mstcn_one(fake,m,np.zeros((4,2048),np.float32),r,p,'cpu');self.assertEqual(stats['num_segments'],2);seg=json.loads((p/'segments_all.json').read_text())['segments'];self.assertEqual(seg[0]['end_frame_exclusive'],2);self.assertAlmostEqual(seg[0]['end_s'],2*1001/30000);self.assertEqual(len(json.loads((p/'segments_steps_only.json').read_text())['segments']),1)
    def test_action_exports(self):
        class Fake:
            num_classes=[10,35,36,244]
            def __call__(self,x):return None,None,[1,2,3,4],None
        def infer(*args):return [[{'segments':torch.tensor([[.2,.5],[1.,1.]]),'labels':torch.tensor([0,0]),'scores':torch.tensor([.7,.2])}] for _ in range(4)]
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);r={'video_id':'X','frame_count':30,'duration_s':1.001};sample={'video_id':'X','segments':None,'labels':None,'feats':torch.zeros(2048,8)};maps={h:{0:'test'} for h in ['verb','manipulated','affected','atomic_operation']};stats=af_one(Fake(),sample,{'test_cfg':{'max_seg_num':2000}},maps,infer,r,p);self.assertEqual(stats['raw_candidate_count'],8);rows=json.loads((p/'candidates_all.json').read_text());self.assertEqual(sum(not x['temporal_interval_valid'] for x in rows),4);self.assertAlmostEqual(rows[0]['start_s'],.2)
if __name__=='__main__':unittest.main(verbosity=2)
