import json, tempfile, unittest, types, sys, shutil
from pathlib import Path
import numpy as np
from labcv_visual_cache import VisualCache,cache_key,source_sha
from labcv_v210_gpu_run import Run
from labcv_progress import active_selection
class CacheTests(unittest.TestCase):
    def test_lossless_and_preserve_new_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c=VisualCache(root,10**8,0)
            x=np.arange(4*8*3,dtype=np.uint8).reshape(4,8,3)
            r={'split':'train','video_id':'v','visual':{'kind':'image','source_file':'a'},'window':{},'evidence':{'new':False}}
            k=cache_key(r,'h',{'decoder':'v1'});info={'source_sha256':'h'}
            c.write(k,r,x,info);r2=dict(r,evidence={'new':True});out,y,m=c.read(k,r2,'h')
            self.assertTrue(np.array_equal(x,y));self.assertEqual(out['evidence'],r2['evidence']);self.assertEqual(m,info)
            self.assertEqual(k,cache_key(r2,'h',{'decoder':'v1'}));self.assertNotEqual(k,cache_key(r,'other',{'decoder':'v1'}))
            self.assertNotEqual(k,cache_key(r,'h',{'decoder':'v2'}))
            (root/k/'rgb.npy').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):c.read(k,r2,'h')
    def test_bounded_cache(self):
        with tempfile.TemporaryDirectory() as td:
            c=VisualCache(td,1,0);c.write('k',{},np.zeros((10,10,3),np.uint8),{});self.assertEqual(c.skips,1);self.assertFalse((Path(td)/'k').exists())
    def test_changed_source_invalidation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'source';p.write_bytes(b'old');a=source_sha(p);p.write_bytes(b'new');self.assertNotEqual(a,source_sha(p))
    def test_train_mode_skips_generation_and_P0(self):
        r=object.__new__(Run);r.a=types.SimpleNamespace(mode='train');calls=[]
        for method in ('checkout','setup_env','data_setup'):
            setattr(r,method,lambda m=method:calls.append(m))
        r.prepare_reviewed=lambda: {'train':'reviewed','valid':'reviewed_v'}
        r.release=lambda reviewed: {'train':'released','valid':'released_v'}
        r.reuse_pilot=lambda valid: calls.append(('reuse',valid)) or {'B2':'metrics'}
        r.fit_released=lambda t,v,m:calls.append(('fit',t,v,m))
        r.train=lambda *a,**kw:self.fail('P0 repeated');r.infer=lambda *a,**kw:self.fail('baseline repeated')
        r.workflow();self.assertEqual(calls[-2:],[('reuse','released_v'),('fit','released','released_v',{'B2':'metrics'})])
    def test_live_release_audit_priority(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);run=root/'runs'/'20261202T200000Z';run.mkdir(parents=True)
            old=root/'token_audits'/'boundary_recovery_20261202T190000Z';old.mkdir(parents=True)
            got=active_selection(root,[{'script':'probe_processor.py','out':run/'train_processor_audit.json'}]);self.assertEqual(got,(run,old,False,'train_processor_audit'))
if __name__=='__main__':unittest.main(verbosity=2)
