"""Offline synthetic tests of streaming/packed-cache contracts; no pretrained inference."""
import unittest,tempfile,subprocess,shutil
from pathlib import Path
import numpy as np
import dense
from verify import check_frame_arrays
class Tests(unittest.TestCase):
    def test_splits(self):
        rs=dense.PLAN['splits'];self.assertEqual([len(rs[k]) for k in ('train','valid','test')],[161,30,35]);self.assertEqual(len({r['video_id'] for x in rs.values() for r in x}),226)
    def test_stream_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'input.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=64x48:rate=30000/1001','-t','3','-c:v','libx264','-threads','2',str(src)],check=True)
            meta,idx,pts=dense.probe(src,{'video_id':'mock'})
            class Det:
                def detect(self,im):
                    assert im.shape==(48,64,3);return np.array([[1,2,4,8]],np.float32),np.array([.7],np.float32),np.array([3],np.uint8),.01
            class Tr:
                def update(self,im,b,s,c):return b,np.array([1]),c,np.array([0]),.02
            req={'split':'train','video_id':'mock','detector_fingerprint':'mock','source_video_sha256':dense.sha(src)};df=p/'det';tf=p/'track';dense.make_detection(Det(),src,meta,idx,pts,df,req);r=dense.existing(df,req);self.assertEqual(r['n_candidates'],len(idx));dense.make_tracks(Tr(),src,meta,idx,pts,df,tf,{**req,'tracker_fingerprint':'mock','detector_data_sha256':r['data_sha256']});tr=dense.existing(tf,req)
            for folder,receipt in [(df,r),(tf,tr)]:
                with np.load(folder/'data.npz',allow_pickle=False) as z:
                    off,c=check_frame_arrays(z,receipt);self.assertEqual(len(c),len(idx));self.assertTrue(np.array_equal(z['source_pts'],pts));self.assertTrue(np.array_equal(np.diff(off),np.ones(len(idx))))
            (df/'data.npz').write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):dense.existing(df,req)
if __name__=='__main__':unittest.main()
