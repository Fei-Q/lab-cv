import sys, unittest
from fractions import Fraction
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from pilot import PLAN, M, frames_for, sample_pts, detection_arrays, xywh, FixedWarp

class TestPilot(unittest.TestCase):
    def test_split(self):
        vids={r['video_id'] for r in M['recordings']}
        self.assertEqual(len(PLAN['clips']),7)
        self.assertEqual({c['protocol'] for c in PLAN['clips']},{f'{i:02}' for i in range(1,8)})
        self.assertTrue(all(c['video_id'] in vids for c in PLAN['clips']))
    def test_sampling(self):
        c=PLAN['clips'][0];ticks=[1000+i*1001 for i in range(c['expected_video_frames'])];rows=sample_pts(ticks,Fraction(1,30000),c)
        self.assertEqual(len(rows),240)
        self.assertEqual(rows[0]['actual_time_s'],0)
        self.assertLessEqual(max(abs(f['actual_time_s']-f['requested_time_s']) for f in rows),.017)
        self.assertEqual(len(frames_for(c,4)),120);self.assertEqual(len(frames_for(c,2)),60)
        self.assertTrue(set(frames_for(c,2))<=set(frames_for(c,4))<=set(frames_for(c,8)))
    def test_boxes(self):
        rows=[{'bbox_xyxy_px':[-5,5,20,30],'score_native':.8,'class_id':0},{'bbox_xyxy_px':[4,5,4,10],'score_native':.9,'class_id':0},{'bbox_xyxy_px':[5,5,15,15],'score_native':.02,'class_id':1}]
        b,s,k,j=detection_arrays(rows,100,100);self.assertEqual(j.tolist(),[0]);np.testing.assert_allclose(b,[[0,5,20,30]]);np.testing.assert_allclose(xywh(b),[[10,17.5,20,25]]);self.assertEqual(xywh(detection_arrays([],100,100)[0]).shape,(0,4))

def tracker_test():
    import cv2, ultralytics, lap
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.utils.gmc import GMC
    assert ultralytics.__version__=='8.3.40'
    args=SimpleNamespace(**PLAN['tracker_settings'])
    image=np.random.default_rng(42).integers(0,255,(240,320,3),dtype=np.uint8)
    for cls in (BYTETracker,BOTSORT):
        t=cls(args=args,frame_rate=8);gmc=GMC(method=args.gmc_method) if cls is BOTSORT else None;warp=FixedWarp()
        if gmc:t.gmc=warp
        ids=[]
        for i in range(4):
            b=np.array([[20+i,30,70+i,80]],np.float32);r=SimpleNamespace(conf=np.array([.9],np.float32),xywh=xywh(b),cls=np.array([2],np.float32))
            if gmc:warp.warp=gmc.apply(image,b)
            out=t.update(r,img=image if gmc else None);assert out.shape==(1,8),out;assert int(out[0,6])==2 and int(out[0,7])==0;ids.append(int(out[0,4]))
        assert len(set(ids))==1,ids
        empty=SimpleNamespace(conf=np.zeros(0,np.float32),xywh=np.empty((0,4),np.float32),cls=np.zeros(0,np.float32));t.update(empty,img=image if gmc else None)
    print('Actual tracker synthetic smoke passed (both trackers, empty frame, index mapping).')
if __name__=='__main__':
    if '--tracker' in sys.argv:tracker_test()
    else:unittest.main()
