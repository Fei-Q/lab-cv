import tempfile, unittest, json, tarfile, io
from pathlib import Path
from analyze import *

def step(i,s,e,l='pipetting'):return dict(id=i,s=s,e=e,label=l)
def atom(i,s,e,score=0.9,verb='take'):return dict(id=i,s=s,e=e,score=score,verb=verb,manipulated_object='tube',affected_object='none')
class Tests(unittest.TestCase):
    def test_matching(self):
        r=[step('r',0,2)];p=[step('p1',0,2),step('p2',0,2)]
        self.assertEqual(len(match(p,r,('label',))),1)
        self.assertEqual(match(p,[step('r',0,2,'vortex')],('label',)),[])
        self.assertAlmostEqual(iou(step('a',0,2),step('b',1,3)),1/3)
        self.assertEqual(match([step('a',0,2)],[step('b',1,3)],('label',),.5),[])
    def test_ap(self):
        base=([step('r',0,3)],[atom('a',0,1)],[],[],[atom('fp',2,3,.99),atom('tp',0,1,.5)])
        g=group('v','v',(0,3),base);x,_=ap_summary([g]);self.assertAlmostEqual(x['mean_mAP'],.5)
    def test_complement(self):
        base=([step('r1',0,2),step('r2',2,4,'vortex')],[atom('a',0,1),atom('b',2,3)],[],[step('p',0,2)],[atom('ap',2,3)])
        g=group('v','v',(0,4),base)
        with tempfile.TemporaryDirectory() as tmp:
            z=analyze([g],'full_recordings',Path(tmp));self.assertEqual(z['complementarity']['ms_missed']['atomic_matches'],1);self.assertEqual(z['complementarity']['ms_matched']['atomic_matches'],0);self.assertEqual(z['step_occurrence_f1']['0.5']['matches'],1);json.dumps(z,allow_nan=False)
    def test_background_and_unannotated(self):
        g=group('v','v',(0,4),([step('r',1,2)],[],[step('bg',0,1,'background')],[step('p',0,4,'background')],[]));z=duration_agreement(g)
        self.assertEqual(z['assessed_s'],2);self.assertEqual(z['correct_s'],1);self.assertEqual(z['unannotated_s'],2)
    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.tar'
            with tarfile.open(p,'w') as t:
                for name,data in [('cache/test/mstcn/v/segments_steps_only.json',{'video_id':'v','segments':[]}),('cache/test/actionformer/v/candidates_all.json',[])]:
                    b=json.dumps(data).encode();m=tarfile.TarInfo(name);m.size=len(b);t.addfile(m,io.BytesIO(b))
            m,a,r=archive_rows(p,{'v'});self.assertEqual(set(m),{'v'});self.assertEqual(len(r),2)
    def test_clipping(self):
        self.assertEqual(clip([step('p',0,2)],1,3)[0]['s'],1)
        self.assertEqual(clip([step('p',0,2)],2,3),[])
if __name__=='__main__':unittest.main()
