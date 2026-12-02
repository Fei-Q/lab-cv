import unittest,zipfile,json,math
from pathlib import Path
from labcv_overlay import patch_boundary
ANCHOR="        require(abs(t-f['requested_time_s'])<=.5/float(fps)+1e-5,'sample not nearest native frame')"
CODE=patch_boundary('def test(t, f, fps, n, pts, start, end, r, require):\n    if True:\n'+ANCHOR)
NS={};exec(CODE,NS)
def check(t,requested,n,last,start=0,end=500,cached=True):
    def require(ok,msg):
        if not ok:raise ValueError(msg)
    class P:
        def __len__(self):return last+1
    f={'requested_time_s':requested}
    if cached:f['source_pts']=n*1001
    NS['test'](t,f,30000/1001,n,P(),start,end,{'video_id':'fixture'},require)
class TestBoundary(unittest.TestCase):
    def test_last_frame(self):check(231.231,231.25,6930,6930,end=231.26436666666666)
    def test_interior_wrong(self):
        with self.assertRaises(ValueError):check(231.231,231.25,6930,6931)
    def test_outside_duration(self):
        with self.assertRaises(ValueError):check(231.231,231.27,6930,6930,end=231.26436666666666)
    def test_uncached_terminal(self):
        with self.assertRaises(ValueError):check(231.231,231.25,6930,6930,cached=False)
    def test_normal(self):check(1,1.012,30,100)
    def test_all_archived_frame_plans(self):
        root=Path('/mnt/data');counts={}
        for split in ('train500','valid74'):
            path=root/(split+'_inspection.zip')
            if not path.exists():self.skipTest('Local archived draft fixtures unavailable')
            with zipfile.ZipFile(path) as z:
                manifest=json.loads(z.read(split+'/source_manifest.json')); records=list(map(json.loads,z.read(split+'/evidence_records.jsonl').splitlines()));exceptions=0
                for r in records:
                    for f in r['visual'].get('frames',[]):
                        if 'actual_time_s' not in f:continue
                        m=manifest['recordings'][r['video_id']]['dense']['detector_receipt']['timebase'];t=(f['source_pts']-m['first_pts'])*float(__import__('fractions').Fraction(f['time_base']));n=f['source_frame_index'];q=f['requested_time_s']
                        check(t,q,n,m['frame_count']-1,r['window']['start_s'],r['window']['end_s']);exceptions+=abs(t-q)>.5*1001/30000+1e-5
                counts[split]=exceptions
        self.assertEqual(counts,{'train500':7,'valid74':2})
if __name__=='__main__':unittest.main(verbosity=2)
