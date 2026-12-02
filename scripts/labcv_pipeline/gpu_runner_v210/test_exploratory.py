import unittest, types, json, zipfile, tempfile
from pathlib import Path
from collections import Counter
from labcv_v210_gpu_run import Run
class ExploratoryTests(unittest.TestCase):
    def test_dispatch_no_release_or_p0(self):
        r=object.__new__(Run);r.a=types.SimpleNamespace(mode='exploratory');calls=[]
        for n in ('checkout','setup_env','data_setup','exploratory_fit'):
            setattr(r,n,lambda n=n:calls.append(n))
        r.prepare_reviewed=lambda: self.fail('review bypass by fake release')
        r.train=lambda *a,**k:self.fail('P0 repeated')
        r.workflow();self.assertEqual(calls,['checkout','setup_env','data_setup','exploratory_fit'])
    def test_actual_annotation_allocation(self):
        p=Path('/mnt/data/train500_inspection.zip')
        if not p.exists():self.skipTest('development archive not available')
        with zipfile.ZipFile(p) as z: es=[json.loads(x) for x in z.read('train500/examples.jsonl').splitlines()]
        selected=[e for e in es if e['family']!='D' and e['supervision']['status']=='annotation_grounded_not_visually_reviewed']
        self.assertEqual(Counter(e['family'] for e in selected),{'A':50,'B':75,'C':75,'E':150,'F':75})
        self.assertEqual(len(es)-len(selected),75)
