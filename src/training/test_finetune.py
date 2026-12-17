"""CPU-only tests. Set LABCV_TRAINER to run the original-data integration test."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import finetune as f

class Tests(unittest.TestCase):
    def test_schedule_and_filter(self):
        train={str(i):{'supervision':{'mode':'steps_direct_loss_only' if i==0 else 'full'}} for i in range(6)}
        groups=f.make_groups(train,2,3,10,46,'filtered')
        self.assertEqual([len(g) for g in groups],[3,2,3,2])
        self.assertEqual(set(sum(groups[:2],[])),set('12345'))
        self.assertEqual(groups,f.make_groups(train,2,3,10,46,'filtered'))
        self.assertEqual(len(f.make_groups(train,3,3,1,46,'all')),1)
        with self.assertRaises(ValueError): f.make_groups(train,1,1,1,46,'filtered',['0'])
        self.assertEqual(f.make_groups(train,1,2,1,46,'all',['0']),[['0']])
    def test_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/'train'/'a.mp4';p.parent.mkdir();p.touch()
            inv={'a':{'split':'train'},'b':{'split':'valid'}}
            paths,missing=f.media_paths(inv,[{'video_id':'a'},{'video_id':'b'},{'video_id':'b'}],root)
            self.assertEqual(paths['a'],p);self.assertEqual(missing,['valid/b.mp4'])
            self.assertEqual(f.resolve(root,'other','default'),root/'other')
            self.assertEqual(f.resolve(root,None,'default'),root/'default')
    def test_bad_hash_and_missing_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'bad';p.write_text('bad')
            with self.assertRaises(ValueError): f.check(p,'0'*64)
            path,hashes=f.select_adapter(root,'E5',None)
            self.assertEqual(path,root/'checkpoints/E5/adapter');self.assertIsNone(hashes)
    @unittest.skipUnless(os.getenv('LABCV_TRAINER'),'Set LABCV_TRAINER to exact authorized trainer')
    def test_original_data(self):
        trainer=Path(os.environ['LABCV_TRAINER']).resolve()
        with tempfile.TemporaryDirectory() as d:
            a=f.make_parser().parse_args(['--data-root',d,'--trainer',str(trainer),'--max-updates','124','--accumulation','8'])
            plan,data,inventory,paths,_,_,_=f.prepare(a)
            self.assertEqual((plan['train_cases'],plan['filtered_cases'],plan['valid_cases']),(1177,990,136))
            self.assertEqual((plan['optimizer_updates'],plan['presentations']),(124,990))
            self.assertEqual(len(plan['groups'][-1]),6)
            self.assertEqual(len({i for group in plan['groups'] for i in group}),990)
            self.assertFalse(set(plan['valid_ids']) & {i for group in plan['groups'] for i in group})
            self.assertTrue(plan['missing_recordings'])
            self.assertFalse(Path(d,'runs').exists())
            with self.assertRaises(FileNotFoundError): f.train(a,(plan,data,inventory,paths,Path(d),None,Path(d)))

if __name__=='__main__': unittest.main()
