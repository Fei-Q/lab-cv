import json,math,os,unittest,copy,tarfile
from pathlib import Path
from continuation_plan import *
ROOT=Path(os.environ['TRAINER'])
PATCH=Path(__file__).parent
class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=build_plan(ROOT);cls.order=json.loads((ROOT/'data/train/epoch_order.json').read_text());cls.groups,cls.prefix=make_groups(cls.order,cls.plan)
    def test_exact_plan(self):self.assertEqual(self.plan,json.loads((PATCH/'filtered_plan.json').read_text()))
    def test_epoch_boundaries(self):
        self.assertEqual([self.prefix[i] for i in (0,111,148,272,396)],[0,888,1177,2167,3157]);self.assertEqual([len(self.groups[i-1]) for i in (148,272,396)],[1,6,6]);self.assertEqual([i for g in self.groups[:148] for i in g],self.order)
    def test_filter_no_duplication(self):
        kept=set(self.plan['retained_ids']);excluded=set(self.plan['excluded_ids']);self.assertEqual(len(kept),990);self.assertEqual(len(excluded),187);self.assertFalse(kept&excluded);self.assertEqual(kept|excluded,set(self.order))
        for epoch in self.plan['epoch_orders']:self.assertEqual(set(epoch),kept);self.assertEqual(len(epoch),990)
        self.assertNotEqual(*self.plan['epoch_orders'])
    def test_actual_archive_prefix(self):
        path=os.environ.get('STEP100_ARCHIVE')
        if not path:self.skipTest('archive not provided')
        with tarfile.open(path) as f:
            rows=[json.loads(x) for x in f.extractfile('microbatches.jsonl')];updates=[json.loads(x) for x in f.extractfile('updates.jsonl')]
        self.assertEqual([(x['step'],x['id']) for x in rows],[(s,i) for s,g in enumerate(self.groups[:updates[-1]['step']],1) for i in g]);self.assertEqual([x['presentations'] for x in updates],self.prefix[1:updates[-1]['step']+1])
    def test_scheduler_and_optimizer_resume(self):
        import torch
        def factory(opt,warmup,total):
            # Same lambda used by HF get_cosine_schedule_with_warmup, for CPU-only test.
            def f(s):return s/max(1,warmup) if s<warmup else max(0.,.5*(1+math.cos(math.pi*(s-warmup)/max(1,total-warmup))))
            return torch.optim.lr_scheduler.LambdaLR(opt,f)
        def setup():
            p=torch.nn.Parameter(torch.tensor([1.]));o=torch.optim.AdamW([p],lr=2e-5);return p,o
        def step(p,o,s):o.zero_grad();(p.square().sum()).backward();o.step();s.step()
        p,o=setup();s=factory(o,8,148)
        for i in range(148):step(p,o,s)
        self.assertEqual(s.last_epoch,148);self.assertEqual(o.param_groups[0]['lr'],0.)
        moments={k:v.clone() for k,v in o.state[p].items()};s=reset_schedule(o,factory)
        for k,v in moments.items():self.assertTrue(torch.equal(v,o.state[p][k]))
        self.assertEqual(s.last_epoch,0)
        for i in range(13):step(p,o,s)
        self.assertAlmostEqual(o.param_groups[0]['lr'],PEAK)
        for i in range(111):step(p,o,s)
        self.assertEqual(s.last_epoch,124)
        cp=(p.detach().clone(),copy.deepcopy(o.state_dict()),copy.deepcopy(s.state_dict()))
        q,o2=setup();q.data.copy_(cp[0]);s2=reset_schedule(o2,factory);o2.load_state_dict(cp[1]);s2.load_state_dict(cp[2]);self.assertEqual(s2.last_epoch,124)
        for i in range(124):
            self.assertEqual(o.param_groups[0]['lr'],o2.param_groups[0]['lr']);step(p,o,s);step(q,o2,s2)
        self.assertTrue(torch.equal(p,q));self.assertEqual(s2.last_epoch,248);self.assertEqual(o2.param_groups[0]['lr'],0.)
if __name__=='__main__':unittest.main(verbosity=2)
