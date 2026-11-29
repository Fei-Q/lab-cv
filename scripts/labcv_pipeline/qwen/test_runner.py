import copy, json, unittest, os, tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from modeling import assistant_ce, normalize_grads
from train import schedule, check_stage, ids_from
from infer import restricted_record, BaselineDataset
from plan_validation import plan
from data import read_rows, index
from evaluate import evaluate
HERE=Path(__file__).resolve().parent
PILOT=Path(os.environ.get('LABCV_PILOT',HERE.parent/'labcv_dataset_v3_pilot/pilot_final'))
SOURCE=Path(os.environ.get('LABCV_SOURCE',HERE.parent))
CFG=json.loads((HERE/'train_config.json').read_text())
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.emb=torch.nn.Embedding(17,5);self.head=torch.nn.Linear(5,17,bias=False)
    def forward(self,input_ids,logits_to_keep,use_cache=False,**kw):
        from types import SimpleNamespace
        return SimpleNamespace(logits=self.head(self.emb(input_ids)[:,logits_to_keep,:]))

def sample(prompt,answer):
    x=torch.tensor([prompt+answer]);l=x.clone();l[:,:len(prompt)]=-100;return {'input_ids':x,'labels':l}

class TestRunner(unittest.TestCase):
    def test_selective_logits_equals_full_ce(self):
        torch.manual_seed(7);m=Tiny();a=sample([1,2,3],[6,7,8]);l,n=assistant_ce(m,a);full=F.cross_entropy(m.head(m.emb(a['input_ids']))[:,:-1,:].reshape(-1,17),a['labels'][:,1:].flatten(),ignore_index=-100,reduction='sum');self.assertEqual(n,3);torch.testing.assert_close(l,full)
        l.backward();g=[p.grad.clone() for p in m.parameters()];m.zero_grad();full.backward();[torch.testing.assert_close(p.grad,x) for p,x in zip(m.parameters(),g)]
    def test_global_token_weighted_gradient(self):
        torch.manual_seed(7);m=Tiny();a=sample([1,2],[3]);b=sample([3],[4,5,6,7]);num=0
        for x in (a,b):l,n=assistant_ce(m,x);l.backward();num+=n
        normalize_grads(m.parameters(),num);g=[p.grad.clone() for p in m.parameters()];m.zero_grad();l1,n1=assistant_ce(m,a);l2,n2=assistant_ce(m,b);((l1+l2)/(n1+n2)).backward();[torch.testing.assert_close(p.grad,x) for p,x in zip(m.parameters(),g)]
    def test_schedule(self):
        ids=[str(i) for i in range(500)];p=schedule(ids,CFG,'M1');self.assertEqual(len(p),189);self.assertEqual(sum(len(x[1]) for x in p),1500);self.assertEqual(sum(x[2] for x in p),3)
        for ep in range(3):self.assertEqual(sorted(k for i,b,s in p if i==ep for k in b),sorted(ids))
        self.assertEqual(p,schedule(ids,CFG,'M1'));q=schedule(ids[:32],CFG,'T0');self.assertEqual(len(q),50);self.assertTrue(q[-1][2]);self.assertEqual(len(schedule(ids[:7],CFG,'P0')),7)
    def test_p0_release_gate(self):
        e=index(read_rows(PILOT/'examples.jsonl'),'example_id');ids=ids_from(HERE/'p0_inspection_ids.json');self.assertEqual(set(check_stage('P0',ids,e,CFG,True)),set('ABCDEF'))
        with self.assertRaisesRegex(ValueError,'unreleased'):check_stage('P0',ids,e,CFG,False)
        with self.assertRaises(ValueError):check_stage('M1',ids,e,CFG,False)
    def test_baseline_projection(self):
        e=index(read_rows(PILOT/'examples.jsonl'),'example_id');r=index(read_rows(PILOT/'evidence_records.jsonl'),'record_id')
        for z in e.values():
            old=r[z['record_id']];before=copy.deepcopy(old);x=restricted_record(old,z);self.assertEqual(old,before);self.assertEqual(x['visual'],old['visual']);self.assertEqual(x['evidence']['protocol']['status'],'unavailable');self.assertEqual(x['evidence']['spatial']['status'],'unavailable');self.assertEqual(x['evidence']['mstcn']['status'],'unavailable')
            if z['family']=='D':self.assertEqual(len(x['evidence']['actionformer']['records']),1);self.assertIn(x['evidence']['actionformer']['records'][0]['id'],z['question'])
            else:self.assertEqual(x['evidence']['actionformer']['status'],'unavailable')
    def test_validation_plan(self):
        md=json.loads((SOURCE/'annotations_verb.json').read_text());p=plan(md);self.assertEqual(p['n_slots'],74);self.assertEqual(p['counts'],{'A':10,'B':10,'C':10,'D':10,'E':24,'F':10});self.assertEqual(len(p['participants']),5)
        for r in p['slots']:
            self.assertEqual(md['database'][r['video_id']]['subset'],'validation')
            if r['family']=='E':self.assertEqual(r['window_end_s']-r['window_start_s'],16);self.assertLessEqual(r['window_end_s'],md['database'][r['video_id']]['duration'])
        self.assertEqual(p,plan(md));ee=[(x['video_id'],x['window_start_s']) for x in p['slots'] if x['family']=='E'];self.assertEqual(len(ee),len(set(ee)))
    def test_eval_subset(self):
        e=read_rows(PILOT/'examples.jsonl')[0];k=e['example_id']
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'resp.jsonl';p.write_text(json.dumps({'example_id':k,'raw_response':json.dumps(e['target'])})+'\n');r=evaluate(PILOT,p,split='train',ids=[k]);self.assertEqual(r['n_examples'],1);self.assertEqual(r['valid'],1)
            with self.assertRaises(ValueError):evaluate(PILOT,p,split='train',ids=['unknown'])
if __name__=='__main__':unittest.main(verbosity=2)
