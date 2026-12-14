"""Local CPU tests; run with PYTHONPATH pointed at the original training runner."""
import collections, tempfile, unittest, math, copy
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from gpu_speed import batched_sdpa, FeatureCache, clip_keys, gradient_comparison, equivalent
from run_training import compatible_manifest, ORIGINAL_RUNNER_SHA256
from execution_data import sha

class Tests(unittest.TestCase):
    def test_batched_attention_isolation(self):
        torch.manual_seed(12)
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__();self.num_heads=2;self.scaling=4**-.5;self.qkv=torch.nn.Linear(8,24);self.proj=torch.nn.Linear(8,8)
        m=Attention();h=torch.randn(35,8);cu=torch.arange(0,36,5);c=torch.randn(35,1,4);s=torch.randn(35,1,4)
        def rotary(q,k,c,s):return q*c+s,k*c+s
        def attn(m,q,k,v,attention_mask,scaling,dropout,is_causal):return F.scaled_dot_product_attention(q,k,v,scale=scaling,is_causal=is_causal).transpose(1,2).contiguous(),None
        q,k,v=m.qkv(h).reshape(len(h),3,2,4).unbind(1);q,k=rotary(q,k,c,s)
        ref=m.proj(torch.cat([attn(m,a.transpose(0,1).unsqueeze(0),b.transpose(0,1).unsqueeze(0),d.transpose(0,1).unsqueeze(0),None,m.scaling,0.,False)[0].reshape(5,8) for a,b,d in zip(q.split(5),k.split(5),v.split(5))]))
        for chunk in (1,2,4,8):torch.testing.assert_close(batched_sdpa(m,h,cu,(c,s),chunk,rotary,attn),ref,rtol=1e-5,atol=1e-6)
        with self.assertRaises(ValueError):batched_sdpa(m,h,torch.tensor([0,4,35]),(c,s),4,rotary,attn)
    @staticmethod
    def record(vid,clips):
        return dict(video_id=vid,plans=[dict(width=768,height=576,frames=[{'source':i} for i in frames]) for frames in clips])
    def test_clip_keys(self):
        a=self.record('A',[[1,2,2],[7,9]]);b=self.record('A',[[1,2,2],[9,7]]);c=self.record('B',[[1,2,2]])
        self.assertEqual(clip_keys(a)[0],clip_keys(b)[0]);self.assertNotEqual(clip_keys(a)[1],clip_keys(b)[1]);self.assertNotEqual(clip_keys(a)[0],clip_keys(c)[0])
    def test_cache_reconstruction_and_order(self):
        a=self.record('V',[[1,2],[3,4]]);b=self.record('V',[[3,4],[5,6]]);c=self.record('V',[[5,6],[5,6]])
        fc=FeatureCache(.01,[a,b,c],reserve_gib=0);v=SimpleNamespace(training=False,spatial_merge_size=2,deepstack_visual_indexes=[1,2,3]);grid=torch.tensor([[1,36,48],[1,36,48]])
        x,y,z=[torch.arange(1728,dtype=torch.float32).reshape(-1,1)+i*2000 for i in range(3)]
        calls=[]
        def original(pixels,grid_thw):
            calls.append(len(grid_thw));main=pixels.reshape(-1,4).mean(1).unsqueeze(1);return main,[main+1,main+2,main+3]
        def check(record,j,pixels):
            ref=original(pixels,grid);fc.begin(record,j);out=fc.call(original,v,pixels,grid);fc.end();torch.testing.assert_close(out[0],ref[0]);self.assertEqual(len(out[1]),3)
            for a,b in zip(out[1],ref[1]):torch.testing.assert_close(a,b)
        check(a,0,torch.cat([x,y]));self.assertEqual(fc.hits,0);self.assertEqual(len(fc.items),1)
        check(b,1,torch.cat([y,z]));self.assertEqual(fc.hits,1);self.assertEqual(calls[-1],1);self.assertEqual(len(fc.items),1)
        before=len(calls);check(c,2,torch.cat([z,z]));self.assertEqual(fc.hits,3);self.assertEqual(len(calls),before+1);self.assertEqual(fc.bytes,0)
    def test_cache_capacity_and_future_use(self):
        fc=FeatureCache(1e-6, reserve_gib=0);fc.future['a'].append(1);fc.future['b'].append(20);fc.future['c'].append(2);x=torch.zeros(64)
        fc.retain('a',[1,36,48],(x,x,x,x));self.assertIn('a',fc.items)
        fc.retain('b',[1,36,48],(x,x,x,x));self.assertNotIn('b',fc.items);self.assertLessEqual(fc.bytes,fc.cap)
        fc.retain('c',[1,36,48],(x,x,x,x));self.assertNotIn('c',fc.items)
    def test_equivalence_guard(self):
        ref=dict(gradient=torch.tensor([1.,2.,3.]),loss=.2,tokens=50);candidate=dict(gradient=torch.tensor([1.,2.,3.]),loss=.201,tokens=50)
        self.assertTrue(equivalent(ref,candidate)['equivalent']);candidate['gradient']=torch.tensor([3.,2.,1.]);self.assertFalse(equivalent(ref,candidate)['equivalent'])
    def test_manifest_rejects_other_changes(self):
        from unittest.mock import patch
        orig={'code_hashes':{'run_training.py':ORIGINAL_RUNNER_SHA256,'modeling.py':'pinned'},'cache_gib':48,'config':{'lr':2e-5},'order':['a','b']};new=copy.deepcopy(orig);new['cache_gib']=110;new['code_hashes'].update({'run_training.py':'updated','gpu_speed.py':'helper'})
        with patch('run_training.sha',return_value=ORIGINAL_RUNNER_SHA256):
            self.assertEqual(compatible_manifest(orig,new,Path('/tmp')),orig)
            for change in ('order','config','other_code'):
                bad=copy.deepcopy(new)
                if change=='order':bad['order'].reverse()
                elif change=='config':bad['config']['lr']=9e-5
                else:bad['code_hashes']['modeling.py']='different'
                with self.assertRaises(ValueError):compatible_manifest(orig,bad,Path('/tmp'))
if __name__=='__main__':unittest.main(verbosity=2)
