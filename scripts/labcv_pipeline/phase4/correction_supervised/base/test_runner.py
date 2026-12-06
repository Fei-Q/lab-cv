import collections,hashlib,json,math,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from native_train import label_mask,expand,text_encoding,plans_for,encode
from supervision import serialize_target
from run_training import prepare_data,rank
from execution_data import compact,sha
from media_cache import FrameCache
from visual_media import probe,decode,FPS
from correction_eval import parse,corr_matches,case,aggregate_new

class FakeTokenizer:
    """Deterministic fake tokenizer: each special token is atomic; all other chars are single tokens."""
    is_fast=True
    specials={'<v>':10,'<s>':11,'</s>':12,'<|im_end|>':13}
    def convert_tokens_to_ids(self,s):return self.specials[s]
    def __call__(self,s,add_special_tokens=False,return_offsets_mapping=False):
        ids=[];off=[];i=0
        while i<len(s):
            k=next((t for t in self.specials if s.startswith(t,i)),None);n=len(k) if k else 1;ids.append(self.specials[k] if k else ord(s[i])+100);off.append((i,i+n));i+=n
        return dict(input_ids=ids,**({'offset_mapping':off} if return_offsets_mapping else {}))

class FakeProcessor:
    vision_start_token='<s>';video_token='<v>';vision_end_token='</s>';video_token_id=10
    tokenizer=FakeTokenizer()
    def _calculate_timestamps(self,inds,fps,patch):
        if len(inds)%2:inds=inds+[inds[-1]]
        return [(inds[i]+inds[i+1])/2/fps for i in range(0,len(inds),2)]
    def apply_chat_template(self,m,tokenize=False,add_generation_prompt=False):
        s=''
        for r in m:
            s+=r['role']+':\n'+''.join(c['text'] if c['type']=='text' else '<s><v></s>' for c in r['content'])+'<|im_end|>\n'
        return s+('assistant:\n' if add_generation_prompt else '')
    def __call__(self,text,videos,videos_kwargs,text_kwargs,**kw):
        import torch
        meta=videos_kwargs['video_metadata'];plans=[dict(width=v['width'],height=v['height'],frames=[dict(output=i) for i in v['frames_indices']]) for v in meta];ids=self.tokenizer(expand(self,text[0],plans))['input_ids'];grid=[[math.ceil(len(v['frames'])/2),v['height']//16,v['width']//16] for v in plans]
        return dict(input_ids=torch.tensor([ids]),attention_mask=torch.ones((1,len(ids)),dtype=torch.long),pixel_values_videos=torch.zeros((1,3)),video_grid_thw=torch.tensor(grid))

class TestRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data,cls.inv,cls.jobs,cls.hashes=prepare_data()
    def test_all_data_hashes_and_plans(self):
        self.assertEqual([len(self.data[k]) for k in ('train','valid','screen')],[1177,136,52]);self.assertEqual(len(self.jobs),166);self.assertEqual(sum(map(len,self.jobs.values())),81294)
    def test_mask_modes_expansion_processor(self):
        proc=FakeProcessor();r=next(iter(self.data['train'].values()));p=r['plans'][0];plans=[dict(p,frames=p['frames'][:3]),dict(p,frames=p['frames'][3:5])]
        class Cache:
            def load(self,vid,p):return np.zeros((len(p['frames']),p['height'],p['width'],3),np.uint8)
        for mode in ('full','partial_corrections','steps_direct_loss_only'):
            r=next(v for v in self.data['train'].values() if v['supervision']['mode']==mode);prompt={'system':'sys','user_text':'user text'};s=r['supervision'];b,meta=encode(proc,prompt,plans,Cache(),r['video_id'],s,65536);self.assertEqual(int((b['labels']!=-100).sum()),meta['supervised_tokens']);self.assertGreater(meta['step_tokens'],0);self.assertEqual(meta['correction_tokens'],[0 if not enabled else n for n,enabled in zip(meta['correction_tokens'],r['target']['correction_supervision_mask'])]);self.assertTrue(all(n>0 for n,enabled in zip(meta['correction_tokens'],r['target']['correction_supervision_mask']) if enabled));self.assertEqual(int(b['labels'][0,meta['eos_index']]),13)
            g,gmeta=encode(proc,prompt,plans,Cache(),r['video_id'],None,65536,128);self.assertEqual(g['input_ids'].shape[1],meta['input_tokens']);self.assertNotIn('labels',g)
    def test_correction_schema_and_match(self):
        for r in self.data['valid'].values():
            t=r['target']['target'];p,c,sv,cv,full=parse(compact(t),r['plans'][0]['interval']);self.assertTrue(full,r['id']);self.assertEqual(len(corr_matches(c,t['corrections'])),len(c))
        p,c,sv,cv,full=parse('{"steps":[]}',[0,10]);self.assertTrue(sv);self.assertFalse(full)
        p,c,sv,cv,full=parse('{"steps":[],"corrections":[{"op":"insert","from":[],"to":[],"evidence":[]}]}',[0,10]);self.assertFalse(cv)
    def test_lossless_cfr_cache_and_edited_order(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=d/'test.mp4';subprocess.run(['ffmpeg','-y','-v','error','-f','lavfi','-i','testsrc2=size=192x144:rate=30000/1001','-frames:v','24','-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(p)],check=True)
            info=probe(p);inds=[0,1,4,8,12,23];h=sha(p);r={'V':{'source_sha256':h,'native_frame_count':24}};inv={'V':{'video':str(p),'native_frames':24}};cache=FrameCache(d/'cache',inv,{'V':set(inds)},r,cap_gib=.1,reserve_gib=0);order=[8,1,8,23];plan={'width':768,'height':576,'frames':[{'source':i} for i in order]};a=cache.load('V',plan);decode(p,info,inds,768,576,d/'raw',h);raw=np.fromfile(d/'raw/frames.rgb',np.uint8).reshape(len(inds),576,768,3);np.testing.assert_array_equal(a,raw[[inds.index(i) for i in order]]);np.testing.assert_array_equal(cache.load('V',plan),a);self.assertEqual(cache.misses,1);self.assertEqual(cache.hits,1);cache2=FrameCache(d/'cache',inv,{'V':set(inds)},r,cap_gib=.1,reserve_gib=0);np.testing.assert_array_equal(cache2.load('V',plan),a);self.assertEqual(cache2.hits,1)
    def test_final_accumulation(self):
        import torch
        from modeling import normalize_grads
        p=torch.nn.Parameter(torch.tensor([2.]));(p*3).sum().backward();(p*7).sum().backward();normalize_grads([p],10);self.assertEqual(float(p.grad),1.)
if __name__=='__main__':unittest.main(verbosity=2)
