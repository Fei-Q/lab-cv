import json,math,os,re,tempfile,unittest,subprocess,shutil
from pathlib import Path
from a3_run import local_data,media_jobs,selected_output
from a3_score import target_results,target_summary
from a3_media import prompt,token_plan,encode
from visual_media import FPS,probe,decode,frame_plan
from execution_data import sha
from full_validate import snapshot
from visual_eval import metrics

class FakeTokenizer:
    def __call__(self,text,**kw):
        # One ID per ordinary character or special token; sufficient to exercise expansion and ordering.
        parts=re.findall(r'<\|video_pad\|>|.',text,re.S);return {'input_ids':[1 if p=='<|video_pad|>' else ord(p)+2 for p in parts]}
    def decode(self,ids,**kw):return ''.join('<|video_pad|>' if i==1 else chr(i-2) for i in ids)
class FakeProcessor:
    vision_start_token='<|vision_start|>';vision_end_token='<|vision_end|>';video_token='<|video_pad|>';image_token='<|image_pad|>';video_token_id=1
    tokenizer=FakeTokenizer()
    def apply_chat_template(self,messages,**kw):
        return '\n'.join(''.join(x['text'] if x['type']=='text' else self.vision_start_token+self.video_token+self.vision_end_token for x in m['content']) for m in messages)
    def _calculate_timestamps(self,idx,fps,merge):
        if len(idx)%2:idx.append(idx[-1])
        return [(a+b)/(2*fps) for a,b in zip(idx[::2],idx[1::2])]
    def __call__(self,text,videos,videos_kwargs,**kw):
        import torch
        s=text[0];grid=[];assert videos_kwargs['do_resize']==videos_kwargs['do_sample_frames']==False
        for v,m in zip(videos,videos_kwargs['video_metadata']):
            n,_,h,w=v.shape;assert n==len(m['frames_indices']);ts=self._calculate_timestamps(m['frames_indices'].copy(),m['fps'],2);grid.append([len(ts),h//16,w//16]);k=(h//32)*(w//32)
            # replace using temporary sentinel, like HF, so subsequent placeholders are not confused
            s=s.replace(self.vision_start_token+self.video_token+self.vision_end_token,''.join(f'<{t:.1f} seconds>'+self.vision_start_token+'@VIDEO@'*k+self.vision_end_token for t in ts),1)
        s=s.replace('@VIDEO@',self.video_token);ids=torch.tensor([self.tokenizer(s)['input_ids']]);return dict(input_ids=ids,attention_mask=torch.ones_like(ids),video_grid_thw=torch.tensor(grid),pixel_values_videos=torch.zeros(1))

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data,cls.plans,cls.req,cls.edits,cls.targets,cls.old=local_data()
    def test_archive_and_full_coverage(self):
        self.assertEqual(len(self.data),52);self.assertEqual(len(self.old['V1']),50);self.assertEqual(sum(len(p['inspection_passes']) for p in self.plans.values()),78);self.assertEqual(sum(len(b['clips']) for p in self.plans.values() for b in p['inspection_passes']),116);self.assertEqual(sum(map(len,self.targets.values())),186)
        self.assertEqual(metrics(list(self.old['B0'].values()),self.data)['step']['0.5']['matches'],118)
        if os.getenv('ARCHIVED_SOURCE'):
            mf,full=snapshot(Path(os.environ['ARCHIVED_SOURCE']));by={r['id']:r for r in full};self.assertTrue(all(self.data[i]==by[i] for i in self.data))
    def test_targets_and_original_denominators(self):
        g=target_summary([d for i,c in self.old['B0'].items() for d in target_results(self.data[i],c,self.targets[i])]);self.assertEqual(sum(q['recovery'][1] for q in g.values()),73);self.assertEqual(sum(q['rejection'][1] for q in g.values()),71);self.assertEqual(sum(q['recovery'][0]+q['rejection'][0] for q in g.values()),0)
    def test_revision_selection(self):
        a=dict(schema_valid=True,termination='eos',pass_number=1);b=dict(schema_valid=False,termination='eos',pass_number=2);c=dict(schema_valid=True,termination='generation_limit',pass_number=3)
        self.assertIs(selected_output([a,b,c]),a);self.assertIs(selected_output([b,c]),c)
    def test_prompt_does_not_leak_targets(self):
        p=self.plans['P4_VALID_0015_01'];r=self.data[p['id']];clips=[p['overview']]+p['inspection_passes'][0]['clips'];pr=FakeProcessor();s=prompt(pr,r,clips,'{"steps":[]}');self.assertEqual(s.count(pr.video_token),len(clips));self.assertNotIn('target_id',s);self.assertNotIn('reference_indices',s);self.assertNotIn('missing_local_label_present_global',s);self.assertNotIn('source_time_s',s);self.assertIn('Previous draft:',s);q=token_plan(pr,s,clips);self.assertEqual(q['visual_tokens'],sum(math.ceil(len(x['frames'])/2)*432 for x in clips))
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg unavailable')
    def test_multi_video_encode_mock_processor(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);f=d/'source.mp4';subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=128x96:rate=30000/1001','-frames:v','60','-c:v','libx264','-threads','1','-y',str(f)],check=True)
            info=probe(f);m=dict(timeline=[dict(source_start_frame=0,source_end_frame=30,output_start_frame=0,output_end_frame=30),dict(source_start_frame=20,source_end_frame=60,output_start_frame=30,output_end_frame=70)],window=[0,70/float(FPS)]);plans=[]
            for fps,interval in [(4,m['window']),(12,[.4,1.7]),(16,[1.2,2.1])]:plans.append(dict(fps=fps,width=128,height=96,interval=interval,timeline_frames=70,frames=frame_plan(dict(m,window=interval),fps)))
            decode(f,info,[x['source'] for p in plans for x in p['frames']],128,96,d/'128x96'/'test',sha(f));r={'prompt':{'system':'System','user_text':'Return JSON.\nEvidence:\n{"frames":[],"local":{}}'}};z,meta=encode(FakeProcessor(),r,plans,d,'test',1024,65536,'{"steps":[]}');self.assertEqual(len(meta['video_grid_thw']),3);self.assertEqual(meta['frames_per_video'],[len(x['frames']) for x in plans]);self.assertEqual(z['input_ids'].shape[1],meta['input_tokens']);self.assertTrue(any(b['source']<a['source'] for a,b in zip(plans[1]['frames'],plans[1]['frames'][1:])))
    def test_frame_cache_estimate(self):
        j=media_jobs(self.plans);self.assertEqual(len(j),22);self.assertEqual(sum(map(len,j.values())),6653)
if __name__=='__main__':unittest.main(verbosity=2)
