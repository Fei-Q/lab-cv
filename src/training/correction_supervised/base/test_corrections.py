import unittest, json, pathlib, collections
from prepare_corrections import derive,video,frame_plan,rows,read,sha,material,OPS
from verify_tokens_vm import messages
ROOT=pathlib.Path(__file__).parent;D=ROOT/'data'

def row(pred,ref,actions=True):
    x={'interval':[0,24],'local':{'step_candidates':[dict(label=l,start_s=s,end_s=e) for l,s,e in pred]}}
    y={'target':{'steps':[dict(step=l,time=[s,e],objects=None,desc=None,flag=None) for l,s,e in ref]}}
    p={'reference':[dict(step=dict(label=l,start_s=s,end_s=e),operations=[dict(id=f'R{i}',source_ref=f'line{i}',start_s=s,end_s=min(e,s+.5),verb='put',manipulated_object='micro_tube',affected_object='vortex_mixer')] if actions else []) for i,(l,s,e) in enumerate(ref)]}
    return x,y,p

class TestCorrections(unittest.TestCase):
    def assert_ops(self,p,r,ops):
        x,y,z=row(p,r);t,a=derive(x,y,z);self.assertEqual([c['op'] for c in t['corrections']],ops);self.assertEqual(t['steps'],y['target']['steps']);return t,a
    def test_insert(self):
        t,a=self.assert_ops([], [('vortex',3,5)],['insert']);self.assertEqual(t['corrections'][0]['from'],[]);self.assertTrue(t['corrections'][0]['evidence'])
    def test_remove_unsupported(self):
        t,a=self.assert_ops([('vortex',3,5)],[],['remove']);self.assertTrue(a['corrections'][0]['weak']);self.assertEqual(t['corrections'][0]['evidence'],[])
    def test_modify_both(self):
        t,a=self.assert_ops([('spindown',3,6)],[('vortex',2.5,5)],['modify']);self.assertEqual(a['corrections'][0]['change'],'label_and_time')
    def test_modify_time(self):
        t,a=self.assert_ops([('vortex',3,6)],[('vortex',2,6)],['modify']);self.assertEqual(a['corrections'][0]['change'],'time')
    def test_retention(self):self.assert_ops([('vortex',3.1,5.1)],[('vortex',3,5)],[])
    def test_merge(self):self.assert_ops([('pipetting',3,5),('pipetting',5,7)],[('pipetting',3,7)],['merge'])
    def test_split(self):self.assert_ops([('spindown',3,7)],[('vortex',3,5),('spindown',5,7)],['split'])
    def test_duplicate(self):self.assert_ops([('vortex',3,5),('vortex',3,5)],[('vortex',3,5)],['remove'])
    def test_evidence_is_reference_only(self):
        x,y,z=row([], [('vortex',3,5)],False);t,a=derive(x,y,z);self.assertEqual(t['corrections'][0]['evidence'],[]);self.assertTrue(a['corrections'][0]['weak'])
    def test_virtual_repeat(self):
        m=dict(window=[0,3],timeline=[dict(output_start_frame=0,output_end_frame=30,source_start_frame=0),dict(output_start_frame=30,output_end_frame=60,source_start_frame=0),dict(output_start_frame=60,output_end_frame=90,source_start_frame=30)])
        f=frame_plan(m,12);self.assertTrue(any(b['source']<a['source'] for a,b in zip(f,f[1:])));self.assertTrue(all(b['output']>a['output'] for a,b in zip(f,f[1:])))
    def test_full_package(self):
        ed={x['media_id']:x for x in rows(D/'edit_manifests.jsonl')};sets={};clips=collections.Counter();expected={'train':1177,'valid':136}
        for split,n in expected.items():
            ts={r['example_id']:r for r in rows(D/split/'targets.jsonl')};ps={r['example_id']:r for r in rows(D/split/'video_plans.jsonl')};aud={r['example_id']:r for r in rows(D/split/'correction_audit_evaluator_only.jsonl')};ep={r['example_id']:r for r in rows(D/split/'video_plans_evaluator_only.jsonl')};pr={r['example_id']:r for r in rows(D/split/'prompts.jsonl')};self.assertEqual(len(ts),n);self.assertEqual(set(ts),set(ps));self.assertEqual(set(ts),set(aud));self.assertEqual(set(ts),set(pr));sets[split]={r['video_id'] for r in ps.values()}
            for i,r in ts.items():
                self.assertEqual(set(r['target']),{'corrections','steps'});self.assertEqual(r['correction_supervision_mask'],[not c['weak'] for c in aud[i]['corrections']]);self.assertEqual(ps[i]['overview']['fps'],4);self.assertEqual(ed[ps[i]['media_id']]['split'],split)
                for v in ps[i]['clips']:self.assertEqual(set(v),{'interval','fps','width','height','frame_count','visual_tokens','frame_plan_sha256'});self.assertIn(v['fps'],(12,16))
                text=json.dumps(messages(pr[i],[ps[i]['overview']]+ps[i]['clips']));self.assertNotIn('evidence_provenance',text);self.assertNotIn('target_index',text);self.assertNotIn('source_ref',text)
                for c in ep[i]['clips']:clips[c['category']]+=1
                if ep[i]['reason']=='shared_evidence_pair_overview_only':self.assertFalse(ps[i]['clips'])
            if split=='train':self.assertEqual(set(read(D/split/'epoch_order.json')),set(ts));self.assertEqual(len(read(D/split/'epoch_order.json')),n)
        self.assertFalse(sets['train']&sets['valid']);self.assertEqual(clips['confirm'],clips['error']//4);self.assertEqual(len(read(D/'valid'/'screen_ids.json')),52)

if __name__=='__main__':unittest.main(verbosity=2)
