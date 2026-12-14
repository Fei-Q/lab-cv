import collections as C, csv, hashlib, json, unittest
from pathlib import Path
from prepare_corrections import rows, read, sha, dump, frame_plan
from supervision import serialize_target,mask_overlapping_offsets
from finalize_inputs import reliability, indexed
D=Path(__file__).parent/'data'; ROOT=D.parent

class TestFinalInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts=indexed(D/'train'/'targets.jsonl');cls.au=indexed(D/'train'/'correction_audit_evaluator_only.jsonl');cls.ps=indexed(D/'train'/'video_plans.jsonl');cls.sup=indexed(D/'train'/'supervision.jsonl');cls.ep=indexed(D/'train'/'video_plans_evaluator_only.jsonl');cls.order=read(D/'train'/'epoch_order.json');cls.summary=read(D/'training_input_summary.json');cls.ed={r['media_id']:r for r in rows(D/'edit_manifests.jsonl')}
    def test_overlay_exact(self):
        p=read(ROOT/'provenance'/'visual_audit'/'summary.json');self.assertEqual(sha(D/'train'/'targets.jsonl'),p['new_targets_sha256']);self.assertEqual(sum(sum(r['correction_supervision_mask']) for r in self.ts.values()),1059)
        found=set()
        for i,r in self.au.items():
            for j,c in enumerate(r['corrections']):
                if 'visual_audit' in c:found.add((i,j));self.assertTrue(self.ts[i]['correction_supervision_mask'][j]);self.assertTrue(c['original_weak'])
        patch=rows(ROOT/'provenance'/'visual_audit'/'mask_patch.jsonl');self.assertEqual(found,{(r['example_id'],r['correction_index']) for r in patch});self.assertEqual(len(found),29)
    def test_exact_order(self):
        self.assertEqual(len(self.order),1177);self.assertEqual(set(self.order),set(self.ts));self.assertEqual(list(self.sup),self.order);self.assertEqual(self.summary['planned_updates'],148)
        for a,b in zip(self.order,self.order[1:]):self.assertNotEqual(self.ps[a]['video_id'],self.ps[b]['video_id'])
        for s in self.summary['partitions']:
            ids=self.order[s['start']-1:s['end']];self.assertEqual(C.Counter(reliability(self.ts[i]) for i in ids),s['reliability'])
            self.assertEqual(len(ids),s['examples']);self.assertGreater(s['previously_unseen'],0)
        r=read(D/'train'/'optional_replay_priority.json');self.assertEqual(len(r),733);self.assertEqual(len(set(r)),len(r));self.assertTrue(all(any(self.ts[i]['correction_supervision_mask']) for i in r))
    def test_serialization_and_masks(self):
        for i,r in self.ts.items():
            s=self.sup[i];self.assertEqual({k:v for k,v in s.items() if k!='example_id'},serialize_target(r));self.assertEqual(json.loads(s['answer_text']),r['target']);self.assertEqual(s['answer_sha256'],hashlib.sha256(s['answer_text'].encode()).hexdigest());m=s['masked_char_spans'];cs=s['correction_entry_spans'];self.assertEqual(len(cs),len(r['correction_supervision_mask']));self.assertEqual(json.loads(s['answer_text'][slice(*s['steps_span'])]),r['target']['steps'])
            for (a,b),enabled,c in zip(cs,r['correction_supervision_mask'],r['target']['corrections']):
                self.assertEqual(json.loads(s['answer_text'][a:b]),c)
                if enabled:self.assertFalse(any(x<b and y>a for x,y in m))
                else:self.assertTrue(any(x<=a and y>=b for x,y in m))
            self.assertTrue(all(y<=s['steps_span'][0] for x,y in m))
            if not cs:self.assertEqual(m,[])
            if cs and not any(r['correction_supervision_mask']):self.assertEqual(s['mode'],'steps_direct_loss_only')
    def test_offset_overlap(self):
        self.assertEqual(mask_overlapping_offsets([(0,0),(1,3),(4,6),(6,8),(8,9),(9,10)],4,[[2,5]]),[False,False,False,True,True,False])
    def test_clips_and_frames(self):
        inventory=read(D/'recording_inventory.json');count=C.Counter();pairs=0
        for i,p in self.ps.items():
            q=self.ep[i];m=self.ed[p['media_id']];self.assertEqual(m['split'],'train');self.assertEqual(p['overview']['interval'],m['window']);self.assertEqual(p['overview']['fps'],4)
            self.assertEqual(len(p['clips']),len(q['clips']));self.assertLessEqual(sum(z['visual_tokens'] for z in [p['overview']]+p['clips']),45000);self.assertLessEqual(q['estimated_total_tokens'],65536)
            for z in [p['overview']]+p['clips']:
                self.assertEqual((z['width'],z['height']),(768,576));f=frame_plan(dict(m,window=z['interval']),z['fps']);self.assertEqual(len(f),z['frame_count']);self.assertEqual(hashlib.sha256(dump(f).encode()).hexdigest(),z['frame_plan_sha256']);self.assertTrue(all(0<=x['source']<inventory[p['video_id']]['native_frames'] for x in f))
            for z in q['clips']:
                count[z['category']]+=1
                if z['category']=='error':self.assertTrue(self.ts[i]['correction_supervision_mask'][z['target_index']])
            if q['reason']=='shared_evidence_pair_overview_only':pairs+=1;self.assertEqual(p['clips'],[])
        self.assertEqual(pairs,190);self.assertEqual(count['confirm'],count['error']//4);self.assertEqual(count,self.summary['train_plan_stats']['clips_by_category'])
    def test_unchanged_validation(self):
        for f,h in self.summary['validation_files_unchanged'].items():self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(sha(D/'train'/'prompts.jsonl'),self.summary['prompt_sha256'])
        self.assertFalse({r['video_id'] for r in self.ps.values()} & {r['video_id'] for r in rows(D/'valid'/'video_plans.jsonl')})

if __name__=='__main__':unittest.main(verbosity=2)
