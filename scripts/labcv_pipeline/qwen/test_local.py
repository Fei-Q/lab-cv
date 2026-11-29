"""CPU tests. Dense fixture uses synthetic arrays solely to test parsing and rejection paths."""
import json,tempfile,unittest,math
from fractions import Fraction
from pathlib import Path
import numpy as np
from jsonschema import Draft202012Validator
from build import Dense, norm_box, frame_plan, tiou, project_interval, validate_refs, sha, dump, load, HERE
from render_examples import read_jsonl,render

class TestBuilder(unittest.TestCase):
    def test_interval(self):
        self.assertEqual(project_interval({'start_s':1,'end_s':3},2,4),{'start_s':0.,'end_s':1.,'start_truncated':True,'end_truncated':False})
        self.assertAlmostEqual(tiou({'start_s':1,'end_s':3},{'start_s':2,'end_s':4}),1/3)
    def test_box(self):
        self.assertEqual(norm_box([0,0,1920,1440],1920,1440),[0,0,1000,1000]);self.assertIsNone(norm_box([10,10,10,20],1920,1440))
    def test_dense_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);vid='P02_01_02';nsource=30;duration=nsource*1001/30000;n=math.ceil(duration*8);ix=np.array([min(round(k/8*30000/1001),nsource-1) for k in range(n)]);pts=ix*1001;off=np.arange(n+1);bbox=np.tile([10,10,100,100],(n,1));common={'source_frame_index':ix,'source_pts':pts,'frame_offsets':off,'bbox_xyxy_px':bbox,'class_id':np.zeros(n,dtype=np.uint8),'elapsed_s':np.ones(n,dtype=np.float32)};m={'video_id':vid,'frame_count':nsource,'duration_s':duration,'fps':'30000/1001','time_base':'1/30000','first_pts':0,'image_wh':[1920,1440]};r={'split':'train','video_id':vid,'timebase':m,'detector_fingerprint':'synthetic','source_video_sha256':'synthetic','n_frames':n,'n_candidates':n};d=root/'train'/'detections'/vid;t=root/'train'/'tracks'/vid;d.mkdir(parents=True);t.mkdir(parents=True);np.savez_compressed(d/'data.npz',**common,score_native=np.full(n,.8,dtype=np.float32));r['data_sha256']=sha(d/'data.npz');dump(d/'receipt.json',r);q={**r,'n_tracks_observations':n,'tracker_fingerprint':'synthetic','detector_data_sha256':r['data_sha256']};np.savez_compressed(t/'data.npz',**common,track_id=np.ones(n,dtype=np.int64),matched_native_candidate_index=np.zeros(n,dtype=np.int32));q['data_sha256']=sha(t/'data.npz');dump(t/'receipt.json',q);meta={'frame':nsource,'duration':duration};x=Dense(root,vid,['left_hand','right_hand'],meta);self.assertEqual(x.predictions(0)[0]['track_ref'],f'{vid}:0:1');self.assertEqual(x.frame(0)['source_pts'],0);self.assertEqual(x.frame(1)['source_frame_index'],ix[1]);
            # Matched index points outside its frame's raw candidate range: even a recomputed hash must fail.
            np.savez_compressed(t/'data.npz',**common,track_id=np.ones(n,dtype=np.int64),matched_native_candidate_index=np.ones(n,dtype=np.int32));q['data_sha256']=sha(t/'data.npz');dump(t/'receipt.json',q)
            with self.assertRaises(AssertionError):Dense(root,vid,['left_hand','right_hand'],meta)
            (t/'receipt.json').unlink();(d/'data.npz').write_bytes(b'bad')
            with self.assertRaises(AssertionError):Dense(root,vid,['left_hand','right_hand'],meta)
    def test_nominal_plan(self):
        p=frame_plan(0,4,{'fps':8},{'duration':10,'frame':300},None,None);self.assertEqual(len(p),32);self.assertTrue(all('actual_time_s' not in f for f in p));self.assertTrue(all(f['status']=='nominal_cfr_plan_pending_decode' for f in p))
    def test_pilot_integrity(self):
        p=HERE/'pilot_final';recs={r['record_id']:r for r in read_jsonl(p/'evidence_records.jsonl')};examples=read_jsonl(p/'examples.jsonl');prompts={r['example_id']:r for r in read_jsonl(p/'prompt_views.jsonl')};self.assertEqual(len(examples),49);self.assertEqual(len(recs),56);self.assertEqual(len(prompts),49)
        validators={n:Draft202012Validator(load(HERE/'schemas'/f'{n}.schema.json')) for n in ('evidence_record','example','output')}
        for r in recs.values():
            validators['evidence_record'].validate(r);self.assertEqual(r['split'],'train');self.assertNotIn('target',r);self.assertNotIn('supervision',r)
            for name in ('actionformer','mstcn','spatial'):
                if r['evidence'][name]['status'] in ('pending','unavailable'):self.assertNotIn('records',r['evidence'][name])
        for e in examples:
            validators['example'].validate(e);validators['output'].validate(e['target']);validate_refs(e['target']);r=recs[e['record_id']];self.assertFalse(e['eligibility']['sft_ready']);self.assertEqual(set(e['target']),set(e['requested_components']));self.assertEqual(e['split'],'train');self.assertEqual(e['record_id'],prompts[e['example_id']]['record_id']);ptext=prompts[e['example_id']]['user_text'];self.assertNotIn('source_refs',ptext);self.assertNotIn('annotation_match_tiou',ptext);self.assertNotIn('sha256',ptext);self.assertNotIn('v1_train_fpv.json:annotation',ptext)
            for k in ('actions','steps','intervals'):
                for x in e['target'].get(k,[]):
                    if 'start_s' in x:self.assertTrue(0<=x['start_s']<x['end_s']<=r['window']['duration_s']+1e-6)
            if e['family']=='D':
                self.assertEqual(e['supervision']['status'],'review_required');aids={a['id'] for a in r['evidence']['actionformer']['records']};self.assertTrue(all(x['candidate_ref'] in aids for x in e['target']['verification']))
        for row in load(p/'previews/manifest.json'):
            if row['kind']=='original_annotated_jpeg':self.assertEqual(sha(p/'previews'/row['file']),row['sha256'])
            else:
                for f in row['frames']:self.assertEqual(sha(p/'previews'/f['file']),f['sha256'])
    def test_projection_no_ground_truth(self):
        p=HERE/'pilot_final';r=read_jsonl(p/'evidence_records.jsonl')[0];e=next(e for e in read_jsonl(p/'examples.jsonl') if e['record_id']==r['record_id']);a=render(r,e,{});e={**e,'target':{'objects':[{'id':'SECRET_TARGET_SENTINEL'}]},'supervision':{'source_refs':['SECRET_PROVENANCE_SENTINEL']}};self.assertEqual(a,render(r,e,{}))

if __name__=='__main__':unittest.main(verbosity=2)
