"""CPU readiness regressions; synthetic reviewer/processor receipts are TEST FIXTURES ONLY."""
import copy, json, os, tempfile, unittest
from pathlib import Path
from build import load,dump,jsonl,sha
from data import read_rows,index,Dataset
from materialize_dataset import training_plan,DEFAULT_COUNTS,ids_for
from repair_validation_plan import propose
from release_dataset import review_packets,apply_review,release,load_release,hashes,validate_primary_plan
from evaluate import validate_output,evaluate
from compare_paired import compare
HERE=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('LABCV_SOURCE','/mnt/data'))
VALID=Path(os.environ.get('LABCV_VALID_INSPECTION',HERE.parent/'validation_inspection_final'))
TRAIN=Path(os.environ.get('LABCV_TRAIN_INSPECTION',HERE.parent/'train_inspection_subset'))
VOCAB=SOURCE/'finebio_vocabulary_v1.json'

class Readiness(unittest.TestCase):
    def test_plan_allocation_determinism(self):
        m=load(SOURCE/'annotations_verb.json');c=load(SOURCE/'v1_train_fpv.json');p=training_plan(m,c,DEFAULT_COUNTS);self.assertEqual(p,training_plan(m,c,DEFAULT_COUNTS));self.assertEqual(len(p['slots']),500);self.assertEqual(p['counts'],DEFAULT_COUNTS);self.assertTrue(set(x['video_id'] for x in p['slots'])<=set(ids_for(m,'train')));self.assertEqual(len({(x['video_id'],x['window_start_s']) for x in p['slots'] if x['family']=='E'}),150)
        q=training_plan(m,c,dict(zip('ABCDEF',(5,7,7,7,15,7))),e_atomic_fraction=.4);self.assertEqual(sum(x['family']=='E' and x['variant']=='atomic' for x in q['slots']),6)
    def test_validation_image_repair(self):
        p=load(HERE/'validation_plan_74.json');q=propose(p,load(SOURCE/'v1_valid_fpv.json'),load(SOURCE/'annotations_verb.json'));self.assertEqual(len(q['substitutions']),2);self.assertEqual([x for x in q['slots'] if x['family']!='A'],[x for x in p['slots'] if x['family']!='A']);validate_primary_plan(p)
        with self.assertRaisesRegex(ValueError,'explicit approval'):validate_primary_plan(q)
    def test_real_materialized_validation(self):
        es=index(read_rows(VALID/'examples.jsonl'),'example_id');rs=index(read_rows(VALID/'evidence_records.jsonl'),'record_id');p=load(HERE/'validation_plan_74.json');self.assertEqual(len(es),63)
        for s in p['slots']:
            if s['family']=='E':
                r=rs[es[s['slot_id']]['record_id']];self.assertEqual((r['window']['start_s'],r['window']['end_s']),(s['window_start_s'],s['window_end_s']))
        for e in es.values():
            r=rs[e['record_id']];self.assertEqual(e['split'],'valid');self.assertFalse(e['eligibility']['sft_ready']);validate_output(e['target'],e,r)
            for name in ('spatial','actionformer','mstcn'):
                if r['evidence'][name]['status']=='pending':self.assertNotIn('records',r['evidence'][name])
        self.assertEqual(sum(e['family']=='D' for e in es.values()),1)
    def test_real_training_subset(self):
        es=read_rows(TRAIN/'examples.jsonl');rs=index(read_rows(TRAIN/'evidence_records.jsonl'),'record_id');self.assertEqual(len(es),27);self.assertEqual(set(e['family'] for e in es),set('ABCDEF'))
        for e in es:validate_output(e['target'],e,rs[e['record_id']]);self.assertFalse(e['eligibility']['sft_ready'])
    def test_review_stale_and_D_gate(self):
        d=next(x for x in review_packets(VALID) if x['family']=='D');d.update(decision='accept_annotation',reviewer='TEST_FIXTURE',basis='reviewed_batch_policy',notes='synthetic test, never actual review')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);before=hashes(VALID)
            with self.assertRaisesRegex(ValueError,'actual visual review'):apply_review(VALID,[d],root/'bad')
            d.update(input_digest='wrong');
            with self.assertRaisesRegex(ValueError,'stale review'):apply_review(VALID,[d],root/'stale')
            self.assertEqual(hashes(VALID),before)
    def test_release_hash_and_processor_gate(self):
        # Fully synthetic release test, using a real schema-compatible image example as shape fixture.
        e=next(e for e in read_rows(TRAIN/'examples.jsonl') if e['family']=='A');rs=index(read_rows(TRAIN/'evidence_records.jsonl'),'record_id');r=rs[e['record_id']];k=e['example_id']
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);root=p/'draft';root.mkdir();jsonl(root/'examples.jsonl',[e]);jsonl(root/'evidence_records.jsonl',[r]);dump(root/'source_manifest.json',{'recordings':{r['video_id']:{}}});before=hashes(root);d=review_packets(root)[0];d.update(decision='accept_annotation',reviewer='TEST_FIXTURE',basis='reviewed_batch_policy',notes='synthetic fixture',media_identity_confirmed=True)
            reviewed=p/'reviewed';apply_review(root,[d],reviewed);self.assertEqual(hashes(root),before);self.assertFalse(read_rows(reviewed/'examples.jsonl')[0]['eligibility']['sft_ready']);require_error=lambda fn:self.assertRaises(ValueError,fn)
            # Missing processor result and changed digest must fail. Synthetic success is isolated to temporary fixture.
            h=r['evidence']['spatial']['source'].get('input_image_sha256') or 'a'*64
            rev='b'*40;report={'dataset_hashes':hashes(reviewed),'vocab_sha256':sha(VOCAB),'model':'Qwen/Qwen3-VL-4B-Instruct','revision':rev,'transformers':'4.57.3','max_tokens':32768,'results':[]};rp=p/'mock_audit.json';dump(rp,report)
            with self.assertRaisesRegex(ValueError,'processor audit'):release(reviewed,rp,[k],p/'fail',rev,VOCAB)
            report['results']=[{'example_id':k,'supervised_tokens':100,'input_tokens':2000,'visual_tokens':1200,'total_tokens':2100,'media':{'kind':'image','width':1280,'height':960,'source_sha256':h}}];dump(rp,report);out=p/'released';release(reviewed,rp,[k],out,rev,VOCAB);self.assertTrue(read_rows(out/'examples.jsonl')[0]['eligibility']['sft_ready']);self.assertEqual(load_release(out,'train',[k],rev,VOCAB)['released_ids'],[k]);(out/'examples.jsonl').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'stale'):load_release(out,'train',[k])
    def test_paired_cluster(self):
        def report(t):return {'split':'valid','dataset_hashes':{'test':'fixture'},'scope':'synthetic','rows':[{'example_id':str(i),'video_id':f'P{i+1:02d}_01_01','family':'E','variant':'joint','metrics':{'action/complete@0.5':{'tp':t,'pred':2,'ref':2}}} for i in range(3)]}
        a,b=report(1),report(2);r=compare(a,b,samples=100);q=r['by_scope']['all']['action/complete@0.5'];self.assertEqual(q['delta_b_minus_a'],.5);self.assertEqual(q['percentile_95_interval'],[.5,.5]);self.assertEqual(q['n_clusters'],3);self.assertEqual(r,compare(a,b,samples=100));b['rows'].pop()
        with self.assertRaisesRegex(ValueError,'ID sets differ'):compare(a,b,samples=100)
if __name__=='__main__':unittest.main(verbosity=2)
