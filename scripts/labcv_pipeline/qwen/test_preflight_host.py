"""CPU regression tests. Real-cache tests require explicit local fixture paths; no GPU."""
import copy, json, os, shutil, tempfile, unittest
from pathlib import Path
from preflight_host import audit, compare_drafts, estimate, p0_plan
from release_dataset import tables

class TestPreflight(unittest.TestCase):
    def test_visual_estimates(self):
        for kind,n,w,h,expected in [('image',0,1280,960,1200),('video',31,768,576,6912),('video',64,768,576,13824),('video',120,640,480,18000)]:
            self.assertEqual(estimate({'visual':{'kind':kind,'config':{'width':w,'height':h},'frames':[{}]*n}}),expected)
    def test_p0_not_selected_by_availability(self):
        keys=['A','B','C','D','E','F_local','F_global'];es={};rs={};rows={}
        for j,group in enumerate(keys):
            for i in range(2):
                k=f'{group}{i}';es[k]={'split':'train','family':group[0],'variant':group.split('_')[-1],'record_id':k};rs[k]={'video_id':k};rows[k]={'estimated_visual_tokens':100+j+i,'blockers':['missing'] if i else []}
        plan=p0_plan(rows,es,rs);self.assertFalse(plan['all_selected_inputs_verified']);self.assertFalse(plan['missing_task_groups']);self.assertEqual(len(plan['proposed_ids']),12)
        clean=copy.deepcopy(rows)
        for v in clean.values():v['blockers']=[]
        good=p0_plan(clean,es,rs);self.assertEqual(good['proposed_ids'],plan['proposed_ids']);self.assertTrue(good['all_selected_inputs_verified'])
    def test_no_p0_from_partial_coverage(self):
        self.assertFalse(p0_plan({'A':{'estimated_visual_tokens':1200,'blockers':[]}}, {'A':{'split':'train','family':'A','variant':'image','record_id':'x'}},{'x':{'video_id':'V'}})['all_selected_inputs_verified'])

@unittest.skipUnless(os.environ.get('LABCV_PREFLIGHT_FIXTURE'),'explicit real-cache fixture required')
class TestActualDense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(os.environ['LABCV_PREFLIGHT_FIXTURE']);cls.source=Path(os.environ['LABCV_SOURCE']);cls.smoke=cls.root/'dense_smoke';cls.dense=cls.root/'dense'
    def run_audit(self,dataset=None,dense=None,media=None):
        return audit(dataset or self.smoke,self.source,media or self.source,self.source,dense or self.dense,'train')
    def test_real_receipts_and_media(self):
        a=self.run_audit();self.assertEqual(a['input_verified_examples'],2);self.assertEqual(a['detector_status_counts'],{'verified':1});self.assertEqual(a['tracker_status_counts'],{'verified':1});self.assertEqual(a['recordings']['P02_01_02']['frames'],918);self.assertFalse(a['p0_proposal']['all_selected_inputs_verified'])
    def test_missing_media_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a=self.run_audit(media=Path(td));self.assertEqual(a['input_verified_examples'],0);self.assertEqual(a['blocker_counts']['video_media_missing'],2)
    def test_corrupted_receipt_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/'dense';shutil.copytree(self.dense,d);p=d/'train/detections/P02_01_02/receipt.json';q=json.loads(p.read_text());q['data_sha256']='0'*64;p.write_text(json.dumps(q));a=self.run_audit(dense=d);self.assertEqual(a['input_verified_examples'],0);self.assertEqual(a['detector_status_counts'],{'invalid_or_inconsistent_cache':1})
    def test_partial_receipt_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/'dense';shutil.copytree(self.dense,d);(d/'train/detections/P02_01_02/receipt.json').unlink();a=self.run_audit(dense=d);self.assertEqual(a['detector_status_counts'],{'partial_no_receipt':1});self.assertEqual(a['input_verified_examples'],0)
    def test_rematerialization_comparison(self):
        es,rs=tables(self.smoke);old,ro=tables(self.root/'drafts/train500')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'examples.jsonl').write_text(''.join(json.dumps(old[k])+'\n' for k in es));(p/'evidence_records.jsonl').write_text(''.join(json.dumps(ro[old[k]['record_id']])+'\n' for k in es));shutil.copyfile(self.root/'drafts/train500/source_manifest.json',p/'source_manifest.json')
            c=compare_drafts(p,self.smoke);self.assertTrue(c['unchanged_supervision_and_temporal_context'],c['differences']);self.assertFalse(c['sample_lattice_changes_requiring_inspection'])
            old[next(iter(es))]['question']+=' altered';(p/'examples.jsonl').write_text(''.join(json.dumps(old[k])+'\n' for k in es));self.assertFalse(compare_drafts(p,self.smoke)['unchanged_supervision_and_temporal_context'])

if __name__=='__main__':unittest.main(verbosity=2)
