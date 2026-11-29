import hashlib,json,os,unittest
from pathlib import Path
from fractions import Fraction
from PIL import Image
from build import frame_plan, FPS, sha
from prepare_review_media import frame_metadata
from release_dataset import tables,packet_digest,hashes

class ReviewMediaTests(unittest.TestCase):
    def test_nominal_boundary_matches_dense(self):
        m={'duration':200,'frame':5994};v={'fps':4};s,t=13.25,19.25
        class Dense:
            det=True
            def frame(self,k):
                z=Fraction(k,8)*FPS;lo=z.numerator//z.denominator;n=lo+int(z-lo>Fraction(1,2));return {'sample_index_8fps':k,'source_frame_index':n,'actual_time_s':round(float(n/FPS),6)}
        a=frame_plan(s,t,v,m,None,None);b=frame_plan(s,t,v,m,Dense(),None);self.assertEqual(len(a),23);self.assertEqual([x['sample_index_8fps'] for x in a],[x['sample_index_8fps'] for x in b]);self.assertTrue(all('actual_time_s' not in x for x in a))
    def test_padding(self):
        m={'kind':'video','frame_count':3,'source_indices':[1,3,5],'source_pts':[10,30,50],'time_base':'1/100','clip_relative_s':[.1,.3,.5]};a,b=frame_metadata(m,2),frame_metadata(m,3);self.assertTrue(b['padding']);self.assertEqual(a['source_pts'],b['source_pts']);self.assertEqual(a['clip_relative_s'],b['clip_relative_s'])
    @unittest.skipUnless(os.getenv('LABCV_REVIEW_BUNDLE') and os.getenv('LABCV_REVIEW_DRAFT'),'real review bundle not supplied')
    def test_real_packets(self):
        root=Path(os.environ['LABCV_REVIEW_BUNDLE']);draft=Path(os.environ['LABCV_REVIEW_DRAFT']);es,rs=tables(draft);r=json.loads((root/'report.json').read_text());self.assertEqual(r['dataset_hashes'],hashes(draft));self.assertEqual(r['n_reviewed'],0);self.assertEqual(r['n_decoded'],6);self.assertEqual(r['n_frames'],209)
        for x in r['results']:
            k=x['example_id'];d=root/k;e=es[k];rec=rs[e['record_id']];self.assertEqual(x['input_digest'],packet_digest(e,rec));self.assertIsNone(json.loads((d/'review_packet.json').read_text())['decision'])
            if x['status']=='blocked':self.assertFalse((d/'index.html').exists());self.assertFalse(list(d.glob('frame_*.png')));continue
            m=json.loads((d/'media_manifest.json').read_text());self.assertEqual(sha(d/'media_manifest.json'),x['media_manifest_sha256']);self.assertEqual(m['input_digest'],x['input_digest']);self.assertFalse(m['processor_audit']);self.assertEqual(len(m['frames']),x['n_frames']);self.assertTrue((d/'index.html').is_file())
            for f in m['frames']:
                p=d/f['file'];self.assertEqual(sha(p),f['sha256']);
                with Image.open(p) as im:self.assertEqual(im.size,(m['width'],m['height']));self.assertEqual(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest(),f['pixel_sha256'])
            if m['kind']=='video':
                self.assertEqual(m['source_indices'],[z['planned_source_frame_index'] for z in rec['visual']['frames']]);self.assertEqual(m['processor_frame_count'],len(m['frames']));self.assertTrue(all(0<=t<rec['window']['duration_s'] for t in m['clip_relative_s']))
                if m['padded_last_frame']:self.assertTrue(m['frames'][-1]['padding']);self.assertEqual(m['frames'][-2]['pixel_sha256'],m['frames'][-1]['pixel_sha256'])
        self.assertTrue(all(json.loads(l)['decision'] is None for l in (root/'decisions.jsonl').read_text().splitlines()))

if __name__=='__main__':unittest.main(verbosity=2)
