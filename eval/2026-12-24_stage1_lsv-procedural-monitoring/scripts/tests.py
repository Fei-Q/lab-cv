import unittest,tempfile,argparse,subprocess
from common import *
class Tests(unittest.TestCase):
    def test_manifests(self):
        for t,n in CFG['tasks'].items():
            rs=rows(ROOT,t);self.assertEqual(len(rs),n);self.assertTrue(all(r['prompt'] for r in rs))
            self.assertEqual(len({key(r) for r in rs}),n)
            if t!='pmd':self.assertTrue(all(r['video_path'].startswith('videos640/') for r in rs))
    def test_controls(self):
        for t in TASKS[:2]:
            cc=controls(ROOT,t);self.assertEqual(len(cc),50);self.assertEqual(len({r['clip_id'] for r,d in cc}),50)
            self.assertEqual([(key(r),key(d)) for r,d in cc],[(key(r),key(d)) for r,d in controls(ROOT,t)])
            for r,d in cc:
                self.assertEqual(r['protocol_title'],d['protocol_title'])
                self.assertNotEqual(semantic_target(t,r),semantic_target(t,d))
                self.assertTrue(r['clip_id']!=d['clip_id'] or d['video_end']<=r['video_start'] or d['video_start']>=r['video_end'])
                if t=='monitor_next_step':
                    self.assertEqual(r['target_start_step_id'],d['target_start_step_id'])
                    self.assertNotEqual(r['target_advances_step'],d['target_advances_step'])
    def test_jobs(self):
        j=jobs(ROOT,TASKS,['native','text','swap']);self.assertEqual(len(j),1213)
        self.assertEqual(len({(t,c,key(r)) for t,c,r,d in j}),1213)
        self.assertEqual(len(jobs(ROOT,['pmd'],['native'])),246)
        self.assertEqual(len(jobs(ROOT,TASKS,['native','text','swap'],True)),16)
        for n in [1,2,5]:
            self.assertEqual(sum(len(j[i::n]) for i in range(n)),len(j))
    def test_durable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'db';db=db_open(p);check_meta(db,'sdpa')
            save(db,'qwen7','pmd','native','1',{'raw_response':'x'},'ok',1)
            save(db,'qwen7','pmd','native','2',{'error':'x'},'error',1);db.close()
            db=db_open(p);check_meta(db,'sdpa')
            self.assertTrue(done(db,'qwen7','pmd','native','1',True));self.assertFalse(done(db,'qwen7','pmd','native','2',True));self.assertTrue(done(db,'qwen7','pmd','native','2'))
            with self.assertRaises(RuntimeError):check_meta(db,'flash_attention_2')
            save(db,'qwen7','pmd','native','2',{'raw_response':'y'},'ok',2)
            self.assertTrue(done(db,'qwen7','pmd','native','2',True));self.assertEqual(db.execute('SELECT count(*) FROM results').fetchone()[0],2);db.close()
    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'lsv').symlink_to(paths(ROOT)[1],target_is_directory=True)
            db=db_open(root/'runs/test/results.sqlite')
            for t in TASKS:
                for c,r,d in [(c,r,d) for _,c,r,d in jobs(ROOT,[t],['native','text','swap'])][:2]:
                    save(db,'qwen7',t,c,key(r),{**r,'raw_response':'CORRECT','eval_key':key(r),'condition':c,'seconds':1},'ok',1)
            db.close();subprocess.run([sys.executable,str(HERE/'report.py'),'--root',tmp,'--run','test'],check=True)
            result=json.loads((root/'runs/test/native_summary.json').read_text());self.assertEqual(len(result),3);self.assertFalse(result['qwen7/pmd']['complete'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();ROOT=a.root;unittest.main(argv=[sys.argv[0]])
