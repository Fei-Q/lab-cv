import unittest, tempfile, shutil, io, contextlib, os, time
from pathlib import Path
from unittest.mock import patch
import common, monitor
from common import *
from build import evaluation_fingerprint
from run_queue import jobs, identity, alive, train_complete
from compare import complete_eval

class Stage6E(unittest.TestCase):
    def test_schedule(self):
        s=jobs(Path('/test'),450)
        self.assertEqual([j['step'] for j in s if j['kind']=='eval'],[225,225,450,450])
        self.assertEqual(sum(j['total'] for j in s if j['kind']=='eval'),360)
        self.assertEqual(len(s),7)
        self.assertEqual((CFG['decoder_lr'],CFG['vision_lr']),(1e-5,5e-6))
        self.assertEqual(CFG['loss_normalization'],'per_example_mean')
    def test_hash_excludes_monitor(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'package';shutil.copytree(HERE,p,ignore=shutil.ignore_patterns('__pycache__'))
            with patch.object(common,'HERE',p):
                a=common.code_hash()
                with (p/'monitor.py').open('a') as f:f.write('\n# dashboard fix\n')
                (p/'monitor_fixed.py').write_text('# alternate monitor\n')
                self.assertEqual(a,common.code_hash())
                with (p/'gpu.py').open('a') as f:f.write('\n# scientific code change\n')
                self.assertNotEqual(a,common.code_hash())
    def test_fingerprint(self):
        a=evaluation_fingerprint('p','base','ad','hash','integrated')
        self.assertNotEqual(a,evaluation_fingerprint('p','base','ad','changed','integrated'))
        self.assertNotEqual(a,evaluation_fingerprint('p','base','ad','hash','focused'))
    def test_liveness(self):
        self.assertTrue(alive(identity(os.getpid())))
        self.assertFalse(alive({'pid':os.getpid(),'start_ticks':'invalid'}))
        self.assertFalse(alive(None))
    def test_monitor(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);now=time.time();stages=jobs(p,450)
            state=dict(status='running',stages=stages,completed=[0],active=1,updated=now-500,active_started=now-500,queue_process=identity(os.getpid()),worker_process=identity(os.getpid()))
            write(p/'queue_status.json',state)
            write(p/'progress.json',dict(step=10,updated=now-500))
            write_rows(p/'train_log.jsonl',[dict(step=10,seconds=80,loss=.3,peak_reserved_gib=22)])
            os.utime(p/'train_log.jsonl',(now-500,now-500))
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf):monitor.monitor(p,now)
            self.assertIn('POSSIBLY STALLED',buf.getvalue())
            self.assertIn('Last completed work',buf.getvalue())
            state.update(status='failed',error='test exception',exit_code=1);write(p/'queue_status.json',state)
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf):monitor.monitor(p,now)
            self.assertIn('QUEUE FAILED',buf.getvalue());self.assertIn('test exception',buf.getvalue())
            # Evaluate correct panel, not stale previous checkpoint.
            state.update(status='running',active=2,active_started=now,updated=now);write(p/'queue_status.json',state)
            write(p/'eval_progress.json',dict(checkpoint='step-000450',panel='focused',updated=now-999))
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf):monitor.monitor(p,now)
            self.assertNotIn('POSSIBLY STALLED',buf.getvalue())
    def test_eval_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_rows(p/'ref',[dict(id='A'),dict(id='B')])
            write_rows(p/'out',[dict(id='A',fingerprint='f'),dict(id='B',fingerprint='f')])
            self.assertTrue(complete_eval(p/'out',p/'ref'))
            write_rows(p/'out',[dict(id='A',fingerprint='f')]);self.assertFalse(complete_eval(p/'out',p/'ref'))
    def test_checkpoint_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);c=p/'checkpoints/step-000450';(c/'adapter').mkdir(parents=True)
            write(p/'progress.json',dict(status='complete',step=450,total=450));write(c/'receipt.json',dict(step=450,plan_sha='h'))
            for f in ['state.pt','adapter/adapter_config.json','adapter/adapter_model.safetensors']:(c/f).write_text('mock')
            self.assertTrue(train_complete(p,'h',450));self.assertFalse(train_complete(p,'bad',450))
if __name__=='__main__':unittest.main()
