"""Monitor integration tests: local live processes and synthetic states, no GPU or remote calls."""
import json, os, signal, subprocess, sys, tempfile, time, unittest
from pathlib import Path
from telemetry import Telemetry,proc_identity,write_json,append_json
from monitor import Reader,System,dashboard,classify,identity,metric_table
ROOT=Path(__file__).resolve().parent

def waitfor(p,timeout=15):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if p.exists():return
        time.sleep(.04)
    raise AssertionError(f'Timed out: {p}')

class Tests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.out=Path(self.tmp.name);self.reader=Reader();self.system=System()
    def tearDown(self):self.tmp.cleanup()
    def snap(self,**kw):return dashboard(self.out,self.reader,self.system,resources=False,**kw)
    def test_not_started_and_failure(self):
        self.assertEqual(self.snap()[1],'NOT YET STARTED')
        r=Telemetry(self.out,'training');r.update(phase='loading');r.update(phase='error',error='deliberate exception');write_json(self.out/'error.json',{'traceback':'Traceback\nRuntimeError: deliberate exception'})
        a,b=self.snap();self.assertEqual(b,'FAILED WITH EXCEPTION');self.assertIn('RuntimeError: deliberate exception',a)
    def test_pid_reuse_stall(self):
        r=Telemetry(self.out,'training');r.update(phase='training');s=r.state.copy();s['identity']=dict(s['identity'],start_ticks=s['identity']['start_ticks']+1);write_json(self.out/'status.json',s)
        self.assertEqual(self.snap()[1],'STALE STATUS / PID REUSED')
        s['identity']=proc_identity(os.getpid());s['updated']=time.time()-200;write_json(self.out/'status.json',s);self.assertEqual(self.snap()[1],'RUNNING / POSSIBLY STALLED')
        s['phase']='backup';write_json(self.out/'status.json',s);self.assertIn('RUNNING',self.snap()[1]);self.assertNotIn('STALLED',self.snap()[1])
    def test_live_process_pause_and_unexpected_death(self):
        cmd=[sys.executable,'-c',f'from telemetry import Telemetry;import time; t=Telemetry({str(self.out)!r},"training");t.update(phase="smoke",operation="CPU fixture");time.sleep(60)'];p=subprocess.Popen(cmd,cwd=ROOT)
        try:
            waitfor(self.out/'status.json');self.assertIn('RUNNING',self.snap()[1]);self.assertIn('verified',self.snap()[0]);os.kill(p.pid,signal.SIGSTOP)
            for _ in range(50):
                if self.snap()[1].startswith('PAUSED'):break
                time.sleep(.02)
            self.assertEqual(self.snap()[1],'PAUSED (OS process stopped)');os.kill(p.pid,signal.SIGCONT);p.kill();p.wait(timeout=5);self.assertIn('PROCESS TERMINATED',self.snap()[1])
        finally:
            if p.poll() is None:p.kill();p.wait()
    def test_checkpoint_backup_and_completion(self):
        t=Telemetry(self.out,'training',target_updates=2,epochs=1,updates_per_epoch=2,examples_per_epoch=2,target_examples=2,checkpoint_interval=1,remote_enabled=True,validation_total=1);t.update(phase='training',epoch=1)
        append_json(self.out/'updates.jsonl',dict(step=1,epoch=1,loss=.5,tokens=40,lr=.00005,gradient_norm=1.,seconds=10));append_json(self.out/'microbatches.jsonl',dict(step=1,id='A',tokens=40,input_tokens=1000,visual_tokens=432))
        t.update(phase='checkpoint',operation='saving');self.assertIn('Latest local: N/A',self.snap()[0]);partial=self.out/'checkpoints/.partial';partial.mkdir(parents=True);(partial/'adapter').mkdir();(partial/'adapter/adapter_model.safetensors').write_bytes(b'fixture');write_json(partial/'hashes.json',{});partial.rename(partial.parent/'step-00001')
        self.assertIn('Latest local: step-00001',self.snap()[0]);self.assertIn('Updates beyond verified remote checkpoint: 1',self.snap()[0])
        b=self.out/'backup.jsonl';append_json(b,{'stats':{'bytes':50,'totalBytes':100,'speed':10,'eta':5,'errors':0}});t.update(phase='backup',backup_log=str(b));self.assertIn('bytes 50/100',self.snap()[0]);append_json(self.out/'backups.jsonl',{'path':'checkpoints/step-00001','status':'verified','time':time.time()});self.assertIn('Updates beyond verified remote checkpoint: 0',self.snap()[0]);write_json(self.out/'completed.json',{'updates':1});t.update(phase='completed');self.assertEqual(self.snap()[1],'COMPLETED')
    def test_partial_logs_resume_and_read_only(self):
        p=self.out/'updates.jsonl';append_json(p,{'step':1});p.write_text(p.read_text()+'{"step":');self.assertEqual(len(self.reader.read(p,True)),1)
        tmp=p.with_suffix('.tmp');append_json(tmp,{'step':2});os.replace(tmp,p);self.assertEqual(self.reader.read(p,True),[{'step':2}]);t=Telemetry(self.out,'preparation');t.update(stage='building',split='train',completed=1,total=2);before={f.name:f.read_bytes() for f in self.out.iterdir() if f.is_file()};self.snap();after={f.name:f.read_bytes() for f in self.out.iterdir() if f.is_file()};self.assertEqual(before,after)
    def test_launch_failure_before_status(self):
        cmd=[sys.executable,str(ROOT/'launch_worker.py'),str(self.out),sys.executable,'-c','raise RuntimeError("early fixture failure")'];p=subprocess.run(cmd,capture_output=True,text=True);self.assertNotEqual(p.returncode,0);text,state=self.snap();self.assertEqual(state,'FAILED WITH EXCEPTION');self.assertIn('early fixture failure',text);self.assertTrue((self.out/'launch_status.json').exists())
    def test_preparation_live_integration(self):
        from test_cpu import fixture
        root=fixture(self.out);out=root/'phase4/data';cmd=[sys.executable,str(ROOT/'launch_worker.py'),str(out),sys.executable,str(ROOT/'prepare.py'),'all','--base',str(root),'--out',str(out),'--train-count','2','--valid-count','1','--frame-cap','32'];p=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            waitfor(out/'status.json');a,b=dashboard(out,Reader(),System(),resources=False);self.assertIn('RUNNING',b);self.assertEqual(p.wait(timeout=30),0);a,b=dashboard(out,Reader(),System(),resources=False);self.assertEqual(b,'COMPLETED');self.assertIn('2 underlying windows',a);events=Reader().read(out/'events.jsonl',True);self.assertTrue(any(x.get('frames_done',0)>0 for x in events));self.assertTrue(any(x.get('event')=='stage_end' for x in events));
            self.assertEqual(subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode,0);a,b=dashboard(out,Reader(),System(),resources=False);self.assertIn('Cache hits/misses (recordings): 3 / 0',a)
        finally:
            if p.poll() is None:p.kill();p.wait()
    def test_metrics_unknowns(self):
        m={'n':2,'step':{'0.5':{'f1':.5}},'strict_valid':1,'eos':1};q='\n'.join(metric_table({'E3':m}));self.assertIn('50.0%',q);self.assertIn('N/A',q)
if __name__=='__main__':unittest.main(verbosity=2)
