import json, tempfile, unittest, shutil, subprocess
from pathlib import Path
from labcv_epoch_backup import EpochUploader, ready_snapshot, final_files, STATE, write, read, sha

class FakeUploader(EpochUploader):
    """Model rclone using a local directory; inject one failure before verification."""
    def __init__(self, root, remote):
        super().__init__(root,str(remote)); self.fail=True; self.calls=[]
    def command(self,args):
        self.calls.append(args[0]); mode,source,dest,*flags=args; source=Path(source); dest=Path(dest)
        if mode=='copyto':
            dest.parent.mkdir(parents=True,exist_ok=True)
            if '--immutable' in flags and dest.exists(): self.assert_same(source,dest)
            else: shutil.copyfile(source,dest)
            return
        if '--files-from-raw' in flags:
            files=Path(flags[flags.index('--files-from-raw')+1]).read_text().splitlines()
        else: files=[STATE]
        for f in files:
            s=source/f; d=dest/f
            if mode=='copy':
                d.parent.mkdir(parents=True,exist_ok=True)
                if d.exists(): self.assert_same(s,d)
                else: shutil.copyfile(s,d)
            elif mode=='check':
                if self.fail: self.fail=False; raise subprocess.CalledProcessError(1,'test check')
                self.assert_same(s,d)
    @staticmethod
    def assert_same(a,b):
        if a.read_bytes()!=b.read_bytes(): raise ValueError('mismatch')

class BackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'run'; self.root.mkdir(); self.m1=self.root/'M1'; self.m1.mkdir()
        self.remote=Path(self.tmp.name)/'remote'; self.hist=[]
        (self.root/'valid_released').mkdir(); (self.root/'valid_released/examples.jsonl').write_text('reference')
        for n in ('updates.jsonl','microbatches.jsonl'): (self.m1/n).write_text('')
    def epoch(self,ep,step,score):
        c=self.m1/f'checkpoint-{step:05d}'; v=self.m1/f'validation-{step:05d}'; c.mkdir(); v.mkdir(); (c/'adapter').mkdir()
        (c/'adapter/adapter_model.safetensors').write_text('adapter'+str(step)); (c/STATE).write_text('optimizer'+str(step))
        self.hist.append({'epoch':ep,'step':step,'f1':score,'checkpoint':str(c)})
        state={'history':self.hist,'best':max(self.hist,key=lambda x:x['f1'])}
        write(c/'monitor_state.json',state); write(self.m1/'monitor_state.json',state); write(c/'run_manifest.json',{})
        for n in ('responses.jsonl','metrics.json','manifest.json','completed.json'): (v/n).write_text(n+str(step))
        for n in ('updates.jsonl','microbatches.jsonl'):
            with (self.m1/n).open('a') as f: f.write(str(step)+'\n')
        ready_snapshot(self.m1,v,c,ep,step); return v,c
    def test_retry_and_remote_completion(self):
        v,c=self.epoch(1,63,.2); u=FakeUploader(self.root,self.remote); u.scan()
        self.assertEqual(u.status['epochs']['63']['status'],'retry_pending')
        self.assertFalse((self.remote/'M1'/v.name/'epoch_upload_complete.json').exists())
        u.scan(); self.assertEqual(u.status['epochs']['63']['status'],'uploaded')
        self.assertEqual(u.status['latest_resume_step'],63)
        self.assertEqual(read(self.remote/'latest_resume/manifest.json')['optimizer_sha256'],sha(c/STATE))
        self.assertTrue((self.remote/'valid_released/examples.jsonl').exists())
        self.assertTrue((self.remote/'M1'/v.name/'epoch_upload_complete.json').exists())
        self.assertFalse((self.remote/'M1'/c.name/STATE).exists())
    def test_snapshot_is_frozen_and_latest_state_monotonic(self):
        v1,c1=self.epoch(1,63,.8); u=FakeUploader(self.root,self.remote); u.fail=False; u.scan()
        self.epoch(2,126,.4); v3,c3=self.epoch(3,189,.3); u.scan(); u.scan()
        self.assertEqual((self.remote/'M1'/v1.name/'epoch_snapshot/updates.jsonl').read_text(),'63\n')
        self.assertEqual(u.status['latest_resume_step'],189)
        self.assertEqual((self.remote/'latest_resume'/STATE).read_text(),'optimizer189')
        self.assertEqual(read(self.remote/'latest_resume/manifest.json')['checkpoint'],'M1/checkpoint-00189')
        state_paths=[p for p in final_files(self.root) if p.name==STATE]
        self.assertEqual(set(state_paths),{c1/STATE,c3/STATE}); self.assertEqual(len(list(self.m1.glob('checkpoint-*/'+STATE))),3)
        self.assertEqual(len([p for p in final_files(self.root,False) if p.name==STATE]),3)
    def test_no_ready_no_transfer(self):
        (self.m1/'validation-00063').mkdir(); u=FakeUploader(self.root,self.remote);u.scan();self.assertEqual(u.calls,[])
    def test_thread_drain(self):
        self.epoch(1,63,.2);u=FakeUploader(self.root,self.remote);u.fail=False;u.start();u.close();self.assertEqual(u.status['epochs']['63']['status'],'uploaded')
    def test_unvalidated_latest_preserved(self):
        _,c1=self.epoch(1,63,.8);_,c2=self.epoch(2,126,.4)
        c3=self.m1/'checkpoint-00189';c3.mkdir();(c3/STATE).write_text('unvalidated')
        self.assertEqual({p for p in final_files(self.root) if p.name==STATE},{c1/STATE,c2/STATE,c3/STATE})

if __name__=='__main__':unittest.main()
