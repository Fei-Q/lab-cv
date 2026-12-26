import unittest, tempfile, pathlib, sys, json, shutil, subprocess, contextlib, io
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from util import *
from schema import *
from prepare import jobs,phase_jobs
from report import report
from run import connect,bind,prior_results
import visual_media as vm
class Tests(unittest.TestCase):
    def setUp(self):
        self.inp=dict(protocol={},recording_duration_s=100,interval=[10,34],global_step_candidates=[],local=dict(step_candidates=[],atomic_candidates=[],groups=[],unassigned_action_ids=[]),spatial={'status':'unavailable'})
        self.step=dict(step='add_pbs',time=[11,15],objects=['pipette'] if 'pipette' in ev.VOCAB['coco_category'] else ['micro_tube'],desc='Adds liquid.',flag=None)
    def test_native_prompt(self):
        self.assertEqual(make_prompt('R0',self.inp),pc.prompt(self.inp))
        self.assertEqual(make_prompt('R0_short',self.inp)['user_text'].split('\nEvidence:\n')[1],make_prompt('R0',self.inp)['user_text'].split('\nEvidence:\n')[1])
        self.assertEqual(make_prompt('R1',self.inp)['user_text'].split('\nEvidence:\n')[1],make_prompt('R2',self.inp)['user_text'].split('\nEvidence:\n')[1])
    def test_formats(self):
        step=self.step;r=compact({'steps':[step]});t=compact({'steps':[[step['step'],*step['time'],step['objects'],step['desc'],step['flag']]]})
        a=parse(r,'R1',[10,34]);b=parse(t,'R2',[10,34]);self.assertTrue(a['valid'] and b['valid']);self.assertEqual(a['steps'],b['steps'])
        self.assertTrue(parse(compact({'corrections':[],'steps':[step]}),'R0',[10,34])['valid'])
        wrong=parse(r,'R2',[10,34]);self.assertFalse(wrong['valid']);self.assertEqual(wrong['steps'],[step])
        self.assertFalse(parse('{"steps":[],"steps":[]}','R1',[10,34])['syntax'])
        self.assertTrue(parse('{"steps":[]}','R1',[10,34])['valid'])
        self.assertFalse(parse(compact({'steps':[dict(step,time=[0,4])]}),'R1',[10,34])['valid'])
    def test_null_time(self):
        x={'steps':[['add_pbs',None,None,None,None,'uncertain']]}
        self.assertTrue(parse(compact(x),'R2',[10,34])['valid'])
        self.assertFalse(parse(compact({'steps':[['add_pbs',None,12,None,None,'uncertain']]}),'R2',[10,34])['valid'])
    def test_history(self):
        q=parse(compact({'steps':[self.step]}),'R1',[10,34]);r=dict(job={'window':'w0'},parsed=q,termination='eos')
        gap=dict(job={'window':'w1'},parsed=parse('bad','R1',[10,34]),termination='cap')
        h=history_context([r,gap]);self.assertEqual(h['previous_steps'],[self.step]);self.assertEqual(h['prior_unusable_windows'],['w1'])
        self.assertIn('include visible continuations',make_prompt('R1',self.inp,h)['user_text'])
    def test_plan(self):
        ww=[dict(id=f'P{i}_w{j}',recording=f'P{i}',index=j) for i in range(8) for j in range(3)]
        jj=jobs(ww);self.assertEqual(len(jj),128);self.assertEqual(len(set(x['id'] for x in jj)),128);self.assertEqual(len(phase_jobs(dict(jobs=jj,pilot_recordings=['P0','P1','P2']),'preflight')),30)
    def test_inputs(self):
        verify_inputs();sp=read(INPUT/'specialists.json');self.assertEqual(len(sp['records']),30);self.assertEqual(sp['split'],'validation')
        self.assertEqual(sha(HERE/'vendor/native/prepare_corrections.py'),'946124da9ab8130f8a8e319ef057b04bd76b3c4f6b9c8ad1fb2d4299bbed85e0')
        self.assertEqual(sha(HERE/'vendor/native/reference/protocols.json'),'5b7b219f11fd57d8e7d7422f49a77ece412a5dfd86474c90d65ee1d29ded85a9')
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg unavailable')
    def test_exact_decode(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t);v=p/'synthetic.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=gray:s=64x48:r=30000/1001','-frames:v','65','-c:v','libx264','-threads','1',str(v)],check=True)
            inf=vm.probe(v);r=vm.decode(v,inf,[0,8,15],768,576,p/'rgb',sha(v));self.assertEqual(r['indices'],[0,8,15]);self.assertEqual((p/'rgb/frames.rgb').stat().st_size,3*768*576*3)
            self.assertEqual(r,vm.decode(v,inf,[0,8,15],768,576,p/'rgb',sha(v)))
    def test_prepare_synthetic(self):
        from unittest.mock import patch
        from prepare import prepare
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t);source=root/'video';source.mkdir();ann=root/'ann';ann.mkdir();infiles=root/'inputs';infiles.mkdir();v1=root/'v1';v1.mkdir();run=root/'v2'
            vids=[f'P{i:02d}_{(i-1)%7+1:02d}_01' for i in range(1,9)]
            assets={};annotations={};rec={};windows=[]
            for vid in vids:
                p=source/(vid+'.mp4');p.write_bytes(vid.encode());assets[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
                a=ann/(vid+'.txt');a.write_text('start_sec,end_sec,verb,manipulated_object,affected_object,task,hand_side\n0,75,,,,add_pbs,\n');annotations[vid]=sha(a)
                rec[vid]={'native_frames':2400,'af':[],'ms':[{'id':'s0','label':'add_pbs','start_s':0,'end_s':75,'score_native':.9}],'raw_af_sha256':'synthetic','raw_ms_sha256':'synthetic'}
                for i in range(3):windows.append(dict(id=f'{vid}_w{i}',recording=vid,index=i,start=i*24,duration=24))
            write(infiles/'sources.json',{'assets':assets,'annotations':annotations})
            write(infiles/'specialists.json',dict(split='validation',records=rec,af_checkpoint='20498a7a50ca028439c8320af73d60525097e38d5ea1e3555b4df3a1ed397fb4',ms_checkpoint='54332a08f8be319ee81f0e2e98fc04c69dc467468d58a37501499f1e6e27e6df'))
            write(v1/'source_manifest.json',dict(split='validation',windows=windows));write(v1/'plan.json',dict(schema='labcv.stage5.v1',windows=windows,source_sha=sha(v1/'source_manifest.json')))
            def fake_decode(p,info,want,w,h,folder,source_hash):
                folder.mkdir(parents=True,exist_ok=True);raw=folder/'frames.rgb';raw.write_bytes(b'synthetic');return {'rgb_sha256':sha(raw)}
            with patch('prepare.INPUT',infiles),patch('prepare.verify_inputs'),patch('prepare.check_space'),patch('prepare.vm.probe',return_value={'native_frames':2400}),patch('prepare.vm.decode',side_effect=fake_decode):
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare(v1,run,source,ann);prepare(v1,run,source,ann)
            self.assertEqual(len(read(run/'plan.json')['jobs']),128)
            self.assertEqual(len(read(run/'model_inputs.json')),24)
            self.assertEqual(len(read(run/'references_evaluator_only.json')),24)
            self.assertEqual(len(read(run/'media_manifest.json')[windows[0]['id']]['frames']),96)
    def test_report_mock(self):
        with tempfile.TemporaryDirectory() as t:
            run=pathlib.Path(t);ww=[dict(id=f'P{i}_w{j}',recording=f'P{i}',index=j) for i in range(3) for j in range(2)]
            jj=jobs(ww);plan=dict(jobs=jj,pilot_recordings=['P0','P1','P2'])
            write(run/'plan.json',plan)
            write(run/'model_inputs.json',{w['id']:self.inp for w in ww})
            target={'steps':[self.step],'corrections':[]}
            ref={'target':target,'provenance':{'reference':[{'window_clipped':[False,False]}]},'correction_target':{'target':target,'correction_supervision_mask':[]}}
            write(run/'references_evaluator_only.json',{w['id']:ref for w in ww});write(run/'media_manifest.json',{w['id']:{'source':'synthetic', 'interval':[10,34]} for w in ww})
            db=connect(run/'results.sqlite');bind(db,sha(run/'plan.json'))
            for j in jj:
                fmt=j['representation'];row=self.step if fmt!='R2' else [self.step['step'],*self.step['time'],self.step['objects'],self.step['desc'],self.step['flag']]
                obj={'steps':[row]}
                if fmt in ('R0','R0_short'):obj['corrections']=[]
                raw=compact(obj);z=dict(job=j,parsed=parse(raw,fmt,[10,34]),raw_response=raw,termination='eos',seconds=.5,wall_seconds=.6,output_tokens=30,input_tokens=22000,visual_tokens=20736,preprocess_seconds=.2,generation_seconds=.3,peak_allocated_gib=5,history_context=None)
                if j['condition']=='history':self.assertEqual(len(prior_results(db,'labcv_e5',j)),1)
                db.execute('INSERT INTO records VALUES(?,?,?,?,?)',('labcv_e5',j['id'],'ok',.6,compact(z)));db.commit()
            db.close();out=run/'report'
            with contextlib.redirect_stdout(io.StringIO()):report(run,'preflight',out)
            self.assertEqual(len(csvread(out/'summary.csv')),6)
            self.assertTrue(all(float(x['step_f1_strict'])==1 for x in csvread(out/'summary.csv')))
            self.assertEqual(len(csvread(out/'blind_review.csv')),30);self.assertEqual(len([r for r in csvread(out/'paired_summary.csv') if r['recording']=='ALL']),5)
if __name__=='__main__':unittest.main()
