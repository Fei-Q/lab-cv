"""Synthetic CPU integration fixture; no real lab data or GPU."""
import json, tempfile, unittest, subprocess, sys, csv
from pathlib import Path
from core import *
from prepare import read_rows, validate
from prompts import render
ROOT=Path(__file__).parent

def fixture(root):
    source=root/'source';source.mkdir();(source/'action_annotations').mkdir()
    train=[f'P{i:03}_02_01' for i in range(1,162)];valid=[f'P{i:03}_02_01' for i in range(201,231)];n=900;d=n/F
    (source/'train.split1.bundle.bin').write_text('\n'.join(train));(source/'annotations_verb.json').write_text(json.dumps({'database':{v:dict(subset='training' if v in train else 'validation',frame=n,duration=d) for v in train+valid}}))
    for split,vid in [('train',train[0]),('train',train[1]),('valid',valid[0])]:
        folder=root/'media'/split;folder.mkdir(parents=True,exist_ok=True)
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x120:rate=30000/1001','-frames:v',str(n),'-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(folder/(vid+'.mp4'))],check=True)
        rows=[];steps=[('remove_culture_medium',2,6),('add_pbs',9,13),('shake_plate',16,20),('aspirate_pbs',23,27)];atomic=[]
        vocab=json.loads((ROOT/'reference/finebio_vocabulary_v1.json').read_text());comp=vocab['crosswalk']['fused_components_by_id'][0]
        for j,(label,a,b) in enumerate(steps):
            rows.append([a,b,label,'','','','']);rows.append([a+.2,b-.2,'','left','take','blue_pipette','']);rows.append([a+.3,b-.3,'','right','take','blue_pipette','']);atomic.append(dict(candidate_id=f'A{j}',prediction_head='atomic_operation',temporal_interval_valid=True,start_s=a+.2,end_s=b-.2,score_native=.8,label_native=comp['label'],native_class_id=comp['id']))
        with (source/'action_annotations'/(vid+'.txt')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['start_sec','end_sec','task','hand_side','verb','manipulated_object','affected_object']);w.writerows(rows)
        for model,file,data in [('mstcn','segments_steps_only.json',{'video_id':vid,'segments':[dict(id=f'M{i}',label=l,start_s=a,end_s=b,mean_softmax_score=.9) for i,(l,a,b) in enumerate(steps)]}),('actionformer','candidates_all.json',atomic)]:
            p=source/'cache'/split/model/vid;p.mkdir(parents=True);(p/file).write_text(json.dumps(data))
    return root

class TestCore(unittest.TestCase):
    def setUp(self):
        self.n=900;self.a=300;self.b=450;self.r={'id':'R1','start_s':self.a/F+.01,'end_s':self.b/F-.01,'label':'add_pbs'}
    def test_omit(self):self.assertEqual(transform([self.r],timeline(self.n,'omit',self.a,self.b)),[])
    def test_repeat(self):
        q=transform([self.r],timeline(self.n,'repeat',self.a,self.b));self.assertEqual(len(q),2);self.assertNotEqual(q[0]['id'],q[1]['id']);self.assertAlmostEqual(q[1]['start_s']-q[0]['start_s'],(self.b-self.a)/F)
    def test_shift(self):
        q={'id':'R2','start_s':18,'end_s':20};z=transform([q],timeline(self.n,'omit',self.a,self.b))[0];self.assertAlmostEqual(z['start_s'],18-(self.b-self.a)/F)
    def test_cross_cut(self):
        q={'id':'R2','start_s':8,'end_s':18};z=transform([q],timeline(self.n,'omit',self.a,self.b));self.assertEqual(len(z),2);self.assertTrue(z[0]['cut_clipped'][1]);self.assertTrue(z[1]['cut_clipped'][0]);self.assertAlmostEqual(z[0]['end_s'],z[1]['start_s'])
    def test_frames(self):
        tm=timeline(self.n,'repeat',self.a,self.b);view={'tm':tm,'n':tm[-1]['output_end_frame'],'s':0,'e':35};f=frame_plan(view,[],[]);self.assertLessEqual(len(f),64);self.assertEqual(len({x['output_frame_index'] for x in f}),len(f));self.assertTrue(any(x['source_frame_index']!=x['output_frame_index'] for x in f))
    def test_leakage(self):
        x={'protocol':{},'recording_duration_s':10,'interval':[0,10],'global_step_candidates':[],'local':{},'spatial':{},'frames':[{'id':'F1','time_s':1,'path':'SECRET','source_frame_index':5}], 'edit_ref':'SECRET','target':'SECRET'};self.assertNotIn('SECRET',render(x)['user_text'])
    def test_evidence(self):
        m=[dict(id='native',label='add_pbs',start_s=1,end_s=3,score_native=.8,source_id='SECRET')];a=[dict(id='native2',verb='take',manipulated_object='blue_pipette',affected_object='none',start_s=1,end_s=2,score_native=.8)]
        ev,_=evidence(m,a,0,5);self.assertEqual(ev['local']['groups'][0]['action_ids'],['A1']);self.assertNotIn('SECRET',json.dumps(ev));ev,_=evidence([],a,0,5);self.assertEqual(ev['local']['unassigned_action_ids'],['A1'])
    def test_selection(self):
        pool=[dict(eligible=True,vid=v,s=s,e=s+24,features=['label:x'],origin='uniform',natural={'errors':0},protocol_id='p') for v in ('P1_01','P2_01') for s in (0,1,24)];q=select(pool,4,42);self.assertEqual(len(q),4);self.assertEqual(len({x['vid'] for x in q[:2]}),2)
    def test_all_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            root=fixture(Path(td));out=root/'phase4'/'data';cmd=[sys.executable,str(ROOT/'prepare.py'),'all','--base',str(root),'--out',str(out),'--train-count','2','--valid-count','1','--workers','2','--frame-cap','32'];p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+'\n'+p.stderr);xs=validate(out,True);summary=json.loads((out/'summary.json').read_text());self.assertEqual(summary['status'],'frames_materialized');self.assertGreaterEqual(len(xs),9);self.assertGreater(summary['counts']['train']['edits']['omit'],0);self.assertGreater(summary['counts']['train']['edits']['repeat'],0);self.assertGreater(summary['counts']['train']['exact_evidence_pairs'],0)
            from execution_data import load_dataset
            data,hashes=load_dataset(out);self.assertEqual(len(data['train'])+len(data['valid']),len(xs))
            prov=read_rows(out/'provenance.jsonl');self.assertTrue(any(x['condition']=='edited' for x in prov));self.assertTrue(any(x['condition']=='prediction_corruption' for x in prov));self.assertTrue(any(x['condition']=='combined' for x in prov));self.assertTrue(any(a.get('hand_side')=='left' for p in prov for r in p['reference'] for a in r['operations']));self.assertTrue(any('(2 annotated operations)' in r['desc'] for split in ('train','valid') for y in read_rows(out/split/'targets.jsonl') for r in y['target']['steps'] if r['desc']))
            p=subprocess.run(cmd,capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stdout+'\n'+p.stderr);self.assertIn('Reusing',p.stdout)
if __name__=='__main__':unittest.main(verbosity=2)
