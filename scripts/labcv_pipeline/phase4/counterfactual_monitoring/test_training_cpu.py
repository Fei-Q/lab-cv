import unittest,tempfile,subprocess,sys,json
from pathlib import Path
from test_cpu import fixture
from execution_data import load_dataset
from sampling import schedule,validation_screen,describe
from evaluate import score,parse,project_legacy,baseline_cases,aggregate,match,case_meta
ROOT=Path(__file__).parent

def event(label='add_pbs',a=1,b=3):return dict(step=label,time=[a,b],objects=None,desc=None,flag=None)
def row(ref,base):
    return {'id':'test','input':{'interval':[0,30],'local':{'step_candidates':[dict(label=x['step'],start_s=x['time'][0],end_s=x['time'][1]) for x in base],'atomic_candidates':[]}},'provenance':{'reference':[{'window_clipped':[False,False]} for _ in ref]}}
class Tests(unittest.TestCase):
    def test_parse(self):
        a=event();self.assertEqual(parse(json.dumps({'steps':[a]}),[0,30]),([a],True));self.assertEqual(parse('{"steps":[]}',[0,30]),([],True));self.assertFalse(parse('{"steps":[{}]}',[0,30])[1]);self.assertFalse(parse('{"steps":[{"step":"background"}]}',[0,30])[1]);self.assertFalse(parse(json.dumps({'steps':[event(a=29,b=31)]}),[0,30])[1])
    def test_legacy(self):
        raw=json.dumps({'steps':[{'s':'add_pbs','t':[1,3],'objects':None,'execution':None,'c':[False,False],'result':None}]});self.assertFalse(parse(raw,[0,30])[1]);self.assertEqual(project_legacy(raw,[0,30]),[event()])
    def test_correction(self):
        a,b,c=event(),event('shake_plate',4,6),event('spindown',7,9);r=row([a,b],[a,c]);s=score([a,b],[a,b],True,r);self.assertEqual(s['recovery'],[1,1]);self.assertEqual(s['damage'],[0,1]);self.assertEqual(s['rejection'],[1,1]);s=score([],[a,b],False,r);self.assertEqual(s['rejection'],[0,1]);self.assertEqual(s['damage'],[1,1]);s=score([a,b],[a,b],True,r,completed=False);self.assertEqual(s['recovery'],[0,1])
    def test_repeats(self):
        a,b=event(a=1,b=3),event(a=4,b=6);b['flag']='repeat';r=row([a,b],[event(a=1,b=6)]);s=score([a,b],[a,b],True,r);self.assertEqual(s['repeat_flag'],[1,1]);self.assertEqual(len(match([a],[a,b])),1);self.assertEqual(len(match([a,b],[a,b])),2)
    def test_schedule(self):
        rr=[{'provenance':{'base_id':str(i),'condition':c}} for i in range(12) for c in ('original','prediction_corruption','edited','combined')];p=schedule(rr,12,2,8,42);self.assertEqual(p,schedule(rr,12,2,8,42));self.assertEqual(len(p),4)
        for ep in (1,2):
            ids=[i for e,ii in p if e==ep for i in ii];self.assertEqual(len(ids),12);self.assertEqual(len({rr[i]['provenance']['base_id'] for i in ids}),12)
    def test_preparation_to_runner(self):
        with tempfile.TemporaryDirectory() as td:
            root=fixture(Path(td));out=root/'phase4'/'data';p=subprocess.run([sys.executable,str(ROOT/'prepare.py'),'all','--base',str(root),'--out',str(out),'--train-count','2','--valid-count','1','--workers','2','--frame-cap','32'],capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            data,_=load_dataset(out);screen=validation_screen(data['valid'],1,42);self.assertEqual(len(screen),len(data['valid']));m=baseline_cases(screen,root/'b0');self.assertEqual(m['n'],len(screen));self.assertIn('by_condition',m);self.assertEqual(m['recovery']['numerator'],0)
            p=subprocess.run([sys.executable,str(ROOT/'train.py'),'--dataset',str(out),'--examples-per-epoch','2','--validation-bases','1','--epochs','2'],capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stdout+p.stderr);self.assertEqual(json.loads(p.stdout)['updates'],2)
if __name__=='__main__':unittest.main(verbosity=2)
