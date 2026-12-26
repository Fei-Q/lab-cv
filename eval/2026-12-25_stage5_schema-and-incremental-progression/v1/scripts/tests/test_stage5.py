import unittest,tempfile,pathlib,json,sqlite3,sys,shutil,subprocess,contextlib,io
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from schema import parse,empty_state,history_context,update_state,make_prompt,jcompact
from prepare import select,jobs,prepare
from run import connect,bind,previous_state,phase_jobs
from report import counts,report,evaluate_review
from util import CFG,write,read,sha,csvread,csvwrite,probe,verify_inputs,HERE
class SchemaTest(unittest.TestCase):
    def test_strict(self):
        self.assertTrue(parse('[[0,3,"opens a tube","seen"]]','R0')['strict'])
        self.assertTrue(parse('{"new":{"e1":"tube"},"events":[[1,2,"open",{"target":"e1"},"seen"]]}','R1')['strict'])
        self.assertTrue(parse('{"new":{"e1":"tube"},"events":[[1,2,"e1","opened",null,"seen"]]}','R2')['strict'])
        self.assertTrue(parse('{"new":{},"events":[]}','R1')['strict'])
    def test_conservative_alias(self):
        r=parse('{"new":{"e1":"tube"},"events":[[1,2,"opening",{"target":"e1"},"seen"]]}','R1')
        self.assertTrue(r['valid']);self.assertFalse(r['strict']);self.assertEqual(r['events'][0]['record'][2],'open')
    def test_invalid(self):
        for raw in ['{"new":{},"events":[[0,1,"open",{"target":"e1"},"seen"]]}','{"new":{},"events":[[0,1,"open",{"target":null},"seen"]]}','{"new":{},"events":[[0,25,"open",{"target":null},"uncertain"]]}','{"new":{},"new":{},"events":[]}','{"new":{"e1":"tube"},"events":[]}','```json\n{"new":{},"events":[]}\n```']:
            self.assertFalse(parse(raw,'R1')['valid'],raw)
        self.assertFalse(parse('[[0,NaN,"x","seen"]]','R0')['valid'])
        self.assertFalse(parse('{"new":{"e1":"tube","e2":"tip"},"events":[[1,2,"e1","opened","e2","seen"]]}','R2')['valid'])
    def test_history(self):
        first=parse('{"new":{"e1":"tube"},"events":[[1,2,"open",{"target":"e1"},"seen"]]}','R1')
        state=empty_state();update_state(state,first,0,'w0');ctx=history_context(state)
        self.assertEqual(ctx['new_ids_start_at'],2);self.assertEqual(ctx['known'],{'e1':'tube'})
        self.assertFalse(parse('{"new":{"e1":"new tube"},"events":[[1,2,"open",{"target":"e1"},"seen"]]}','R1',ctx['known'],2)['valid'])
        second=parse('{"new":{},"events":[[1,2,"close",{"target":"e1"},"seen"]]}','R1',ctx['known'],2)
        self.assertTrue(second['valid']);update_state(state,second,24,'w1')
        self.assertEqual(state['ledger'][1]['s'],25)
        update_state(state,parse('bad','R1'),48,'w2')
        self.assertEqual(history_context(state)['prior_windows_unparsed'],['w2'])
        self.assertEqual(len(state['ledger']),2)
        self.assertIn('Compact prior context',make_prompt('R1',state,48))
    def test_history_budget(self):
        s=empty_state()
        for i in range(1,100):
            r=parse(jcompact({'new':{f'e{i}':'x'*100},'events':[[1,2,'open',{'target':f'e{i}'},'seen']]}),'R1',{},i)
            update_state(s,r,0,f'w{i}')
        c=history_context(s);self.assertLessEqual(len(jcompact(c)),CFG['history_chars']);self.assertLessEqual(len(c['known']),48)
        self.assertEqual(c['new_ids_start_at'],100);self.assertTrue(c['omitted_entities']>0);self.assertTrue(c['omitted_events']>0)
    def test_query(self):
        a=parse('{"new":{"e1":"tube"},"events":[[1,2,"open",{"target":"e1"},"seen"],[2,3,"close",{"target":"e1"},"uncertain"]]}','R1')
        b=parse('{"new":{"e1":"tube"},"events":[[1,2,"e1","opened",null,"seen"]]}','R2')
        self.assertEqual(counts(a,'R1'),counts(b,'R2'));self.assertIsNone(counts(a,'R0'))
class PlanTests(unittest.TestCase):
    def test_selection_and_jobs(self):
        data=[dict(id=f'P{p:02d}_{i:02d}_01',participant=f'P{p:02d}',protocol=f'{i:02d}',duration=100) for p in range(5) for i in range(1,8)]
        rr=select(data);self.assertEqual(len(rr),8);self.assertEqual(len({r['protocol'] for r in rr}),7);self.assertEqual(rr,select(data))
        windows=[dict(id=f'{r["id"]}_w{i}',recording=r['id'],index=i,offset=i*24) for r in rr for i in range(3)]
        jj=jobs(windows);self.assertEqual(len(jj),104);self.assertEqual(len({j['id'] for j in jj}),104)
        self.assertEqual(sum(j['condition']=='history' for j in jj),32);self.assertEqual(len(phase_jobs(dict(jobs=jj,preflight_recording=rr[0]['id']),'preflight')),8)
        self.assertEqual({j['expected_visual_tokens'] for j in jj},{9408})
    def test_frozen_inputs(self):verify_inputs()
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg unavailable')
    def test_synthetic_prepare_report(self):
        # Synthetic color video: tests mechanics only; never passed to a model.
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t);src=root/'src';src.mkdir();base=src/'base.mp4'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=c=gray:s=64x48:r=4','-t','76','-c:v','libx264','-threads','1',str(base)],check=True)
            assets={}
            names=[f'P{p:02d}_{i:02d}_01' for p in range(1,6) for i in range(1,8)][:30]
            from os import link
            for x in names:
                dst=src/(x+'.mp4');link(base,dst);assets[str(dst)]={'sha256':sha(base),'bytes':base.stat().st_size}
            inp=root/'inputs';inp.mkdir();write(inp/'sources.json',{'assets':assets});run=root/'run'
            with patch('prepare.INPUT',inp),patch('prepare.verify_inputs'),patch('prepare.check_space'):
                with contextlib.redirect_stdout(io.StringIO()):prepare(src,run)
                with contextlib.redirect_stdout(io.StringIO()):prepare(src,run) # idempotent
            p=read(run/'plan.json');self.assertEqual(len(p['jobs']),104)
            self.assertEqual(len(read(run/'media_manifest.json')),24)
            db=connect(run/'full/results.sqlite');bind(db,sha(run/'plan.json'))
            for m in p['models']:
                for j in p['jobs']:
                    raw='[]' if j['representation']=='R0' else '{"new":{},"events":[]}'
                    state=previous_state(db,m,j);ctx=history_context(state) if state is not None else None
                    z=dict(job=j,raw_response=raw,parsed=parse(raw,j['representation']),history_context=ctx,seconds=.1,wall_seconds=.11,output_tokens=10,input_tokens=9500,generation_seconds=.09,preprocess_seconds=.01,visual_tokens=9408)
                    db.execute('INSERT INTO records VALUES(?,?,?,?,?)',(m,j['id'],'ok',.11,json.dumps(z)));db.commit()
            db.close();out=run/'report-full'
            with contextlib.redirect_stdout(io.StringIO()):report(run,'full',out)
            self.assertEqual(len(csvread(out/'blind_review.csv')),208)
            self.assertEqual(len(csvread(out/'history_paired.csv')),64)
            refs=csvread(run/'reference_windows.csv');refs[0].update(complete_review='yes',reference_fact_count='0');csvwrite(run/'reference_windows.csv',refs)
            rev=csvread(out/'blind_review.csv');r=next(r for r in rev if r['window']==refs[0]['window']);r.update(review_complete='yes',supported_claims='0',unsupported_claims='0',indeterminate_claims='0',matched_fact_ids='');csvwrite(out/'blind_review.csv',rev)
            q=csvread(out/'count_query_reference.csv');q[0].update(review_complete='yes',expected_seen_count='0');csvwrite(out/'count_query_reference.csv',q)
            with contextlib.redirect_stdout(io.StringIO()):evaluate_review(run,out)
            self.assertEqual(len(csvread(out/'semantic_review_detail.csv')),1);self.assertTrue((out/'count_query_results.csv').exists())
if __name__=='__main__':unittest.main()
