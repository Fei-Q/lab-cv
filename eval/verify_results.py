"""CPU-only audit of the frozen evaluation package (Python standard library)."""
from pathlib import Path
from collections import Counter
import hashlib, json, math, sqlite3, tempfile, zipfile, subprocess, sys

HERE=Path(__file__).resolve().parent
S1=HERE/'2026-12-24_stage1_lsv-procedural-monitoring'
S2=HERE/'2026-12-24_stage2_finebio-capability-diagnostics'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_manifest():
    for line in (HERE/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ',1)
        assert sha(HERE/name)==h,name
def verify_stage1():
    for config,expected in [('config.baselines.recorded.json','1819782afd0966618d61164d4a8cce03eec03e563272df8f5646ebc33a606b9c'),('config.json','5bf10a170c2825715fda443be3936747f4666787565a4b19d42c10e7e8847c07')]:
        fp=hashlib.sha256(b''.join((S1/'scripts'/p).read_bytes() for p in (config,'common.py','backends.py','worker.py'))+b'sdpa').hexdigest()
        assert fp==expected,(config,fp)
    expected={'monitoring_step':255,'monitor_next_step':512,'pmd':246}
    correct={'monitoring_step':'observed_step_correct','monitor_next_step':'current_step_correct','pmd':'binary_correct'}
    records=0
    for archive,models in [('baselines-complete.zip',['qwen7','labos7','cambrian7']),('labcv-e3-e5-complete.zip',['labcv_e3','labcv_e5'])]:
        with zipfile.ZipFile(S1/'results'/archive) as z:
            assert z.testzip() is None
            report=json.loads(z.read('native_summary.json'))
            controls=json.loads(z.read('control_summary.json'))
            for m in models:
                for t,n in expected.items():
                    pre=f'exports/{m}/{t}/'
                    rows=[json.loads(x) for x in z.read(pre+'predictions.jsonl').splitlines()]
                    s=report[m+'/'+t]
                    assert len(rows)==n==s['expected']==s['recorded']
                    assert len({r['eval_key'] for r in rows})==n
                    assert sum(bool(r.get(correct[t])) for r in rows)==s['correct']
                    assert sum(not r.get('pred_parse_ok') for r in rows if not r.get('error'))==s['unparsed']
                    records+=n
                    if t=='pmd':continue
                    native={r['eval_key']:r for r in rows}
                    for c in ['text','swap']:
                        cc=[json.loads(x) for x in z.read(pre+c+'.jsonl').splitlines()]
                        cs=controls[m+'/'+t][c];assert len(cc)==50==cs['matched_recorded']
                        assert len({r['eval_key'] for r in cc})==50
                        assert sum(bool(native[r['eval_key']].get(correct[t])) for r in cc)==cs['native_correct']
                        assert sum(bool(r.get(correct[t])) for r in cc)==cs['original_target_correct']
                        records+=len(cc)
    assert records==6065
    print('Stage 1: 6,065 complete exported predictions; native and control count checks passed; both inference fingerprints match.')
def equivalent(a,b):
    if isinstance(a,float) and isinstance(b,float): return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    if isinstance(a,dict) and isinstance(b,dict): return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list): return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b
def verify_stage2():
    with zipfile.ZipFile(S2/'results/stage2-complete.zip') as z, tempfile.TemporaryDirectory() as temp:
        assert z.testzip() is None
        z.extractall(temp);p=Path(temp);panel=p/'panel';report=p/'report'
        manifest=json.loads((panel/'panel_manifest.json').read_text())
        for name,h in manifest['files'].items(): assert sha(panel/name)==h,name
        assert sha(S2/'scripts/prepare.py')==manifest['prepare_sha256']
        assert sha(S2/'scripts/reference/finebio_vocabulary_v1.json')==manifest['vocab_sha256']
        assert sha(S2/'scripts/reference/protocols.json')==manifest['protocol_sha256']
        with sqlite3.connect(p/'run/full/results.sqlite') as db:
            assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
            config=json.loads(db.execute("SELECT value FROM meta WHERE key='configuration'").fetchone()[0])
            assert sha(panel/'panel_manifest.json')==config['panel']
            assert sha(panel/'media_receipts.json')==config['media']
            for stage,d in [('stage1',S1),('stage2',S2)]:
                for name,h in config[stage].items():assert sha(d/'scripts'/name)==h,name
            assert dict(db.execute("SELECT model,count(*) FROM records WHERE status='ok' GROUP BY model"))=={m:576 for m in ['labcv_m0','labcv_e5','qwen7','labos7','cambrian7']}
        # Independently regenerate exact archived report from the original evaluator.
        out=p/'recomputed'
        subprocess.run([sys.executable,str(S2/'scripts/report.py'),'--panel',str(panel),'--run',str(p/'run'),'--export',str(out),'--quiet'],check=True)
        for name in ['summary.json','matched_controls.json']:
            assert equivalent(json.loads((out/name).read_text()),json.loads((report/name).read_text())),name
        refs=json.loads((panel/'references.json').read_text())
        assert len(refs)==576
        pred=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
        lookup={(x['model'],x['id']):x for x in pred}
        print('Stage 2: 2,880 successful jobs; replay of summary/matched controls (float tolerance 1e-12) and source hashes passed.')
        print('Boundary targets:',dict(Counter(x['target'] for x in refs if x['task']=='boundary' and x['condition']=='native')))
        for m in ['labcv_m0','labcv_e5','qwen7','labos7','cambrian7']:
            a=[x for x in pred if x['model']==m and x['task']=='verb' and x['condition']=='native']
            def hit(row,task): return lookup[m,row['case_id']+'/'+task+'/native']['correct']
            vo=sum(x['correct'] and hit(x,'manipulated_object') for x in a)
            voh=sum(x['correct'] and hit(x,'manipulated_object') and hit(x,'hand_side') for x in a)
            affected=[x for x in a if (m,x['case_id']+'/affected_object/native') in lookup]
            full=sum(x['correct'] and hit(x,'manipulated_object') and hit(x,'hand_side') and hit(x,'affected_object') for x in affected)
            print(m,'verb+object',vo,'/60; +hand',voh,'/60; +affected object',full,'/28')
if __name__=='__main__':
    verify_manifest();verify_stage1();verify_stage2()
    subprocess.run([sys.executable,str(HERE/'2026-12-24_stage3_specialist-fusion'/'verify.py')],check=True)
