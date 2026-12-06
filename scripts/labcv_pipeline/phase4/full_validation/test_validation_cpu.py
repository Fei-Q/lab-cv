"""CPU regression checks against the exported Phase IV results. Run with archive extracted."""
import argparse, copy, tempfile, json
from pathlib import Path
from full_validate import snapshot, screen_cases, plan_info, check_case
from execution_data import atomic
from evaluate import aggregate, baseline_cases
from monitor import dashboard,Reader,System

def main(source):
    m,d=snapshot(source);sc=screen_cases(source,m,d);p=plan_info(d,sc,True)
    assert p['new_generations']==303 and plan_info(d,sc,False)['new_generations']==408
    for tag,cs in sc.items():
        a=aggregate([cs[e] for e in m['validation_ids']]);o=json.loads((source/'validation'/tag/'metrics.json').read_text())
        for k in ('step','objects','recovery','damage','rejection'):assert a[k]==o[k],(tag,k)
    x=copy.deepcopy(next(iter(sc['E3'].values())));x['score']['n_ref']+=1
    try:check_case(x,next(r for r in d if r['id']==x['example_id']));raise AssertionError('not rejected')
    except ValueError:pass
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);b=baseline_cases(d,out/'validation/B0');assert b['n']==136 and b['step']['0.5']['matches']==302
        atomic(out/'manifest.json',{'schema':'phase4-full-validation-v1','validation_ids':[r['id'] for r in d],'evaluation_tags':list(sc),'plan':p})
        for tag,cs in sc.items():
            for eid,c in cs.items():atomic(out/'validation'/tag/'cases'/f'{eid}.json',dict(c,evaluation_origin='reused_training_screen'))
        atomic(out/'status.json',{'kind':'evaluation','phase':'paused','tag':'E3','validation_total':136});text,state=dashboard(out,Reader(),System(),resources=False)
        assert '105/408' in text and '0/303' in text and 'PAUSED' in text and 'TRAINING (committed' not in text
        # A newly generated case supplies a measured inference ETA; old cases are excluded.
        eid=next(r['id'] for r in d if r['id'] not in sc['E3']);atomic(out/'validation/E3/cases'/f'{eid}.json',dict(example_id=eid,evaluation_origin='new_generation',generation_s=20,prepare_s=1,schema_valid=True,termination='eos'))
        text,_=dashboard(out,Reader(),System(),resources=False);assert '106/408' in text and '1/303' in text and '00:00:21 / case' in text
    print('PASS: snapshot hashes, 136 rows/45 bases/23 recordings, 12 pairs, 105 case scores, 3 original-screen aggregates, full B0, tampered-score rejection, generation plan, evaluation monitor')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);main(p.parse_args().source)
