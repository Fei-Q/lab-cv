"""CPU-only native metrics, strict versus recoverable steps, paired ablations, blind review."""
from util import *
from schema import *
from prepare import phase_jobs
import sqlite3,argparse,statistics,random
def read_rows(run,phase):
    p=read(run/'plan.json');expected=phase_jobs(p,phase);allowed={j['id']:j for j in expected}
    dbpath=run/'results.sqlite';need(dbpath.exists(),'No inference results')
    with sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True) as db:
        rows=[dict(json.loads(data),model=m,id=i,status=s) for m,i,s,data in db.execute('SELECT model,id,status,data FROM records ORDER BY model,id') if i in allowed]
    return p,expected,rows
def stats(a):
    if not a:return dict(mean=None,p50=None,p95=None)
    x=sorted(a);k=(len(x)-1)*.95;i=int(k)
    return dict(mean=statistics.mean(x),p50=statistics.median(x),p95=x[i]+(x[min(i+1,len(x)-1)]-x[i])*(k-i))
def compute(r,inp,ref):
    q=r.get('parsed') or parse('',r['job']['representation'],inp['interval'])
    done=r.get('termination')=='eos';row=dict(input=inp,provenance=ref['provenance'])
    valid=bool(q['valid'] and done and r['status']=='ok')
    recovered=ev.score(q['steps'],ref['target']['steps'],q['step_schema_valid'],row,completed=done)
    strict=ev.score(q['steps'] if valid else [],ref['target']['steps'],valid,row,completed=done)
    z=dict(model=r['model'],id=r['id'],window=r['job']['window'],representation=r['job']['representation'],condition=r['job']['condition'],recording=r['job']['recording'],status=r['status'],termination='generation_limit' if r.get('termination')=='cap' else r.get('termination'),syntax=q['syntax'],contract=q['valid'],valid_complete=valid,step_schema=q['step_schema_valid'],correction_schema=q['correction_valid'],raw_rows=q['raw_rows'],wrong_shape=q['wrong_shape'],recoverable=len(q['steps']),row_errors=q['row_errors'],empty=q['empty'],score=recovered,strict_score=strict,generated_tokens=r.get('output_tokens',0),generation_s=r.get('generation_seconds',0))
    for k in ('seconds','wall_seconds','input_tokens','output_tokens','visual_tokens','preprocess_seconds','generation_seconds','peak_allocated_gib'):z[k]=r.get(k)
    if r['job']['representation'] in ('R0','R0_short'):
        native=ce.case(r.get('raw_response',''),z['termination'],row,ref['correction_target']);z['native_correction_score']=native['correction_score'];z['native_score']=native['score']
    return z
def summary(rs,expected):
    if not rs:return dict(expected=expected,recorded=0)
    sc=ev.aggregate_core(rs);st=ev.aggregate_core([dict(r,score=r['strict_score']) for r in rs])
    z=dict(expected=expected,recorded=len(rs),runtime_errors=sum(r['status']!='ok' for r in rs),json_syntax=sum(r['syntax'] for r in rs),contract_valid=sum(r['contract'] for r in rs),complete_valid=sum(r['valid_complete'] for r in rs),step_valid=sum(r['step_schema'] for r in rs),cap_hits=sum(r['termination']=='generation_limit' for r in rs),valid_empty=sum(r['valid_complete'] and r['empty'] for r in rs),recoverable_rows=sum(r['recoverable'] for r in rs),wrong_shape_rows=sum(r['wrong_shape'] for r in rs),step_f1_recovered=sc['step']['0.5']['f1'],step_f1_strict=st['step']['0.5']['f1'],step_f1_tiou_07=sc['step']['0.7']['f1'],objects_f1=sc['objects']['f1'],description_token_f1=sc['description_token_overlap']['f1'],boundary_mae=sc['matched_boundary_mae_s'],recovery_rate=sc['recovery']['rate'],damage_rate=sc['damage']['rate'])
    for f in ('seconds','wall_seconds','input_tokens','output_tokens','preprocess_seconds','generation_seconds','peak_allocated_gib'):
        z.update({f+'_'+k:v for k,v in stats([r[f] for r in rs if r[f] is not None]).items()})
    cor=[r['native_correction_score'] for r in rs if 'native_correction_score' in r]
    if cor:
        z['correction_all_f1']=ev.f1(*[sum(x['all'][i] for x in cor) for i in range(3)])['f1'];z['correction_enabled_f1']=ev.f1(*[sum(x['enabled'][i] for x in cor) for i in range(3)])['f1']
    return z
def report(run,phase,out):
    plan,expected,rows=read_rows(run,phase);inputs=read(run/'model_inputs.json');refs=read(run/'references_evaluator_only.json');media=read(run/'media_manifest.json')
    need(rows,'No records for selected phase');out.mkdir(parents=True,exist_ok=True)
    cases=[compute(r,inputs[r['job']['window']],refs[r['job']['window']]) for r in rows]
    groups=collections.defaultdict(list);ex=collections.Counter((j['representation'],j['condition']) for j in expected)
    for r in cases:groups[r['model'],r['representation'],r['condition']].append(r)
    models=sorted({r['model'] for r in cases})
    csvwrite(out/'summary.csv',[dict(model=m,representation=f,condition=c,**summary(groups[m,f,c],n)) for m in models for (f,c),n in sorted(ex.items())])
    contrasts=[('descriptions',('R0','independent'),('R0_short','independent')),('corrections',('R0_short','independent'),('R1','independent')),('serialization',('R1','independent'),('R2','independent')),('history_R1',('R1','independent'),('R1','history')),('history_R2',('R2','independent'),('R2','history'))]
    paired=[];per=[]
    for m in models:
        for label,aa,bb in contrasts:
            a={r['window']:r for r in groups[(m,*aa)]};b={r['window']:r for r in groups[(m,*bb)]};ids=sorted(a.keys()&b.keys())
            if not ids:continue
            for rec in ['ALL']+sorted({a[i]['recording'] for i in ids}):
                ii=[i for i in ids if rec=='ALL' or a[i]['recording']==rec];sa=summary([a[i] for i in ii],len(ii));sb=summary([b[i] for i in ii],len(ii))
                d=dict(model=m,contrast=label,recording=rec,paired_n=len(ii))
                for k in ('complete_valid','step_f1_recovered','step_f1_strict','objects_f1','description_token_f1','seconds_mean','seconds_p95','output_tokens_mean','cap_hits'):
                    d[k+'_baseline']=sa.get(k);d[k+'_variant']=sb.get(k);d[k+'_delta']=sb[k]-sa[k] if sa.get(k) is not None and sb.get(k) is not None else None
                paired.append(d)
            for i in ids:
                x,y=a[i],b[i];per.append(dict(model=m,contrast=label,window=i,recording=x['recording'],baseline_valid=x['valid_complete'],variant_valid=y['valid_complete'],baseline_matched=x['score']['matches']['0.5'],variant_matched=y['score']['matches']['0.5'],ref_count=x['score']['n_ref'],seconds_baseline=x['seconds'],seconds_variant=y['seconds'],tokens_baseline=x['output_tokens'],tokens_variant=y['output_tokens']))
    if paired:csvwrite(out/'paired_summary.csv',paired);csvwrite(out/'paired_cases.csv',per)
    # B0 same-window deterministic baseline, no GPU and no claim of independent visual grounding.
    b0=[]
    for w in sorted({j['window'] for j in expected}):
        row=dict(input=inputs[w],provenance=refs[w]['provenance']);pred=ev.baseline(row);b0.append(dict(score=ev.score(pred,refs[w]['target']['steps'],True,row),termination='not_applicable'))
    write(out/'b0_metrics.json',ev.aggregate_core(b0))
    write(out/'cases.json',cases)
    with (out/'predictions.jsonl').open('w') as f:
        for r in rows:f.write(compact(r)+'\n')
    blinded=[];key=[]
    for r in rows:
        j=r['job'];w=j['window'];rid=hashlib.sha256(f'{r["model"]}|{r["id"]}|v2'.encode()).hexdigest()[:16]
        key.append(dict(review_id=rid,model=r['model'],representation=j['representation'],condition=j['condition'],window=w))
        blinded.append(dict(review_id=rid,window=w,source=media[w]['source'],start_s=media[w]['interval'][0],end_s=media[w]['interval'][1],raw=r['raw_response'],history_context=compact(r.get('history_context')),review_complete='',supported_claims='',unsupported_claims='',indeterminate_claims='',missed_meaningful_facts='',description_sufficient='',notes=''))
    random.Random(42).shuffle(blinded);csvwrite(out/'review_key_PRIVATE.csv',key)
    f=out/'blind_review.csv'
    if not f.exists():csvwrite(f,blinded)
    elif {x['review_id'] for x in csvread(f)}!={x['review_id'] for x in blinded}:print('Existing blind review retained; use a new --out for updated inventory.')
    write(out/'receipt.json',dict(phase=phase,plan_sha=sha(run/'plan.json'),recorded=len(rows),expected_per_model=len(expected),note='Annotation agreement, not independently judged visual truth. Strict score excludes invalid/unfinished entire responses; recovered score includes valid rows even from wrong serialization. Partial runs must not be compared as complete.'))
    print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--phase',choices=['preflight','full'],default='full');p.add_argument('--out',type=pathlib.Path);a=p.parse_args();report(a.run,a.phase,a.out or a.run/('report-'+a.phase))
