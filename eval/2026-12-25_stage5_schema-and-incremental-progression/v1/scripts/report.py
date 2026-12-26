"""CPU reporting, blinded visual review and deterministic count-query evaluation."""
from util import *
from schema import *
import argparse,sqlite3,statistics,random
from cpu_audit import agg
COMMON={'pick_up':'picked_up','put_down':'put_down','open':'opened','close':'closed','aspirate':'aspirates_from','dispense':'dispenses_into','press':'pressed','activate':'activated','deactivate':'deactivated'}
def counts(parsed,fmt):
    if not parsed or not parsed['valid'] or fmt=='R0':return None
    inv={v:k for k,v in COMMON.items()};c=collections.Counter()
    for event in parsed['events']:
        r=event['record']
        if r[-1]!='seen':continue
        op=r[2] if fmt=='R1' else inv.get(r[3])
        if op in COMMON:c[op]+=1
    return {k:c[k] for k in COMMON}
def read_rows(run,phase):
    p=run/phase/'results.sqlite'
    if not p.exists():return []
    with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as db:
        return [dict(json.loads(z),model=m,id=i,status=s,wall_seconds=elapsed) for m,i,s,elapsed,z in db.execute('SELECT model,id,status,seconds,data FROM records ORDER BY model,id')]
def review_id(r):return hashlib.sha256((CFG['schema']+'|'+r['model']+'|'+r['id']).encode()).hexdigest()[:16]
def create_csv(path,rows,fields=None):
    if not path.exists():csvwrite(path,rows,fields)
def summary(rows,expected):
    ok=[r for r in rows if r['status']=='ok'];v=[r for r in ok if (r.get('parsed') or {}).get('valid')]
    events=[(r,e['record']) for r in v for e in r['parsed']['events']]
    out=dict(expected=expected,recorded=len(rows),runtime_errors=len(rows)-len(ok),missing=expected-len(rows),json_syntax=sum(r['parsed']['syntax'] for r in ok),strict=sum(r['parsed']['strict'] for r in ok),normalized_valid=len(v),alias_used=sum(bool(r['parsed']['aliases']) for r in v),empty=sum(not r['parsed']['events'] for r in v),events=len(events),uncertain=sum(e[-1]=='uncertain' for _,e in events),fallback=sum((r['job']['representation']=='R1' and e[2]=='other') or (r['job']['representation']=='R2' and str(e[3]).startswith('other:')) for r,e in events),cap_hits=sum(r.get('generation_cap_hit',False) for r in ok),history_with_gaps=sum(bool((r.get('history_context') or {}).get('prior_windows_unparsed')) for r in ok),history_truncated=sum(bool((r.get('history_context') or {}).get('omitted_events') or (r.get('history_context') or {}).get('omitted_entities')) for r in ok))
    for f in ['seconds','wall_seconds','generation_seconds','preprocess_seconds','input_tokens','visual_tokens','output_tokens','peak_allocated_gib']:
        out.update({f+'_'+k:z for k,z in agg([r[f] for r in ok if isinstance(r.get(f),(int,float))]).items()})
    out['compute_to_video_ratio']=out['seconds_total']/(len(ok)*CFG['window_s']) if ok else None
    return out
def report(run,phase,out):
    plan=read(run/'plan.json');media=read(run/'media_manifest.json');rows=read_rows(run,phase);need(rows,'No run records')
    expected=plan['jobs'] if phase=='full' else [j for j in plan['jobs'] if j['recording']==plan['preflight_recording'] and j['index']<2]
    groups=collections.defaultdict(list);exp=collections.Counter((j['representation'],j['condition']) for j in expected)
    for r in rows:groups[r['model'],r['job']['representation'],r['job']['condition']].append(r)
    out.mkdir(parents=True,exist_ok=True)
    csvwrite(out/'summary.csv',[dict(model=m,representation=f,condition=c,**summary(groups[m,f,c],n)) for m in plan['models'] for (f,c),n in sorted(exp.items())])
    by={(r['model'],r['id']):r for r in rows};pair=[]
    for r in rows:
        j=r['job']
        if j['condition']!='history':continue
        x=by.get((r['model'],j['window']+'/'+j['representation']+'/independent'))
        if not x or x['status']!='ok' or r['status']!='ok':continue
        pair.append(dict(model=r['model'],representation=j['representation'],recording=j['recording'],window=j['window'],history_valid=r['parsed']['valid'],independent_valid=x['parsed']['valid'],history_gap=bool(r['history_context']['prior_windows_unparsed']),**{f'{k}_delta_history_minus_independent':r[k]-x[k] for k in ['seconds','input_tokens','output_tokens','generation_seconds','preprocess_seconds']}))
    csvwrite(out/'history_paired.csv',pair,fields=list(pair[0]) if pair else ['model','representation','recording','window'])
    with (out/'predictions.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    with (out/'history_ledgers.jsonl').open('w') as f:
        for m in plan['models']:
            for fmt in CFG['history_formats']:
                for rec in sorted({j['recording'] for j in expected}):
                    state=empty_state();covered=[]
                    for i in range(CFG['windows']):
                        w=f'{rec}_w{i}';c='independent' if i==0 else 'history';r=by.get((m,f'{w}/{fmt}/{c}'))
                        if not r or r['status']!='ok':break
                        covered.append(w);update_state(state,r['parsed'],i*CFG['window_s'],w)
                    if covered:f.write(jcompact(dict(model=m,representation=fmt,recording=rec,covered=covered,**state))+'\n')
    # Blind model and arm, not representation; reviewers can see prior registry if required to interpret IDs.
    review=[];mapping=[];cross=[]
    for r in rows:
        j=r['job'];rid=review_id(r);mapping.append(dict(review_id=rid,model=r['model'],representation=j['representation'],condition=j['condition'],window=j['window']))
        ctx=r.get('history_context') or {}
        review.append(dict(review_id=rid,window=j['window'],clip=media[j['window']]['path'],raw_response=r.get('raw_response',''),entity_context=jcompact(ctx.get('known',{})),parse_usable=bool((r.get('parsed') or {}).get('valid')),review_complete='',supported_claims='',unsupported_claims='',indeterminate_claims='',matched_fact_ids='',notes=''))
        if j['condition']=='history':
            cross.append(dict(review_id=rid,recording=j['recording'],window=j['window'],prior_context=jcompact(ctx),raw_response=r.get('raw_response',''),review_complete='',correct_reused_ids='',incorrect_reused_ids='',unresolved_identity='',missed_reuse='',duplicate_old_events='',unsupported_history_carryover='',notes=''))
    rng=random.Random(CFG['seed']);rng.shuffle(review);rng.shuffle(cross)
    csvwrite(out/'review_key_PRIVATE.csv',mapping)
    # Prevent stale manual review when reporting a partial run and then rerunning.
    for name,data in [('blind_review.csv',review),('history_identity_review.csv',cross)]:
        if not data:continue
        path=out/name
        if path.exists():
            existing={r['review_id'] for r in csvread(path)}
            need(existing=={r['review_id'] for r in data},'Existing review inventory differs; choose a new --out directory')
        else:csvwrite(path,data)
    create_csv(out/'count_query_reference.csv',[dict(window=w['id'],operation=op,expected_seen_count='',review_complete='',notes='') for w in plan['windows'] for op in COMMON])
    write(out/'report_receipt.json',dict(phase=phase,plan_sha=sha(run/'plan.json'),rows=len(rows),expected=len(expected)*len(plan['models']),source=str(run),semantic_review='Pending independent video review; syntactic validity is not semantic accuracy.'))
    print('Report:',out)
def integer(x):
    v=int(x);need(v>=0,'Negative review count');return v
def evaluate_review(run,out):
    refs={}
    for r in csvread(run/'reference_facts.csv'):
        if not r['fact_id']:continue
        need(r['observability'] in ('visible','indeterminate'),'Use visible or indeterminate for reference facts')
        if r['observability']=='visible':
            need(r['fact_id'] not in refs.setdefault(r['window'],set()),'Duplicate fact ID');refs[r['window']].add(r['fact_id'])
    reviewed={}
    for r in csvread(run/'reference_windows.csv'):
        if r['complete_review'].strip().lower()=='yes':
            n=integer(r['reference_fact_count']);need(n==len(refs.get(r['window'],set())),'Fact count differs '+r['window']);reviewed[r['window']]=n
    key={r['review_id']:r for r in csvread(out/'review_key_PRIVATE.csv')}
    detail=[];semantic_groups=collections.defaultdict(list)
    for r in csvread(out/'blind_review.csv'):
        if r['review_complete'].strip().lower()!='yes':continue
        k=key[r['review_id']];w=k['window'];need(w in reviewed,'Review reference first '+w)
        supported,unsupported,indeterminate=[integer(r[x]) for x in ('supported_claims','unsupported_claims','indeterminate_claims')]
        matched={v.strip() for v in r['matched_fact_ids'].split(';') if v.strip()};need(matched<=refs.get(w,set()),'Unknown reference fact ID');need(len(matched)<=supported,'More matched facts than supported atomic claims')
        # Invalid records cannot enter deterministic pipeline; raw semantic review remains diagnostic.
        usable=r['parse_usable'].lower()=='true'
        z=dict(**k,parse_usable=usable,supported_claims=supported,unsupported_claims=unsupported,indeterminate_claims=indeterminate,matched_facts=len(matched),usable_matched_facts=len(matched) if usable else 0,reference_facts=reviewed[w]);detail.append(z);semantic_groups[k['model'],k['representation'],k['condition']].append(z)
    if detail:
        csvwrite(out/'semantic_review_detail.csv',detail)
        sums=[]
        for k,rr in sorted(semantic_groups.items()):
            sums0={f:sum(r[f] for r in rr) for f in ('supported_claims','unsupported_claims','indeterminate_claims','matched_facts','usable_matched_facts','reference_facts')}
            a,b,c=[sums0[f] for f in ('supported_claims','unsupported_claims','indeterminate_claims')]
            n=sums0['reference_facts'];sums.append(dict(model=k[0],representation=k[1],condition=k[2],reviewed_predictions=len(rr),**sums0,precision_judged=a/(a+b) if a+b else None,indeterminate_rate=c/(a+b+c) if a+b+c else None,raw_fact_recall=sums0['matched_facts']/n if n else None,usable_fact_recall=sums0['usable_matched_facts']/n if n else None))
        csvwrite(out/'semantic_review_summary.csv',sums)
        # Matched history evaluation on the same reviewed windows.
        index={(r['model'],r['representation'],r['window'],r['condition']):r for r in detail}
        hist=[]
        for r in detail:
            if r['condition']!='history':continue
            x=index.get((r['model'],r['representation'],r['window'],'independent'))
            if x:hist.append(dict(model=r['model'],representation=r['representation'],window=r['window'],usable_matched_fact_delta=r['usable_matched_facts']-x['usable_matched_facts'],unsupported_claim_delta=r['unsupported_claims']-x['unsupported_claims'],reference_facts=r['reference_facts']))
        if hist:csvwrite(out/'semantic_history_paired.csv',hist)
    truth={}
    for r in csvread(out/'count_query_reference.csv'):
        if r['review_complete'].lower()=='yes':
            need(r['window'] in reviewed,'Count query requires completed reference video review')
            need(r['operation'] in COMMON,'Unknown common operation');truth[r['window'],r['operation']]=integer(r['expected_seen_count'])
    tests=[]
    for r in read_rows(run,'full'):
        j=r['job']
        if j['representation']=='R0':continue
        c=counts(r.get('parsed'),j['representation'])
        for op in COMMON:
            if (j['window'],op) in truth:
                target=truth[j['window'],op];prediction=c[op] if c is not None else None
                tests.append(dict(model=r['model'],representation=j['representation'],condition=j['condition'],window=j['window'],operation=op,target=target,prediction=prediction,correct=prediction==target,usable=c is not None))
    if tests:
        csvwrite(out/'count_query_results.csv',tests)
        gg=collections.defaultdict(list)
        for r in tests:gg[r['model'],r['representation'],r['condition']].append(r)
        csvwrite(out/'count_query_summary.csv',[dict(model=k[0],representation=k[1],condition=k[2],n=len(v),usable=sum(x['usable'] for x in v),correct=sum(x['correct'] for x in v),accuracy=sum(x['correct'] for x in v)/len(v)) for k,v in sorted(gg.items())])
    identity=[]
    for r in csvread(out/'history_identity_review.csv') if (out/'history_identity_review.csv').exists() else []:
        if r['review_complete'].lower()=='yes':
            identity.append(dict(**key[r['review_id']],**{f:integer(r[f]) for f in ('correct_reused_ids','incorrect_reused_ids','unresolved_identity','missed_reuse','duplicate_old_events','unsupported_history_carryover')}))
    if identity:csvwrite(out/'history_identity_results.csv',identity)
    print('Reviewed predictions:',len(detail),'count queries:',len(tests),'identity reviews:',len(identity))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['report','score-review']);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--phase',choices=['preflight','full'],default='full');p.add_argument('--out',type=pathlib.Path);a=p.parse_args();out=a.out or a.run/('report-'+a.phase)
    if a.command=='report':report(a.run,a.phase,out)
    else:need(a.phase=='full','Score only full report');evaluate_review(a.run,out)
