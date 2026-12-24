#!/usr/bin/env python3
"""CPU-only Stage 2 status, matched controls, and export. Reads committed records."""
import argparse, collections as C, csv, json, sqlite3, time
from pathlib import Path
from prepare import BASE,panel,read,dump,need
from run import parse,smoke
def ratio(a,b):return a/b if b else None
def export_csv(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def analyze(a):
    jobs,refs,_=panel(a.panel);rmap={r['id']:r for r in refs}
    if a.preflight:jobs=smoke(jobs)
    db=a.run/('preflight' if a.preflight else 'full')/'results.sqlite'
    if not db.exists():print('No results yet:',db);return
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as d:
        rows=d.execute('SELECT model,id,status,seconds,data FROM records').fetchall()
    groups=C.defaultdict(list);got={};models=sorted({x[0] for x in rows})
    for m,i,status,sec,data in rows:
        r=rmap[i];z=json.loads(data);raw=z['raw_response']
        state,k=parse(raw,r['options']) if r['options'] else ('qualitative',None)
        hit=k==r['answer'] if r['options'] else None
        got[m,i]=dict(model=m,**r,status=status,seconds=sec,parse=state if status=='ok' else 'runtime_error',predicted_choice=k,predicted_label=r['options'].get(k) if k and r['options'] else None,correct=bool(hit and status=='ok') if hit is not None else None,raw_response=raw,cap_hit=bool(z.get('generation_cap_hit')),input_tokens=z.get('input_tokens'),output_tokens=z.get('output_tokens'),peak_allocated_gib=z.get('peak_allocated_gib'),details=z)
    summary=[];matched=[];class_rows=[];record_rows=[];protocol_rows=[]
    for m in models:
        for j in jobs:groups[m,j['task'],j['condition']].append(j['id'])
    for (m,t,c),ids in sorted(groups.items()):
        rr=[got[m,i] for i in ids if (m,i) in got];ok=[x for x in rr if x['status']=='ok'];valid=[x for x in ok if x['parse']=='valid'];n=len(ids)
        hit=sum(x['correct'] is True for x in valid);mc=t!='describe'
        class_counts=C.defaultdict(lambda:[0,0])
        if mc:
            for i in ids:
                r=rmap[i];class_counts[r['target']][1]+=1;class_counts[r['target']][0]+=int((m,i) in got and got[m,i]['correct'])
            for k,(h,b) in sorted(class_counts.items()):class_rows.append(dict(model=m,task=t,condition=c,label=k,correct=h,expected=b,recall=h/b))
        if mc:
            for key, dest in [('video_id',record_rows),('protocol',protocol_rows)]:
                strat=C.defaultdict(lambda:[0,0])
                for i in ids:
                    label=rmap[i][key];strat[label][1]+=1;strat[label][0]+=int((m,i) in got and got[m,i]['correct'])
                for label,(h,b) in sorted(strat.items()):dest.append(dict(model=m,task=t,condition=c,**{key:label},correct=h,expected=b,accuracy=h/b))
        peak=max((x['peak_allocated_gib'] or 0 for x in rr),default=0)
        z=dict(model=m,task=t,condition=c,expected=n,OK=len(ok),errors=len(rr)-len(ok),missing=n-len(rr),parsed=len(valid) if mc else None,abstain=sum(x['parse']=='abstain' for x in ok),unparsed=sum(x['parse']=='unparsed' for x in ok),correct=hit if mc else None,accuracy_all_expected=ratio(hit,n) if mc else None,accuracy_recorded=ratio(hit,len(rr)) if mc else None,accuracy_parsed=ratio(hit,len(valid)) if mc else None,balanced_accuracy=ratio(sum(h/b for h,b in class_counts.values()),len(class_counts)) if mc else None,uniform_choice_baseline=ratio(sum(1/len(rmap[i]['options']) for i in ids),n) if mc else None,seconds=sum(x['seconds'] for x in rr),mean_seconds=ratio(sum(x['seconds'] for x in ok),len(ok)),cap_hits=sum(x['cap_hit'] for x in rr),peak_gib=peak,complete=len(ok)==n)
        summary.append(z)
        if not a.quiet:print(f'{m:12} {t:20} {c:15} {len(ok):4}/{n:<4} err={z["errors"]:<3} parsed={z["parsed"]!s:<4} acc={z["accuracy_all_expected"] if mc else None!s:<8} sec/case={z["mean_seconds"] or 0:.2f}')
    # Matched per-case comparisons: same prompt/options except the explicitly oracle text.
    for m in models:
        for t in sorted({j['task'] for j in jobs if j['task']!='describe'}):
            for cond in ('text','swap','oracle_actions','view_tpv','view_both'):
                baseline='view_fpv' if cond.startswith('view_') else 'native'
                ids=[j['case_id'] for j in jobs if j['task']==t and j['condition']==cond and f'{j["case_id"]}/{t}/{baseline}' in rmap]
                if not ids:continue
                paired=[]
                for c in ids:
                    x=got.get((m,f'{c}/{t}/{baseline}'));y=got.get((m,f'{c}/{t}/{cond}'))
                    if x and y and x['status']==y['status']=='ok':paired.append((x,y))
                both=[(x,y) for x,y in paired if x['parse']==y['parse']=='valid']
                native_correct=sum(x['correct'] for x,y in paired);condition_correct=sum(y['correct'] for x,y in paired)
                rd=dict(model=m,task=t,baseline=baseline,condition=cond,expected_pairs=len(ids),recorded_ok_pairs=len(paired),both_parseable=len(both),baseline_correct=native_correct,condition_correct=condition_correct,baseline_accuracy=ratio(native_correct,len(paired)),condition_accuracy=ratio(condition_correct,len(paired)),prediction_changed=sum(x['predicted_choice']!=y['predicted_choice'] for x,y in both),correct_to_wrong=sum(x['correct'] and not y['correct'] for x,y in paired),wrong_to_correct=sum(not x['correct'] and y['correct'] for x,y in paired))
                if cond=='swap':
                    rd.update(original_target_retained=sum(y['predicted_label']==x['target'] for x,y in paired),desired_original_to_donor=sum(x['correct'] and y['correct'] for x,y in paired),donor_correct=condition_correct)
                matched.append(rd)
    if a.export:
        out=a.export;out.mkdir(parents=True,exist_ok=True)
        export_csv(out/'summary.csv',summary);export_csv(out/'matched_controls.csv',matched);export_csv(out/'per_class.csv',class_rows);export_csv(out/'per_recording.csv',record_rows);export_csv(out/'per_protocol.csv',protocol_rows)
        dump(out/'summary.json',summary);dump(out/'matched_controls.json',matched)
        with open(out/'predictions.jsonl','w') as f:
            for z in got.values():f.write(json.dumps(z,ensure_ascii=False)+'\n')
        export_csv(out/'review_responses.csv',[{'model':z['model'],'case_id':z['case_id'],'video_id':z['video_id'],'raw_response':z['raw_response'],'reviewer':'','visibility':'','supported_claims':'','unsupported_claims':'','omitted_observed_events':'','notes':''} for z in got.values() if z['task']=='describe'])
        print('Wrote',out)
    if (a.run/'active.json').is_file():print('Active:',read(a.run/'active.json'))
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--panel',type=Path,default=BASE/'lsv-stage2-v1/panel');p.add_argument('--run',type=Path,default=BASE/'lsv-stage2-v1/run');p.add_argument('--preflight',action='store_true');p.add_argument('--export',type=Path);p.add_argument('--watch',type=float);p.add_argument('--quiet',action='store_true');a=p.parse_args()
    while True:
        analyze(a)
        if not a.watch:break
        time.sleep(a.watch)
if __name__=='__main__':main()
