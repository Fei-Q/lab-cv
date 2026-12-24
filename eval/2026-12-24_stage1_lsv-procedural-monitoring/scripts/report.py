"""Official native scores and explicitly separate all-case/paired diagnostic summaries."""
import argparse,csv
from common import *
def ratio(a,b):return a/b if b else None
def summarize(rr,expected,correct):
    ok=[r for r in rr if not r.get('error')]
    return {'expected':expected,'recorded':len(rr),'runtime_errors':len(rr)-len(ok),'missing':expected-len(rr),'unparsed':sum(not r.get('pred_parse_ok') for r in ok),'correct':sum(bool(r.get(correct)) for r in ok),'all_case_accuracy':ratio(sum(bool(r.get(correct)) for r in ok),expected)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',default='stage1');a=p.parse_args()
    root=paths(a.root)[0];run=root/'runs'/a.run;db=db_open(run/'results.sqlite');get=upstream(root);summary={};controls_out={}
    for m in MODELS:
        for t in TASKS:
            task=get(t);correct={'monitoring_step':'observed_step_correct','monitor_next_step':'current_step_correct','pmd':'binary_correct'}[t]
            pred={'monitoring_step':'pred_observed_step_id','monitor_next_step':'pred_current_step_id','pmd':'pred_binary'}[t]
            def fetch(c):return [task.parse_record(json.loads(x[0])) for x in db.execute('SELECT data FROM results WHERE model=? AND task=? AND condition=? ORDER BY id',(m,t,c))]
            rr=fetch('native')
            if not rr:continue
            dest=run/'exports'/m/t;dest.mkdir(parents=True,exist_ok=True)
            with open(dest/'predictions.jsonl','w') as f:
                for r in rr:f.write(json.dumps(r,default=str,ensure_ascii=False)+'\n')
            reference=rows(root,t);s=summarize(rr,len(reference),correct)
            s['complete']=len(rr)==len(reference);s['official_metrics']=task.score(rr)
            s['strata']={}
            for field in (['target_binary','mistake_type','needs_review'] if t=='pmd' else ['view_role','subset','history_variant','target_advances_step']):
                vals={str(r.get(field)) for r in reference}
                if vals=={'None'}:continue
                s['strata'][field]={v:summarize([r for r in rr if str(r.get(field))==v],sum(str(r.get(field))==v for r in reference),correct) for v in sorted(vals)}
            if t=='pmd':
                recalls=[v['all_case_accuracy'] for v in s['strata']['target_binary'].values()];s['all_case_binary_balanced_accuracy']=sum(recalls)/len(recalls)
            s['compute']={'gpu_seconds_successful':sum(r.get('seconds',0) for r in rr if not r.get('error')),'peak_allocated_gib':max((r.get('peak_allocated_gib',0) for r in rr),default=0),'cap_hits':sum(bool(r.get('generation_cap_hit')) for r in rr)}
            summary[f'{m}/{t}']=s
            if t=='pmd':continue
            from lsvbench.parsing import normalize_step_id
            native={r['eval_key']:r for r in rr};cc={}
            for c in ['text','swap']:
                rs=fetch(c)
                if not rs:continue
                with open(dest/f'{c}.jsonl','w') as f:
                    for r in rs:f.write(json.dumps(r,default=str,ensure_ascii=False)+'\n')
                paired=[(native[r['eval_key']],r) for r in rs if r['eval_key'] in native]
                expected=len(controls(root,t));n=len(paired)
                cc[c]={'panel_expected':expected,'matched_recorded':n,'native_correct':sum(bool(x.get(correct)) for x,y in paired),'original_target_correct':sum(bool(y.get(correct)) for x,y in paired),'both_parseable':sum(bool(x.get('pred_parse_ok') and y.get('pred_parse_ok')) for x,y in paired),'prediction_changed':sum(bool(x.get('pred_parse_ok') and y.get('pred_parse_ok') and normalize_step_id(x.get(pred))!=normalize_step_id(y.get(pred))) for x,y in paired),'runtime_errors':sum(bool(y.get('error')) for x,y in paired)}
                if c=='swap':cc[c]['donor_target_correct']=sum(bool(y.get('pred_parse_ok') and normalize_step_id(y.get(pred))==normalize_step_id(y.get('donor_target'))) for x,y in paired)
            if cc:controls_out[f'{m}/{t}']=cc
    write_json(run/'native_summary.json',summary);write_json(run/'control_summary.json',controls_out)
    with open(run/'native_summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model/task','expected','recorded','runtime_errors','unparsed','all_case_accuracy','official_primary_metric','official_primary_value','gpu_hours','peak_allocated_gib'])
        for k,s in summary.items():
            metric=get(k.split('/')[1]).primary_metric;w.writerow([k,s['expected'],s['recorded'],s['runtime_errors'],s['unparsed'],s['all_case_accuracy'],metric,s['official_metrics'].get(metric),s['compute']['gpu_seconds_successful']/3600,s['compute']['peak_allocated_gib']])
    print(run/'native_summary.csv');print(run/'native_summary.json');print(run/'control_summary.json')
if __name__=='__main__':main()
