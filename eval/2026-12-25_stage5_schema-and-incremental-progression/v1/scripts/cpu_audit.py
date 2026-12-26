"""CPU-only latency, format and paired descriptive diagnostics; no inference."""
import argparse, csv, json, math, statistics as st, pathlib, zipfile, collections, re
from util import HERE, csvwrite, write, sha, need
def num(x):return x if isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) else None
def pct(xs,p):
    if not xs:return None
    xs=sorted(xs);i=(len(xs)-1)*p;a=int(i);return xs[a]+(xs[min(a+1,len(xs)-1)]-xs[a])*(i-a)
def agg(xs):
    return dict(n=len(xs),mean=st.mean(xs) if xs else None,p50=pct(xs,.5),p95=pct(xs,.95),total=sum(xs))
def readlines(f):return [json.loads(l) for l in f if l.strip()]
def stage1_rows(paths):
    for src in paths:
        p=pathlib.Path(src)
        def convert(name,rows):
            m=re.search(r'(?:^|/)([^/]+)/(monitoring_step|monitor_next_step|pmd)/(predictions|text|swap)\.jsonl$',name)
            if not m:return
            model,task,cond=m.groups();cond='native' if cond=='predictions' else cond
            for r in rows:
                yield dict(r,model=model,task=task,condition=cond,id=str(r['eval_key']),_source=str(p),stage='stage1')
        if p.is_file() and zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    if re.search(r'/(monitoring_step|monitor_next_step|pmd)/(predictions|text|swap)\.jsonl$',name):
                        with z.open(name) as f:yield from convert(name,readlines(f))
        elif p.is_dir():
            for f in sorted(p.rglob('*.jsonl')):
                name=f.as_posix()
                if re.search(r'/(monitoring_step|monitor_next_step|pmd)/(predictions|text|swap)\.jsonl$',name):
                    with f.open() as stream:yield from convert(name,readlines(stream))
        else:raise ValueError('Stage1 input must be a ZIP or exports directory: '+str(p))
def normalize(r):
    d=r.get('details') or {};stage=r['stage']
    def get(k):return r.get(k,d.get(k))
    task=r['task'];ok=not r.get('error') and r.get('status','ok')=='ok'
    valid=r.get('parse')=='valid' if stage=='stage2' else r.get('pred_parse_ok')
    correct=r.get('correct') if stage=='stage2' else r.get({'monitoring_step':'observed_step_correct','monitor_next_step':'current_step_correct','pmd':'binary_correct'}[task])
    out={k:r[k] for k in ('stage','model','task','condition','id')}
    out.update(ok=ok,valid=valid,correct=correct,cap=bool(get('generation_cap_hit') or get('cap_hit')),seconds=num(get('seconds')),output_tokens=num(get('output_tokens')),input_tokens=num(get('input_tokens')),preprocess_seconds=num(get('preprocess_seconds')),generation_seconds=num(get('generation_seconds')),batch_size=num(get('batch_size')),peak_allocated_gib=num(get('peak_allocated_gib')),raw_response=get('raw_response'))
    if out['batch_size'] not in (None,1): # generation and preprocess are batch-level in archived backends
        out['preprocess_seconds']=out['generation_seconds']=None
    raw=out['raw_response'] or '';out['chars']=len(raw);out['looks_json']=raw.lstrip().startswith(('{','[','```json'))
    out['mentions_correction']=bool(re.search(r'\b(correct(?:ion|ions|ed)?|specialist|unsupported)\b',raw,re.I))
    return out
def stats(rows):
    ok=[r for r in rows if r['ok']];timed=[r for r in ok if r['seconds'] is not None]
    a=dict(n=len(rows),ok=len(ok),valid=sum(r['valid'] is True for r in ok),valid_known=sum(r['valid'] is not None for r in ok),correct=sum(r['correct'] is True for r in ok),correct_known=sum(r['correct'] is not None for r in ok),cap_hits=sum(r['cap'] for r in ok),json_like=sum(r['looks_json'] for r in ok),correction_word_hits=sum(r['mentions_correction'] for r in ok))
    for f in ['seconds','output_tokens','input_tokens','preprocess_seconds','generation_seconds','peak_allocated_gib','chars']:
        a.update({f+'_'+k:v for k,v in agg([r[f] for r in ok if r[f] is not None]).items()})
    total=sum(r['seconds'] for r in timed)
    a['cap_share_seconds']=sum(r['seconds'] for r in timed if r['cap'])/total if total else None
    for label,fn in [('cap',lambda r:r['cap']),('noncap',lambda r:not r['cap'])]:
        xs=[r['seconds'] for r in timed if fn(r)];a[label+'_n']=len(xs);a[label+'_seconds_mean']=st.mean(xs) if xs else None
        ss=[r for r in ok if fn(r)];a[label+'_correct']=sum(r['correct'] is True for r in ss);a[label+'_correct_known']=sum(r['correct'] is not None for r in ss);a[label+'_valid']=sum(r['valid'] is True for r in ss);a[label+'_valid_known']=sum(r['valid'] is not None for r in ss)
    pts=[(r['output_tokens'],r['generation_seconds']) for r in ok if r['output_tokens'] is not None and r['generation_seconds'] is not None]
    a['token_generation_pearson']=st.correlation(*zip(*pts)) if len(pts)>2 and len({p[0] for p in pts})>1 and len({p[1] for p in pts})>1 else None
    return a
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--stage1',nargs='*',default=None);p.add_argument('--stage2',type=pathlib.Path,default=HERE/'inputs/stage2_predictions.jsonl');p.add_argument('--out',type=pathlib.Path,default=HERE/'cpu_audit');a=p.parse_args()
    source_paths=a.stage1
    if source_paths is None:
        default=pathlib.Path('/mnt/disks/labcv/lsv-stage1-v2/runs/stage1/exports');bundled=sorted((HERE/'inputs').glob('*-complete.zip'));source_paths=[str(p) for p in bundled] if bundled else ([str(default)] if default.is_dir() else [])
    with a.stage2.open() as f:raw=[dict(r,stage='stage2') for r in readlines(f)]
    stage1=list(stage1_rows(source_paths))
    need(not source_paths or stage1,'Stage1 export not found in supplied inputs; inspect path')
    rows=[normalize(x) for x in raw+stage1];keys=[tuple(r[k] for k in ('stage','model','task','condition','id')) for r in rows];need(len(keys)==len(set(keys)),'Duplicate case rows; do not combine repeated archives')
    group=collections.defaultdict(list)
    for r in rows:group[tuple(r[k] for k in ('stage','model','task','condition'))].append(r)
    summary=[dict(zip(('stage','model','task','condition'),k),**stats(rs)) for k,rs in sorted(group.items())]
    pair=[]
    for stage,task,cond in sorted({(r['stage'],r['task'],r['condition']) for r in rows}):
        for comp in ('labos7','labcv_m0','labcv_e3','qwen7'):
            x={r['id']:r for r in group.get((stage,'labcv_e5',task,cond),[]) if r['ok']}
            y={r['id']:r for r in group.get((stage,comp,task,cond),[]) if r['ok']}
            ids=sorted(x.keys()&y.keys())
            if not ids:continue
            d={'stage':stage,'task':task,'condition':cond,'comparison':comp,'paired_n':len(ids)}
            for field in ('seconds','output_tokens','generation_seconds','preprocess_seconds'):
                dif=[x[i][field]-y[i][field] for i in ids if x[i][field] is not None and y[i][field] is not None]
                d.update({field+'_difference_'+k:v for k,v in agg(dif).items()})
            d.update(e5_only_cap=sum(x[i]['cap'] and not y[i]['cap'] for i in ids),other_only_cap=sum(y[i]['cap'] and not x[i]['cap'] for i in ids))
            pair.append(d)
    a.out.mkdir(parents=True,exist_ok=True)
    boundary=[]
    for m in sorted({r['model'] for r in raw}):
        for cond in ('native','text'):
            rr=[r for r in raw if r['model']==m and r['task']=='boundary' and r['condition']==cond]
            if not rr:continue
            ref=collections.Counter(str(r.get('target')) for r in rr);pred=collections.Counter(str(r.get('predicted_label')) for r in rr)
            for label in sorted(ref.keys()|pred.keys()):
                subset=[r for r in rr if str(r.get('target'))==label]
                boundary.append(dict(model=m,condition=cond,label=label,total=len(rr),reference_count=ref[label],prediction_count=pred[label],correct_with_this_reference=sum(r.get('correct') is True for r in subset),majority_reference_baseline=max(ref.values())/len(rr)))
    csvwrite(a.out/'boundary_distribution.csv',boundary)
    csvwrite(a.out/'latency_summary.csv',summary)
    csvwrite(a.out/'paired_e5_minus_other.csv',pair)
    csvwrite(a.out/'slowest_cases.csv',[{**r,'raw_response':(r['raw_response'] or '')[:500]} for r in sorted([r for r in rows if r['seconds'] is not None],key=lambda r:r['seconds'],reverse=True)[:100]])
    with (a.out/'case_metrics.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write(a.out/'audit_receipt.json',dict(stage1_paths=source_paths,stage1_sha256={str(p):sha(p) for p in source_paths if pathlib.Path(p).is_file()},stage1_records=len(stage1),stage2_records=len(raw),stage2_sha256=sha(a.stage2),models=sorted({r['model'] for r in rows}),stage1_note='Parsed official Stage1 exports only; no inferred missing values.',timing_note='Archived generation includes visual encoding/prefill/decoding; not isolated decode. Batch-level component times excluded for batch >1. Cross-model comparisons descriptive.'))
    print(f'{len(stage1)} Stage1 + {len(raw)} Stage2 cases; {len(summary)} groups; outputs {a.out}')
if __name__=='__main__':main()
