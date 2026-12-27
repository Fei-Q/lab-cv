"""Matched integrated/focused evaluation report and compact results ZIP."""
import argparse, collections as C, statistics, zipfile
from common import *
from report import evaluate_case,summary,canonical,iou
from overnight import stage_defs,complete_eval

def focus_summary(cases):
    if not cases:return {}
    valid=[x for x in cases if x['valid']]
    t=[x for x in cases if x['task']=='temporal'];tv=[x for x in t if x['valid']]
    s=[x for x in cases if x['task']!='temporal']
    return dict(n=len(cases),valid_fraction=len(valid)/len(cases),exact_text_correct=sum(x['exact'] for x in s) if s else None,exact_text_n=len(s),exact_text_accuracy=sum(x['exact'] for x in s)/len(s) if s else None,
                temporal_n=len(t),temporal_mean_iou=sum(x['iou'] for x in t)/len(t) if t else None,temporal_iou_ge_05=sum(x['iou']>=.5 for x in t)/len(t) if t else None,
                temporal_boundary_mae=sum(x['boundary'] for x in tv)/len(tv) if tv else None,mean_seconds=statistics.mean(x['seconds'] for x in cases),mean_output_tokens=statistics.mean(x['output_tokens'] for x in cases))

def focused_eval(x,y):
    q=x['focus'];pred=y['pred'];valid=y['strict_valid'];ans=q['answer'];temporal=q['task']=='temporal'
    return dict(id=x['id'],task=q['task'],view=x['view'],status=x['label_status'],protocol=x['protocol'],duration=x['duration'],valid=valid,exact=int(valid and not temporal and canonical(pred,{})==canonical(ans,{})),iou=iou(pred,ans) if valid and temporal else 0.,boundary=sum(abs(a-b) for a,b in zip(pred,ans))/2 if valid and temporal else None,seconds=y['seconds'],output_tokens=y['output_tokens'])

def scopes(cases,fn,focused=False):
    out={'all':fn(cases)}
    for k in ('view','status','protocol','duration')+ (('task',) if focused else ()):
        for v in sorted({x[k] for x in cases},key=str):out[f'{k}:{v}']=fn([x for x in cases if x[k]==v])
    if focused:
        for v in sorted({x['view'] for x in cases}):
            for t in sorted({x['task'] for x in cases}):out[f'{v}|{t}']=fn([x for x in cases if x['view']==v and x['task']==t])
    return out

def main(root,parent,epoch1):
    result={};blind=[];key={};training={}
    stages=stage_defs(parent,root,epoch1)
    for s in stages:
        if s['kind']!='eval':continue
        r=Path(s['run']);focused=s.get('panel')=='focused';ref=r/('valid_focus.jsonl' if focused else 'valid.jsonl');p=Path(s['output'])
        need(complete_eval(p,ref),'Missing/partial eval: '+str(p))
        index={x['id']:x for x in rows(ref)};rr=rows(p);cases=[]
        for y in rr:
            x=index[y['id']];cases.append(focused_eval(x,y) if focused else evaluate_case(x,y,{}))
            k=digest([s['name'],x['id']])[:20];key[k]=s['name']
            blind.append(dict(review_id=k,case_id=x['id'],source_id=x.get('source_id',x['id']),view=x['view'],reference_status=x['label_status'],duration=x['duration'],prompt=x.get('focus',{}).get('prompt',PROMPT),reference=x.get('focus',{}).get('answer',x['target']),raw=y['raw'],prediction=y['pred'],strict_valid=y['strict_valid'],assessment=None,notes=''))
        result[s['name']]=scopes(cases,focus_summary if focused else summary,focused)
    for b in ('A','C'):
        rr=rows(root/b/'train_log.jsonl');dedup={x['step']:x for x in rr};need(set(dedup)==set(range(1,101)),'Incomplete training log')
        tasks=C.defaultdict(lambda:dict(examples=0,tokens=0,loss_sum=0.))
        for x in dedup.values():
            for t,z in x['task_stats'].items():
                for k,v in z.items():tasks[t][k]+=v
        training[b]=dict(updates=100,seconds=sum(x['seconds'] for x in dedup.values()),supervised_tokens=sum(x['tokens'] for x in dedup.values()),tasks=dict(tasks),peak_gib=max(x['peak_reserved_gib'] for x in dedup.values()))
    d=root/'report';d.mkdir(exist_ok=True)
    write(d/'summary.json',dict(notice='Exact text/temporal scores against weak or coarse references are diagnostic, not semantic gold. Invalid outputs count as incorrect. No test data.',training=training,results=result))
    blind.sort(key=lambda x:digest(x['review_id']));write(d/'blind_review.json',blind);write(d/'model_key_PRIVATE.json',key)
    lines=['| Model / panel | n | Valid | Event F1 @ .5 | Exact text | Temporal IoU ≥ .5 | seconds/case |','|---|---:|---:|---:|---:|---:|---:|']
    pct=lambda v:'-' if v is None else f'{v*100:.1f}%'
    for k,v in result.items():
        x=v['all'];lines.append(f"| {k} | {x['n']} | {pct(x['valid_fraction'])} | {pct(x.get('f1_tiou_0.5'))} | {pct(x.get('exact_text_accuracy'))} | {pct(x.get('temporal_iou_ge_05'))} | {x['mean_seconds']:.2f} |")
    (d/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    out=root/'LabCV_Stage6B_Results.zip';tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for r,tag in [(root,'6B'),(parent,'6A')]:
            for p in sorted(r.rglob('*')):
                if not p.is_file():continue
                rel=p.relative_to(r)
                if p.name.endswith('_candidates.jsonl'):continue
                if any(x in ('checkpoints','review_exports','__pycache__') for x in rel.parts) or p.suffix not in ('.json','.jsonl','.log','.md'):continue
                z.write(p,Path(tag)/rel)
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path('package')/p.relative_to(HERE))
    os.replace(tmp,out);print(out,out.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--parent',type=Path,required=True);p.add_argument('--epoch1',action=argparse.BooleanOptionalAction,default=False);a=p.parse_args();main(a.run,a.parent,a.epoch1)
