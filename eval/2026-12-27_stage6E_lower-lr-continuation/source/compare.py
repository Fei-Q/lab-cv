"""Matched integrated/focused evaluation report and compact results ZIP."""
import argparse, collections as C, statistics, zipfile
from common import *
from report import evaluate_case,summary,canonical,iou
from report import match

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
    out={'all':fn(cases),'view:TPV_combined':fn([x for x in cases if x['view']!='FPV'])}
    for k in ('view','status','protocol','duration')+ (('task',) if focused else ()):
        for v in sorted({x[k] for x in cases},key=str):out[f'{k}:{v}']=fn([x for x in cases if x[k]==v])
    if focused:
        for v in sorted({x['view'] for x in cases}):
            for t in sorted({x['task'] for x in cases}):out[f'{v}|{t}']=fn([x for x in cases if x['view']==v and x['task']==t])
    return out

def complete_eval(path,ref):
    if not path.exists():return False
    a=rows(path);b=rows(ref)
    return len(a)==len(b) and len({r['id'] for r in a})==len(a) and {r['id'] for r in a}=={r['id'] for r in b} and len({r['fingerprint'] for r in a})==1

def main(run):
    plan=load_plan(run);tr=rows(run/'train.jsonl')
    # existing integrated cases carry unchanged source IDs, recorded in parent 6A
    parent=Path(plan['initial_adapter']['parent_run'])
    old=rows(parent/'train.jsonl')
    # Focused 6BC examples retain full source target, so old vocabulary is identical.
    known={canonical(e[1],{}) for x in old for e in x['target']}
    expanded={canonical(e[1],{}) for x in tr for e in x['target']}
    result={};blind=[];key={}
    for panel,folder,refname in [('integrated','eval','valid.jsonl'),('focused','eval_focus','valid_focus.jsonl')]:
        ref=run/refname;index={x['id']:x for x in rows(ref)}
        paths=sorted(run.glob(f'baseline_*_{panel}.jsonl'))+sorted((run/folder).glob('checkpoint-*-video.jsonl'))
        for p in paths:
            if not complete_eval(p,ref):continue
            name=p.stem.replace(f'_{panel}','')+' / '+panel;rr=rows(p);cases=[];novel=C.defaultdict(lambda:[0,0,0])
            for y in rr:
                x=index[y['id']];cases.append(focused_eval(x,y) if panel=='focused' else evaluate_case(x,y,{}))
                if panel=='integrated':
                    pred=y['pred'] if y['strict_valid'] else []
                    matched={j for i,j in match(pred,x['target'],{},.5)}
                    exact={j for i,j in match(pred,x['target'],{})}
                    for j,e in enumerate(x['target']):
                        desc=canonical(e[1],{});tag='previously_seen' if desc in known else 'newly_introduced' if desc in expanded else 'still_unseen'
                        novel[tag][0]+=1;novel[tag][1]+=int(j in exact);novel[tag][2]+=int(j in matched)
                k=digest([name,x['id']])[:20];key[k]=name
                blind.append(dict(review_id=k,case_id=x['id'],view=x['view'],reference_status=x['label_status'],duration=x['duration'],prompt=x.get('focus',{}).get('prompt',PROMPT),reference=x.get('focus',{}).get('answer',x['target']),raw=y['raw'],prediction=y['pred'],strict_valid=y['strict_valid'],assessment=None,notes=''))
            result[name]=scopes(cases,focus_summary if panel=='focused' else summary,panel=='focused')
            if novel:result[name]['reference_event_recall_by_training_exposure']={k:dict(n=n,untimed_recall=u/n,tiou_05_recall=t/n) for k,(n,u,t) in novel.items()}
    log=rows(run/'train_log.jsonl') if (run/'train_log.jsonl').exists() else []
    total=math.ceil(len(tr)/CFG['grad_accum'])*CFG['epochs']
    trajectory=[]
    for j in range(0,len(log),25):
        block=log[j:j+25];tasks=C.defaultdict(lambda:dict(examples=0,tokens=0,loss_sum=0.,example_loss_sum=0.))
        for x in block:
            for t,z in x['task_stats'].items():
                for k,v in z.items():tasks[t][k]+=v
        trajectory.append(dict(first_step=block[0]['step'],last_step=block[-1]['step'],per_task={t:dict(**z,example_mean_loss=z['example_loss_sum']/z['examples'],token_mean_loss=z['loss_sum']/z['tokens']) for t,z in tasks.items()}))
    d=run/'report';d.mkdir(exist_ok=True)
    write(d/'summary.json',dict(notice='Weak reference agreement, not semantic correctness. Exposure groups are exact normalized reference phrases, not novel visual concepts. Same 6D dataset and objective: continuation at lower LR with new optimizer/shuffle; no independent causal comparison. No test data.',training=dict(updates=len(log),planned=total,seconds=sum(x['seconds'] for x in log),task_trajectory=trajectory),results=result))
    blind.sort(key=lambda x:digest(x['review_id']));write(d/'blind_review.json',blind);write(d/'model_key_PRIVATE.json',key)
    lines=['| Model / panel | n | Valid | Event F1 @ .5 | Exact text | Temporal IoU ≥ .5 | seconds/case |','|---|---:|---:|---:|---:|---:|---:|']
    pct=lambda v:'-' if v is None else f'{v*100:.1f}%'
    for k,v in result.items():
        x=v['all'];lines.append(f"| {k} | {x['n']} | {pct(x['valid_fraction'])} | {pct(x.get('f1_tiou_0.5'))} | {pct(x.get('exact_text_accuracy'))} | {pct(x.get('temporal_iou_ge_05'))} | {x['mean_seconds']:.2f} |")
    (d/'summary.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
    export_results(run)

def export_results(run):
    out=run/'LabCV_Stage6E_Results.zip';tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob('*')):
            if p.is_file() and 'checkpoints' not in p.relative_to(run).parts and p.suffix in ('.json','.jsonl','.log','.md'):z.write(p,Path('6E')/p.relative_to(run))
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path('package')/p.relative_to(HERE))
    os.replace(tmp,out);print(out,out.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(CFG['run']));a=p.parse_args();main(a.run)
