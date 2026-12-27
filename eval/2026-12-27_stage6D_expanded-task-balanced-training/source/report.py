"""Weak-reference diagnostics and blinded review export. No GPU or extra dependencies."""
import argparse, collections as C, csv, statistics, unicodedata
from common import *
def canonical(s,aliases):
    s=' '.join(unicodedata.normalize('NFKC',s).lower().strip(' .').split())
    return aliases.get(s,s)
def iou(a,b):
    return max(0,min(a[1],b[1])-max(a[0],b[0]))/(max(a[1],b[1])-min(a[0],b[0]))
def match(pred,ref,aliases,threshold=None):
    # Maximum cardinality, one-to-one matching; prefer temporal overlap in ties.
    adj={}
    for i,p in enumerate(pred):
        opts=[(iou(p[0],r[0]),j) for j,r in enumerate(ref) if canonical(p[1],aliases)==canonical(r[1],aliases)]
        adj[i]=[j for q,j in sorted(opts,reverse=True) if threshold is None or q>=threshold]
    owner={}
    def visit(i,seen):
        for j in adj[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):owner[j]=i;return True
        return False
    for i in range(len(pred)):visit(i,set())
    return sorted((i,j) for j,i in owner.items())
def f1(tp,p,r):return 2*tp/(p+r) if p+r else None
def evaluate_case(x,y,aliases):
    pred=y['pred'] if y['strict_valid'] else [];ref=x['target']
    # Diagnostic untimed matching must not count unparseable outputs as correct negatives.
    pairs=match(pred,ref,aliases)
    errs=[abs(pred[i][0][k]-ref[j][0][k]) for i,j in pairs for k in (0,1)]
    order=[]
    for i,j in pairs:
        for k,l in pairs:
            if j==l or ref[j][0][1]>ref[l][0][0]:continue
            order.append(int(pred[i][0][0]<pred[k][0][0]))
    return dict(id=x['id'],view=x['view'],status=x['label_status'],protocol=x['protocol'],valid=y['strict_valid'],cap_hit=y['cap_hit'],pred=len(pred),ref=len(ref),untimed=len(pairs),
                **{f'tp_{str(t)}':len(match(pred,ref,aliases,t)) for t in (.3,.5,.7)},boundary_error_sum=sum(errs),boundary_error_n=len(errs),order_correct=sum(order),order_n=len(order),empty_ref_correct=int(not ref and not pred and y['strict_valid']),empty_ref=int(not ref),
                count_abs=abs(len(pred)-len(ref)),seconds=y['seconds'],preprocess_seconds=y['preprocess_seconds'],generation_seconds=y['generation_seconds'],duration=x['duration'],input_tokens=y['input_tokens'],output_tokens=y['output_tokens'],peak_gib=y['peak_reserved_gib'])
def summary(xs):
    if not xs:return {}
    sm=lambda k:sum(x[k] for x in xs);avg=lambda k:sm(k)/len(xs)
    p,r=sm('pred'),sm('ref')
    return dict(n=len(xs),valid=sm('valid'),valid_fraction=avg('valid'),cap_hits=sm('cap_hit'),pred=p,ref=r,untimed_f1=f1(sm('untimed'),p,r),
                **{f'f1_tiou_{t}':f1(sm(f'tp_{t}'),p,r) for t in (.3,.5,.7)},boundary_mae=sm('boundary_error_sum')/sm('boundary_error_n') if sm('boundary_error_n') else None,
                order_accuracy=sm('order_correct')/sm('order_n') if sm('order_n') else None,negative_window_accuracy=sm('empty_ref_correct')/sm('empty_ref') if sm('empty_ref') else None,
                mean_count_error=avg('count_abs'),mean_seconds=avg('seconds'),median_seconds=statistics.median(x['seconds'] for x in xs),mean_preprocess_seconds=avg('preprocess_seconds'),mean_generation_seconds=avg('generation_seconds'),real_time_factor=sm('seconds')/sm('duration'),mean_input_tokens=avg('input_tokens'),mean_output_tokens=avg('output_tokens'),peak_gib=max(x['peak_gib'] for x in xs))
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--aliases',type=Path);a=p.parse_args()
    load_plan(a.run);ref={x['id']:x for x in rows(a.run/'valid.jsonl')};aliases=read(a.aliases) if a.aliases else {}
    need(isinstance(aliases,dict) and all(isinstance(k,str) and isinstance(v,str) for k,v in aliases.items()),'Aliases must map normalized full event descriptions to one canonical phrase')
    out={};blind=[];private={}
    for q in sorted((a.run/'eval').glob('*.jsonl')):
        rr=rows(q);need(len({x['id'] for x in rr})==len(rr) and all(x['id'] in ref for x in rr),'Invalid evaluation IDs')
        cases=[evaluate_case(ref[y['id']],y,aliases) for y in rr];scopes={}
        for tag,subset in [('all',cases),('strict_valid_only',[x for x in cases if x['valid']])]+[(k,[x for x in cases if x['status']==k]) for k in ('weak_annotation_unverified','visually_reviewed','coarse_visual_review')]+[(v,[x for x in cases if x['view']==v]) for v in ('FPV','T1','T2','T5')]+[(v+'|'+k,[x for x in cases if x['view']==v and x['status']==k]) for v in ('FPV','T1','T2','T5') for k in ('weak_annotation_unverified','visually_reviewed','coarse_visual_review')]:
            scopes[tag]=summary(subset)
        out[q.stem]=dict(completed=len(rr),planned=len(ref),metrics=scopes)
        for y in rr:
            x=ref[y['id']];key=digest([q.stem,y['id']])[:16];private[key]=dict(model_file=q.name,id=y['id'])
            blind.append(dict(review_id=key,case_id=y['id'],duration=x['duration'],view=x['view'],raw=y['raw'],prediction=y['pred'],strict_valid=y['strict_valid'],reference_status=x['label_status'],reviewed_reference=x['target'] if x['label_status'] in ('visually_reviewed','coarse_visual_review') else None,semantic_event_assessment=[],omissions=[],notes=''))
    # Model name not exposed in review file. Review clips available for reviewed subset.
    blind.sort(key=lambda x:digest(x['review_id']))
    folder=a.run/'report';folder.mkdir(exist_ok=True)
    write(folder/'summary.json',dict(diagnostic_notice='Exact/explicit alias matching is not general semantic recognition. Weak reference omissions are not hallucinations. Invalid outputs scored as no parsed events in strict end-to-end metrics; negative accuracy requires valid output. Review raw predictions separately.',aliases=aliases,results=out))
    write(folder/'blind_semantic_review.json',blind);write(folder/'review_key_PRIVATE.json',private)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
