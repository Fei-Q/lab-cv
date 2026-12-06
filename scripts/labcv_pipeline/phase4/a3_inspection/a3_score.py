"""Evaluator-only diagnostics. Never imported by the prompt-building function."""
from collections import defaultdict
from evaluate import match, baseline, aggregate
from visual_eval import metrics

def target_results(row,case,targets):
    ref=[x for x in row['target']['steps'] if x['time'] is not None];b=baseline(row);p=[x for x in case['prediction'] if x['time'] is not None]
    old=match(b,ref);new=match(p,ref);oldref={j:i for i,j in old};newref={j:i for i,j in new};oldpred={i for i,j in old};newpred={i for i,j in new};bad=[i for i in range(len(b)) if i not in oldpred];extra=[i for i in range(len(p)) if i not in newpred]
    reproduced={bad[j] for _,j in match([p[i] for i in extra],[b[i] for i in bad])};eligible=case['score']['strict'] and case['termination'] in ('eos','not_applicable');out=[]
    for t in targets:
        r=dict(target_id=t['target_id'],kind=t['kind'],interval=t['interval'],eligible=eligible,reference=[],baseline=[])
        for j in t['reference_indices']:
            q=dict(index=j,matched_before=j in oldref,matched_after=j in newref,eligible_recovery=j not in oldref,recovered=bool(eligible and j not in oldref and j in newref))
            if t.get('boundary') and j in oldref:
                k=0 if t['boundary']=='start' else 1;err0=abs(b[oldref[j]]['time'][k]-ref[j]['time'][k]);err1=abs(p[newref[j]]['time'][k]-ref[j]['time'][k]) if j in newref else None
                q.update(boundary=t['boundary'],baseline_abs_error_s=err0,output_abs_error_s=err1,boundary_improved=bool(eligible and err1 is not None and err1+1e-6<err0))
            r['reference'].append(q)
        for i in t['baseline_indices']:
            r['baseline'].append(dict(index=i,eligible_rejection=i in bad,rejected=bool(eligible and i in bad and i not in reproduced)))
        r['directly_scorable']=bool(r['reference'] or r['baseline']);out.append(r)
    return out

def target_summary(details):
    g=defaultdict(lambda:dict(targets=0,scorable_targets=0,recovery=[0,0],rejection=[0,0],boundary_improvement=[0,0]))
    for d in details:
        q=g[d['kind']];q['targets']+=1;q['scorable_targets']+=d['directly_scorable']
        for v in d['reference']:
            if v['eligible_recovery']:q['recovery'][1]+=1;q['recovery'][0]+=v['recovered']
            if 'boundary_improved' in v:q['boundary_improvement'][1]+=1;q['boundary_improvement'][0]+=v['boundary_improved']
        for v in d['baseline']:
            if v['eligible_rejection']:q['rejection'][1]+=1;q['rejection'][0]+=v['rejected']
    return dict(g)
