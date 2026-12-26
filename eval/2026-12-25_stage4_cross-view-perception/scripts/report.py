"""Paired view comparisons, exact field accuracy, structured validity and measured cost."""
from util import *
from score import *
import argparse,sqlite3,statistics
def summarize(rows):
    d={'n':len(rows),'completed':sum(r['status']=='ok' for r in rows)}
    for metric in ('correct','valid','abstain','joint_all_scored','joint_verb_manipulated','joint_verb_manipulated_hand','joint_all_four','verb_correct','manipulated_object_correct','affected_object_correct','hand_side_correct','verb_abstain','manipulated_object_abstain','affected_object_abstain','hand_side_abstain','seconds','visual_tokens','input_tokens','output_tokens','generation_cap_hit'):
        xs=[r[metric] for r in rows if r.get(metric) is not None]
        d[metric+'_n']=len(xs);d[metric+'_mean']=statistics.mean(xs) if xs else None
    peaks=[r['peak_allocated_gib'] for r in rows if r.get('peak_allocated_gib') is not None];d['peak_allocated_gib_max']=max(peaks) if peaks else None
    return d
def report(run):
    plan=read(run/'plan.json');ns=read(INPUT/'vocabulary.json')['namespaces'];dbpath=run/'full/results.sqlite';need(dbpath.exists(),'No full inference DB')
    db=sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True);rows={(m,i):(s,json.loads(z)) for m,i,s,z in db.execute('SELECT model,id,status,data FROM records')};db.close()
    out=[]
    for m in plan['models']:
        for j in plan['jobs']:
            ref=plan['references'][j['case_id']];st,raw=rows.get((m,j['id']),('pending',{}))
            r=dict(model=m,id=j['id'],case_id=j['case_id'],arm=j['arm'],task=j['task'],video_id=ref['video_id'],participant=ref['video_id'].split('_')[0],protocol=ref['protocol'],status=st,raw_response=raw.get('raw_response',''))
            if st=='ok':
                for k in ('seconds','visual_tokens','input_tokens','output_tokens','peak_allocated_gib','generation_cap_hit'):r[k]=raw.get(k)
                if j['task']=='atomic':
                    state,vals,fields=parse_atomic(raw['raw_response'],ns);r['valid']=int(state=='valid');r['abstain']=int(any(v=='abstain' for v in fields.values()))
                    score_fields=ref['scored_fields'];target=ref['target'];correct={k:int(vals.get(k)==target[k] and fields.get(k)=='valid') for k in FIELDS}
                    for k in FIELDS:
                        r[k+'_correct']=correct[k] if k in score_fields else None
                        r[k+'_abstain']=int(fields.get(k)=='abstain') if k in score_fields else None
                        r[k+'_prediction']=vals.get(k);r[k+'_status']=fields.get(k,'unparsed')
                    for name,keys in [('all_scored',score_fields),('verb_manipulated',FIELDS[:2]),('verb_manipulated_hand',(FIELDS[0],FIELDS[1],FIELDS[3])),('all_four',FIELDS)]:
                        r['joint_'+name]=int(all(correct[k] for k in keys)) if set(keys)<=set(score_fields) and keys else None
                    r['correct']=r['joint_all_scored'];r['target']=json.dumps(target)
                else:
                    state,pred=parse_step(raw['raw_response'],ref['options']);r.update(valid=int(state=='valid'),abstain=int(state=='abstain'),correct=int(state=='valid' and pred==ref['target']),prediction=pred,target=ref['target'])
            out.append(r)
    dest=run/'report';dest.mkdir(exist_ok=True);csvwrite(dest/'predictions.csv',out)
    summary=[]
    for keys in [('model','task','arm'),('model','task','arm','participant'),('model','task','arm','protocol')]:
        g=collections.defaultdict(list)
        for r in out:g[tuple(r[k] for k in keys)].append(r)
        rows_s=[dict(zip(keys,k))|summarize(v) for k,v in sorted(g.items())]
        csvwrite(dest/('summary.csv' if len(keys)==3 else 'by_'+keys[-1]+'.csv'),rows_s)
        if len(keys)==3:summary=rows_s
    # Every ordered experimental comparison uses exactly the intersection of completed cases.
    idx={(r['model'],r['task'],r['arm'],r['case_id']):r for r in out}
    arms=list(plan['arms'])+(['dual_full'] if plan['full_subset'] else []);pairs=[]
    for m in plan['models']:
        for t in ('atomic','step'):
            for i,a in enumerate(arms):
                for b in arms[i+1:]:
                    for c in sorted(plan['references']):
                        x=idx.get((m,t,a,c));y=idx.get((m,t,b,c))
                        if not x or not y:continue
                        row=dict(model=m,task=t,arm_a=a,arm_b=b,case_id=c,participant=x['participant'],protocol=x['protocol'],complete=x['status']==y['status']=='ok')
                        for key in ('correct','joint_verb_manipulated','joint_verb_manipulated_hand','joint_all_four','verb_correct','manipulated_object_correct','affected_object_correct','hand_side_correct','valid','seconds','visual_tokens'):
                            v,w=x.get(key),y.get(key);row[key+'_a']=v;row[key+'_b']=w;row[key+'_delta']=w-v if v is not None and w is not None else None
                        pairs.append(row)
    csvwrite(dest/'pairs.csv',pairs)
    g=collections.defaultdict(list)
    for r in pairs:g[r['model'],r['task'],r['arm_a'],r['arm_b']].append(r)
    pm=[]
    for k,rs in sorted(g.items()):
        d=dict(zip(('model','task','arm_a','arm_b'),k));d['planned_pairs']=len(rs);d['completed_pairs']=sum(r['complete'] for r in rs)
        for x in [key for key in rs[0] if key.endswith('_delta')]:
            v=[r[x] for r in rs if r['complete'] and r[x] is not None];d[x+'_n']=len(v);d[x+'_mean']=statistics.mean(v) if v else None
            if x not in ('seconds_delta','visual_tokens_delta'):d[x+'_gain']=sum(y==1 for y in v);d[x+'_loss']=sum(y==-1 for y in v)
        pm.append(d)
    csvwrite(dest/'paired_summary.csv',pm)
    write(dest/'summary.json',{'expected_jobs':len(plan['jobs'])*len(plan['models']),'completed_jobs':sum(r['status']=='ok' for r in out),'summary':summary,'paired':pm})
    print('Report:',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));a=p.parse_args();report(a.run)
