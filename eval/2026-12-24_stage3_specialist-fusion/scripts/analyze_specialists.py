"""Matched specialist-only CPU evaluation. No annotations are used for ranking."""
from data import *
def relation(a,b):
    return 'both' if a and b else 'specialist_only' if a else 'vlm_only' if b else 'neither'
def group_summary(rows, keys, metrics):
    grouped=C.defaultdict(list)
    for r in rows:grouped[tuple(r[k] for k in keys)].append(r)
    out=[]
    for ks,rr in sorted(grouped.items(),key=lambda x:str(x[0])):
        z=dict(zip(keys,ks));z['n']=len(rr)
        for k in metrics:
            xs=[r[k] for r in rr if r.get(k) is not None];z[k+'_n']=len(xs)
            z[k+'_mean']=sum(xs)/len(xs) if xs else None
        out.append(z)
    return out
def candidate_metrics(rows,match,gt,top_ks):
    top=rows[0] if rows else None
    val=lambda x:tiou(x['start_s'],x['end_s'],gt['s'],gt['e'])
    hit=lambda rr: int(any(match(x) for x in rr))
    z={'coverage':int(bool(rows)),'eligible':len(rows),'top_id':top['candidate_id'] if top else None,'top_score':top['score_native'] if top else None,'top_label':top['label_native'] if top else None,'top_tiou':val(top) if top else None,'top_start_error_s':abs(top['start_s']-gt['s']) if top else None,'top_end_error_s':abs(top['end_s']-gt['e']) if top else None,'top_correct_tiou':val(top) if top and match(top) else None,'available':hit(rows)}
    for k in top_ks:z[f'top{k}']=hit(rows[:k])
    for t in (.3,.5,.7):
        z[f'top1_localized_{t}']=int(bool(top and match(top) and val(top)>=t))
        z[f'available_localized_{t}']=int(any(match(x) and val(x)>=t for x in rows))
    return z
def analyze(d,out):
    field=[];joint=[];pair=[];steps=[]
    for c in d.events:
        vid,s,e,t=d.clip(c);gt=d.event_gt(c);grp=d.af[vid]
        for floor in d.cfg['cpu_thresholds']:
            for f,head in HEADS.items():
                ref=d.reference(c,f)
                if not ref:continue
                for h in (head,'atomic_operation'):
                    rs=ranked(grp[h],t,floor)
                    label=lambda x:x[f] if h=='atomic_operation' else x['label_native']
                    for mode in ('unrestricted','option_restricted'):
                        selected=rs if mode=='unrestricted' else [x for x in rs if label(x) in ref['options'].values()]
                        z=dict(case=c,video=vid,participant=vid.split('_')[0],protocol=ref['protocol'],field=f,head=h,floor=floor,mode=mode,target=ref['target'],**candidate_metrics(selected,lambda x:label(x)==ref['target'],gt,d.cfg['cpu_top_k']))
                        z['top_field_label']=label(selected[0]) if selected else None
                        field.append(z)
                        for mod in d.models:
                            v=d.pred[mod,ref['id']];pair.append({**{k:z[k] for k in ('case','video','participant','protocol','field','head','floor','mode','target')},'model':mod,'specialist_correct':z['top1'],'vlm_correct':int(v['correct']),'vlm_parse':v['parse'],'relation':relation(z['top1'],v['correct']),'available':z['available'],'top5':z['top5']})
            for fs,name in [(['verb','manipulated_object'],'verb_manip'),(['verb','manipulated_object','affected_object'],'verb_manip_affected')]:
                if any(d.reference(c,f) is None for f in fs):continue
                rs=ranked(grp['atomic_operation'],t,floor)
                for mode in ('unrestricted','option_restricted'):
                    selected=rs if mode=='unrestricted' else [x for x in rs if all(x[f] in d.reference(c,f)['options'].values() for f in fs)]
                    z=dict(case=c,video=vid,participant=vid.split('_')[0],protocol=d.reference(c,'verb')['protocol'],field=name,head='atomic_operation',floor=floor,mode=mode,**candidate_metrics(selected,lambda x:all(x[f]==gt[f] for f in fs),gt,d.cfg['cpu_top_k']))
                    joint.append(z)
                    for mod in d.models:
                        correct=all(d.pred[mod,d.reference(c,f)['id']]['correct'] for f in fs)
                        pair.append({**{k:z[k] for k in ('case','video','participant','protocol','field','head','floor','mode')},'model':mod,'specialist_correct':z['top1'],'vlm_correct':int(correct),'relation':relation(z['top1'],correct),'available':z['available'],'top5':z['top5']})
    for c in d.seq:
        vid,s,e,t=d.clip(c);r=d.reference(c,'step');need(r is not None,'No step reference')
        rs=[x for x in d.ms[vid] if x['start_frame']/(30000/1001)<=t<x['end_frame_exclusive']/(30000/1001)]
        need(len(rs)==1,'Expected one native step at midpoint');x=rs[0]
        correct=int(x['label']==r['target'])
        z=dict(case=c,video=vid,participant=vid.split('_')[0],protocol=r['protocol'],target=r['target'],prediction=x['label'],correct=correct,score=x['mean_softmax_score'],tiou=tiou(x['start_s'],x['end_s'],r['source']['s'],r['source']['e']))
        steps.append(z)
        for m in d.models:
            v=d.pred[m,r['id']];pair.append(dict(case=c,video=vid,participant=z['participant'],protocol=z['protocol'],field='step',head='mstcn',floor=0,mode='unrestricted',model=m,specialist_correct=correct,vlm_correct=int(v['correct']),relation=relation(correct,v['correct']),available=correct,top5=None))
    keys=['field','head','floor','mode'];metrics=['coverage','eligible','top1','top3','top5','top10','available','top_tiou','top_correct_tiou','top_start_error_s','top_end_error_s']+[f'{a}_localized_{b}' for a in ('top1','available') for b in (.3,.5,.7)]
    summary=group_summary(field+joint,keys,metrics)
    for x in pair:
        for k in ('both','specialist_only','vlm_only','neither'):x[k]=int(x['relation']==k)
    pp=group_summary(pair,keys+['model'],['specialist_correct','vlm_correct','both','specialist_only','vlm_only','neither','available','top5'])
    for label,rows in [('fields',field),('joint',joint),('steps',steps),('paired',pair),('summary',summary),('paired_summary',pp),('paired_by_participant',group_summary(pair,keys+['model','participant'],['specialist_correct','vlm_correct','specialist_only','vlm_only','available'])),('paired_by_protocol',group_summary(pair,keys+['model','protocol'],['specialist_correct','vlm_correct','specialist_only','vlm_only','available']))]:csvwrite(out/(label+'.csv'),rows)
    write(out/'summary.json',{'specialists':summary,'paired':pp,'step_accuracy':sum(r['correct'] for r in steps)/len(steps),'scope':{'events':len(d.events),'sequences':len(d.seq),'recordings':len(d.ids)},'limitations':'MC predictions joined across independent queries; not a generated tuple. Reference annotations not visually verified. Top-k is an availability ceiling, not a deployable classifier.'})
    print('CPU complete:',len(field),'field rows,',len(joint),'joint rows,',len(pair),'paired rows')
    return field,joint,pair,steps
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();analyze(Dataset(),a.out)
