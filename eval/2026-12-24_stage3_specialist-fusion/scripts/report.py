"""Read-only report on committed GPU rows, even during execution."""
from data import *
from score import *
from analyze_specialists import group_summary
import argparse,sqlite3,time
def report(run,out):
    refs={r['id']:r for r in read(run/'plan/references.json')};ns=read(INPUT/'vocabulary.json')['namespaces']
    dbpath=run/'full/results.sqlite';need(dbpath.exists(),'No full inference database')
    db=sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True,timeout=30)
    records=db.execute('SELECT model,id,status,seconds,data FROM records').fetchall();db.close()
    rows=[];got={}
    for m,i,status,sec,data in records:
        r=refs[i];z=json.loads(data);raw=z['raw_response'];x=dict(model=m,id=i,case=r['case_id'],task=r['task'],condition=r['condition'],video=r['video_id'],participant=r['video_id'].split('_')[0],protocol=r['protocol'],evidence_case=r['evidence_case'],status=status,seconds=sec,output_tokens=z.get('output_tokens'),cap_hit=int(bool(z.get('generation_cap_hit'))),peak_gib=z.get('peak_allocated_gib'))
        if r['task']=='atomic':
            parse,vals,states=parse_atomic(raw,ns);x.update(parse=parse,structural_valid=int(parse=='valid'))
            for k in FIELDS:
                x['pred_'+k]=vals.get(k);x['state_'+k]=states.get(k,'invalid');x['correct_'+k]=int(status=='ok' and vals.get(k)==r['target'][k]) if k in r['scored_fields'] else None
            x['joint_vm']=int(all(x['correct_'+k]==1 for k in FIELDS[:2]));x['joint_vma']=int(all(x['correct_'+k]==1 for k in FIELDS[:3])) if 'affected_object' in r['scored_fields'] else None
            x['joint_vmh']=int(x['joint_vm'] and x['correct_hand_side']==1)
            x['joint_vmah']=int(x['joint_vm'] and x['correct_hand_side']==1 and x['correct_affected_object']==1) if 'affected_object' in r['scored_fields'] else None
        else:
            parse,pred=parse_step(raw,r['options']);x.update(parse=parse,pred_step=pred,correct_step=int(status=='ok' and pred==r['target']))
        rows.append(x);got[m,i]=x
    metrics=['correct_'+k for k in FIELDS]+['joint_vm','joint_vma','joint_vmh','joint_vmah','structural_valid','correct_step','seconds','output_tokens','cap_hit','peak_gib']
    summary=group_summary(rows,['model','task','condition'],metrics)
    expected=C.Counter((r['task'],r['condition']) for r in refs.values())
    for x in summary:x['expected']=expected[x['task'],x['condition']]
    # Fusion preservation/recovery against the matched video-only and evidence-only records.
    gains=[];swaps=[];models=sorted({m for m,i in got});pairs=read(run/'plan/pairs.json');evidence=read(run/'plan/evidence.json')
    cpu_steps={}
    if (run/'cpu/steps.csv').exists():
        with (run/'cpu/steps.csv').open() as f:cpu_steps={r['case']:r for r in csv.DictReader(f)}
    stage2={}
    with (INPUT/'stage2_predictions.jsonl').open() as f:
        for l in f:
            z=json.loads(l)
            if z['task']=='step':stage2[z['model'],z['id']]=z
    def compare(m,c,base,fused,metric,base_name,fusion_name):
        if base is None or fused is None or base.get(metric) is None or fused.get(metric) is None or base.get('status')!='ok' or fused.get('status')!='ok':return
        a,b=base[metric],fused[metric]
        gains.append(dict(model=m,case=c,baseline=base_name,fusion=fusion_name,metric=metric,baseline_correct=a,fusion_correct=b,preserved=int(a and b),recovered=int(not a and b),damaged=int(a and not b),both_wrong=int(not a and not b)))
    for m in models:
        for c in sorted({r['case_id'] for r in refs.values() if r['task']=='atomic'}):
            v=got.get((m,f'atomic/{c}/video'));p=got.get((m,f'atomic/{c}/evidence'));f=got.get((m,f'atomic/{c}/fusion'))
            for metric in ['correct_'+k for k in FIELDS]+['joint_vm','joint_vma','joint_vmh','joint_vmah']:
                compare(m,c,v,f,metric,'video','fusion');compare(m,c,p,f,metric,'evidence','fusion')
        for c in sorted({r['case_id'] for r in refs.values() if r['task']=='step'}):
            for b in ['native','text','oracle_actions']:
                z=stage2.get((m,c+'/step/'+b))
                if z:
                    for cond in ('af','video_af','af_ms','video_af_ms'):
                        compare(m,c,dict(correct_step=int(z['correct']),status=z['status']),got.get((m,f'step/{c}/{cond}')),'correct_step','stage2_'+b,cond)
            if c in cpu_steps:
                for cond in ('af','video_af','af_ms','video_af_ms'):
                    compare(m,c,dict(correct_step=int(cpu_steps[c]['correct']),status='ok'),got.get((m,f'step/{c}/{cond}')),'correct_step','mstcn',cond)
        for pair in pairs:
            a,b=pair['original'],pair['donor'];ga=pair['actual_original_target'];gb=pair['actual_donor_target']
            for target,ev,gt,other in [(a,b,ga,gb),(b,a,gb,ga)]:
                matched=got.get((m,f'atomic/{target}/fusion'));cross=got.get((m,f'atomic/{target}/cross/{ev}'));alternative=got.get((m,f'atomic/{ev}/fusion'))
                v=got.get((m,f'atomic/{target}/video'));p=got.get((m,f'atomic/{ev}/evidence'))
                # Actual semantic candidate conflict is determined by the evidence-only response as a proxy.
                if not matched or not cross or not alternative or not v or not p or any(x['status']!='ok' for x in [matched,cross,alternative,v,p]):continue
                for k in FIELDS:
                    if gt[k]==other[k] or cross.get('correct_'+k) is None:continue
                    # Do not treat donor absence as a verified negative target.
                    if k=='affected_object' and other[k]=='none':continue
                    pred=cross['pred_'+k];other_pred=p['pred_'+k];candidates=evidence[ev]['candidate_tuples'];top=candidates[0].get(k) if candidates else None
                    swaps.append(dict(model=m,original_pair=a,donor_pair=b,target_case=target,evidence_case=ev,field=k,actual=gt[k],other=other[k],matched_correct=matched['correct_'+k],cross_correct=cross['correct_'+k],video_correct=v['correct_'+k],matched_donor_correct=alternative['correct_'+k],correct_switch=int(alternative['pred_'+k]==other[k] and pred==gt[k]),top_candidate_label=top,top_candidate_conflicts=int(top is not None and top!=gt[k]),follow_wrong_top_candidate=int(top is not None and top!=gt[k] and pred==top),target_in_candidate_list=int(any(x.get(k)==gt[k] for x in candidates)),evidence_only_prediction=other_pred,evidence_only_conflicts=int(other_pred is not None and other_pred!=gt[k]),follow_wrong_evidence=int(other_pred is not None and other_pred!=gt[k] and pred==other_pred),follow_donor_target=int(pred==other[k]),matched_prediction=matched['pred_'+k],cross_prediction=pred))
    out.mkdir(parents=True,exist_ok=True)
    gain_summary=group_summary(gains,['model','baseline','fusion','metric'],['baseline_correct','fusion_correct','preserved','recovered','damaged','both_wrong'])
    for z in gain_summary:
        for k in ('baseline_correct','fusion_correct','preserved','recovered','damaged','both_wrong'):z[k+'_count']=round(z[k+'_mean']*z['n'])
        n=z['baseline_correct_count'];w=z['n']-n
        z['preservation_rate']=z['preserved_count']/n if n else None
        z['damage_rate']=z['damaged_count']/n if n else None
        z['recovery_rate']=z['recovered_count']/w if w else None
    for n,x in [('predictions',rows),('summary',summary),('by_participant',group_summary(rows,['model','task','condition','participant'],metrics)),('by_protocol',group_summary(rows,['model','task','condition','protocol'],metrics)),('gains',gains),('gain_summary',gain_summary),('crossed',swaps),('crossed_summary',group_summary(swaps,['model','field'],['matched_correct','cross_correct','video_correct','correct_switch','top_candidate_conflicts','follow_wrong_top_candidate','target_in_candidate_list','evidence_only_conflicts','follow_wrong_evidence','follow_donor_target']))]:csvwrite(out/(n+'.csv'),x)
    write(out/'summary.json',{'recorded':len(records),'expected_per_model':len(refs),'metrics':summary,'note':'Cross results use donor evidence-only response as conflict proxy. Correct-switch is paired fixed evidence, different video. Human visual verification pending. Rates shown over recorded rows; compare expected counts before interpreting.'})
    print('Report rows',len(rows),'of',len(refs),'per model; saved',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,default=HERE/'run');p.add_argument('--out',type=pathlib.Path);a=p.parse_args();report(a.run,a.out or a.run/'report')
