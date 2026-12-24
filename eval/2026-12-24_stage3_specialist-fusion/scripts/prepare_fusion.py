"""Freeze joint-event and step-fusion jobs. Ground truth is only in reference output."""
from data import *
def atomic_prompt(ns,evidence=None):
    v=', '.join(ns['verb']);obj=', '.join(ns['coco_category'])
    p=f"""Identify the single atomic operation at the midpoint of the 3-second clip.
Use the same operation for every field. Identify the anatomical active hand, not screen position.
Vocabulary: verb: {v}; object classes: {obj}.
Use none for affected_object only when no other object is affected. Use unknown for unobservable or uncertain fields. Hand_side: left, right, or unknown."""
    if evidence is not None:p+='\n'+evidence
    return p+'\nReturn exactly one short JSON object with keys verb, manipulated_object, affected_object, hand_side. No prose.'
def format_atomic(rows,s,e):
    if not rows:return 'Atomic specialist hypotheses: none retained; this does not establish absence of an event.'
    return 'Atomic specialist hypotheses (fallible, confidence uncalibrated; times relative to clip start):\n'+'\n'.join(f"{max(s,x['start_s'])-s:.2f}–{min(e,x['end_s'])-s:.2f}s | {x['verb']} | manipulated={x['manipulated_object']} | affected={x['affected_object']} | score={x['score_native']:.4f}" for x in rows)
def format_steps(rows,s,e):
    return 'Step specialist hypotheses (fallible; times relative to clip start):\n'+'\n'.join(f"{max(s,x['start_s'])-s:.2f}–{min(e,x['end_s'])-s:.2f}s | {x['label']} | score={x['mean_softmax_score']:.4f}" for x in rows if overlap(x,s,e))
def plan(d,out):
    cfg=d.cfg; jobs=[];refs=[];pairs=[];evidence={}
    for c in d.events+d.seq:
        vid,s,e,t=d.clip(c)
        rows=d.af[vid]['atomic_operation']
        rr=ranked(rows,t,cfg['candidate_floor'])[:cfg['atomic_top_k']] if c in d.events else select_sequence(rows,s,e,cfg['candidate_floor'],cfg['sequence_cap'],cfg['sequence_bins'])
        evidence[c]={'atomic':format_atomic(rr,s,e),'candidate_ids':[x['candidate_id'] for x in rr],'candidate_tuples':[{k:x[k] for k in ('verb','manipulated_object','affected_object','candidate_id','score_native')} for x in rr],'steps':format_steps(d.ms[vid],s,e)}
    def add(task,target,cond,clip,ev,prompt,cap,reference):
        # target/ev are identifiers only, never included in model-visible text.
        id=f'{task}/{target}/{cond}'+(f'/{ev}' if cond=='cross' else '')
        jobs.append(dict(id=id,task=task,case_id=target,condition=cond,clip=clip,evidence_case=ev,prompt=prompt,cap=cap))
        refs.append(dict(id=id,task=task,case_id=target,condition=cond,clip=clip,evidence_case=ev,**reference))
        return id
    def atom(c,cond,clip,ev):
        gt=d.event_gt(c);r=dict(target={k:gt[k] for k in FIELDS},scored_fields=[k for k in FIELDS if d.reference(c,k)],video_id=d.clips[c]['video_id'],protocol=d.reference(c,'verb')['protocol'])
        return add('atomic',c,cond,clip,ev,atomic_prompt(d.ns,evidence[ev]['atomic'] if ev else None),cfg['atomic_cap'],r)
    for c in d.events:
        atom(c,'video',c,None);atom(c,'evidence',None,c);atom(c,'fusion',c,c)
    seen=set()
    for r in d.refs.values():
        if r['task']=='verb' and r['condition']=='swap':
            a,b=r['case_id'],r['donor_case'];need(a!=b and d.event_gt(a)['verb']!=d.event_gt(b)['verb'],'Invalid donor')
            for x,y in [(a,b),(b,a)]:
                if (x,y) not in seen:atom(x,'cross',x,y);seen.add((x,y))
            pairs.append(dict(original=a,donor=b,actual_original_target=d.event_gt(a),actual_donor_target=d.event_gt(b),original_candidate_ids=evidence[a]['candidate_ids'],donor_candidate_ids=evidence[b]['candidate_ids']))
    for c in d.seq:
        ref=d.reference(c,'step');base=d.jobs[ref['id']]['prompt']
        suffix='\nReply with only the letter of your answer. Reply U if uncertain or the evidence is insufficient.'
        need(base.endswith(suffix),'Stage2 prompt suffix changed')
        for cond,clip,with_ms in [('af',None,False),('video_af',c,False),('af_ms',None,True),('video_af_ms',c,True)]:
            ev=evidence[c]['atomic']+ ('\n'+evidence[c]['steps'] if with_ms else '')
            prompt=base[:-len(suffix)]+'\n'+ev+suffix
            add('step',c,cond,clip,c,prompt,cfg['step_cap'],dict(target=ref['target'],options=ref['options'],answer=ref['answer'],video_id=ref['video_id'],protocol=ref['protocol']))
    need(len(jobs)==len({x['id'] for x in jobs})==len(refs),'Duplicate jobs')
    # Freeze exact plan and all model-visible candidate rows; separate scoring references.
    out.mkdir(parents=True,exist_ok=True)
    for n,x in [('jobs.json',jobs),('references.json',refs),('pairs.json',pairs),('evidence.json',evidence)]:
        p=out/n
        if p.exists():need(read(p)==x,f'Plan differs: {p}; use a new run directory')
        else:write(p,x)
    manifest={'schema':'labcv.stage3.plan.v1','files':{n:sha(out/n) for n in ('jobs.json','references.json','pairs.json','evidence.json')},'config':sha(HERE/'config.json'),'input_manifest':sha(HERE/'INPUT_SHA256.json'),'planner':sha(__file__)}
    mp=out/'manifest.json'
    if mp.exists():need(read(mp)==manifest,'Frozen plan manifest mismatch')
    else:write(mp,manifest)
    print('Plan:',C.Counter((x['task'],x['condition']) for x in jobs),'per model;',len(pairs),'donor pairs')
    return jobs,refs
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();plan(Dataset(),a.out)
