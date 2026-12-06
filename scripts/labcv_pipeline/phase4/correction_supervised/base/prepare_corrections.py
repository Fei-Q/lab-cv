#!/usr/bin/env python3
"""Prepare annotation-derived correction targets and native-video plans from immutable Phase IV snapshot.
No GPU, no source-video decoding, no new examples. All weak-label decisions remain auditable.
"""
import argparse, collections as C, hashlib, json, math, random, statistics as S, csv
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import numpy as np
from evaluate import valid_step, iou
from visual_media import frame_plan, FPS
from core import PAST

SEED=42; LIMIT=65536; VISUAL_CAP=45000; PAD=1.; WIDTH=768; HEIGHT=576
OPS={'insert':(0,1),'remove':(1,0),'modify':(1,1),'merge':(2,1),'split':(1,2)}
PRIORITY={'insert':6,'modify_label':6,'split':5,'merge':4,'remove':3,'modify_time':1,'confirm':0}
SYSTEM='Reconstruct actual laboratory execution using native video, fallible specialist hypotheses, and the independent expected SOP. Expected steps are not observations. Preserve repeated occurrences and their order. Specialist scores are uncalibrated. Do not infer quantities, reagent identities, successful transfer, biochemical outcomes or completion solely from the SOP. Return one JSON object, no markdown.'
INSTRUCTION='''Return exactly {"corrections":[{"op":"insert|remove|modify|merge|split","from":[{"step":native_label,"time":[start,end]}],"to":[{"step":native_label,"time":[start,end]}],"evidence":[brief factual action or object-interaction phrases]}],"steps":[{"step":native_label,"time":[start,end],"objects":list_or_null,"desc":concise_factual_description_or_null,"flag":null_or_supported_qualification}]}.
Compare against the local procedural candidates (clip their intervals to the requested window). Do not list unchanged candidates. Insert: zero from, one to; remove: one from, zero to; modify: one from, one to (change label, timing, or both); merge: multiple from, one to; split: one from, multiple to. Evidence should be short, relevant actions, object interactions or state changes supporting the correction, not expected SOP actions or invented observations. Use [] if reliable supporting evidence is unavailable. Do not make changes merely because a detailed clip is supplied. Generate corrections before steps. The final steps must incorporate the corrections and preserve other supported occurrences. All times use the supplied recording timeline, not clip-relative time. For a corresponding same-label occurrence, omit a timing-only correction when both boundary errors are below 0.5 seconds and temporal IoU is at least 0.7. Use null for unknown correctness; repetitions need not be failures. Do not infer a missing required step from a local window. If no procedural occurrence is supported, steps may be empty. The first video covers the complete window; any subsequent videos are additional views of intervals within that same timeline, not additional events. Inspect the detailed clips, when supplied, to verify actions, objects and temporal boundaries.'''

def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return [json.loads(x) for x in f]
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def jl(p,rr):
    with p.open('w') as f:
        for r in rr:f.write(dump(r)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(x):return (x['step'],*x['time'])
def ov(a,b):return max(0,min(a[1],b[1])-max(a[0],b[0]))
def length(a):return a[1]-a[0]
def span(a):return [min(x[0] for x in a),max(x[1] for x in a)]
def union_length(a):
    out=[]
    for s,e in sorted(a):
        if out and s<=out[-1][1]:out[-1][1]=max(e,out[-1][1])
        else:out.append([s,e])
    return sum(length(x) for x in out)
def duration_error(a,b):return max(abs(a[0]-b[0]),abs(a[1]-b[1]))
def material(a,b):return a['step']!=b['step'] or duration_error(a['time'],b['time'])>=.5 or iou(a,b)<.7

def candidates(x):
    s,e=x['interval']; rr=[]
    for a in x['local']['step_candidates']:
        l,h=max(s,a['start_s']),min(e,a['end_s'])
        if h>l and a['label']!='background':rr.append(dict(step=a['label'],time=[l,h]))
    return sorted(rr,key=lambda a:a['time'])

def link(a,b):
    inter=ov(a['time'],b['time']); return inter>=.5*min(length(a['time']),length(b['time']))-1e-8 and inter>0 and (a['step']==b['step'] or inter>=.25 or inter>=.8*max(length(a['time']),length(b['time'])))

def association(pred,ref):
    # Strong-overlap bipartite components; avoid counting overlapping duplicate predictions as fragments.
    n,m=len(pred),len(ref);adj=[set() for _ in range(n+m)]
    for i,a in enumerate(pred):
        for j,b in enumerate(ref):
            if link(a,b):adj[i].add(n+j);adj[n+j].add(i)
    seen=set(); groups=[]
    for k in range(n+m):
        if k in seen:continue
        todo=[k];g=set()
        while todo:
            v=todo.pop()
            if v in g:continue
            g.add(v);todo.extend(adj[v]-g)
        seen|=g; ii=sorted(i for i in g if i<n);jj=sorted(i-n for i in g if i>=n)
        groups.append((ii,jj))
    return groups

def distinct(xs):return all(ov(a['time'],b['time'])<=.2*min(length(a['time']),length(b['time'])) for i,a in enumerate(xs) for b in xs[i+1:])
def covers(one,many):
    t=one['time']; ints=[[max(t[0],a['time'][0]),min(t[1],a['time'][1])] for a in many if ov(t,a['time'])>0]
    return union_length(ints)>=.65*length(t) and all(ov(t,a['time'])>=.6*length(a['time']) for a in many)

def assign(pred,ref,ii,jj):
    n,m=len(ii),len(jj);w=np.zeros((n+m,n+m));w[:n,:m]=-1
    for a,i in enumerate(ii):
        for b,j in enumerate(jj):
            if link(pred[i],ref[j]):w[a,b]=2+iou(pred[i],ref[j])+(2 if pred[i]['step']==ref[j]['step'] else 0)
    u,v=linear_sum_assignment(w,maximize=True)
    return [(ii[a],jj[b]) for a,b in zip(u,v) if a<n and b<m and w[a,b]>0]

def phrase(a):
    s=PAST.get(a['verb'],a['verb'].capitalize())+' '+a['manipulated_object'].replace('_',' ')
    if a['affected_object']!='none':s+=' (involving '+a['affected_object'].replace('_',' ')+')'
    return s

def evidence_for(op,ii,jj,pred,ref,prov,window):
    interval=span([pred[i]['time'] for i in ii]+[ref[j]['time'] for j in jj]); found=[]
    # Evidence from reference occurrence(s), not candidate actions. For removal use only overlapping reference operations.
    refs=jj if jj else [j for j,b in enumerate(ref) if ov(b['time'],interval)>0]
    for j in refs:
        for a in prov['reference'][j]['operations']:
            t=[max(window[0],a['start_s']),min(window[1],a['end_s'])]
            if length(t)<=0 or ov(t,interval)<=0 or ov(t,ref[j]['time'])<=0:continue
            found.append((j,a,t))
    # Prefer object-pair evidence, boundary-local actions for timing-only corrections, and at least one per target occurrence.
    timing=op=='modify' and pred[ii[0]]['step']==ref[jj[0]]['step']
    def rank(z):
        j,a,t=z; boundary=min(abs(t[0]-ref[j]['time'][0]),abs(t[1]-ref[j]['time'][1]))
        return ((boundary if timing else 0),a['affected_object']=='none',-ov(t,interval),t[0],a['id'])
    selected=[];used=set()
    def add(z):
        p=phrase(z[1]);
        if p not in used and len(selected)<6:used.add(p);selected.append(z)
    for j in refs:
        choices=[z for z in found if z[0]==j]
        if choices:add(min(choices,key=rank))
    for z in sorted(found,key=rank):add(z)
    selected.sort(key=lambda z:(z[2][0],z[2][1],z[1]['id']))
    return [phrase(z[1]) for z in selected],[dict(reference_index=z[0],annotation_id=z[1]['id'],source_ref=z[1]['source_ref'],time=z[2],phrase=phrase(z[1])) for z in selected]

def derive(x,y,p):
    pred=candidates(x);ref=[{k:s[k] for k in ('step','time')} for s in y['target']['steps']];window=x['interval']
    assert len(ref)==len(p['reference']) and all(valid_step(s,window) for s in y['target']['steps'])
    for b,q in zip(ref,p['reference']):
        a=q['step'];assert b['step']==a['label'] and duration_error(b['time'],[max(window[0],a['start_s']),min(window[1],a['end_s'])])<.002
    corrections=[];audit=[];retained=[];ambiguous=[]
    def emit(op,ii,jj,reason,weak=False):
        ev,evsrc=evidence_for(op,ii,jj,pred,ref,p,window)
        subtype=('modify_label' if pred[ii[0]]['step']!=ref[jj[0]]['step'] else 'modify_time') if op=='modify' else op
        if op=='remove':
            t=pred[ii[0]]['time'];cover=union_length([[max(t[0],b['time'][0]),min(t[1],b['time'][1])] for b in ref if ov(t,b['time'])>0])/length(t)
            if cover<.5:weak=True;reason+='; insufficient reference coverage for negative claim'
        if op in ('insert','modify','split','merge') and not ev:weak=True;reason+='; no supporting atomic annotation'
        c=dict(op=op,**{'from':[pred[i] for i in ii],'to':[ref[j] for j in jj]},evidence=ev)
        a=dict(op=op,subtype=subtype,from_indices=ii,to_indices=jj,interval=span([z['time'] for z in c['from']+c['to']]),reason=reason,weak=weak,evidence_provenance=evsrc)
        if op=='modify':a['change']='label_and_time' if subtype=='modify_label' and duration_error(pred[ii[0]]['time'],ref[jj[0]]['time'])>=.5 else ('label' if subtype=='modify_label' else 'time')
        corrections.append(c);audit.append(a)
    def one(i,j,weak=False):
        if material(pred[i],ref[j]):emit('modify',[i],[j],'one-to-one temporal association',weak)
        else:retained.append([i,j])
    for ii,jj in association(pred,ref):
        if not ii:emit('insert',[],jj,'no strongly overlapping local candidate')
        elif not jj:emit('remove',ii,[],'no strongly overlapping reference')
        elif len(ii)==len(jj)==1:one(ii[0],jj[0])
        elif len(ii)>1 and len(jj)==1 and distinct([pred[i] for i in ii]) and covers(ref[jj[0]],[pred[i] for i in ii]) and all(pred[i]['step']==ref[jj[0]]['step'] for i in ii):emit('merge',ii,jj,'non-overlapping same-label fragments cover one reference')
        elif len(ii)==1 and len(jj)>1 and distinct([ref[j] for j in jj]) and covers(pred[ii[0]],[ref[j] for j in jj]):emit('split',ii,jj,'one candidate covers multiple distinct references')
        else:
            # Complex/overlapping components: deterministic same-label-prioritized matching, not a claim of unique alignment.
            pairs=assign(pred,ref,ii,jj); usedi={i for i,j in pairs};usedj={j for i,j in pairs}
            duplicate_only=len(jj)==1 and all(pred[i]['step']==ref[jj[0]]['step'] for i in ii) and not distinct([pred[i] for i in ii])
            weak=not duplicate_only
            if weak:ambiguous.append(dict(from_indices=ii,to_indices=jj))
            for i,j in pairs:one(i,j,weak)
            for i in ii:
                if i not in usedi:emit('remove',[i],[],'duplicate candidate' if duplicate_only else 'unmatched in complex temporal component',weak)
            for j in jj:
                if j not in usedj:emit('insert',[],[j],'unmatched in complex temporal component',weak)
    order=sorted(range(len(audit)),key=lambda k:(audit[k]['interval'],audit[k]['op']));corrections=[corrections[k] for k in order];audit=[audit[k] for k in order]
    # Every source and target accounted for exactly once. Unchanged matches differ only within declared tolerance.
    assert sorted([i for a in audit for i in a['from_indices']]+[i for i,j in retained])==list(range(len(pred)))
    assert sorted([j for a in audit for j in a['to_indices']]+[j for i,j in retained])==list(range(len(ref)))
    for c,a in zip(corrections,audit):
        assert set(c)=={'op','from','to','evidence'} and c['from']==[pred[i] for i in a['from_indices']] and c['to']==[ref[j] for j in a['to_indices']]
        n,m=len(c['from']),len(c['to']);assert (c['op']=='merge' and n>=2 and m==1) or (c['op']=='split' and n==1 and m>=2) or (n,m)==OPS[c['op']]
        assert len(c['evidence'])==len(a['evidence_provenance'])<=6
    return dict(corrections=corrections,steps=y['target']['steps']),dict(corrections=audit,retained=retained,ambiguous_components=ambiguous,weak_count=sum(a['weak'] for a in audit),local_candidates=pred)

def video(m,t,fps):
    # Exactly preserve virtual edit mapping. Plans are compact but reproducible from m + interval + fps.
    f=frame_plan(dict(m,window=t),fps);return dict(interval=t,fps=fps,width=WIDTH,height=HEIGHT,frame_count=len(f),visual_tokens=math.ceil(len(f)/2)*432,frame_plan_sha256=hashlib.sha256(dump(f).encode()).hexdigest())

def clip_options(a,m,window):
    t=a['interval'];s=max(window[0],t[0]-PAD);e=min(window[1],t[1]+PAD)
    fps=16 if length(t)<=1 else 12
    # Retain long target interval as an option; also allow shorter overlapping tiles for context-limited examples.
    out=[video(m,[s,e],fps)]
    if e-s>4:
        n=math.ceil((e-s)/4);step=(e-s)/n
        for i in range(n):
            l=max(s,s+i*step-.25);h=min(e,s+(i+1)*step+.25);out.append(video(m,[l,h],fps))
    return out

def prompt(x):return dict(system=SYSTEM,user_text=INSTRUCTION+'\nEvidence:\n'+dump({k:x[k] for k in ('protocol','recording_duration_s','interval','global_step_candidates','local','spatial')}))
def token_est(p,t,v):
    # Planning estimate only: conservative ~2 UTF-8 bytes/token plus timestamp/control overhead.
    return math.ceil(len((p['system']+p['user_text']+dump(t)).encode())/2)+1024+sum(z['visual_tokens']+math.ceil(z['frame_count']/2)*12+100 for z in v)
def overlap_clip(a,b):return ov(a['interval'],b['interval'])>.3*min(length(a['interval']),length(b['interval']))
def choose_options(record,m):
    x=record['input'];a=record['audit'];options=[];w=x['interval']
    for k,c in enumerate(a['corrections']):
        if c['weak']:continue
        for v in clip_options(c,m,w):options.append(dict(**v,category='error',target_index=k,priority=PRIORITY[c['subtype']],subtype=c['subtype']))
    # Confirm a matched prediction, preferably one not covered by an error interval.
    for i,j in a['retained']:
        t=x['interval'];b=record['target']['steps'][j]['time'];c=dict(interval=b)
        for v in clip_options(c,m,w):
            if not any(ov(v['interval'],z['interval'])>.25*length(v['interval']) for z in a['corrections']):options.append(dict(**v,category='confirm',target_index=j,priority=0,subtype='confirm'))
    return options

def select_plans(records,edits,split,subset=None):
    rng=random.Random(SEED+(split=='valid')); plans={}; opts={}; random_key={r['id']:rng.random() for r in records}
    for r in records:
        i=r['id'];m=edits[r['media_id']];v=video(m,r['input']['interval'],4);plans[i]=dict(example_id=i,video_id=r['input']['video_id'],media_id=r['media_id'],overview=v,clips=[],estimated_total_tokens=token_est(r['prompt'],r['target'],[v]),reason='overview_only')
        opts[i]=choose_options(r,m) if split=='train' or (subset is not None and i in subset) else []
    if split=='valid' and subset is None:return plans
    # Keep exact shared-evidence counterfactual pairs overview-only so inspection location cannot reveal the answer.
    pool=[r for r in records if (split!='train' or not r['provenance'].get('exact_evidence_pair')) and opts[r['id']] and (subset is None or r['id'] in subset)]
    requested=round(.75*len(records)) if split=='train' else len(pool)
    pool.sort(key=lambda r:(-max(c['priority'] for c in opts[r['id']]),random_key[r['id']]))
    counts=C.Counter(); chosen=[]; by_id={r['id']:r for r in records}
    def add(i,c):
        p=plans[i];r=by_id[i]
        if any(overlap_clip(c,z) for z in p['clips']):return False
        v=[p['overview']]+p['clips']+[c];n=token_est(r['prompt'],r['target'],v)
        if n>LIMIT or sum(z['visual_tokens'] for z in v)>VISUAL_CAP:return False
        p['clips'].append(c);p['estimated_total_tokens']=n;p['reason']='detailed_inspection';counts[c['category']]+=1;return True
    # Prioritize errors over filling a quota with confirmation-only clips. First distribute one error clip per eligible case.
    for r in pool:
        if len(chosen)>=requested:break
        i=r['id']; candidates_=sorted([c for c in opts[i] if c['category']=='error'],key=lambda c:(-c['priority'],-length(c['interval']),c['interval']))
        if any(add(i,c) for c in candidates_):chosen.append(i)
    # Cover additional distinct errors or nonoverlapping portions of longer operations where budget allows.
    for _ in range(8):
        changed=False
        for i in chosen:
            p=plans[i];candidates_=sorted([c for c in opts[i] if c['category']=='error'],key=lambda c:(-c['priority'],any(z['target_index']==c['target_index'] and z['category']==c['category'] for z in p['clips']),-length(c['interval']),c['interval']))
            if any(add(i,c) for c in candidates_):changed=True
        if not changed:break
    # Confirmation is a useful negative control, but cap at 20% of all detailed clips. Prefer a mixture of
    # correct-only and mixed examples; never inflate confirmations to meet a case-level quota.
    limit=counts['error']//4
    mixed=[r['id'] for r in pool if r['id'] in chosen]
    other=[r['id'] for r in pool if r['id'] not in chosen]
    rng.shuffle(mixed);rng.shuffle(other)
    # Roughly half of confirmation allocation to mixed examples, remaining to new cases (if available).
    for ids,max_count in [(mixed,limit//2),(other,limit),(mixed,limit)]:
        for i in ids:
            if counts['confirm']>=max_count:break
            if not plans[i]['clips'] and len(chosen)>=requested:continue
            cc=sorted([c for c in opts[i] if c['category']=='confirm'],key=lambda c:(-length(c['interval']),c['interval']))
            if any(add(i,c) for c in cc) and i not in chosen:chosen.append(i)
    for r in records:
        i=r['id'];p=plans[i];p['clips'].sort(key=lambda z:z['interval']);
        if r['provenance'].get('exact_evidence_pair') and split=='train':p['reason']='shared_evidence_pair_overview_only'
        elif not p['clips'] and opts[i] and p['estimated_total_tokens']>LIMIT:p['reason']='overview_estimated_context_exceeded'
        elif not p['clips'] and not opts[i]:p['reason']='no_eligible_inspection_target'
        elif not p['clips']:p['reason']='overview_only_ratio_or_context_budget'
    return plans

def summary(records,plans,edits,inventory):
    all_a=[a for r in records for a in r['audit']['corrections']]; clips=[c for p in plans.values() for c in p['clips']]; uniq=C.defaultdict(set);coverage=C.Counter();categories=C.Counter();per=[]
    for r in records:
        i=r['id'];p=plans[i];m=edits[p['media_id']];v=[p['overview']]+p['clips'];
        for z in v:
            frames=frame_plan(dict(m,window=z['interval']),z['fps']);assert hashlib.sha256(dump(frames).encode()).hexdigest()==z['frame_plan_sha256'];assert all(0<=f['source']<inventory[p['video_id']]['n'] for f in frames);uniq[p['video_id']].update(f['source'] for f in frames)
        for a in r['audit']['corrections']:
            t=a['interval'];c=union_length([[max(t[0],z['interval'][0]),min(t[1],z['interval'][1])] for z in p['clips'] if ov(t,z['interval'])>0]);coverage['targets_any']+=c>0;coverage['targets_full']+=c>=length(t)-1e-6
            if not a['weak']:coverage['eligible_targets']+=1;coverage['eligible_any']+=c>0;coverage['eligible_full']+=c>=length(t)-1e-6
        per.append(dict(example_id=i,base_id=r['provenance']['base_id'],recording=r['input']['video_id'],condition=r['provenance']['condition'],correction_count=len(r['target']['corrections']),weak_corrections=r['audit']['weak_count'],retained=len(r['audit']['retained']),**{k:sum(a['op']==k for a in r['audit']['corrections']) for k in OPS},clips=len(p['clips']),error_clips=sum(c['category']=='error' for c in p['clips']),confirm_clips=sum(c['category']=='confirm' for c in p['clips']),inspection_seconds=round(sum(length(c['interval']) for c in p['clips']),6),overview_frames=p['overview']['frame_count'],visual_tokens=sum(z['visual_tokens'] for z in v),estimated_total_tokens=p['estimated_total_tokens'],reason=p['reason']))
    def stats(v):return dict(min=min(v),median=S.median(v),mean=S.mean(v),max=max(v)) if v else None
    return dict(examples=len(records),base_windows=len({r['provenance']['base_id'] for r in records}),recordings=len({r['input']['video_id'] for r in records}),conditions=dict(C.Counter(r['provenance']['condition'] for r in records)),corrections=dict(C.Counter(a['op'] for a in all_a)),subtypes=dict(C.Counter(a['subtype'] for a in all_a)),modify_changes=dict(C.Counter(a['change'] for a in all_a if a['op']=='modify')),weak_by_op=dict(C.Counter(a['op'] for a in all_a if a['weak'])),nonweak_by_op=dict(C.Counter(a['op'] for a in all_a if not a['weak'])),cases_with_weak=sum(r['audit']['weak_count']>0 for r in records),cases_with_ambiguous_components=sum(bool(r['audit']['ambiguous_components']) for r in records),no_correction_cases=sum(not r['target']['corrections'] for r in records),evidence_nonempty=sum(bool(a['evidence_provenance']) for a in all_a),evidence_phrases=sum(len(a['evidence_provenance']) for a in all_a),corrections_per_case=stats([len(r['target']['corrections']) for r in records]),correction_cases_by_op={k:sum(any(a['op']==k for a in r['audit']['corrections']) for r in records) for k in OPS},overview_only=sum(not p['clips'] for p in plans.values()),detailed=sum(bool(p['clips']) for p in plans.values()),plan_reasons=dict(C.Counter(p['reason'] for p in plans.values())),clips=len(clips),clips_by_category=dict(C.Counter(c['category'] for c in clips)),clips_by_subtype=dict(C.Counter(c['subtype'] for c in clips)),clips_by_fps=dict(C.Counter(c['fps'] for c in clips)),clip_duration_s=stats([length(c['interval']) for c in clips]),clips_per_example=stats([len(p['clips']) for p in plans.values()]),inspection_seconds_per_example=stats([sum(length(c['interval']) for c in p['clips']) for p in plans.values()]),total_inspection_seconds=sum(length(c['interval']) for c in clips),visual_tokens=stats([a['visual_tokens'] for a in per]),estimated_total_tokens=stats([a['estimated_total_tokens'] for a in per]),estimated_over_context=sum(a['estimated_total_tokens']>LIMIT for a in per),coverage=dict(coverage),unique_source_frames=sum(map(len,uniq.values())),raw_rgb_cache_gib=sum(map(len,uniq.values()))*WIDTH*HEIGHT*3/2**30,target_json_bytes=stats([len(dump(r['target']).encode()) for r in records])),per

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--validation-subset',type=Path,required=True);a=p.parse_args();d=a.snapshot;o=a.out;o.mkdir(parents=True,exist_ok=True);manifest=read(a.manifest)
    files=['train/inputs.jsonl','train/targets.jsonl','train/prompts.jsonl','valid/inputs.jsonl','valid/targets.jsonl','valid/prompts.jsonl','provenance.jsonl','edit_manifests.jsonl','source_inventory.json','base_windows.jsonl','summary.json','config.json']
    hashes={f:sha(d/f) for f in files};assert all(manifest['dataset_hashes'].get(f)==h for f,h in hashes.items()),'Historical dataset snapshot hash mismatch'
    prov={r['example_id']:r for r in rows(d/'provenance.jsonl')};edits={r['media_id']:r for r in rows(d/'edit_manifests.jsonl')};inventory=read(d/'source_inventory.json')['recordings'];subset=set(read(a.validation_subset));assert len(subset)==52
    result={};allrec={};allplans={};
    for split,n in [('train',1177),('valid',136)]:
        xx=rows(d/split/'inputs.jsonl');yy={r['example_id']:r for r in rows(d/split/'targets.jsonl')};assert len(xx)==len(yy)==n==len({r['example_id'] for r in xx});records=[]
        for x in xx:
            i=x['example_id'];q=prov[i];y=yy[i];m=edits[q['media_id']];assert x['split']==q['split']==m['split']==inventory[x['video_id']]['split']==split and x['interval']==m['window'] and x['video_id']==m['video_id'] and m['source_fps']==str(FPS)
            t,au=derive(x,y,q);assert t['steps']==y['target']['steps'];r=dict(id=i,input=x,target=t,audit=au,prompt=prompt(x),provenance=q,media_id=q['media_id']);records.append(r)
        plans=select_plans(records,edits,split);z,per=summary(records,plans,edits,inventory);result[split]=z;allrec[split]=records;allplans[split]=plans
        dest=o/split;dest.mkdir(exist_ok=True)
        jl(dest/'targets.jsonl',[dict(example_id=r['id'],target=r['target'],supervision='annotation_derived_not_visually_adjudicated',correction_supervision_mask=[not a['weak'] for a in r['audit']['corrections']]) for r in records]);jl(dest/'prompts.jsonl',[dict(example_id=r['id'],**r['prompt']) for r in records]);jl(dest/'correction_audit_evaluator_only.jsonl',[dict(example_id=r['id'],**r['audit']) for r in records]);jl(dest/'video_plans_evaluator_only.jsonl',plans.values());
        # Model-facing plans deliberately omit inspection reason, category, priority and target index.
        def clean(v):return {k:v[k] for k in ('interval','fps','width','height','frame_count','visual_tokens','frame_plan_sha256')}
        jl(dest/'video_plans.jsonl',[dict(example_id=i,video_id=p['video_id'],media_id=p['media_id'],overview=clean(p['overview']),clips=[clean(v) for v in p['clips']]) for i,p in plans.items()]);
        with (dest/'case_audit.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
        print(split,json.dumps({k:z[k] for k in ('corrections','weak_by_op','overview_only','detailed','clips','clips_by_category','estimated_over_context','unique_source_frames')},indent=2),flush=True)
    assert not ({r['input']['video_id'] for r in allrec['train']}&{r['input']['video_id'] for r in allrec['valid']}) and subset<={r['id'] for r in allrec['valid']}
    # Optional oracle-inspection plans for the already agreed 52-case screen, kept separate from normal validation.
    vr=[r for r in allrec['valid'] if r['id'] in subset];vp=select_plans(vr,edits,'valid',subset);z,per=summary(vr,vp,edits,inventory);result['valid_oracle_52']=z
    jl(o/'valid'/'oracle_52_video_plans_evaluator_only.jsonl',vp.values());jl(o/'valid'/'oracle_52_video_plans.jsonl',[dict(example_id=i,video_id=p['video_id'],media_id=p['media_id'],overview=clean(p['overview']),clips=[clean(v) for v in p['clips']]) for i,p in vp.items()]);save(o/'valid'/'screen_ids.json',sorted(subset))
    save(o/'summary.json',result);save(o/'source_hashes.json',hashes);save(o/'source_manifest_sha256.json',sha(a.manifest));jl(o/'edit_manifests.jsonl',edits.values());save(o/'recording_inventory.json',{k:{'split':v['split'],'video':v['video'],'native_frames':v['n'],'annotation_sha256':v['annotation_sha256']} for k,v in inventory.items()});
    # Preserve exact original example IDs and previous training exposure counts, all records once, interleaved by base and recording.
    prev=C.Counter(i for ep in manifest['epoch_sample_ids'] for i in (ep if isinstance(ep,list) else [])) if isinstance(manifest['epoch_sample_ids'],list) else C.Counter(i for ep in manifest['epoch_sample_ids'].values() for i in ep)
    rr=allrec['train'];rng=random.Random(SEED);order=[]
    for unseen in (True,False):
        groups=C.defaultdict(list)
        for r in rr:
            if (prev[r['id']]==0)==unseen:groups[r['provenance']['base_id']].append(r['id'])
        for g in groups.values():rng.shuffle(g)
        while groups:
            keys=list(groups);rng.shuffle(keys)
            for k in keys:
                order.append(groups[k].pop(0))
                if not groups[k]:del groups[k]
    result['prior_exposure']={'previously_unseen':sum(prev[r['id']]==0 for r in rr),'previously_seen':sum(prev[r['id']]>0 for r in rr),'order':'all previously unused variants first, round-robin by base window in each group'}
    save(o/'summary.json',result)
    assert len(order)==len(set(order))==1177;save(o/'train'/'epoch_order.json',order)
    print('Prepared all records; source hashes, partitioning, target correspondence, operation cardinalities, frame mapping and coverage checks passed.',flush=True)
if __name__=='__main__':main()
