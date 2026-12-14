import json,sys,math,csv,statistics as st,collections,hashlib,argparse,shutil
from pathlib import Path
from copy import deepcopy
from scipy.optimize import linear_sum_assignment
import numpy as np
parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True,help='Directory containing extracted Experiment 1 package and result archives');parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
ROOT=args.workspace.resolve()
sys.path.insert(0,str(ROOT/'LabCV_Visual_Experiment1'))
from evaluate import baseline,match,iou
from visual_media import frame_plan,FPS
from execution_data import sha
OUT=args.out.resolve(); OUT.mkdir(parents=True,exist_ok=True)
SUB=ROOT/'LabCV_Visual_Experiment1/subset'; FULL=ROOT/'p4-v1/dataset_snapshot'; EXP=ROOT/'p4-visual-exp1'; FV=ROOT/'p4-full-validation/validation/B0/cases'
def read(p):return json.loads(p.read_text())
def jl(p):return [json.loads(l) for l in p.read_text().splitlines()]
def ix(p):return {x['example_id']:x for x in jl(p)}
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def writejl(p,x):p.write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in x))
def csvout(p,x):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in x for k in r)));w.writeheader();w.writerows({k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in x)
I=ix(FULL/'valid/inputs.jsonl'); T=ix(FULL/'valid/targets.jsonl'); P={x['example_id']:x for x in jl(FULL/'provenance.jsonl') if x['split']=='valid'}
ids=read(SUB/'case_ids.json'); req={x['id']:x for x in read(SUB/'media_requests.json')}; E={x['media_id']:x for x in jl(SUB/'edit_manifests.jsonl')}; V=read(EXP/'frame_plans.json')['V1']; manifest=read(EXP/'manifest.json'); source=read(EXP/'source_media.json')
assert len(I)==len(T)==len(P)==136 and len(ids)==50 and set(ids)==set(V)
for n,d in [('inputs',I),('targets',T),('provenance',P)]:assert all(d[x['example_id']]==x for x in jl(SUB/(n+'.jsonl')))
for name in ['inputs','targets','prompts']:
 assert sha(FULL/f'valid/{name}.jsonl')==read(SUB/'summary.json')['source_dataset_hashes'][f'valid/{name}.jsonl']
def overlap(a,b):return max(0,min(a[1],b[1])-max(a[0],b[0]))
def union(a,b):return [min(a[0],b[0]),max(a[1],b[1])]
def interval(a):return [a['start_s'],a['end_s']]
def clip(t,w):return [max(t[0],w[0]),min(t[1],w[1])]
def assign(a,b,eligible):
 if not a or not b:return []
 n,m=len(a),len(b); W=np.zeros((n+m,n+m));W[:n,:m]=-1
 for i,x in enumerate(a):
  for j,y in enumerate(b):
   z=eligible(x,y)
   if z>0:W[i,j]=min(n,m)+1+z
 u,v=linear_sum_assignment(W,maximize=True);return [(int(i),int(j)) for i,j in zip(u,v) if i<n and j<m and W[i,j]>0]
def atomkey(a):return tuple(a[k] for k in ('verb','manipulated_object','affected_object'))
def tiou(a,b):return iou({'time':a},{'time':b})
def audit(i):
 x=I[i]; p=P[i]; w=x['interval']; r=T[i]['target']['steps']; b=baseline({'input':x}); archived=read(FV/(i+'.json')); assert b==archived['prediction'] and T[i]['target']==archived['reference']
 pairs=match(b,r); bi={a for a,j in pairs}; ri={j for a,j in pairs}; bm=[a for a in range(len(b)) if a not in bi]; rm=[j for j in range(len(r)) if j not in ri]; assert (len(rm),len(bm),len(pairs))==(archived['score']['recovery'][1],archived['score']['rejection'][1],archived['score']['damage'][1]); out=[]
 def add(kind,t,ref_indices=(),pred_indices=(),**kw):
  t=clip(t,w)
  if t[1]>t[0]:out.append(dict(kind=kind,interval=t,reference_indices=list(ref_indices),baseline_indices=list(pred_indices),**kw))
 # Pair unmatched same-label overlapping occurrences first, then overlapping different labels. Weak pairing diagnostic, not ground truth classification.
 usedb=set();usedr=set()
 for same in [True,False]:
  aa=[k for k in bm if k not in usedb];bb=[k for k in rm if k not in usedr]
  for a,j in assign(aa,bb,lambda a,j:tiou(b[a]['time'],r[j]['time']) if (b[a]['step']==r[j]['step'])==same else 0):
   a,j=aa[a],bb[j];usedb.add(a);usedr.add(j);add('unmatched_same_label_overlap' if same else 'possible_wrong_label',union(b[a]['time'],r[j]['time']),[j],[a])
 for j in rm:
  if j in usedr:continue
  l=r[j]['step'];local=[k for k,v in enumerate(b) if v['step']==l];glob=any(v['label']==l for v in x['global_step_candidates']); kind='unmatched_occurrence_same_label_elsewhere' if local else 'missing_local_label_present_global' if glob else 'missing_label_local_and_global';add(kind,r[j]['time'],[j])
 for a in bm:
  if a in usedb:continue
  same=[j for j,v in enumerate(r) if v['step']==b[a]['step'] and overlap(v['time'],b[a]['time'])>0];kind='possible_duplicate_or_fragment' if same else 'unmatched_prediction';add(kind,b[a]['time'],[],[a],overlapping_reference_indices=same)
 # Matched but materially displaced boundaries: inspect only displaced boundary, not whole step.
 for a,j in pairs:
  for k in (0,1):
   if not p['reference'][j]['window_clipped'][k] and abs(b[a]['time'][k]-r[j]['time'][k])>=.75:
    add('matched_boundary_discrepancy',sorted([b[a]['time'][k],r[j]['time'][k]]),[j],[a],boundary='start' if k==0 else 'end')
 # Atomic annotation diagnostic: only within annotated step operations; one-to-one match on verb+both objects, tIoU>=.3.
 ops={v['id']:v for rr in p['reference'] for v in rr['operations']}; ar=[v for v in ops.values() if overlap(interval(v),w)>0]; ap=[v for v in x['local']['atomic_candidates'] if overlap(interval(v),w)>0]; am=assign(ap,ar,lambda a,b:tiou(clip(interval(a),w),clip(interval(b),w)) if atomkey(a)==atomkey(b) and tiou(clip(interval(a),w),clip(interval(b),w))>=.3 else 0); armiss=[v for j,v in enumerate(ar) if j not in {j for a,j in am}]
 c=p['corruption'] or {};op=c.get('operation')
 if op in ('atomic_omit','object_substitute','atomic_shift','atomic_insert','atomic_duplicate','atomic_substitute'):
  for a in c.get('before') or []:
   if 'verb' in a:add('injected_atomic_discrepancy',interval(a),atomic_operation_id=a['id'],corruption=op)
 # Known edited-video junctions; do not treat a deliberately removed action as present.
 if p['view']=='omit' and p['cut_frames']:
  t=p['cut_frames'][0]/float(FPS);add('edited_omission_junction',[t-.5,t+.5])
 if p['view']=='repeat' and p['cut_frames']:
  t=p['cut_frames'][1]/float(FPS);add('edited_repeat_junction',[t-.5,t+.5])
 # One additional short reference-action candidate outside existing padded targets, where present.
 # This keeps procedural targeting primary, avoids treating every ActionFormer proposal as a verified error.
 brief=[v for v in armiss if .08<=v['end_s']-v['start_s']<=.5 and w[0]<=v['start_s']<v['end_s']<=w[1] and not any(overlap(interval(v),clip([q['interval'][0]-1,q['interval'][1]+1],w))>0 for q in out)]
 if brief:
  a=min(brief,key=lambda v:(v['end_s']-v['start_s'],v['start_s'],v['id']));add('brief_unmatched_atomic_reference',interval(a),atomic_operation_id=a['id'],atomic_signature=list(atomkey(a)))
 for k,q in enumerate(out):
  q['target_id']=f'{i}:T{k+1:03}'
  q['reference_steps']=[{'index':j,'reference_id':p['reference'][j]['step']['id'],'step':r[j]['step'],'time':r[j]['time']} for j in q['reference_indices']]
  q['baseline_steps']=[{'index':j,'step':b[j]['step'],'time':b[j]['time']} for j in q['baseline_indices']]
 return dict(id=i,base_id=p['base_id'],video_id=x['video_id'],condition=p['condition'],view=p['view'],interval=w,misses=len(rm),false_candidates=len(bm),correct_candidates=len(pairs),absent_local_reference_occurrences=sum(not any(v['step']==r[j]['step'] for v in b) for j in rm),absent_global_and_local_occurrences=sum(not any(v['step']==r[j]['step'] for v in b) and not any(v['label']==r[j]['step'] for v in x['global_step_candidates']) for j in rm),atomic_reference=len(ar),atomic_candidates=len(ap),atomic_matched=len(am),short_unmatched_atomic=sum(0<v['end_s']-v['start_s']<=.5 for v in armiss),targets=out)
A={i:audit(i) for i in sorted(I)}
# Build exact media plans using original V1 frames, edited-frame mapping, and per-case context budgeting.
# Use conservative allowance 14 nonvisual tokens per temporal pair + 256 per clip, 2048 for prompt/generation reserve beyond V1.
LIMIT=65536; RESERVE=4096; H=576; W=768

# Approved two-case expansion; preserve original 50 and all prior V1 plans.
extra_ids=['P4_VALID_0003_02','P4_VALID_0010_03']
all_edits={x['media_id']:x for x in jl(FULL/'edit_manifests.jsonl')}
for i in extra_ids:
 assert i not in ids
 x=I[i]; p=P[i]; m=all_edits[p['media_id']]; E[p['media_id']]=m
 req[i]=dict(id=i,base_id=p['base_id'],media_id=p['media_id'],video_id=x['video_id'],interval=x['interval'],source_fps=str(FPS),source_video='/mnt/disks/labcv/media/valid/'+x['video_id']+'.mp4')
 frames=frame_plan(m,4); vis=math.ceil(len(frames)/2)*432
 old=read(ROOT/'p4-full-validation/validation/epoch-02/cases'/f'{i}.json')
 # Conservative estimate; exact token counts are verified by the pinned tokenizer on VM.
 n=old['input_tokens']-len(x['frames'])*432+vis+14*math.ceil(len(frames)/2)+256
 V[i]=dict(fps=4,width=768,height=576,frames=frames,timeline_frames=m['timeline'][-1]['output_end_frame'],input_tokens=n,visual_tokens=vis)
ids=ids+extra_ids

def media(i,t,fps):
 m=deepcopy(E[req[i]['media_id']]);m['window']=t; frames=frame_plan(m,fps); v=math.ceil(len(frames)/2)*(W//32)*(H//32); overhead=14*math.ceil(len(frames)/2)+256
 assert all(0<=f['source']<source[req[i]['video_id']]['native_frames'] for f in frames)
 return dict(interval=t,fps=fps,width=W,height=H,frames=frames,visual_tokens=v,estimated_extra_tokens=v+overhead)
plans=[];case_rows=[];clip_rows=[];target_rows=[]; audit_rows=[]
for i in ids:
 a=A[i];w=a['interval'];targs=a['targets']; base=V[i]; cap=LIMIT-base['input_tokens']-RESERVE; assert cap>0
 # Pad targets then merge intersecting or adjacent intervals. Only isolated brief atomic intervals use 16 FPS.
 clusters=[]
 for t in sorted(targs,key=lambda q:q['interval']):
  x=clip([t['interval'][0]-1,t['interval'][1]+1],w)
  if clusters and x[0]<=clusters[-1]['interval'][1]+.05:
   clusters[-1]['interval']=union(clusters[-1]['interval'],x);clusters[-1]['targets'].append(t)
  else:clusters.append(dict(interval=x,targets=[t]))
 clips=[]
 for c in clusters:
  fps=16 if all(t['kind'] in ('brief_unmatched_atomic_reference','injected_atomic_discrepancy') and t['interval'][1]-t['interval'][0]<=.5 for t in c['targets']) else 12
  start,end=c['interval']; cur=start; maxpairs=(cap-256)//(432+14); maxframes=2*maxpairs; maxlen=(maxframes-1)/fps; assert maxlen>1
  while cur<end-1e-7:
   stop=min(end,cur+maxlen)
   # Avoid <2 sampled frames at tail; split with overlap rather than discard.
   z=media(i,[round(cur,6),round(stop,6)],fps);assert z['estimated_extra_tokens']<=cap
   z['target_ids']=[t['target_id'] for t in c['targets'] if overlap(t['interval'],z['interval'])>0]; clips.append(z)
   if stop>=end-1e-7:break
   cur=stop-.5
 # Greedy chronological packing, never degrade resolution or fps silently.
 batches=[]
 for k,c in enumerate(clips):
  c['clip_id']=f'{i}:C{k+1:02}'
  if not batches or sum(z['estimated_extra_tokens'] for z in batches[-1])+c['estimated_extra_tokens']>cap:batches.append([])
  batches[-1].append(c)
 # No targets => no new inference needed; existing V1 is retained, not counted as new output.
 def coverage(t):
  rr=sorted([clip(c['interval'],t) for c in clips if overlap(c['interval'],t)>0]); merged=[]
  for s,e in rr:
   if merged and s<=merged[-1][1]+1e-5:merged[-1][1]=max(e,merged[-1][1])
   else:merged.append([s,e])
  return sum(e-s for s,e in merged)
 for t in targs:
  assert coverage(t['interval'])>=t['interval'][1]-t['interval'][0]-1e-5,(i,t,coverage(t['interval']))
  target_rows.append(dict(case_id=i,**t,covered_s=coverage(t['interval']),clip_ids=[c['clip_id'] for c in clips if overlap(c['interval'],t['interval'])>0]))
 for k,bb in enumerate(batches):
  for c in bb:
   clip_rows.append(dict(case_id=i,base_id=a['base_id'],video_id=a['video_id'],condition=a['condition'],view=a['view'],batch=k+1,clip_id=c['clip_id'],start_s=c['interval'][0],end_s=c['interval'][1],duration_s=c['interval'][1]-c['interval'][0],fps=c['fps'],width=W,height=H,frames=len(c['frames']),visual_tokens=c['visual_tokens'],target_ids=c['target_ids']))
 # inference-facing file contains no targets, error type or annotations
 plans.append(dict(id=i,media_id=req[i]['media_id'],video_id=req[i]['video_id'],interval=w,source_video=req[i]['source_video'],overview=base,inspection_passes=[dict(pass_number=k+1,estimated_total_tokens_including_reserve=base['input_tokens']+RESERVE+sum(c['estimated_extra_tokens'] for c in bb),clips=[{q:v for q,v in c.items() if q!='target_ids'} for c in bb]) for k,bb in enumerate(batches)]))
 case_rows.append(dict(case_id=i,base_id=a['base_id'],video_id=a['video_id'],condition=a['condition'],view=a['view'],window_duration_s=w[1]-w[0],misses=a['misses'],false_candidates=a['false_candidates'],correct_candidates=a['correct_candidates'],n_targets=len(targs),n_clips=len(clips),n_passes=len(batches),inspection_duration_s=sum(c['interval'][1]-c['interval'][0] for c in clips),unique_coverage_s=sum(c['interval'][1]-c['interval'][0] for c in clusters),inspection_frames=sum(len(c['frames']) for c in clips),inspection_visual_tokens=sum(c['visual_tokens'] for c in clips),overview_input_tokens=base['input_tokens'],target_kinds=sorted(set(t['kind'] for t in targs))))
for i,a in A.items():audit_rows.append({k:v for k,v in a.items() if k!='targets'}|{'selected':i in ids,'target_counts':dict(collections.Counter(q['kind'] for q in a['targets']))})
for n,r in [('case_audit.csv',case_rows),('inspection_clips.csv',clip_rows),('targets_evaluator_only.csv',target_rows),('full_pool_audit.csv',audit_rows)]:csvout(OUT/n,r)
writejl(OUT/'inspection_inputs.jsonl',plans);writejl(OUT/'targets_evaluator_only.jsonl',target_rows);dump(OUT/'case_ids.json',ids)
# preserve prompt inputs separately; no labels included in input manifest
writejl(OUT/'inputs.jsonl',[I[i] for i in ids]); PR=ix(FULL/'valid/prompts.jsonl');writejl(OUT/'prompts.jsonl',[PR[i] for i in ids]);dump(OUT/'media_requests.json',[req[i] for i in ids]);writejl(OUT/'edit_manifests.jsonl',list(E.values()))
# separate full scoring references, copied unchanged
writejl(OUT/'reference_targets_evaluator_only.jsonl',[T[i] for i in ids])
writejl(OUT/'provenance_evaluator_only.jsonl',[P[i] for i in ids])
def stat(v):return dict(min=min(v),median=st.median(v),mean=st.mean(v),max=max(v),total=sum(v)) if v else {}
def group(xs):
 return dict(cases=len(xs),base_windows=len({a['base_id'] for a in xs}),recordings=len({a['video_id'] for a in xs}),misses=sum(a['misses'] for a in xs),false_candidates=sum(a['false_candidates'] for a in xs),correct_candidates=sum(a['correct_candidates'] for a in xs),cases_with_procedural_errors=sum(bool(a['misses']+a['false_candidates']) for a in xs),absent_local_reference_occurrences=sum(a['absent_local_reference_occurrences'] for a in xs),cases_with_absent_local_labels=sum(bool(a['absent_local_reference_occurrences']) for a in xs),absent_global_and_local_occurrences=sum(a['absent_global_and_local_occurrences'] for a in xs),cases_with_absent_global_and_local_labels=sum(bool(a['absent_global_and_local_occurrences']) for a in xs),atomic_reference=sum(a['atomic_reference'] for a in xs),atomic_candidates=sum(a['atomic_candidates'] for a in xs),atomic_matched=sum(a['atomic_matched'] for a in xs),target_kinds=dict(collections.Counter(t['kind'] for a in xs for t in a['targets'])))
selected=[A[i] for i in ids]; rest=[a for i,a in A.items() if i not in ids]; srcsets=collections.defaultdict(set)
for p in plans:
 for bb in p['inspection_passes']:
  for c in bb['clips']:srcsets[(p['video_id'],c['width'],c['height'])].update(f['source'] for f in c['frames'])
summary=dict(selected=group(selected),remaining=group(rest),all=group(list(A.values())),selected_conditions=dict(collections.Counter(a['condition'] for a in selected)),clips_per_case=stat([r['n_clips'] for r in case_rows]),clip_duration_s=stat([r['duration_s'] for r in clip_rows]),inspection_duration_per_case_s=stat([r['inspection_duration_s'] for r in case_rows]),unique_inspection_coverage_fraction=stat([r['unique_coverage_s']/r['window_duration_s'] for r in case_rows]),total_window_seconds=sum(r['window_duration_s'] for r in case_rows),total_unique_inspection_seconds=sum(r['unique_coverage_s'] for r in case_rows),fps_counts=dict(collections.Counter(r['fps'] for r in clip_rows)),clip_count_distribution=dict(collections.Counter(r['n_clips'] for r in case_rows)),pass_count_distribution=dict(collections.Counter(r['n_passes'] for r in case_rows)),cases_with_clips=sum(r['n_clips']>0 for r in case_rows),cases_with_procedural_targets=sum(r['misses']+r['false_candidates']>0 for r in case_rows),cases_multi_pass=sum(r['n_passes']>1 for r in case_rows),total_passes=sum(r['n_passes'] for r in case_rows),new_inspection_frames=sum(r['frames'] for r in clip_rows),unique_inspection_source_frames=sum(map(len,srcsets.values())),raw_inspection_cache_bytes=sum(len(v)*k[1]*k[2]*3 for k,v in srcsets.items()),max_estimated_total_tokens=max(b['estimated_total_tokens_including_reserve'] for p in plans for b in p['inspection_passes']),no_clip_ids=[r['case_id'] for r in case_rows if not r['n_clips']],cases_full_or_near_full_inspection=sum(r['unique_coverage_s']/r['window_duration_s']>=.8 for r in case_rows),coverage_of_procedural_errors={'misses':sum(r['misses'] for r in case_rows),'false_candidates':sum(r['false_candidates'] for r in case_rows)},source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [SUB/'case_ids.json',SUB/'inputs.jsonl',SUB/'targets.jsonl',SUB/'provenance.jsonl',EXP/'frame_plans.json',EXP/'source_media.json',FULL/'valid/inputs.jsonl',FULL/'valid/targets.jsonl',FULL/'provenance.jsonl']})
# Document optional expansion candidates, independently of selected 50. No promotion to active manifest.
expansion=[]
for i,a in A.items():
 if i in ids or not a['absent_global_and_local_occurrences']:continue
 x=I[i]; known={z['label'] for z in x['local']['step_candidates']+x['global_step_candidates']}
 for j,r in enumerate(T[i]['target']['steps']):
  if r['step'] not in known:
   expansion.append(dict(case_id=i,base_id=a['base_id'],video_id=a['video_id'],condition=a['condition'],view=a['view'],corruption=(P[i]['corruption'] or {}).get('operation'),reference_index=j,step=r['step'],interval=r['time'],duration_s=r['time'][1]-r['time'][0],window_clipped=P[i]['reference'][j]['window_clipped'],annotation_description=r['desc'],recommendation='add_if_approved' if i in ('P4_VALID_0003_02','P4_VALID_0010_03') else 'defer'))
csvout(OUT/'optional_expansion_evaluator_only.csv',expansion)
summary['optional_expansion']={'candidates':len(expansion),'distinct_base_windows':len({r['base_id'] for r in expansion}),'recommended_ids':[r['case_id'] for r in expansion if r['recommendation']=='add_if_approved']}
# Include archived baselines for later scoring, never as model input (unless an explicit revision strategy is approved).
for tag in ('B0','V0','V1','V2'):
 d=OUT/'baselines_evaluator_only'/tag;d.mkdir(parents=True,exist_ok=True)
 for i in ids:
  src=EXP/'validation'/tag/'cases'/(i+'.json')
  if not src.exists():
   assert i in extra_ids
   if tag in ('V1','V2'):continue
   src=ROOT/'p4-full-validation/validation'/('B0' if tag=='B0' else 'epoch-02')/'cases'/(i+'.json')
  shutil.copyfile(src,d/src.name)
summary['approved_added_ids']=extra_ids;summary['inspection_resolution']=[W,H];summary['planning_reserve']=RESERVE;dump(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))
