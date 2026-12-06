import json,tarfile,hashlib,csv,collections,sys,pathlib,zipfile
from collections import Counter,defaultdict
import argparse
parser=argparse.ArgumentParser(description='Reproduce the visual validation subset from the two Phase IV result archives.')
parser.add_argument('--training-results',type=pathlib.Path,required=True)
parser.add_argument('--validation-results',type=pathlib.Path,required=True)
parser.add_argument('--out',type=pathlib.Path,required=True)
args=parser.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
a=tarfile.open(args.training_results); b=tarfile.open(args.validation_results)
root='p4-v1/dataset_snapshot/'; full='p4-full-validation/'
def raw(t,n):return t.extractfile(n).read()
def load(t,n):return json.loads(raw(t,n))
def lines(n):return [json.loads(s) for s in raw(a,root+n).splitlines()]
def write(n,x): (out/n).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def jl(n,x): (out/n).write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in x))
def ix(rows,k='example_id'):return {r[k]:r for r in rows}
I=ix(lines('valid/inputs.jsonl')); T=ix(lines('valid/targets.jsonl')); Pm=ix(lines('valid/prompts.jsonl')); Pr=ix([x for x in lines('provenance.jsonl') if x['split']=='valid']); E=ix([x for x in lines('edit_manifests.jsonl') if x['split']=='valid'],'media_id'); W=ix([x for x in lines('base_windows.jsonl') if x['split']=='valid'],'base_id'); R=ix(load(b,full+'validation_set.json'),'id'); inv=load(a,root+'source_inventory.json')['recordings']; m=load(b,full+'manifest.json')
assert len(I)==len(T)==len(Pr)==len(R)==136 and set(I)==set(T)==set(Pr)==set(R)==set(Pm)
for n in ['valid/inputs.jsonl','valid/targets.jsonl','valid/prompts.jsonl']:
 assert hashlib.sha256(raw(a,root+n)).hexdigest()==m['dataset_hashes'][n]
B={i:load(b,full+'validation/B0/cases/'+i+'.json') for i in R}
orig={r['base_id']:i for i,r in R.items() if r['condition']=='original'}
small={'micro_tube','yellow_tip','blue_tip','white_tip','pipette_tip','yellow_pipette','blue_pipette','white_pipette','8_tube_stripes','tube_stripe','pcr_tube'}
# Only annotation metadata and deterministic baseline are used for selection.
def features(i):
 s=B[i]['score']; pred=B[i]['prediction']; ref=T[i]['target']['steps']; x=I[i]; w=x['interval'];
 assert B[i]['reference']==T[i]['target']
 pl={p['step'] for p in pred}; glob={p['label'] for p in x['global_step_candidates']};
 ops={o['id']:o for r in Pr[i]['reference'] for o in r['operations']}
 clipped=[o for o in ops.values() if min(w[1],o['end_s'])>max(w[0],o['start_s'])]
 short=[o for o in clipped if 0<o['end_s']-o['start_s']<=.5 and o['start_s']>=w[0] and o['end_s']<=w[1]]
 obs={o for p in ref for o in (p['objects'] or [])}; smallops=[o for o in clipped if {o['manipulated_object'],o['affected_object']}&small]
 labels={p['step'] for p in ref}; counts=Counter(p['step'] for p in ref)
 return dict(missed_tiou05=s['recovery'][1],false_candidates_tiou05=s['rejection'][1],correct_candidates_tiou05=s['damage'][1],absent_local_labels=sorted(labels-pl),absent_global_and_local_labels=sorted(labels-pl-glob),short_atomic_count=len(short),small_object_operation_count=len(smallops),small_objects=sorted(obs&small),labels=sorted(labels),verbs=sorted({o['verb'] for o in clipped}),repeated_reference_labels=sorted(k for k,v in counts.items() if v>1),n_reference=len(ref))
F={i:features(i) for i in R}; selected=set(); reasons=defaultdict(list)
def add(i,reason):selected.add(i);reasons[i].append(reason)
pairs=defaultdict(list)
for i,r in R.items():
 if r['exact_evidence_pair']:pairs[r['exact_evidence_pair']].append(i)
assert len(pairs)==12
for pair,ids in sorted(pairs.items()):
 assert len(ids)==2
 j,k=ids; assert I[j]['local']==I[k]['local'] and I[j]['global_step_candidates']==I[k]['global_step_candidates'] and I[j]['protocol']==I[k]['protocol']; assert R[j]['view']!=R[k]['view']
 for i in ids:add(i,'matched shared-specialist-evidence pair')
 add(orig[R[j]['base_id']],'unmodified control for paired window')
# Add one original for every recording not covered. Prefer labels not yet selected, errors, brief operations and small-object manipulation.
allvid={r['video_id'] for r in R.values()}
def covered():return {R[i]['video_id'] for i in selected}
while allvid-covered():
 labels={l for i in selected for l in F[i]['labels']}; verbs={v for i in selected for v in F[i]['verbs']}
 candidates=[i for i in orig.values() if R[i]['video_id'] not in covered()]
 def priority(i):
  x=F[i]; return (len(set(x['labels'])-labels),len(set(x['verbs'])-verbs),int(bool(x['absent_local_labels'])),int(x['missed_tiou05']>0 and x['false_candidates_tiou05']>0),min(6,x['missed_tiou05']+x['false_candidates_tiou05']),min(15,x['short_atomic_count']),min(20,x['small_object_operation_count']))
 i=max(sorted(candidates,reverse=True),key=priority);add(i,'original example from otherwise unrepresented recording; ranked by annotation diversity and B0 errors')
print('mandatory',len(selected),len(covered()),len({R[i]['base_id'] for i in selected}))
# Fill remaining positions with targeted corruption controls of existing selected originals.
for op in ['focused_occurrence_drop','insert','substitute','split','atomic_omit','object_substitute','delete','boundary','atomic_shift']:
 if len(selected)>=50:break
 candidates=[i for i,r in R.items() if i not in selected and r['condition']=='prediction_corruption' and orig[r['base_id']] in selected and (Pr[i]['corruption'] or {}).get('operation')==op]
 if not candidates:continue
 def rank(i):
  x=F[i]; o=F[orig[R[i]['base_id']]]; return (int(len(x['absent_local_labels'])>len(o['absent_local_labels'])), x['missed_tiou05']-o['missed_tiou05'] if op in ('focused_occurrence_drop','delete') else x['false_candidates_tiou05']-o['false_candidates_tiou05'], -sum(R[j]['base_id']==R[i]['base_id'] for j in selected), min(15,x['short_atomic_count']))
 i=max(sorted(candidates,reverse=True),key=rank);add(i,'additional '+op+' corruption with selected original control')
assert len(selected)==50 and covered()==allvid
ids=sorted(selected); rows=[]; medias=set();
for i in ids:
 r=R[i]; x=I[i]; p=Pr[i]; e=E[p['media_id']]; assert e['video_id']==x['video_id'] and e['window']==x['interval']; assert x['split']=='valid' and inv[x['video_id']]['split']=='valid'; medias.add(p['media_id']);
 rows.append({**r,'protocol_id':x['protocol']['protocol_id'],'media_id':p['media_id'],'interval':x['interval'],'source_video':inv[x['video_id']]['video'],'source_fps':e['source_fps'],'corruption_operation':(p['corruption'] or {}).get('operation'),'selection_reasons':reasons[i],**F[i]})
# Inference-facing metadata excludes target/error/selection details; never put diagnostic manifest or targets in prompt.
media_rows=[{k:r[k] for k in ('id','video_id','base_id','media_id','interval','source_video','source_fps')} for r in rows]
write('case_manifest.json',rows); write('media_requests.json',media_rows); write('case_ids.json',ids); jl('inputs.jsonl',[I[i] for i in ids]); jl('targets.jsonl',[T[i] for i in ids]); jl('prompts.jsonl',[Pm[i] for i in ids]); jl('edit_manifests.jsonl',[E[k] for k in sorted(medias)]); jl('provenance.jsonl',[Pr[i] for i in ids]);
for tag in ('B0','epoch-02'):
 d=out/'baseline'/tag;d.mkdir(parents=True,exist_ok=True)
 for i in ids:
  data=raw(b,full+'validation/'+tag+'/cases/'+i+'.json'); (d/(i+'.json')).write_bytes(data)
with (out/'case_manifest.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows({k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
summary={'cases':len(ids),'base_windows':len({r['base_id'] for r in rows}),'recordings':len(covered()),'participants':len({r['video_id'].split('_')[0] for r in rows}),'protocols':dict(Counter(r['protocol_id'] for r in rows)),'conditions':dict(Counter(r['condition'] for r in rows)),'views':dict(Counter(r['view'] for r in rows)),'pairs':len(pairs),'unique_media_views':len(medias),'original_screen_cases':sum(r['in_original_screen'] for r in rows),'original_cases_with_baseline_errors':sum(r['condition']=='original' and r['missed_tiou05']+r['false_candidates_tiou05']>0 for r in rows),'cases_with_short_atomic_operations':sum(r['short_atomic_count']>0 for r in rows),'cases_with_small_object_operations':sum(r['small_object_operation_count']>0 for r in rows),'reference_label_count':len({l for r in rows for l in r['labels']}),'cases_with_absent_local_labels':sum(bool(r['absent_local_labels']) for r in rows),'cases_with_absent_global_and_local_labels':sum(bool(r['absent_global_and_local_labels']) for r in rows),'B0_eligible_misses':sum(r['missed_tiou05'] for r in rows),'B0_eligible_false_candidates':sum(r['false_candidates_tiou05'] for r in rows),'B0_eligible_correct_candidates':sum(r['correct_candidates_tiou05'] for r in rows),'corruptions':dict(Counter(r['corruption_operation'] for r in rows if r['corruption_operation'])),'additional_corruptions':{r['id']:r['corruption_operation'] for r in rows if any(x.startswith('additional ') for x in r['selection_reasons'])},'source_dataset_hashes':{k:v for k,v in m['dataset_hashes'].items() if k.startswith('valid/')},'selection_uses_learned_predictions':False,'source_dataset':'phase4-v1'}
write('summary.json',summary); print(json.dumps(summary,indent=2));
