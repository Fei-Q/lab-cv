"""Coverage-first continuation dataset, constructed on VM from original frozen sources."""
import argparse, collections as C, heapq, random, sys
from common import *
from audit import labels, conversion, candidate_windows
from prepare import create_case
from label_cleanup import refine_case
from focus import allocate, focused_case, TASKS, VIEWS, candidates

def verify_frozen(run):
    plan=read(run/'plan.json')
    for name,h in plan['files'].items():need(sha(run/name)==h,'Parent input changed '+name)
    return plan

def checked_parent(a,b):
    need(sha(a/'plan.json')==CFG['expected_parent6a_plan'] and sha(b/'plan.json')==CFG['expected_parent6bc_plan'],'Unexpected parent plan; expected archived Stage 6 runs')
    pa,pb=verify_frozen(a),verify_frozen(b)
    need(pa['schema']=='stage6a-v2' and pb['schema']=='stage6b-v1' and pb['branch']=='C','Wrong parent run')
    need(pb['initial_adapter']['parent_plan_sha']==sha(a/'plan.json'),'6BC lineage mismatch')
    for k in ('base','fps','long_edge','rank','alpha','dropout','grad_accum','attention','versions','max_context','max_new_tokens','focus_max_new_tokens'):
        need(pb['config'][k]==CFG[k],'Unexpected parent config '+k)
    p=read(b/'progress.json');need(p['status']=='complete' and p['step']==p['total']==100,'6BC incomplete')
    cp=b/'checkpoints/step-000100';h=sha(b/'plan.json')
    need(read(cp/'receipt.json')==dict(step=100,plan_sha=h),'6BC receipt mismatch')
    ad=cp/'adapter';hashes={f:sha(ad/f) for f in ('adapter_config.json','adapter_model.safetensors')}
    tr=rows(a/'train.jsonl');bc=rows(b/'train.jsonl')
    need(len(tr)==len(bc)==800 and [x['id'] for x in tr]==[x.get('source_id',x['id']) for x in bc],'Parent sample mismatch')
    for f in ('valid.jsonl',):need(sha(a/f)==sha(b/f),'Validation changed')
    return tr,dict(path=str(ad.resolve()),hashes=hashes,step=100,parent_plan_sha=h,parent_run=str(b.resolve()))

def merged(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out

def coverage(intervals):return sum(b-a for a,b in merged(intervals))
def marginal(interval,covered):
    a,b=interval
    return max(0,b-a-sum(max(0,min(b,d)-max(a,c)) for c,d in covered))

def tuple_key(p):
    a=p['annotation'];return '|'.join(a[k] for k in ('verb','object','affected'))

def make_window(vid,acts,s,e,origin):
    s,e=round(s,3),round(e,3);target,prov=conversion(acts,s,e)
    return dict(window_id=f'{vid}_{round(s*1000)}_{round(e*1000)}',vid=vid,protocol=vid.split('_')[1],split='train',window=[s,e],duration=round(e-s,3),origin=origin,kind='positive' if target else 'annotation_empty',target=target,provenance=prov)

def expand(audit,old,records,n=1800):
    """Greedy marginal coverage per trial, then rare/new event opportunities. No annotation-empty supervision."""
    rng=random.Random(CFG['seed'])
    existing={x['window_id'] for x in old};need(len(existing)==600,'Expected 600 existing windows')
    byvid=C.defaultdict(list)
    for x in old:byvid[x['vid']].append(x['window'])
    covered={v:merged(byvid[v]) for v in records}
    pool={};neg=[];full=sum(audit['annotations'][v]['duration'] for v in records)
    freq=audit['counts']['train']['tuples']
    for v,(acts,bg,d) in records.items():
        raw=candidate_windows(v,acts,bg,d,CFG['seed'])
        # Gap-directed candidates add windows starting at uncovered intervals.
        for l,h in zip([0]+[b for a,b in covered[v]],[a for a,b in covered[v]]+[d]):
            if h-l<=.01:continue
            for length in (24,12,6):
                if d<length:continue
                s=min(max(0,l),d-length)
                while s<h:
                    s=min(s,d-length)
                    raw.append(make_window(v,acts,s,s+length,'gap'))
                    if s+length>=d-.001:break
                    s+=length
        dedup={}
        for w in raw:
            w['split']='train'
            if w['window_id'] in existing:continue
            if not w['target']:
                if len(neg)<250:neg.append(w)
                continue
            # Require at least one conservatively retained TPV event.
            vs=[x for x in VIEWS if x!='FPV' and x in audit['media'][v]]
            if not vs:continue
            if not refine_case(create_case(w,vs[0],audit))['target']:continue
            keys={tuple_key(p) for p in w['provenance']}
            rarity=sum(1/math.sqrt(max(1,freq.get(k,1))) for k in keys)
            dedup[w['window_id']]=(w,min(1.,rarity),rng.random())
        pool[v]=list(dedup.values())
    total=sum(coverage(x) for x in covered.values());chosen=[]
    # Recompute only the selected trial's heap entry, rather than all 11k candidates.
    heap=[];mode='coverage'
    def best(v):
        if not pool[v]:return
        def score(item):
            w,rare,jitter=item;g=marginal(w['window'],covered[v])
            if mode=='coverage':return g+.15*rare+.001*jitter
            # Once sufficient coverage is reached, prioritize rare tuples and longer
            # uncovered regions; favor 6/12s for localized examples.
            return 3*rare+.15*g+.3*(w['duration']<=12)+.001*jitter
        i=max(range(len(pool[v])),key=lambda j:score(pool[v][j]))
        heapq.heappush(heap,(-score(pool[v][i]),v,i))
    for v in sorted(pool):best(v)
    while len(chosen)<n-len(existing):
        need(heap,'Exhausted positive eligible windows')
        _,v,i=heapq.heappop(heap);w,_,_=pool[v].pop(i)
        g=marginal(w['window'],covered[v]);total+=g;covered[v]=merged(covered[v]+[w['window']]);chosen.append(w)
        if mode=='coverage' and total/full>=CFG['coverage_target']:
            mode='diversity';heap=[]
            for v in sorted(pool):best(v)
        else:best(v)
    return chosen,neg,total/full

def camera_expand(old,new,audit):
    rng=random.Random(CFG['seed']+1)
    counts=C.Counter(x['view'] for x in old);out=list(old)
    # Assign least-used eligible TPV, constrained trials first; exact FPV total.
    for w in sorted(new,key=lambda x:(len([v for v in ('T1','T2','T5') if v in audit['media'][x['vid']]]),x['window_id'])):
        vs=[v for v in ('T1','T2','T5') if v in audit['media'][w['vid']]]
        v=min(vs,key=lambda k:(counts[k],rng.random()))
        x=refine_case(create_case(w,v,audit));need(x['target'],'Empty TPV label');out.append(x);counts[v]+=1
    pool=[w for w in new if 'FPV' in audit['media'][w['vid']]]
    rng.shuffle(pool);bytrial=C.Counter(x['vid'] for x in old if x['view']=='FPV')
    for _ in range(600-counts['FPV']):
        need(pool,'Insufficient FPV windows for 75:25 mix')
        j=min(range(len(pool)),key=lambda i:(bytrial[pool[i]['vid']],pool[i]['duration']==24))
        w=pool.pop(j);x=refine_case(create_case(w,'FPV',audit))
        need(x['target'],'Empty FPV label');out.append(x);bytrial[x['vid']]+=1
    return out

def statistics(data,audit):
    per=C.defaultdict(list);perview=C.defaultdict(list);byprotocol=C.defaultdict(set)
    for x in data:
        per[x['vid']].append(x['window']);perview[x['vid'],x['view']].append(x['window']);byprotocol[x['protocol']].add(x['window_id'])
    d=sum(audit['annotations'][v]['duration'] for v in audit['splits']['train'])
    return dict(examples=len(data),unique_windows=len({x['window_id'] for x in data}),camera_clips=len({x.get('source_id',x['id']) for x in data}),trials=len(per),participants=len({v.split('_')[0] for v in per}),tasks=dict(C.Counter(x.get('focus',{}).get('task','integrated') for x in data)),views=dict(C.Counter(x['view'] for x in data)),durations=dict(C.Counter(str(x['duration']) for x in data)),label_status=dict(C.Counter(x['label_status'] for x in data)),temporal_seconds=sum(coverage(v) for v in per.values()),temporal_coverage=sum(coverage(v) for v in per.values())/d,camera_seconds=sum(coverage(v) for v in perview.values()),protocol_coverage={p:sum(coverage(per[v]) for v in audit['splits']['train'] if v.split('_')[1]==p)/sum(audit['annotations'][v]['duration'] for v in audit['splits']['train'] if v.split('_')[1]==p) for p in byprotocol},source_tuple_count=len({tuple_key(p) for x in data for p in x['provenance']}))

def main(a,b,run):
    need(run.resolve() not in (a.resolve(),b.resolve()) and a.resolve() not in run.resolve().parents and b.resolve() not in run.resolve().parents,'Use new run')
    need(not (run/'plan.json').exists(),'Frozen plan already exists')
    old,init=checked_parent(a,b);audit=read(a/'audit.json')
    need(len(audit['splits']['train'])==161 and len(audit['splits']['valid'])==30 and len(audit['splits']['test'])==35,'Unexpected split')
    records={}
    for vid in audit['splits']['train']:
        info=audit['annotations'][vid];p=Path(info['path']);need(sha(p)==info['sha256'],'Annotation changed '+vid)
        views=audit['media'][vid]
        for m in views.values():verify_stat({k:m[k] for k in ('path','size','mtime_ns')})
        d=min(info['duration'],min(m['duration'] for m in views.values()));acts,bg=labels(p,info['duration']);records[vid]=(acts,bg,d)
    print('Selecting coverage-aware windows from 161 recordings...',flush=True)
    new,neg,cov=expand(audit,old,records)
    need(cov>=CFG['minimum_temporal_coverage'],f'Coverage {cov:.1%} below target; inspect candidate inventory before changing plan')
    integrated=camera_expand(old,new,audit)
    need(len(integrated)==2400 and len({x['id'] for x in integrated})==2400 and len({x['window_id'] for x in integrated})==1800,'Integrated counts mismatch')
    need(C.Counter(x['view']=='FPV' for x in integrated)=={True:600,False:1800},'Camera mix mismatch')
    print('Assigning 1200 unique focused questions...',flush=True)
    sys.setrecursionlimit(10000)
    # 75 questions per task per camera: actual camera counts must support matching.
    assigned=allocate(integrated,{v:{t:75 for t in TASKS} for v in VIEWS},CFG['seed'])
    focused=[focused_case(x,assigned[x['id']]) for x in integrated if x['id'] in assigned]
    train=integrated+focused
    need(len(train)==3600 and all(x['target'] and valid_events(x['target'],x['duration']) for x in train),'Unexpected target')
    need({x['vid'] for x in train}==set(audit['splits']['train']),'Training split mismatch')
    valid=rows(b/'valid.jsonl');vf=rows(b/'valid_focus.jsonl')
    need(len(valid)==120 and len(vf)==60 and all(x['vid'] in audit['splits']['valid'] for x in valid+vf),'Validation mismatch')
    for x in valid+vf:
        m=x['media'];verify_stat({k:m[k] for k in ('path','size','mtime_ns')})
    # Retain exact previous evaluation predictions for baseline, no rerunning GPU.
    baselines={}
    for tag,r,integ,focus in [('6A',a,'checkpoint-step-000200-video.jsonl',None),('6BA',b.parent/'A','checkpoint-step-000100-video.jsonl','checkpoint-step-000100-video.jsonl'),('6BC',b,'checkpoint-step-000100-video.jsonl','checkpoint-step-000100-video.jsonl')]:
        for panel,p in [('integrated',r/'eval'/integ),('focused',r/'eval_focus'/focus if focus else b.parent/'A'/'eval_focus'/'parent-base-video.jsonl')]:
            if p.exists():
                rr=rows(p);ref=valid if panel=='integrated' else vf
                need(len(rr)==len(ref) and {x['id'] for x in rr}=={x['id'] for x in ref} and len({x['fingerprint'] for x in rr})==1,'Incomplete baseline '+str(p))
                baselines[f'baseline_{tag}_{panel}.jsonl']=rr
    need('baseline_6BC_integrated.jsonl' in baselines and 'baseline_6BC_focused.jsonl' in baselines,'6BC baseline missing')
    run.mkdir(parents=True,exist_ok=True)
    stats=dict(before=statistics(old,audit),after=statistics(train,audit),integrated=statistics(integrated,audit),unreviewed_negative_candidates=len(neg),negative_policy='No unverified negatives in training; candidate windows exported for future review.',focus_by_view=dict(C.Counter(x['view']+'|'+x['focus']['task'] for x in focused)))
    files={}
    for name,data in {'train.jsonl':train,'valid.jsonl':valid,'valid_focus.jsonl':vf,'new_windows.jsonl':new,'negative_candidates.jsonl':neg,**baselines}.items():
        write_rows(run/name,data);files[name]=sha(run/name)
    write(run/'audit.json',audit);files['audit.json']=sha(run/'audit.json')
    write(run/'selection_summary.json',stats);files['selection_summary.json']=sha(run/'selection_summary.json')
    write(run/'plan.json',dict(schema=CFG['version'],config=CFG,prompt=PROMPT,files=files,initial_adapter=init,code_hash=code_hash(),parent6a_plan_sha=sha(a/'plan.json'),design='3600 presentations; 2400 integrated, 1200 focused; per-example CE; unchanged validation; weak labels, no unreviewed negatives; no control branch'))
    print(json.dumps(stats,indent=2));print('PLAN SHA256:',sha(run/'plan.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--parent6a',type=Path,default=Path(CFG['root'])/'lsv-stage6a-v1');p.add_argument('--parent6bc',type=Path,default=Path(CFG['root'])/'lsv-stage6b-v1/C');p.add_argument('--run',type=Path,default=Path(CFG['run']));a=p.parse_args();main(a.parent6a,a.parent6bc,a.run)
