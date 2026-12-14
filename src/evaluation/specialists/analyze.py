#!/usr/bin/env python3
"""CPU-only held-out specialist annotation agreement; no B0 reconstruction or model inference."""
import argparse, collections as C, csv, hashlib, json, math, tarfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

EXPECTED='50424cfcd84b45e1b8a87954550017235ec67b92627a52e000dba460604c2b88'
T=(.3,.4,.5,.6,.7)
ROLES=('verb','manipulated_object','affected_object')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    if not rows: Path(p).write_text(''); return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def div(a,b): return a/b if b else None
def prf(m,p,r): return dict(matches=int(m),predictions=int(p),references=int(r),precision=div(m,p),recall=div(m,r),f1=div(2*m,p+r))
def ov(a,b): return max(0.,min(a['e'],b['e'])-max(a['s'],b['s']))
def iou(a,b):
    x=ov(a,b);return x/(a['e']-a['s']+b['e']-b['s']-x) if x else 0.
def clip(rows,s,e): return [dict(x,s=max(s,x['s']),e=min(e,x['e'])) for x in rows if min(e,x['e'])>max(s,x['s'])]
def label(x,keys): return tuple(x[k] for k in keys)
def match(p,r,keys,threshold=.5):
    # Maximum-cardinality one-to-one matching, then maximize summed IoU.
    pg=C.defaultdict(list);rg=C.defaultdict(list)
    for i,x in enumerate(p):pg[label(x,keys)].append(i)
    for j,x in enumerate(r):rg[label(x,keys)].append(j)
    pairs=[]
    for k,ii in pg.items():
        jj=rg.get(k,[]);n,m=len(ii),len(jj)
        if not m:continue
        bonus=min(n,m)+1
        # Vectorized rectangular assignment; zero-weight nonmatches, cardinality dominates IoU.
        ps=np.array([p[i]['s'] for i in ii])[:,None];pe=np.array([p[i]['e'] for i in ii])[:,None]
        rs=np.array([r[j]['s'] for j in jj])[None,:];re=np.array([r[j]['e'] for j in jj])[None,:]
        inter=np.maximum(0,np.minimum(pe,re)-np.maximum(ps,rs));ious=inter/(pe-ps+re-rs-inter)
        z=np.where(ious>=threshold,bonus+ious,0)
        a,b=linear_sum_assignment(z,maximize=True)
        pairs.extend((ii[u],jj[v]) for u,v in zip(a,b) if z[u,v]>0)
    return pairs

def unique(root,name):
    a=list(root.rglob(name));require(len(a)==1,f'Expected one {name} under {root}, found {len(a)}');return a[0]
def interval(s,e,d):
    s,e=float(s),float(e);require(math.isfinite(s) and math.isfinite(e) and e>s,'Invalid interval')
    s,e=max(0,s),min(d,e);return (s,e) if e>s else None

def read_gt(path,d,vocab):
    st,ac,bg=[],[],[]
    with open(path,newline='') as f:
        for i,r in enumerate(csv.DictReader(f),2):
            t=interval(r['start_sec'],r['end_sec'],d)
            if not t:continue
            x=dict(id=f'R{i}',s=t[0],e=t[1])
            if r['verb']:
                v,m,a=r['verb'],r['manipulated_object'],r['affected_object'] or 'none'
                require(v in vocab['verb'] and m in vocab['coco_category'] and (a=='none' or a in vocab['coco_category']),f'Unknown atomic annotation: {path}:{i}')
                ac.append(dict(x,verb=v,manipulated_object=m,affected_object=a,hand_side=r.get('hand_side')))
            else:
                require(r['task'] in vocab['step'],f'Unknown step: {path}:{i}')
                (bg if r['task']=='background' else st).append(dict(x,label=r['task']))
    return st,ac,bg

def archive_rows(path,ids):
    """Stream only native temporal JSON members; never extract an arbitrary tar path."""
    ms={};af={};members=[]
    with tarfile.open(path,'r|*') as tar:
        for m in tar:
            parts=Path(m.name).parts
            if not m.isfile() or len(parts)<3 or parts[-2] not in ids:continue
            target=ms if parts[-3:] == ('mstcn',parts[-2],'segments_steps_only.json') else af if parts[-3:]==('actionformer',parts[-2],'candidates_all.json') else None
            if target is None:continue
            v=parts[-2];require(v not in target,f'Duplicate member {m.name}');b=tar.extractfile(m).read();target[v]=json.loads(b);members.append(dict(video_id=v,member=m.name,sha256=hashlib.sha256(b).hexdigest()))
    require(set(ms)==set(af)==ids,f'Incomplete temporal cache: MS missing {sorted(ids-set(ms))}, AF missing {sorted(ids-set(af))}')
    return ms,af,members

def normalize(ms,af,v,d,vocab,comp):
    require(ms['video_id']==v,'MS recording mismatch');p=[];a=[];excluded=C.Counter()
    for r in ms['segments']:
        require(r['label'] in vocab['step'],f'Unknown MS step {r["label"]}')
        t=interval(r['start_s'],r['end_s'],d)
        if t:p.append(dict(id=str(r['id']),s=t[0],e=t[1],label=r['label']))
        else:excluded['ms_outside']+=1
    for r in af:
        if r['prediction_head']!='atomic_operation':excluded['other_af_heads']+=1;continue
        if not r['temporal_interval_valid'] or r['end_s']<=r['start_s']:excluded['af_invalid_interval']+=1;continue
        t=interval(r['start_s'],r['end_s'],d)
        if not t:excluded['af_outside']+=1;continue
        c=comp[r['label_native']];require(c['id']==r['native_class_id'],'AF crosswalk mismatch');s=float(r['score_native']);require(math.isfinite(s),'Non-finite AF score')
        a.append(dict(id=str(r['candidate_id']),s=t[0],e=t[1],score=s,**{k:c[k] for k in ROLES}))
    return p,a,dict(excluded)

def ap_summary(groups):
    """Continuous interpolated PR AP, confidence-greedy same-class/video matching. Not official FineBio evaluator."""
    refs=C.defaultdict(lambda:C.defaultdict(list));pred=C.defaultdict(list)
    for g in groups:
        for x in g['ar']:refs[label(x,ROLES)][g['id']].append(x)
        for x in g['ap']:pred[label(x,ROLES)].append((g['id'],x))
    per=[];agg={}
    for t in T:
        vals=[]
        for k in sorted(set(refs)|set(pred)):
            rr=refs[k];n=sum(map(len,rr.values()));pp=sorted(pred[k],key=lambda q:(-q[1]['score'],q[0],q[1]['id']));used=C.defaultdict(set);tp=[]
            for vid,x in pp:
                choices=[(iou(x,y),j) for j,y in enumerate(rr.get(vid,[])) if j not in used[vid]]
                z,j=max(choices,default=(0,-1));hit=z>=t;tp.append(int(hit))
                if hit:used[vid].add(j)
            ap=None
            if n:
                ct=np.cumsum(tp,dtype=float);rec=ct/n;prec=ct/np.arange(1,len(tp)+1);r=np.r_[0,rec,1];p=np.r_[0,prec,0];p=np.maximum.accumulate(p[::-1])[::-1];ap=float(np.sum(np.diff(r)*p[1:]));vals.append(ap)
            per.append(dict(threshold=t,verb=k[0],manipulated_object=k[1],affected_object=k[2],references=n,predictions=len(pp),ap=ap))
        agg[str(t)]=dict(mAP=float(np.mean(vals)) if vals else None,classes_with_references=len(vals),prediction_only_classes=sum(k not in refs or not any(refs[k].values()) for k in pred))
    vals=[x['mAP'] for x in agg.values() if x['mAP'] is not None];return dict(by_tiou=agg,mean_mAP=float(np.mean(vals)) if vals else None),per

def sequence_edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]
def duration_agreement(g):
    # Continuous-time accuracy on explicitly annotated, unambiguous intervals only.
    rr=g['sr']+g['bg'];pp=g['sp_all'];s,e=g['window'];bounds=sorted({s,e,*[v for x in rr+pp for v in (x['s'],x['e'])]});z=C.Counter()
    for a,b in zip(bounds,bounds[1:]):
        mid=(a+b)/2;rt={x['label'] for x in rr if x['s']<=mid<x['e']};pt={x['label'] for x in pp if x['s']<=mid<x['e']};dt=b-a
        if len(rt)!=1:z['unannotated_s' if not rt else 'ambiguous_reference_s']+=dt;continue
        z['assessed_s']+=dt
        if len(pt)!=1:z['missing_prediction_s' if not pt else 'ambiguous_prediction_s']+=dt
        if rt==pt:z['correct_s']+=dt
    return z

def complement(g,spairs,apairs,scope):
    # Reference-only event association: assign each GT atom to unique step with maximum positive overlap.
    # No use of predicted step boundaries; ties and no-overlap atoms are reported, not assigned.
    sm={j for i,j in spairs};am={j for i,j in apairs};attached=C.defaultdict(list);unassigned=C.Counter()
    for j,a in enumerate(g['ar']):
        vals=sorted(((ov(a,r),i) for i,r in enumerate(g['sr']) if ov(a,r)>0),reverse=True)
        if not vals:unassigned['no_step_overlap']+=1;continue
        if len(vals)>1 and abs(vals[0][0]-vals[1][0])<1e-8:unassigned['tie']+=1;continue
        attached[vals[0][1]].append(j)
    rows=[]
    for i,r in enumerate(g['sr']):
        idx=attached[i];hits=sum(j in am for j in idx);rows.append(dict(scope=scope,case_id=g['id'],video_id=g['video_id'],reference_id=r['id'],label=r['label'],start_s=r['s'],end_s=r['e'],ms_matched=i in sm,atomic_references=len(idx),atomic_matched=hits,atomic_recall=div(hits,len(idx))))
    return rows,unassigned

def analyze(groups,scope,out):
    step={};atomic={};case_rows=[];comp=[];unassigned=C.Counter();align=[];duration=C.Counter();edits=den=0
    for g in groups:
        p,r=g['sp'],g['sr'];a,b=g['ap'],g['ar'];a02=[x for x in a if x['score']>=.2] if scope!='visible_windows' else a
        for t in (.1,.25,.3,.5,.7,.75):
            m=match(p,r,('label',),t);z=step.setdefault(str(t),[0,0,0]);z[0]+=len(m);z[1]+=len(p);z[2]+=len(r)
        for keys in (ROLES,('verb',),('manipulated_object',),('affected_object',)):
            k='+'.join(keys)
            # 'none' is a valid affected role, report including it; also provide affected non-none separately.
            for tag,pp,rr in [('all',a02,b)]+([('non_none',[x for x in a02 if x['affected_object']!='none'],[x for x in b if x['affected_object']!='none'])] if keys==('affected_object',) else []):
                for t in (.3,.5,.7):
                    z=atomic.setdefault(k+'|'+tag+'|'+str(t),[0,0,0]);z[0]+=len(match(pp,rr,keys,t));z[1]+=len(pp);z[2]+=len(rr)
        sp=match(p,r,('label',));ap=match(a02,b,ROLES);rows,ua=complement(g,sp,ap,scope);comp.extend(rows);unassigned.update(ua)
        for task,pp,rr,pairs in [('step',p,r,sp),('atomic_fused',a02,b,ap)]:
            pm={i:j for i,j in pairs};rm={j:i for i,j in pairs}
            for i,x in enumerate(pp):
                y=rr[pm[i]] if i in pm else None
                align.append(dict(scope=scope,case_id=g['id'],video_id=g['video_id'],task=task,status='matched' if y else 'unmatched_prediction',prediction_id=x['id'],reference_id=y['id'] if y else '',prediction_label='|'.join(label(x,('label',) if task=='step' else ROLES)),reference_label='|'.join(label(y,('label',) if task=='step' else ROLES)) if y else '',pred_start=x['s'],pred_end=x['e'],ref_start=y['s'] if y else None,ref_end=y['e'] if y else None,tiou=iou(x,y) if y else None,score=x.get('score')))
            for j,y in enumerate(rr):
                if j not in rm:align.append(dict(scope=scope,case_id=g['id'],video_id=g['video_id'],task=task,status='unmatched_reference',reference_id=y['id'],reference_label='|'.join(label(y,('label',) if task=='step' else ROLES)),ref_start=y['s'],ref_end=y['e']))
        if scope!='visible_windows':duration.update(duration_agreement(g))
        s1=[x['label'] for x in sorted(p,key=lambda x:(x['s'],x['e'],x['id']))];s2=[x['label'] for x in sorted(r,key=lambda x:(x['s'],x['e'],x['id']))];edits+=sequence_edit(s1,s2);den+=max(len(s1),len(s2))
        case_rows.append(dict(scope=scope,case_id=g['id'],video_id=g['video_id'],step_matches=len(sp),step_pred=len(p),step_ref=len(r),atomic_matches=len(ap),atomic_pred=len(a02),atomic_ref=len(b)))
    cells={}
    for ms in (True,False):
        q=[x for x in comp if x['ms_matched']==ms];eligible=[x for x in q if x['atomic_references']>0];n=sum(x['atomic_references'] for x in eligible);m=sum(x['atomic_matched'] for x in eligible)
        cells['ms_matched' if ms else 'ms_missed']=dict(steps=len(q),steps_with_atomic_annotations=len(eligible),steps_with_any_matched_atomic=sum(x['atomic_matched']>0 for x in eligible),steps_with_all_matched_atomic=sum(x['atomic_matched']==x['atomic_references'] for x in eligible),atomic_matches=m,atomic_references=n,atomic_recall=div(m,n),any_atomic_coverage=div(sum(x['atomic_matched']>0 for x in eligible),len(eligible)))
    d=dict(duration);d['annotated_time_accuracy']=div(d.get('correct_s',0),d.get('assessed_s',0))
    z=dict(scope=scope,recordings=len({g['video_id'] for g in groups}),cases=len(groups),step_occurrence_f1={k:prf(*v) for k,v in step.items()},step_sequence_edit_similarity=1-edits/den if den else None,step_annotated_time_agreement=d if scope!='visible_windows' else None,atomic_fixed_operating_point={k:prf(*v) for k,v in atomic.items()},complementarity=cells,unassigned_reference_atoms=dict(unassigned))
    if scope=='full_recordings':z['atomic_confidence_ranked_ap'],per=ap_summary(groups);table(out/'atomic_ap_by_class.csv',per)
    table(out/f'{scope}_cases.csv',case_rows);table(out/f'{scope}_alignments.csv',align);table(out/f'{scope}_complementarity.csv',comp)
    return z

def group(vid,case,window,base,visible=None):
    s,e=window;sr,ar,bg,sp,ap=base
    pp=clip(sp,s,e);aa=clip(ap,s,e)
    if visible is not None:
        pp=[dict(id=str(x['id']),s=float(x['start_s']),e=float(x['end_s']),label=x['label']) for x in visible['local']['step_candidates']];pp=clip(pp,s,e)
        aa=[dict(id=str(x['id']),s=float(x['start_s']),e=float(x['end_s']),score=float(x['score_native']),**{k:x[k] for k in ROLES}) for x in visible['local']['atomic_candidates']];aa=clip(aa,s,e)
    return dict(id=case,video_id=vid,window=window,sr=clip(sr,s,e),ar=clip(ar,s,e),bg=clip(bg,s,e),sp=[x for x in pp if x['label']!='background'],sp_all=pp,ap=aa)

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--train-split',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--specialists',type=Path,required=True);p.add_argument('--test-run',type=Path,required=True,help='frozen test directory containing inputs, evaluator references, manifest');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists(),'Output exists: choose new directory');require(not a.out.resolve().is_relative_to(a.test_run.resolve()),'Keep analysis separate from frozen test directory')
    db=load(a.metadata)['database'];tr={v for v,r in db.items() if r['subset']=='training'};va={v for v,r in db.items() if r['subset']=='validation'};te={v for v,r in db.items() if r['subset'] in ('test','testing')};require((len(tr),len(va),len(te))==(161,30,35),'Split sizes');require(set(a.train_split.read_text().split())==tr,'Training split mismatch');require(not {v.split('_')[0] for v in te}&{v.split('_')[0] for v in tr|va},'Participant leakage')
    mf=load(a.test_run/'frozen_manifest.json');require(mf['metadata_sha256']==sha(a.metadata),'Metadata hash mismatch');require(sha(a.specialists)==EXPECTED==mf['specialists_sha256'],'Specialist archive hash mismatch');
    for n in ('inputs.json','references_evaluator_only.json','inventory.json','coverage.json'):require(sha(a.test_run/n)==mf['files'][n],f'Frozen file mismatch: {n}')
    inv=load(a.test_run/'inventory.json');require(set(inv)==te,'Test inventory differs');require(sha(a.vocab)==mf['source_hashes']['reference/finebio_vocabulary_v1.json'],'Frozen vocabulary hash mismatch');v=load(a.vocab);vocab=v['namespaces'];comp={x['label']:x for x in v['crosswalk']['fused_components_by_id']};ms,af,members=archive_rows(a.specialists,te)
    base={};full=[];exclusions={};annhash={}
    for vid in sorted(te):
        d=int(db[vid]['frame'])/(30000/1001);require(abs(d-float(db[vid]['duration']))<=.15,'Metadata duration mismatch');ann=unique(a.annotations,vid+'.txt');annhash[vid]=sha(ann);require(annhash[vid]==inv[vid]['annotation_sha256'],f'Annotation hash mismatch: {vid}');st,ac,bg=read_gt(ann,d,vocab);sp,ap,ex=normalize(ms[vid],af[vid],vid,d,vocab,comp);base[vid]=(st,ac,bg,sp,ap);exclusions[vid]=ex;full.append(group(vid,vid,(0,d),base[vid]))
    rr={x['id']:x for x in load(a.test_run/'references_evaluator_only.json')};xs=load(a.test_run/'inputs.json');require(len(xs)==len(rr)==len({x['id'] for x in xs}) and {x['id'] for x in xs}==set(rr),'Frozen ID mismatch');natural=[x for x in xs if rr[x['id']]['provenance']['condition']=='original'];require(len(natural)==105 and C.Counter(x['video_id'] for x in natural)==C.Counter({v:3 for v in te}),'Natural coverage mismatch');raw=[];visible=[]
    for x in natural:
        vid=x['video_id'];window=x['input']['interval'];require(x['input']==rr[x['id']]['input'],'Input mismatch');raw.append(group(vid,x['id'],window,base[vid]));visible.append(group(vid,x['id'],window,base[vid],x['input']))
        # Verify procedural clipping agrees with frozen VLM references (ID naming differs).
        ref=rr[x['id']]['target']['steps'];g=raw[-1];require(len(ref)==len(g['sr']) and all(y['step']==z['label'] and max(abs(y['time'][0]-z['s']),abs(y['time'][1]-z['e']))<.002 for y,z in zip(sorted(ref,key=lambda y:(y['time'][0],y['time'][1],y['step'])),sorted(g['sr'],key=lambda z:(z['s'],z['e'],z['label'])))),f'GT projection mismatch {x["id"]}')
    a.out.mkdir(parents=True);result={}
    for scope,gg in [('full_recordings',full),('raw_windows',raw),('visible_windows',visible)]:
        print('Analyzing',scope,len(gg),flush=True);result[scope]=analyze(gg,scope,a.out)
    dump(a.out/'metrics.json',result);dump(a.out/'provenance.json',dict(script_sha256=sha(__file__),frozen_manifest_sha256=sha(a.test_run/'frozen_manifest.json'),metadata_sha256=sha(a.metadata),train_split_sha256=sha(a.train_split),vocabulary_sha256=sha(a.vocab),archive_sha256=sha(a.specialists),annotation_sha256=annhash,archive_members=members,excluded_raw_records=exclusions,policy='Raw AF fused head; AP all archived valid scores; fixed point >=0.2; visible exact frozen local candidates. No B0. Natural only for matched windows.'))
    print('Completed:',a.out)
if __name__=='__main__':main()
