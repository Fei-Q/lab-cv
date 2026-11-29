#!/usr/bin/env python3
"""Conservative cross-window event aggregation; partial coverage is explicit.
This is postprocessing, not a new inference or a recording-level accuracy metric.
"""
import argparse, collections, json, math
from pathlib import Path
from jsonschema import ValidationError
from data import require, read_rows, index
from evaluate import ROLE, parse, validate_output, b0_project, tiou
from release_dataset import hashes, load_release
from build import sha

EPS=1e-5

def union_intervals(intervals):
    out=[]
    for s,t in sorted(intervals):
        if t<=s:continue
        if out and s<=out[-1][1]+EPS:out[-1][1]=max(t,out[-1][1])
        else:out.append([s,t])
    return out

def gaps(intervals,duration):
    pos=0.;out=[]
    for s,t in intervals:
        if s>pos+EPS:out.append([pos,s])
        pos=max(pos,t)
    if duration is not None and duration>pos+EPS:out.append([pos,duration])
    return out

def signature(x,kind,mode):
    keys=(ROLE[1:] if mode=='b0' else ROLE) if kind=='actions' else ('label',)
    vals=tuple(x.get(k) for k in keys)
    # Unknown is not a wildcard, and cannot establish identity.
    return vals if all(v not in (None,'unknown','') for v in vals) else None

def project(x,e,r):
    w=r['window'];s,t=w['start_s'],w['end_s'];a=x['start_s'];b=x['end_s']
    require(0<=a<b<=w['duration_s']+EPS,'invalid interval')
    return {'example_id':e['example_id'],'record_id':r['record_id'],'family':e['family'],'variant':e['variant'],
            'window':[s,t],'start_s':s+a,'end_s':min(t,s+b),'local_id':x['id'],'original':x}

def compatibility(a,b,kind,mode,threshold):
    if a['example_id']==b['example_id'] or a['record_id']==b['record_id']:return 0.
    k=signature(a['original'],kind,mode)
    if k is None or k!=signature(b['original'],kind,mode):return 0.
    lo=max(a['window'][0],b['window'][0]);hi=min(a['window'][1],b['window'][1])
    if hi<=lo:return 0.
    p={'start_s':max(lo,a['start_s']),'end_s':min(hi,a['end_s'])};q={'start_s':max(lo,b['start_s']),'end_s':min(hi,b['end_s'])}
    if min(p['end_s']-p['start_s'],q['end_s']-q['start_s'])<=EPS:return 0.
    z=tiou(p,q)
    return z if z>=threshold else 0.

def representative(cluster,kind,mode):
    # Prefer fully bounded observations, then longest visible duration, then stable ID.
    # No interval union: two partial observations are not proof of uninterrupted action.
    def rank(a):
        x=a['original'];return (int(x.get('start_truncated',False))+int(x.get('end_truncated',False)), -(a['end_s']-a['start_s']), a['example_id'],a['local_id'])
    rep=min(cluster,key=rank);x=rep['original'];keys=(ROLE[1:] if mode=='b0' else ROLE) if kind=='actions' else ('label',)
    out={k:x[k] for k in keys if k in x}
    out.update(start_s=rep['start_s'],end_s=rep['end_s'],start_truncated=x.get('start_truncated',False),end_truncated=x.get('end_truncated',False),
               representative={'example_id':rep['example_id'],'local_id':rep['local_id']},support_count=len(cluster),sources=cluster)
    # Preserve disagreements instead of promoting observed/inferred status or expected step identity.
    out['evidential_statuses']=sorted({a['original']['evidential_status'] for a in cluster if 'evidential_status' in a['original']})
    out['expected_step_refs']=sorted({a['original']['expected_step_ref'] for a in cluster if 'expected_step_ref' in a['original']})
    return out

def merge(rows,kind,mode,threshold=.5):
    groups=collections.defaultdict(list)
    for x in rows:groups[(x['window'][0],x['window'][1],x['example_id'])].append(x)
    clusters=[];ambiguities=[]
    for key,items in sorted(groups.items()):
        items=sorted(items,key=lambda x:(x['start_s'],x['end_s'],x['local_id']))
        def sim(x,c):return min(compatibility(x,b,kind,mode,threshold) for b in c)
        # Complete-link prevents transitive merges across repeated adjacent events.
        # Ambiguous links are left separate; no arbitrary event-identity assignment.
        edges=[(i,j) for i,x in enumerate(items) for j,c in enumerate(clusters) if sim(x,c)>=threshold]
        pc=collections.Counter(i for i,j in edges);gc=collections.Counter(j for i,j in edges)
        safe=[(i,j) for i,j in edges if pc[i]==gc[j]==1]
        for i,j in edges:
            if pc[i]>1 or gc[j]>1:ambiguities.append({'source':[items[i]['example_id'],items[i]['local_id']], 'possible_match_sources':[[b['example_id'],b['local_id']] for b in clusters[j]]})
        used=set()
        for i,j in safe:clusters[j].append(items[i]);used.add(i)
        clusters.extend([x] for i,x in enumerate(items) if i not in used)
    events=sorted((representative(c,kind,mode) for c in clusters),key=lambda x:(x['start_s'],x['end_s'],x['representative']['example_id'],x['representative']['local_id']))
    for i,x in enumerate(events,1):x['id']=f'{kind}_{i:05d}'
    return {'input_count':len(rows),'output_count':len(events),'merged_count':len(rows)-len(events),'ambiguous_links':ambiguities,'events':events}

def aggregate(root,split,mode,predictions=None,inspection=False,threshold=.5):
    require(split in ('train','valid'),'development splits only');require(mode in ('predictions','b0'),'unknown mode');require(0<threshold<=1,'invalid threshold')
    root=Path(root);es=index(read_rows(root/'examples.jsonl'),'example_id');rs=index(read_rows(root/'evidence_records.jsonl'),'record_id')
    selected={k:e for k,e in es.items() if e['split']==split and e['family'] in ('E','F')};require(selected,'no reconstruction windows')
    if not inspection:load_release(root,split,list(selected))
    ps=index(read_rows(predictions),'example_id') if predictions else {};require(mode=='b0' or predictions is not None,'predictions required');require(set(ps)<={k for k,e in es.items() if e['split']==split},'prediction outside split')
    bins=collections.defaultdict(lambda:collections.defaultdict(lambda:{'rows':[],'planned':[],'successful':[],'failed':[]}));statuses=[]
    for k,e in selected.items():
        r=rs[e['record_id']];require(r['split']==split,'record split mismatch');w=r['window'];require(r['visual']['kind']=='video','expected video');require(0<=w['start_s']<w['end_s'] and abs(w['end_s']-w['start_s']-w['duration_s'])<EPS,'invalid window')
        error=None
        try:
            if mode=='b0':out=b0_project(e,r)
            else:
                out=parse(ps[k]['raw_response']);validate_output(out,e,r)
                # Generation-limit outputs are incomplete even when parseable.
                require(ps[k].get('termination')!='generation_limit','generation limit')
        except (ValueError,KeyError,TypeError,ValidationError) as ex:out=None;error=str(ex).splitlines()[0][:300]
        statuses.append({'example_id':k,'video_id':r['video_id'],'family':e['family'],'variant':e['variant'],'valid':out is not None,'error':error})
        for kind in ('actions','steps'):
            if kind not in e['requested_components']:continue
            name='global_steps' if kind=='steps' and e['variant']=='global' else kind
            b=bins[r['video_id']][name];interval=[w['start_s'],w['end_s']];b['planned'].append(interval)
            available=mode!='b0' or r['evidence']['actionformer' if kind=='actions' else 'mstcn']['status'] in ('available','empty')
            if out is None or not available:b['failed'].append({'example_id':k,'window':interval,'reason':error or 'specialist unavailable'});continue
            b['successful'].append(interval);b['rows'].extend(project(x,e,r) for x in out.get(kind,[]))
    # A whole-recording global window is not proof of exact media duration. Use only explicitly available metadata.
    manifest=json.loads((root/'source_manifest.json').read_text());recordings=[]
    for vid,streams in sorted(bins.items()):
        meta=manifest['recordings'].get(vid,{});dur=meta.get('duration_s');dur=dur if isinstance(dur,(int,float)) and math.isfinite(dur) and dur>0 else None
        result={'video_id':vid,'duration_s':dur,'duration_basis':meta.get('duration_basis') if dur is not None else None,'streams':{}}
        for name,b in sorted(streams.items()):
            p=union_intervals(b['planned']);s=union_intervals(b['successful']);m=merge(b['rows'],'actions' if name=='actions' else 'steps',mode,threshold)
            m.update(planned_intervals=p,successful_intervals=s,uncovered_intervals=gaps(s,dur),known_coverage_seconds=sum(t-u for u,t in s),tail_coverage_unknown=dur is None,full_recording_coverage=bool(dur is not None and len(s)==1 and s[0][0]<=EPS and s[0][1]>=dur-EPS),failed_windows=b['failed'])
            result['streams'][name]=m
        # Overlap links are descriptive geometry, not functional step attribution.
        actions=result['streams'].get('actions',{}).get('events',[])
        for st in result['streams'].get('steps',{}).get('events',[]):
            st['temporal_action_links']=[{'action_ref':a['id'],'overlap_fraction':max(0,min(a['end_s'],st['end_s'])-max(a['start_s'],st['start_s']))/(a['end_s']-a['start_s'])} for a in actions if min(a['end_s'],st['end_s'])>max(a['start_s'],st['start_s'])]
        recordings.append(result)
    return {'schema_version':'labcv.recording_aggregation.v1','dataset_hashes':hashes(root),'predictions_sha256':sha(predictions) if predictions else None,'scope':'inspection' if inspection else 'released','split':split,'mode':mode,'threshold':threshold,'window_status':statuses,'recordings':recordings,'caution':'Partial observation logs, not verified execution histories. Global F steps separate. No coverage inferred beyond successful windows; unknown duration prevents full-coverage claim. No GT or protocol used for merging.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--split',choices=['train','valid'],default='valid');p.add_argument('--mode',choices=['predictions','b0'],default='predictions');p.add_argument('--predictions',type=Path);p.add_argument('--inspection',action='store_true');p.add_argument('--threshold',type=float,default=.5);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=aggregate(a.dataset,a.split,a.mode,a.predictions,a.inspection,a.threshold);a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(f"{len(r['recordings'])} recording logs; {len(r['window_status'])} windows")
