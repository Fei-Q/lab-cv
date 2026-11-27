"""Reproduce annotation-guided candidate mining from the earlier 2026-11-26 selection
using original FineBio annotations. This is a VERIFICATION reconstruction, not a
replacement for the originally approved clip manifest. Source durations use the
latest annotated event endpoint plus a 3-s safety margin, because the original
MP4 metadata are not available in this runtime. Require exact cross-check against
original source manifest before GCP inference.
"""
import csv, json, glob, random, collections
from pathlib import Path
ROOT=Path('/mnt/data');OUT=ROOT/'labcv_pilot_v2';SEED=20261126
rng=random.Random(SEED)
UNAVAILABLE={'P05_03_01','P05_04_01','P09_04_01','P15_04_01','P32_05_01','P32_06_01','P32_07_01'}
SELECT={
'P05':'VC_003 VC_008 VC_013 VC_020 VC_024 VC_030 VC_036 VC_045 VC_006 VC_017 VC_040'.split(),
'P09':'VC_048 VC_049 VC_053 VC_054 VC_057 VC_059 VC_060 VC_066 VC_067'.split(),
'P15':'VC_070 VC_072 VC_075 VC_078 VC_083 VC_084 VC_088 VC_090 VC_086'.split(),
'P24':'VC_097 VC_094 VC_100 VC_101 VC_109 VC_108 VC_112 VC_119'.split(),
'P32':'VC_124 VC_125 VC_127 VC_129 VC_132 VC_136 VC_138 VC_139'.split(),
}
DEMOS=['TR_010','TR_003','TR_011','TR_027']

def load(p):
    o=[];s=[];max_t=0
    for ix,x in enumerate(csv.DictReader(open(p,encoding='utf-8-sig'))):
        a,b=float(x['start_sec']),float(x['end_sec']);max_t=max(max_t,b)
        if x['verb'].strip():o.append(dict(start=a,end=b,hand=x['hand_side'] or None,verb=x['verb'],manipulated=x['manipulated_object'] or None,affected=x['affected_object'] or None,source_row=ix+2))
        elif x['task'].strip():s.append(dict(start=a,end=b,label=x['task'],source_row=ix+2))
    return sorted(o,key=lambda x:x['start']),sorted(s,key=lambda x:x['start']),max_t

def intersects(e,a,b):return min(e['end'],b)-max(e['start'],a)
def makecase(video,ops,steps,a,kind,focus=None):
    b=a+3
    ev=[]
    for x in ops:
        ov=intersects(x,a,b)
        if ov>.04:
            e={**x,'start_rel':round(max(x['start'],a)-a,4),'end_rel':round(min(x['end'],b)-a,4),'overlap_s':round(ov,4),'partial':x['start']<a or x['end']>b,'visible_fraction':round(ov/(x['end']-x['start']),3)}
            ev.append(e)
    st=[dict(label=x['label'],start=x['start'],end=x['end'],partial=x['start']<a or x['end']>b) for x in steps if intersects(x,a,b)>.04]
    complete=[x for x in ev if x['start']>=a and x['end']<=b]
    classes=sorted(set(x['verb'] for x in ev))
    objs=sorted(set(y for x in ev for y in (x['manipulated'],x['affected']) if y))
    double=any(x['hand']!=y['hand'] and x['hand'] and y['hand'] and intersects(x,y['start'],y['end'])>=.15 for i,x in enumerate(ev) for y in ev[i+1:])
    return dict(case_id=None,source_split='valid' if video.stem.startswith(('P05','P09','P15','P24','P32')) else 'train',video_id=video.stem,video_file=video.name,participant=video.stem.split('_')[0],protocol=video.stem.split('_')[1],start_s=round(a,3),end_s=round(b,3),kind=kind,focus=focus,events=ev,steps=st,verbs=classes,objects=objs,n_events=len(ev),n_complete=len(complete),n_partials=len(ev)-len(complete),concurrent=double,short_events=sum(e['end']-e['start']<.25 for e in ev),frame_input=dict(fps=8,height_px=448,expected_frames=24),visual_status='unreviewed',annot_status='original_finebio_not_adjudicated')
def mining(video,ops,steps,D,extra=False):
    prop=[]
    for x in ops:
        dur=x['end']-x['start']
        if dur>.04 and dur<2.6:
            mid=(x['start']+x['end'])/2
            a=max(0,min(D-3,mid-1.5))
            c=makecase(video,ops,steps,a,'annotated',x['verb'])
            if c['n_events']>9 or c['n_complete']==0:continue
            score=.6+(2 if x['verb'] in ('shake','eject') else 0)
            score+=(1 if 2<=c['n_events']<=4 else .25)
            score+=(.7 if c['concurrent'] else 0)
            score+=(.35 if c['short_events'] else 0)
            score+=(.3 if len(c['objects'])>=2 else 0)
            score+=.1*(len(c['verbs'])>=2)
            score-=.5*c['n_partials'];score+=rng.uniform(-.25,.25)
            prop.append((score,c))
    target=8 if extra else 5
    result=[];rep=collections.Counter()
    while prop and len(result)<target:
        best=None
        for ix,(v,c) in enumerate(prop):
            if any(abs(c['start_s']-z['start_s'])<5.5 for z in result):continue
            score=v+(1.5 if rep[c['focus']]==0 else 0)+(.4 if c['focus'] in ('shake','eject') else 0)
            if best is None or score>best[0]:best=(score,ix)
        if best is None:break
        _,ix=best;item=prop.pop(ix)[1];result.append(item);rep[item['focus']]+=1
    merged=[]
    for e in ops:
        if not merged or e['start']>merged[-1][1]:merged.append([e['start'],e['end']])
        else:merged[-1][1]=max(merged[-1][1],e['end'])
    gaps=[]
    for (_,x),(y,_) in zip(merged,merged[1:]):
        if y-x>=3.05:
            a=(x+y-3)/2
            c=makecase(video,ops,steps,a,'annotation_negative_unverified')
            if c['n_events']==0:gaps.append((y-x,c))
    if gaps:result.append(max(gaps,key=lambda k:k[0])[1])
    return result

def run(paths,prefix,extra):
    result=[]
    for p in sorted(paths):
        ops,steps,end=load(p)
        # Deliberate provisional duration substitution. Original used ffprobe duration.
        for c in mining(p.with_suffix('.mp4'),ops,steps,end+3,extra(p.stem)):
            c['case_id']=f'{prefix}_{len(result)+1:03d}';result.append(c)
    return result
paths=[p for p in ROOT.glob('P??_??_??.txt') if p.stem.startswith(('P05','P09','P15','P24','P32')) and p.stem not in UNAVAILABLE]
cases=run(paths,'VC',lambda s:s.startswith('P32'))
train=run([ROOT/(x+'.txt') for x in ('P01_01_02','P02_04_01','P07_05_01','P31_02_01')],'TR',lambda s:True)
byid={c['case_id']:c for c in cases};td={c['case_id']:c for c in train}
selected=[byid[x] for group in SELECT.values() for x in group if x in byid]
demos=[td[x] for x in DEMOS if x in td]
OUT.joinpath('private_reference/reconstructed_candidate_pool.json').write_text(json.dumps(cases,indent=2)+'\n')
OUT.joinpath('private_reference/reconstructed_train_pool.json').write_text(json.dumps(train,indent=2)+'\n')
OUT.joinpath('private_reference/reconstructed_shortlist_45.json').write_text(json.dumps(selected,indent=2)+'\n')
OUT.joinpath('private_reference/reconstructed_demos.json').write_text(json.dumps(demos,indent=2)+'\n')
ct=collections.Counter(e['verb'] for c in selected for e in c['events'])
summary=dict(candidates=len(cases),training_candidates=len(train),selected=len(selected),demonstrations=len(demos),positives=sum(c['n_events']>0 for c in selected),negatives=sum(c['n_events']==0 for c in selected),reference_mentions=sum(c['n_events'] for c in selected),partial_mentions=sum(c['n_partials'] for c in selected),partial_cases=sum(c['n_partials']>0 for c in selected),recordings=len({c['video_id'] for c in selected}),participants=dict(collections.Counter(c['participant'] for c in selected)),verbs=dict(ct),demo_timings=[(c['case_id'],c['video_id'],c['start_s']) for c in demos])
print(json.dumps(summary,indent=2))
for cid in ('VC_006','VC_017','VC_040','VC_086','TR_010','TR_003','TR_011','TR_027'):
  o=byid.get(cid) or td.get(cid);print(cid,'t=',o['start_s'] if o else None,'video=',o['video_id'] if o else None)
OUT.joinpath('private_reference/reconstruction_verification_summary.json').write_text(json.dumps(summary,indent=2)+'\n')