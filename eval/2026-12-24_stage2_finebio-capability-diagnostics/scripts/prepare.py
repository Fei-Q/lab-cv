#!/usr/bin/env python3
"""CPU-only FineBio Stage 2 panel creation and clip preparation. No model execution."""
import argparse, collections as C, csv, hashlib, itertools, json, math, random, re, shutil, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/disks/labcv')
V=json.loads((HERE/'reference/finebio_vocabulary_v1.json').read_text())['namespaces']
SOP=json.loads((HERE/'reference/protocols.json').read_text())
SEED=42
FIELDS=('verb','manipulated_object','affected_object','hand_side')
Q={'verb':'Which action is being performed at the midpoint of the clip?',
   'manipulated_object':'Which object is directly manipulated in the action at the midpoint of the clip?',
   'affected_object':'Which other object is affected by the action at the midpoint of the clip?',
   'hand_side':'Which of the operator’s hands performs the action at the midpoint (anatomical left or right, not screen position)?',
   'object':'Which object is enclosed by the marked rectangle?',
   'step':'Which laboratory procedural step best matches the activity at the midpoint of the clip?'}
NS={'verb':list(V['verb']),'manipulated_object':list(V['coco_category']),'affected_object':list(V['coco_category']),'hand_side':['left','right'],'object':list(V['coco_category'])}
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def rng(s):return random.Random(int(hashlib.sha256(f'{SEED}/{s}'.encode()).hexdigest()[:16],16))
def unique(root,name):
    hits=list(root.rglob(name))
    need(len(hits)==1,f'Expected one {name} under {root}, found {len(hits)}')
    return hits[0].resolve()
def human(s):return s.replace('_',' ')
def desc(a):return f"{human(a['verb'])} {human(a['manipulated_object'])}"+(f" (affected object: {human(a['affected_object'])})" if a['affected_object']!='none' else '')
def overlaps(a,s,e):return a['s']<e and a['e']>s
def active(a,t):return a['s']<=t<a['e']
def probe(path):
    x=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_frames,duration:format=duration','-of','json',str(path)]))
    need(len(x['streams'])==1,f'No first video stream {path}')
    s=x['streams'][0];n=int(s['nb_frames']) if s.get('nb_frames','N/A').isdigit() else None
    return {'duration':float(s.get('duration') or x.get('format',{}).get('duration') or 0),'frames':n,'width':s['width'],'height':s['height'],'fps':s['avg_frame_rate']}
def anno(path,d):
    acts=[];steps=[]
    with open(path,newline='') as f:
        rr=csv.DictReader(f)
        need({'start_sec','end_sec','verb','manipulated_object','affected_object','task'}<=set(rr.fieldnames or []),f'Unexpected annotation schema {path}: {rr.fieldnames}')
        for i,r in enumerate(rr,2):
            s,e=float(r['start_sec']),float(r['end_sec'])
            need(math.isfinite(s) and math.isfinite(e) and e>s,f'Invalid annotation {path}:{i}')
            s,e=max(s,0),min(e,d)
            if e<=s:continue
            a=dict(s=s,e=e,line=i)
            if r['verb']:
                v,m,af,h=r['verb'],r['manipulated_object'],r['affected_object'] or 'none',r.get('hand_side','')
                need(v in V['verb'] and m in V['coco_category'] and af in set(V['coco_category'])|{'none'},f'Unknown atomic label {path}:{i}')
                acts.append(dict(a,verb=v,manipulated_object=m,affected_object=af,hand_side=h))
            elif r['task']:
                need(r['task'] in V['step'],f'Unknown step {path}:{i}')
                steps.append(dict(a,label=r['task']))
            else:raise ValueError(f'Unknown annotation row {path}:{i}')
    return sorted(acts,key=lambda a:(a['s'],a['e'],a['line'])),sorted(steps,key=lambda a:(a['s'],a['e'],a['line']))
def inventory(a, check_media=True):
    db=read(a.metadata)['database'];tr={v for v,r in db.items() if r['subset']=='training'};va={v for v,r in db.items() if r['subset']=='validation'};te={v for v,r in db.items() if r['subset'] in ('test','testing')}
    need((len(tr),len(va),len(te))==(161,30,35),'Expected official 161/30/35 recordings')
    need(set(a.train_split.read_text().split())==tr,'Official train split mismatch')
    people=lambda vs:{v.split('_')[0] for v in vs}
    need(not (people(tr)&people(va) or people(va)&people(te) or people(tr)&people(te)),'Participant leakage')
    records={};errors=[]
    for v in sorted(va):
        try:
            p=unique(a.videos,v+'.mp4');ann=unique(a.annotations,v+'.txt')
            d=int(db[v]['frame'])*1001/30000
            need(abs(d-float(db[v]['duration']))<=.15,f'Metadata duration mismatch {v}')
            if check_media:
                pr=probe(p)
                need(abs(pr['duration']-d)<=.20 and (pr['frames'] is None or pr['frames']==int(db[v]['frame'])),f'Video/metadata mismatch {v}: {pr}')
                # All official source video timestamps use the original 30000/1001 timebase.
                need(abs(float(__import__('fractions').Fraction(pr['fps']))-30000/1001)<.02,f'Unexpected native FPS {v}: {pr}')
            ac,st=anno(ann,d)
            proto='protocol_'+v.split('_')[1];need(proto in SOP,f'Unknown protocol {v}')
            records[v]=dict(video=str(p),annotation=str(ann),annotation_sha256=sha(ann),duration=d,protocol=proto,acts=ac,steps=st)
        except (ValueError,FileNotFoundError,subprocess.CalledProcessError) as e:errors.append(f'{v}: {e}')
    need(not errors,'Source inventory incomplete; repair paths, do not silently omit recordings:\n'+'\n'.join(errors))
    return records

def event_candidates(r):
    out=[]
    for x in r['acts']:
        t=(x['s']+x['e'])/2
        if not (1.5<=t<=r['duration']-1.5 and x['e']-x['s']>=1.0):continue
        # Only one annotated operation throughout the central one-second interval.
        if [y['line'] for y in r['acts'] if overlaps(y,t-.5,t+.5)]!=[x['line']]:continue
        out.append(dict(s=t-1.5,e=t+1.5,anchor=x))
    return out
def sequence_candidates(r):
    out=[]
    for i,x in enumerate(r['acts']):
        if x['e']-x['s']<.55:continue
        for y in r['acts'][i+1:]:
            # break is unsafe for overlapping intervals; sorted by onset.
            if y['s']-x['s']>15:break
            if y['e']-x['s']>15 or y['s']<x['e']+.15 or y['e']-y['s']<.55 or desc(x)==desc(y):continue
            if y['s']-x['e']>8:continue
            t=(x['s']+y['e'])/2;s=t-8;e=t+8
            if s<0 or e>r['duration']:continue
            # Both descriptors unique in the clip; order unambiguous in annotation.
            local=[z for z in r['acts'] if overlaps(z,s,e)]
            if sum(desc(z)==desc(x) for z in local)!=1 or sum(desc(z)==desc(y) for z in local)!=1:continue
            ss=[z for z in r['steps'] if active(z,t)]
            if len(ss)!=1 or ss[0]['label']=='background':continue
            out.append(dict(s=s,e=e,early=x,late=y,step=ss[0],local=local))
    return out
def select(records):
    event=[];seq=[];coverage={};counts=C.Counter()
    for v,r in records.items():
        pool=event_candidates(r);sp=sequence_candidates(r);coverage[v]={'event_eligible':len(pool),'sequence_eligible':len(sp)}
        chosen=[]
        for k in range(2):
            candidates=[x for x in pool if all(not overlaps(x,y['s'],y['e']) for y in chosen)]
            if not candidates:break
            # Cover minority verbs and manipulated objects across recordings; deterministic tie breaking.
            rr=rng(f'{v}/{k}');rr.shuffle(candidates)
            x=min(candidates,key=lambda x:(counts['v',x['anchor']['verb']],counts['m',x['anchor']['manipulated_object']]))
            chosen.append(x);counts['v',x['anchor']['verb']]+=1;counts['m',x['anchor']['manipulated_object']]+=1
            event.append(dict(x,video_id=v,protocol=r['protocol'],id=f'E{len(event)+1:03}'))
        if sp:
            # Prefer no overlap with selected short clips, then seeded random selection.
            rr=rng(v+'/sequence');rr.shuffle(sp)
            x=min(sp,key=lambda x:sum(overlaps(x,y['s'],y['e']) for y in chosen))
            seq.append(dict(x,video_id=v,protocol=r['protocol'],id=f'S{len(seq)+1:03}'))
        coverage[v].update(event_selected=len(chosen),sequence_selected=int(bool(sp)))
    need(event and seq,'No eligible event or sequence windows; inspect annotation intervals')
    return event,seq,coverage

def clip_entry(clips,c,records):
    v=c['video_id'];clips[c['id']]=dict(kind='video',source=records[v]['video'],start=c['s'],duration=c['e']-c['s'],video_id=v)
def choices(correct,universe,key,donor=None,preferred=()):
    pool=sorted(set(universe)-{correct,donor});r=rng(key)
    r.shuffle(pool);pool.sort(key=lambda x:(x not in preferred));labels=[correct]+([donor] if donor is not None and donor!=correct else [])
    labels+=pool[:max(0,min(4,len(set(universe)))-len(labels))]
    need(len(labels)>=2,'Not enough distinct choices');r.shuffle(labels)
    return dict(zip('ABCD',labels))
def prompt(q,opts,oracle=None):
    s=q+'\n'+ '\n'.join(f'{k}. {human(v)}' for k,v in opts.items())
    if oracle is not None:s+='\n'+oracle
    return s+'\nReply with only the letter of your answer. Reply U if uncertain or the evidence is insufficient.'
def plan(a):
    out=a.out.resolve();need(not out.exists(),'Panel directory already exists; use a new path or run media/validate.')
    need(not out.is_relative_to(a.videos.resolve()) and not out.is_relative_to(a.annotations.resolve()),'Output must be separate from source assets')
    records=inventory(a);events,seq,coverage=select(records)
    clips={};jobs=[];refs=[];review=[]
    def add(case,task,condition,pr,options,target,media=None,source=None,ref_extra=None):
        jid=f'{case["id"]}/{task}/{condition}';answer=next((k for k,v in options.items() if v==target),None) if options else None
        need(not options or answer is not None,f'No answer {jid}')
        jobs.append(dict(id=jid,case_id=case['id'],task=task,condition=condition,prompt=pr,clip=media,cap=128 if task=='describe' else 32))
        refs.append(dict(id=jid,case_id=case['id'],task=task,condition=condition,video_id=case['video_id'],protocol=case['protocol'],options=options,target=target,answer=answer,source=source,**(ref_extra or {})))
    for c in events+seq:clip_entry(clips,c,records)
    # Select one short clip per eligible recording (up to 24), then fill across protocols.
    controls=[];seen=set()
    ec=list(events);rng('controls').shuffle(ec)
    for c in ec:
        if c['video_id'] not in seen and len(controls)<24:controls.append(c['id']);seen.add(c['video_id'])
    for c in events:
        x=c['anchor']
        for field in FIELDS:
            val=x[field]
            if val not in NS[field]:continue # no affected-object absence or missing laterality labels
            possible=[d for d in events if d['protocol']==c['protocol'] and d['id']!=c['id'] and d['anchor'][field]!=val and d['anchor'][field] in NS[field] and (d['video_id']!=c['video_id'] or not overlaps(d,c['s'],c['e']))]
            rng(c['id']+'/'+field+'/donor').shuffle(possible)
            donor=possible[0] if possible and c['id'] in controls else None
            preferred={d['anchor'][field] for d in events if d['protocol']==c['protocol'] and d['anchor'][field] in NS[field]}
            if field in ('manipulated_object','affected_object'):
                preferred|={z for z in NS[field] if z.split('_')[-1]==val.split('_')[-1]}
            opts=choices(val,NS[field],c['id']+'/'+field,donor['anchor'][field] if donor else None,preferred)
            pr=prompt(Q[field],opts)
            add(c,field,'native',pr,opts,val,c['id'],source=x)
            if c['id'] in controls:
                add(c,field,'text',pr,opts,val,None,source=x)
                if donor: add(c,field,'swap',pr,opts,donor['anchor'][field],donor['id'],source=donor['anchor'],ref_extra={'donor_case':donor['id'],'donor_video_id':donor['video_id'],'original_target':val})
    for c in seq:
        # Binary order with independently randomized option position; text baseline measures commonsense order.
        o=choices(desc(c['early']),[desc(c['early']),desc(c['late'])],c['id']+'/order')
        p=prompt('Which of these two actions occurred first in the clip?',o)
        for cond in ('native','text'):add(c,'order',cond,p,o,desc(c['early']),c['id'] if cond=='native' else None,source=[c['early'],c['late']])
        # Coarse boundary localization for a unique annotated event; exclude near-bin edges.
        target_start=c['early']['s']-c['s']
        if min(abs(target_start-x) for x in (0,4,8,12,16))>=.5:
            bins=['0 to 4 seconds','4 to 8 seconds','8 to 12 seconds','12 to 16 seconds']
            val=bins[min(3,int(target_start//4))];o=choices(val,bins,c['id']+'/boundary')
            p=prompt('Approximately when does the following action begin, measured from the beginning of the clip? '+desc(c['early']),o)
            for cond in ('native','text'):add(c,'boundary',cond,p,o,val,c['id'] if cond=='native' else None,source=c['early'])
        label=c['step']['label'];universe=sorted({z['native_label'] for z in SOP[c['protocol']]['steps']}|{label})
        if len(universe)>=2:
            o=choices(label,universe,c['id']+'/step')
            p=prompt(Q['step'],o)
            for cond in ('native','text'):add(c,'step',cond,p,o,label,c['id'] if cond=='native' else None,source=c['step'])
            oracle='The target clip is 16 seconds long (midpoint: 8 seconds). The following atomic observations are supplied as reference annotations, without procedural step labels. Times are relative to clip start in seconds.\n'+'\n'.join(f'{max(0,z["s"]-c["s"]):.2f}–{min(c["e"],z["e"])-c["s"]:.2f}: {z["hand_side"]} hand; {desc(z)}' for z in c['local'])
            add(c,'step','oracle_actions',prompt(Q['step'],o,oracle),o,label,None,source=c['step'])
    for c in (events[:6]+seq[:6]):
        p='Describe only what is visibly happening in this footage, in chronological order. Include identifiable objects, hand-object interactions and actions. Explicitly state what is not clear; do not assume the specified procedure or biochemical outcome.'
        add(c,'describe','native',p,None,None,c['id'])
        review.append(dict(case_id=c['id'],video_id=c['video_id'],clip=c['id'],prompt=p,reviewer='',visibility='',supported_claims='',unsupported_claims='',omitted_observed_events='',notes=''))
    # Optional true synchronized views. Never assume equal MP4 time origins from filenames.
    view_coverage={}
    if a.views:
        with open(a.views,newline='') as f: rows=list(csv.DictReader(f))
        for z in rows:
            v=z['video_id'];need(v in records,f'View belongs outside validation {v}')
            need(z['sync_verified'].lower()=='yes',f'Unverified synchronization {v}')
            need(v not in view_coverage,f'Duplicate TPV per recording {v}')
            tp=Path(z['tpv_path']).expanduser().resolve();need(tp.is_file(),f'Missing TPV {tp}')
            need(re.fullmatch(re.escape(v)+r'_T[1-5]\.mp4',tp.name) is not None,f'TPV filename mismatch {tp}')
            off=float(z['offset_s']);need(math.isfinite(off),'Invalid offset')
            d=probe(tp)['duration']; view_coverage[v]={'offset_s':off,'source':str(tp),'eligible':0,'sync_evidence':z.get('sync_evidence','')}
            need(bool(z.get('sync_evidence','').strip()),f'Specify synchronization evidence {v}')
            cc=[c for c in events if c['video_id']==v and c['s']+off>=0 and c['e']+off<=d]
            if not cc:continue
            c=cc[0];view_coverage[v]['eligible']=1
            for condition in ('view_fpv','view_tpv','view_both'):
                mid=c['id']+'_'+condition
                clips[mid]=dict(kind=condition,source=records[v]['video'],tpv=str(tp),start=c['s'],tpv_start=c['s']+off,duration=3,video_id=v)
                for field in ('verb','manipulated_object'):
                    native=next(r for r in refs if r['id']==f'{c["id"]}/{field}/native')
                    pr=next(j['prompt'] for j in jobs if j['id']==native['id'])
                    add(c,field,condition,pr,native['options'],native['target'],mid,source=c['anchor'])
    # Optional official bbox-conditioned recognition, not unrestricted object detection.
    spatial=[]
    if a.coco_json or a.image_root:
        need(a.coco_json and a.image_root,'Both --coco-json and --image-root required')
        coco=read(a.coco_json);images={x['id']:x for x in coco['images']};categories={x['id']:x['name'] for x in coco['categories']}
        pool=C.defaultdict(list)
        for o in coco['annotations']:
            im=images[o['image_id']];name=Path(im['file_name']).name
            vv=[v for v in records if name.startswith(v+'_') and re.fullmatch(re.escape(v)+r'_\d+\.(jpg|jpeg|png)',name,re.I)]
            label=categories[o['category_id']]
            if not vv or label not in NS['object'] or label in ('left_hand','right_hand') or o.get('iscrowd'):continue
            x,y,w,h=map(float,o['bbox'])
            if min(w,h)<20 or x<0 or y<0 or x+w>im['width']+.5 or y+h>im['height']+.5:continue
            pool[vv[0]].append((o,im,label))
        for v,pp in sorted(pool.items()):
            rng(v+'/objects').shuffle(pp);o,im,label=pp[0];source=unique(a.image_root,Path(im['file_name']).name)
            c=dict(id=f'O{len(spatial)+1:03}',video_id=v,protocol=records[v]['protocol'])
            clips[c['id']]=dict(kind='object',source=str(source),bbox=o['bbox'],width=im['width'],height=im['height'],duration=2,video_id=v)
            opts=choices(label,NS['object'],c['id']);p=prompt(Q['object'],opts)
            for cond in ('native','text'):add(c,'object',cond,p,opts,label,c['id'] if cond=='native' else None,source={'annotation_id':o['id']})
            spatial.append(c['id'])
        need(spatial,'No eligible FPV COCO annotation/image pairs found')
    if getattr(a,'supplement_only',False):
        jobs=[j for j in jobs if j['task']=='object' or j['condition'].startswith('view_')]
        need(jobs,'Supplement-only requires eligible COCO objects or verified aligned TPV clips')
        ids={j['id'] for j in jobs};refs=[r for r in refs if r['id'] in ids]
        clips={k:v for k,v in clips.items() if any(j['clip']==k for j in jobs)}
    need(len({j['id'] for j in jobs})==len(jobs)==len(refs),'Duplicate jobs')
    # Source hashes are frozen once, using only selected asset files, not every original video.
    paths=sorted({x['source'] for x in clips.values()}|{x['tpv'] for x in clips.values() if 'tpv' in x})
    assets={p:{"sha256":sha(p),"bytes":Path(p).stat().st_size} for p in paths}
    out.mkdir(parents=True)
    dump(out/'jobs.json',jobs);dump(out/'references.json',refs);dump(out/'clips.json',clips)
    dump(out/'coverage.json',{'recordings':coverage,'event_clips':sum(c['id'] in clips for c in events),'sequence_clips':sum(c['id'] in clips for c in seq),'object_clips':len(spatial),'view_recordings':view_coverage,'jobs':dict(C.Counter(f"{j['task']}/{j['condition']}" for j in jobs)),'protocols':dict(C.Counter(c['protocol'] for c in events+seq)),'selected_event_fields':dict(C.Counter(f'{f}/{c["anchor"][f]}' for c in events for f in FIELDS))})
    dump(out/'sources.json',{'metadata_sha256':sha(a.metadata),'train_split_sha256':sha(a.train_split),'annotations':{v:r['annotation_sha256'] for v,r in records.items()},'assets':assets,'source_commit':'b704fe23e69d3d8713b68f20dac3a7215d030089','finebio_commit':'cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3','views_sha256':sha(a.views) if a.views else None,'coco_sha256':sha(a.coco_json) if a.coco_json else None})
    with open(out/'review_template.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows([] if getattr(a,'supplement_only',False) else review)
    freeze={n:sha(out/n) for n in ('jobs.json','references.json','clips.json','coverage.json','sources.json','review_template.csv')}
    dump(out/'panel_manifest.json',{'schema':'labcv.stage2.v1','seed':SEED,'split':'validation','files':freeze,'prepare_sha256':sha(__file__),'vocab_sha256':sha(HERE/'reference/finebio_vocabulary_v1.json'),'protocol_sha256':sha(HERE/'reference/protocols.json')})
    print(json.dumps(read(out/'coverage.json'),indent=2),flush=True)

def panel(out):
    m=read(out/'panel_manifest.json')
    for n,h in m['files'].items():need(sha(out/n)==h,f'Frozen panel changed: {n}')
    return read(out/'jobs.json'),read(out/'references.json'),read(out/'clips.json')
def make_clip(x,dst):
    d=x['duration'];cmd=['ffmpeg','-nostdin','-v','error','-y']
    common=['-an','-threads','2','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart']
    def inp(p,s):return ['-ss',str(s),'-i',p]
    if x['kind']=='object':
        pr=probe(x['source']);need((pr['width'],pr['height'])==(x['width'],x['height']),'COCO image dimensions mismatch')
        b=[round(z) for z in x['bbox']]
        cmd+=['-loop','1','-framerate','4','-i',x['source'],'-vf',f'drawbox=x={b[0]}:y={b[1]}:w={b[2]}:h={b[3]}:color=red:t=4,pad=ceil(iw/2)*2:ceil(ih/2)*2','-t',str(d)]
    elif x['kind']=='view_both':
        cmd+=inp(x['source'],x['start'])+inp(x['tpv'],x['tpv_start'])
        fmt='fps=8,scale=512:576:force_original_aspect_ratio=decrease,pad=512:576:(ow-iw)/2:(oh-ih)/2,setsar=1,setpts=PTS-STARTPTS'
        cmd+=['-filter_complex_threads','1','-filter_complex',f'[0:v]{fmt}[f];[1:v]{fmt}[t];[f][t]hstack=inputs=2[v]','-map','[v]','-t',str(d)]
    elif x['kind'] in ('view_fpv','view_tpv'):
        src,st=(x['source'],x['start']) if x['kind']=='view_fpv' else (x['tpv'],x['tpv_start'])
        cmd+=inp(src,st)+['-vf','fps=8,scale=1024:576:force_original_aspect_ratio=decrease,pad=1024:576:(ow-iw)/2:(oh-ih)/2,setsar=1','-t',str(d)]
    else:
        cmd+=inp(x['source'],x['start'])+['-t',str(d),'-map','0:v:0','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2']
    tmp=dst.with_suffix('.tmp.mp4');subprocess.run(cmd+common+[str(tmp)],check=True)
    pr=probe(tmp);need(abs(pr['duration']-d)<=.30,f'Trim duration mismatch {dst}: {pr}')
    tmp.replace(dst);return pr
def materialize(out):
    _,_,clips=panel(out);sources=read(out/'sources.json')['assets'];media=out/'media';media.mkdir(exist_ok=True)
    for p,x in sources.items():need(sha(p)==x['sha256'],f'Source changed {p}')
    receipts_path=out/'media_receipts.json';receipts=read(receipts_path) if receipts_path.exists() else {}
    for k,x in clips.items():
        p=media/(k+'.mp4')
        if k in receipts:
            need(p.is_file() and sha(p)==receipts[k]['sha256'],f'Existing clip changed {k}');continue
        print('Preparing',k,flush=True);pr=make_clip(x,p);receipts[k]={'sha256':sha(p),'bytes':p.stat().st_size,**pr};dump(receipts_path,receipts)
    validate(out);print('All frozen clips verified.',flush=True)
def validate(out):
    jobs,refs,clips=panel(out);rc=read(out/'media_receipts.json')
    need(set(clips)==set(rc),'Media incomplete; run media')
    for k,r in rc.items():need(sha(out/'media'/(k+'.mp4'))==r['sha256'],f'Media hash mismatch {k}')
    need({j['id'] for j in jobs}=={r['id'] for r in refs},'Reference mismatch')
    need(all(j['clip'] is None or j['clip'] in clips for j in jobs),'Missing clip')
    return jobs,refs
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['inventory','plan','media','validate','all'])
    p.add_argument('--out',type=Path,default=BASE/'lsv-stage2-v1/panel')
    p.add_argument('--metadata',type=Path,default=BASE/'source/annotations_verb.json');p.add_argument('--train-split',type=Path,default=BASE/'source/train.split1.bundle.bin')
    p.add_argument('--videos',type=Path,default=BASE/'media/valid');p.add_argument('--annotations',type=Path,default=BASE/'source/action_annotations')
    p.add_argument('--supplement-only',action='store_true');p.add_argument('--views',type=Path);p.add_argument('--coco-json',type=Path);p.add_argument('--image-root',type=Path)
    a=p.parse_args()
    if a.command=='inventory':
        r=inventory(a);print(json.dumps({v:{k:x[k] for k in ('video','annotation','duration','protocol')}|{'events':len(event_candidates(x)),'sequences':len(sequence_candidates(x))} for v,x in r.items()},indent=2))
    elif a.command=='plan':plan(a)
    elif a.command=='media':materialize(a.out)
    elif a.command=='validate':validate(a.out);print('Panel and media valid')
    else:plan(a);materialize(a.out)
if __name__=='__main__':main()
