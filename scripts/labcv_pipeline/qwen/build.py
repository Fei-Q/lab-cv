#!/usr/bin/env python3
"""Training-only dataset design pilot. No GPU, no model generation, no test annotation access.
Read-only sources; write separate output directory. See README for gates and limitations.
"""
import argparse, bisect, collections, csv, hashlib, json, math, random, re, tarfile
from fractions import Fraction
from pathlib import Path
import numpy as np
from jsonschema import Draft202012Validator

HERE=Path(__file__).resolve().parent
FPS=Fraction(30000,1001)
SYSTEM=('Analyze laboratory footage using the supplied visual evidence. CV candidates are fallible hypotheses; '
        'their native scores are not calibrated probabilities. The full expected protocol describes intended behavior, '
        'not proof of execution. Follow the requested output projection. Use standardized FineBio labels for annotated '
        'concepts. Preserve overlapping actions. Do not invent object identities, reagent identities, or unsupported claims. '
        'Use clip-relative seconds and normalized XYXY boxes on the original uncropped image (0–1000). '
        'Return one JSON object, without markdown.')

def load(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def jsonl(p,rows):
    with Path(p).open('w') as f:
        for r in rows:f.write(compact(r)+'\n')
def intersect(a,b,s,e):return max(0.,min(b,e)-max(a,s))
def tiou(a,b):
    i=intersect(a['start_s'],a['end_s'],b['start_s'],b['end_s']);u=a['end_s']-a['start_s']+b['end_s']-b['start_s']-i
    return i/u if u>0 else 0.
def roles(a):return tuple(a[k] for k in ('verb','manipulated_object','affected_object'))
def action_key(a):return (a['hand'],*roles(a))
def roundtime(x):return round(float(x),6)
def overlap(a,s,e):return intersect(a['start_s'],a['end_s'],s,e)>0
def even_indices(n,k):
    if n<=k:return list(range(n))
    if k==1:return [n//2]
    return sorted(set(round(i*(n-1)/(k-1)) for i in range(k)))
def norm_box(b,w,h):
    assert w>0 and h>0 and len(b)==4 and all(math.isfinite(float(x)) for x in b)
    z=[round(min(1000,max(0,1000*float(x)/d))) for x,d in zip(b,(w,h,w,h))]
    if z[2]<=z[0] or z[3]<=z[1]:return None
    return z

def select_tar(path,predicate):
    result={}; refs={}
    with tarfile.open(path,'r|*') as t:
        for m in t:
            if not m.isfile() or not predicate(m.name):continue
            raw=t.extractfile(m).read();result[m.name]=json.loads(raw);refs[m.name]={'archive':Path(path).name,'member':m.name,'sha256':sha_bytes(raw)}
    return result,refs

def read_rows(path,meta,vocab):
    acts=[];steps=[];issues=[];duration=meta['duration']
    with path.open(newline='') as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s,e=map(float,(r['start_sec'],r['end_sec']));ref=f'{path.name}:line{i}'
            if not (math.isfinite(s) and math.isfinite(e) and e>s):raise ValueError(f'Invalid interval {ref}')
            if s<0 or e>duration:issues.append({'source_ref':ref,'raw_interval_s':[s,e],'duration_s':duration})
            if intersect(s,e,0,duration)<=0:continue
            if r['verb']:
                assert not r['task'] and r['hand_side'] in ('left','right') and r['verb'] in vocab['verb'] and r['manipulated_object'] in vocab['coco_category']
                affect=r['affected_object'] or 'none';assert affect=='none' or affect in vocab['coco_category']
                acts.append({'source_ref':ref,'start_s':s,'end_s':e,'hand':r['hand_side']+'_hand','verb':r['verb'],'manipulated_object':r['manipulated_object'],'affected_object':affect})
            elif r['task']:
                assert r['task'] in vocab['step'];steps.append({'source_ref':ref,'start_s':s,'end_s':e,'label':r['task']})
            else:raise ValueError(f'Unrecognized row {ref}')
    # Exact duplicate semantic/time rows are not silently removed; flag them for adjudication.
    dup=collections.Counter((a['start_s'],a['end_s'],action_key(a)) for a in acts)
    issues.extend({'duplicate_atomic_key':list(k),'count':n} for k,n in dup.items() if n>1)
    return sorted(acts,key=lambda a:(a['start_s'],a['end_s'],a['source_ref'])), sorted(steps,key=lambda a:(a['start_s'],a['end_s'],a['source_ref'])),issues

def project_interval(a,s,e):
    return {'start_s':roundtime(max(a['start_s'],s)-s),'end_s':roundtime(min(a['end_s'],e)-s),'start_truncated':a['start_s']<s,'end_truncated':a['end_s']>e}

def step_targets(steps,s,e):
    out=[];refs=[]
    for a in steps:
        if overlap(a,s,e):
            out.append({'id':f'S{len(out)+1:03d}','label':a['label'],**project_interval(a,s,e)})
            refs.append(a['source_ref'])
    return out,refs

def action_targets(acts,s,e):
    out=[];refs=[]
    for a in acts:
        if overlap(a,s,e):
            out.append({'id':f'A{len(out)+1:03d}',**{k:a[k] for k in ('hand','verb','manipulated_object','affected_object')},**project_interval(a,s,e)})
            refs.append(a['source_ref'])
    return out,refs

def step_links(actions,steps):
    # Explicitly a derived temporal association, not functional contribution.
    for st in steps:
        links=[]
        for a in actions:
            d=a['end_s']-a['start_s'];i=intersect(a['start_s'],a['end_s'],st['start_s'],st['end_s'])
            if i>0 and d>0:links.append({'action_ref':a['id'],'overlap_fraction':round(i/d,4)})
        if links:st['temporal_action_links']=links

def candidate_record(a,origin):
    return {'id':a['candidate_id'],'start_s':roundtime(a['start_s']-origin),'end_s':roundtime(a['end_s']-origin),
            **{k:a[k] for k in ('verb','manipulated_object','affected_object')},'score_native':round(a['score_native'],4)}
def load_af(rows,components):
    result=[]
    for a in rows:
        if a['prediction_head']!='atomic_operation' or not a['temporal_interval_valid'] or a['end_s']<=a['start_s']:continue
        c=components[a['label_native']];assert c['id']==a['native_class_id'];result.append({**a,**{k:c[k] for k in ('verb','manipulated_object','affected_object')}})
    return result

def packet(status,records=None,source=None,reason=None):
    p={'status':status}
    if records is not None:p['records']=records
    if source is not None:p['source']=source
    if reason is not None:p['reason']=reason
    return p

class Dense:
    """Adapter to labcv_full_cv_v1 NPZ layout. Fail closed for malformed receipts/arrays."""
    def __init__(self,root,vid,classes,metadata,split="train"):
        if split not in ("train","valid"):raise ValueError("development splits only")
        self.root=Path(root);self.vid=vid;self.classes=classes;self.det=None;self.track=None
        folder=self.root/split/'detections'/vid
        if not (folder/'receipt.json').is_file():return
        r,z=self.read(folder);m=r['timebase'];assert r['split']==split and r['video_id']==vid and m['video_id']==vid
        assert m['frame_count']==metadata['frame'] and abs(m['duration_s']-metadata['duration'])<1e-4 and Fraction(m['fps'])==FPS
        assert r['n_frames']==math.ceil(Fraction(m['frame_count'],1)/FPS*8) and z['frame_offsets'][-1]==r['n_candidates']
        assert np.all((z['score_native']>=0)&(z['score_native']<=1)) and len(z['score_native'])==len(z['class_id'])
        assert z['source_frame_index'][0]==0 and z['source_frame_index'][-1]<m['frame_count']
        actual=(z['source_pts']-m['first_pts'])*float(Fraction(m['time_base']));assert np.max(abs(actual-np.arange(len(actual))/8))<=.040001
        # If root provenance exists, tie receipts to it. A copied per-recording cache can still be validated by its receipt.
        prov=self.root/'detector_provenance.json'
        if prov.is_file():
            p=load(prov);assert r['detector_fingerprint']==sha_bytes(json.dumps(p,sort_keys=True).encode()) and p['fps']==8 and p['resize_scale_wh']==[1333,800]
        self.det=(r,z);self.by_source={int(k):i for i,k in enumerate(z['source_frame_index'])}
        folder=self.root/split/'tracks'/vid
        if (folder/'receipt.json').is_file():
            q,y=self.read(folder)
            assert all(q[k]==r[k] for k in ('split','video_id','timebase','source_video_sha256','detector_fingerprint')) and q['detector_data_sha256']==r['data_sha256']
            assert np.array_equal(y['source_frame_index'],z['source_frame_index']) and np.array_equal(y['source_pts'],z['source_pts'])
            assert len(y['track_id'])==len(y['matched_native_candidate_index'])==len(y['class_id'])==q['n_tracks_observations']
            for i in range(r['n_frames']):
                a,b=z['frame_offsets'][i:i+2];c,d=y['frame_offsets'][i:i+2];match=y['matched_native_candidate_index'][c:d]
                assert np.all((match>=0)&(match<b-a)) and np.array_equal(y['class_id'][c:d],z['class_id'][a+match])
                assert len(set(zip(y['class_id'][c:d].tolist(),y['track_id'][c:d].tolist())))==d-c
            prov=self.root/'tracker_provenance.json'
            if prov.is_file():assert q['tracker_fingerprint']==sha_bytes(json.dumps(load(prov),sort_keys=True).encode())
            self.track=(q,y)
    def read(self,folder):
        r=load(folder/'receipt.json');p=folder/'data.npz';assert sha(p)==r['data_sha256'],f'checksum mismatch {p}'
        with np.load(p,allow_pickle=False) as x:z={k:x[k] for k in x.files}
        n=r['n_frames'];off=z['frame_offsets'];assert off.shape==(n+1,) and off[0]==0 and np.all(np.diff(off)>=0)
        assert z['source_pts'].shape==z['source_frame_index'].shape==(n,) and np.all(np.diff(z['source_pts'])>0) and np.all(np.diff(z['source_frame_index'])>0)
        assert z['bbox_xyxy_px'].shape==(off[-1],4) and z['class_id'].shape==(off[-1],) and np.isfinite(z['bbox_xyxy_px']).all() and np.all((z['class_id']>=0)&(z['class_id']<len(self.classes)))
        return r,z
    def frame(self,k):
        r,z=self.det;m=r['timebase'];return {'sample_index_8fps':int(k),'source_frame_index':int(z['source_frame_index'][k]),'source_pts':int(z['source_pts'][k]),'time_base':m['time_base'],'requested_time_s':k/8,'actual_time_s':roundtime((int(z['source_pts'][k])-m['first_pts'])*float(Fraction(m['time_base']))),'status':'dense_receipt_verified'}
    def predictions(self,k):
        r,z=self.det;a,b=z['frame_offsets'][k:k+2];track={}
        if self.track:
            q,y=self.track;c,d=y['frame_offsets'][k:k+2]
            for j in range(c,d):track[int(y['matched_native_candidate_index'][j])]=f"{self.vid}:{int(y['class_id'][j])}:{int(y['track_id'][j])}"
        return [{'native_candidate_index':j-a,'class_name':self.classes[int(z['class_id'][j])],'bbox_xyxy_px':z['bbox_xyxy_px'][j].tolist(),'score_native':float(z['score_native'][j]),**({'track_ref':track[j-a]} if j-a in track else {})} for j in range(a,b)]
    def provenance(self):
        return {'format':'labcv_full_cv_v1','detector_receipt':self.det[0],**({'tracker_receipt':self.track[0]} if self.track else {})}

class SmokeSpatial:
    def __init__(self,path,vid):
        self.data={};self.tracks={};self.refs={};self.vid=vid
        if not path:return
        pattern=f'detections/h800/{vid}_000_030/'
        d,refs=select_tar(path,lambda n:n.startswith(pattern) and re.search(r'/\d{4}\.json$',n) or n==f'tracks/h800/8fps/botsort/{vid}_000_030.json')
        self.refs=refs
        for n,a in d.items():
            if n.startswith(pattern):
                f=a['frame'];assert a['provenance']['resize_scale']==[1333,800];self.data[int(f['sample_index'])]=a
            elif n.startswith('tracks/'):
                for f in a['frames']:
                    self.tracks[int(f['sample_index'])]=f
        for k,f in self.tracks.items():
            if k not in self.data:raise ValueError('track frame without detection')
            a=self.data[k];assert abs(f['actual_time_s']-a['frame']['actual_time_s'])<1e-6
            for t in f['tracks']:
                j=t['matched_native_candidate_index'];assert a['predictions'][j]['class_name']==t['class_name']
    def frame(self,k):
        f=self.data[k]['frame'];return {'sample_index_8fps':k,'source_frame_index':f['source_frame_index'],'source_pts':f['source_pts'],'time_base':f['source_time_base'],'requested_time_s':f['requested_time_s'],'actual_time_s':roundtime(f['actual_time_s']),'status':'smoke_cache_verified'}
    def predictions(self,k):
        t={x['matched_native_candidate_index']:f"smoke:{self.vid}:{x['track_id']}" for x in self.tracks.get(k,{}).get('tracks',[])}
        return [{**p,**({'track_ref':t[p['native_candidate_index']]} if p['native_candidate_index'] in t else {})} for p in self.data[k]['predictions']]
    def provenance(self):return {'format':'spatial_tracking_pilot_v1','scope':'first 30 seconds only; clip-scoped identities; not interchangeable with dense recording tracks','archive_members':self.refs}

def frame_plan(s,e,visual,meta,dense,smoke):
    # Recording-origin 8 FPS lattice; requested time is within [s,e). Actual PTS can differ by <= one source frame.
    ks=list(range(math.ceil(s*8-1e-8),min(math.ceil(e*8-1e-8),math.ceil(meta['duration']*8))))
    if 'max_frames' in visual:ks=[ks[i] for i in even_indices(len(ks),visual['max_frames'])]
    else:
        stride=8//visual['fps'];assert 8%visual['fps']==0;ks=ks[::stride]
    out=[]
    for k in ks:
        if dense and dense.det:f=dense.frame(k)
        elif smoke and k in smoke.data:f=smoke.frame(k)
        else:
            # A nominal plan is not a decoded timestamp. Do not provide it as verified evidence.
            x=Fraction(k,8)*FPS;lo=x.numerator//x.denominator;n=min(lo+int(x-lo>Fraction(1,2)),meta['frame']-1)
            f={'sample_index_8fps':k,'requested_time_s':k/8,'planned_source_frame_index':n,'status':'nominal_cfr_plan_pending_decode'}
        # Do not include actual samples outside the provided interval (nearest-frame rounding near boundaries).
        # Use the same half-open window rule for the nominal CFR plan; this remains
        # a plan, never a verified PTS. Dense-cache receipts still determine actual times.
        t=f['actual_time_s'] if 'actual_time_s' in f else roundtime(Fraction(f['planned_source_frame_index'],1)/FPS)
        if not s<=t<e:continue
        out.append(f)
    return out

def spatial_records(preds,w,h,frame_id,cfg,relevant):
    eligible=[]
    for p in preds:
        if p['score_native']<cfg['detr_score_min']:continue
        box=norm_box(p['bbox_xyxy_px'],w,h)
        if box is None:continue
        eligible.append({'id':f"{frame_id}:d{p['native_candidate_index']}",'class':p['class_name'],'bbox':box,'score_native':round(float(p['score_native']),4),**({'track_ref':p['track_ref']} if 'track_ref' in p else {})})
    # Preserve hands and interaction categories, reserve at least 1/3 for general scene coverage.
    rank=lambda p:(-p['score_native'],p['id']);hands=sorted([p for p in eligible if p['class'] in ('left_hand','right_hand')],key=rank)
    rel=sorted([p for p in eligible if p['class'] in relevant and p not in hands],key=rank)
    limit=cfg['objects_per_snapshot_max'];first=(hands+rel)[:max(1,limit*2//3)];rest=sorted([p for p in eligible if p not in first],key=rank)
    return first+rest[:limit-len(first)]

class Builder:
    def __init__(self,a):
        self.a=a;self.cfg=load(a.config);self.e=self.cfg['evidence'];self.source=a.source;self.train=set((self.source/'train.split1.bundle.bin').read_text().split());assert len(self.train)==161
        self.vids=a.recordings or self.cfg['recordings'];assert len(self.vids)==len(set(self.vids)) and set(self.vids)<=self.train,'Training split only'
        self.db=load(self.source/'annotations_verb.json')['database'];assert all(self.db[v]['subset']=='training' for v in self.vids)
        self.vocab=load(self.source/'finebio_vocabulary_v1.json');self.ns=self.vocab['namespaces'];self.classes=[k for k,v in sorted(self.ns['coco_category'].items(),key=lambda x:x[1])];self.components={c['label']:c for c in self.vocab['crosswalk']['fused_components_by_id']}
        self.protocol={p['protocol_id']:p for p in load(self.source/'protocol_step_mapping.json')['protocols']};self.anchor={x['file_name']:x for x in load(self.source/'finebio_timebase_audit_v1.json')['training_spatial_anchors']}
        coco=load(self.source/'v1_train_fpv.json');self.images=collections.defaultdict(list);self.boxes=collections.defaultdict(list);self.cat={c['id']:c['name'] for c in coco['categories']}
        for im in coco['images']:
            v=im['file_name'].rsplit('_',1)[0];assert v in self.train
            if v in self.vids:self.images[v].append(im)
        for b in coco['annotations']:self.boxes[b['image_id']].append(b)
        names=set(self.vids);self.afs,self.afrefs=select_tar(a.af,lambda n:n.startswith('actionformer/') and n.split('/')[1] in names and n.endswith('/candidates_all.json'))
        self.mss,self.msrefs=select_tar(a.ms,lambda n:n.startswith('mstcn/') and n.split('/')[1] in names and n.endswith('/segments_steps_only.json'))
        self.sparse,self.sparserefs=select_tar(a.sparse,lambda n:n.startswith('deformable_detr/') and n.split('/')[1] in names and n.endswith('/prediction.json'))
        self.records={};self.examples=[];self.review=[];self.issues=[];self.rng=random.Random(self.cfg['seed']);self.sources={};self.counts=collections.Counter()
    def start_recording(self,v):
        self.v=v;self.meta=self.db[v];self.duration=self.meta['duration'];self.rng=random.Random(f"{self.cfg['seed']}:{v}")
        p=self.a.annotations_dir/(v+'.txt');self.acts,self.steps,issues=read_rows(p,self.meta,self.ns);self.issues.extend({'video_id':v,**i} for i in issues)
        # Compare raw atomic verb intervals against prepared metadata; require exact within numerical tolerance.
        raw=collections.Counter((round(a['start_s'],5),round(a['end_s'],5),a['verb']) for a in self.acts);prep=collections.Counter((round(a['segment'][0],5),round(a['segment'][1],5),a['label']) for a in self.meta['annotations'])
        if raw!=prep:self.issues.append({'video_id':v,'raw_vs_prepared_verb_interval_difference':{'raw_only':sum((raw-prep).values()),'prepared_only':sum((prep-raw).values())}})
        ak=f'actionformer/{v}/candidates_all.json';mk=f'mstcn/{v}/segments_steps_only.json';self.af=load_af(self.afs[ak],self.components);self.ms=self.mss[mk]['segments'];assert self.mss[mk]['video_id']==v
        self.dense=Dense(self.a.dense_root,v,self.classes,self.meta) if self.a.dense_root else None
        self.smoke=SmokeSpatial(self.a.smoke_spatial,v) if self.a.smoke_spatial and v==self.cfg['pilot']['local_smoke_recording'] else None
        self.prot=self.protocol['protocol_'+v.split('_')[1]]
        self.sources[v]={'atomic_step_txt':{'file':p.name,'sha256':sha(p)},'actionformer':self.afrefs[ak],'mstcn':self.msrefs[mk],**({'dense':self.dense.provenance()} if self.dense and self.dense.det else {}),**({'smoke':self.smoke.provenance()} if self.smoke and self.smoke.data else {})}
        self.video=self.a.video_dir/(v+'.mp4');self.video_exists=self.video.is_file()
        if self.video_exists:
            h=sha(self.video);self.sources[v]['local_video_sha256']=h
            if self.dense and self.dense.det:assert h==self.dense.det[0]['source_video_sha256']
    def choose_window(self,center,d,limit=None):
        limit=self.duration if limit is None else min(limit,self.duration);d=min(d,limit);left=max(0,min(limit-d,center-d*self.rng.uniform(.3,.7)));s=round(left*8)/8;s=max(0,min(s,limit-d));return roundtime(s),roundtime(s+d)
    def temporal(self,s,e,global_,query=None):
        a=[x for x in self.af if overlap(x,s,e) and x['score_native']>=self.e['af_score_min']];a.sort(key=lambda x:(-x['score_native'],x['candidate_id']))
        cap=self.e['af_candidates_global_max'] if global_ else self.e['af_candidates_local_max'];a=a[:cap]
        if query and not any(x['candidate_id']==query['candidate_id'] for x in a):a=([query]+a)[:cap]
        a.sort(key=lambda x:(x['start_s'],x['end_s'],x['candidate_id']));af=[candidate_record(x,s) for x in a]
        ms=[{'id':x['id'],'label':x['label'],'start_s':roundtime(x['start_s']-s),'end_s':roundtime(x['end_s']-s),'score_native':round(x['mean_softmax_score'],4)} for x in self.ms if overlap(x,s,e)]
        return packet('available' if af else 'empty',af,self.sources[self.v]['actionformer']),packet('available' if ms else 'empty',ms,self.sources[self.v]['mstcn'])
    def video_record(self,s,e,vis,query=None):
        # Candidate-query inclusion is explicit. No GT-dependent filtering.
        key={'video':self.v,'start_s':s,'end_s':e,'visual':vis,'query_candidate':query['candidate_id'] if query else None};rid='W_'+sha_bytes(compact(key).encode())[:16]
        if rid in self.records:return self.records[rid]
        frames=frame_plan(s,e,vis,self.meta,self.dense,self.smoke);af,ms=self.temporal(s,e,'max_frames' in vis,query)
        relevant={a[k] for a in af.get('records',[]) for k in ('manipulated_object','affected_object')};selected=[frames[i] for i in even_indices(len(frames),self.e['spatial_snapshots_max'])];snaps=[];missing=[];track_status='pending'
        for f in selected:
            k=f['sample_index_8fps'];d=self.dense if self.dense and self.dense.det else self.smoke if self.smoke and k in self.smoke.data else None
            if d is None or 'actual_time_s' not in f:missing.append(k);continue
            preds=d.predictions(k);wh=self.dense.det[0]['timebase']['image_wh'] if d is self.dense else [1920,1440];fid=f'F{k:06d}'
            snaps.append({'frame_id':fid,'sample_index_8fps':k,'time_s':roundtime(f['actual_time_s']-s),'source_frame_index':f['source_frame_index'],'detections':spatial_records(preds,*wh,fid,self.e,relevant)})
        if self.dense and self.dense.det:track_status='available' if self.dense.track else 'pending'
        elif self.smoke and snaps:track_status='smoke_clip_only'
        status='pending' if not snaps else 'partial' if missing else 'available'
        spatial=packet(status,snaps if snaps else None,reason='Dense cache missing for selected visual samples' if missing else None);spatial['missing_sample_indices']=missing;spatial['tracking_status']=track_status
        if status!='pending':spatial['source']={'recording_id':self.v,'source_manifest_ref':self.v,'scope':'dense' if self.dense and self.dense.det else 'smoke_clip'}
        r={'schema_version':self.cfg['schema_version'],'record_id':rid,'split':'train','video_id':self.v,'protocol_id':self.prot['protocol_id'],'window':{'start_s':s,'end_s':e,'duration_s':roundtime(e-s)},'visual':{'kind':'video','source_file':self.v+'.mp4','local_source_available':self.video_exists,'config':vis,'frames':frames,'timestamp_status':'verified_cache' if frames and all('actual_time_s' in f for f in frames) else 'pending_decode'},'evidence':{'spatial':spatial,'actionformer':af,'mstcn':ms,'protocol':self.expected()},'provenance_ref':self.v}
        self.records[rid]=r;return r
    def expected(self):return {'status':'available','protocol_id':self.prot['protocol_id'],'name':self.prot['name'],'steps':[{k:s[k] for k in ('step_id','native_label','description')} for s in self.prot['steps']]}
    def image_record(self,im):
        name=im['file_name'];anchor=self.anchor[name];t=anchor.get('verified_time_s_cfr_grid');rid='I_'+Path(name).stem;path=self.a.image_dir/name
        pkey=f'deformable_detr/{self.v}/{Path(name).stem}/prediction.json';sp=self.sparse.get(pkey);spatial=packet('pending',reason='No exact-image detector cache')
        if sp:
            assert sp['image_file']==name and sp['source_split']=='train' and sp['original_image_size']==[im['width'],im['height']]
            if path.is_file():assert sha(path)==sp['input_image_sha256']
            spatial=packet('available',[{'frame_id':'I0','time_s':0.,'detections':spatial_records(sp['predictions'],im['width'],im['height'],'I0',self.e,set())}],self.sparserefs[pkey]);spatial['tracking_status']='not_applicable'
        # JPEG alone is the visual scope. Temporal predictions included only when the anchor was independently aligned.
        if t is not None:
            af,ms=self.temporal(t,t+1/float(FPS),False)
        else:af=packet('unavailable',reason='JPEG-to-video alignment unresolved');ms=packet('unavailable',reason='JPEG-to-video alignment unresolved')
        r={'schema_version':self.cfg['schema_version'],'record_id':rid,'split':'train','video_id':self.v,'protocol_id':self.prot['protocol_id'],'window':{'start_s':t,'end_s':t,'duration_s':0},'visual':{'kind':'image','source_file':name,'local_source_available':path.is_file(),'config':self.cfg['visual']['A'],'anchor':{'status':anchor['status'],**({'source_frame_index':anchor['verified_zero_based_frame_index'],'time_s':t} if t is not None else {})}},'evidence':{'spatial':spatial,'actionformer':af,'mstcn':ms,'protocol':self.expected()},'provenance_ref':self.v}
        self.records[rid]=r;return r
    def add(self,family,variant,r,question,target,refs,review=False,derived=None):
        eid=f'{self.v}_{family}_{variant}';assert eid not in {x['example_id'] for x in self.examples};fields=list(target)
        # Separate model-facing prompt and target. Provenance/target sources are never in rendered prompt.
        e={'schema_version':self.cfg['schema_version'],'example_id':eid,'split':'train','family':family,'variant':variant,'record_id':r['record_id'],'question':question,'requested_components':fields,'target':target,'supervision':{'source_refs':refs,'status':'review_required' if review else 'annotation_grounded_not_visually_reviewed','derived':derived or []},'eligibility':{'sft_ready':False,'reasons':['processor_and_observability_gate_pending']+(['human_review_required'] if review else [])+(['source_media_not_local'] if not r['visual']['local_source_available'] else [])+(['spatial_evidence_pending_or_partial'] if r['evidence']['spatial']['status'] not in ('available','empty') else [])+(['temporal_evidence_unavailable'] if any(r['evidence'][k]['status']=='unavailable' for k in ('actionformer','mstcn')) else [])}}
        self.examples.append(e)
        if review:self.review.append({'example_id':eid,'video_id':self.v,'record_id':r['record_id'],'type':'candidate_assessment','proposed_target':target,'status':'pending_visual_review'})
        return e
    def run_recording(self,v):
        self.start_recording(v);V=self.cfg['visual'];limit=self.cfg['pilot']['local_smoke_end_s'] if v==self.cfg['pilot']['local_smoke_recording'] else self.duration
        # A: exact annotated image. Prefer an available, verified anchor; otherwise deterministic labeled image.
        if self.images[v]:
            ims=sorted(self.images[v],key=lambda x:(not (self.a.image_dir/x['file_name']).is_file(),not bool(x['left_triplets'] or x['right_triplets']),x['file_name']));im=ims[0];r=self.image_record(im);objs=[];objids={};refs=[]
            for b in sorted(self.boxes[im['id']],key=lambda b:b['id']):
                if b.get('iscrowd'):continue
                x,y,w,h=b['bbox'];box=norm_box([x,y,x+w,y+h],im['width'],im['height']);
                if box is None:continue
                oid=f'O{len(objs)+1:03d}';objids[b['id']]=oid;objs.append({'id':oid,'class':self.cat[b['category_id']],'observations':[{'time_s':0.,'bbox':box}]});refs.append(f"v1_train_fpv.json:annotation:{b['id']}")
            relations=[]
            for hand in ('left','right'):
                for j,tr in enumerate(im[hand+'_triplets']):
                    (verb,hid),(man,mid),(aff,aid)=tr;row={'hand':hand+'_hand','verb':verb,'manipulated_object':man,'affected_object':aff or 'none'};ids={k:objids[x] for k,x in [('actor',hid),('manipulated',mid),('affected',aid)] if x in objids};
                    if ids:row['object_refs']=ids
                    relations.append(row);refs.append(f"v1_train_fpv.json:image:{im['id']}:{hand}_triplets:{j}")
            tar={'objects':objs};question='List annotated-vocabulary objects visible in this image, with independent normalized bounding boxes.'
            if relations:tar['scene']={'relationships':relations};question+=' Also describe the hand-specific atomic relationships at this image instant, with object references where identifiable.'
            self.add('A','image',r,question,tar,refs,derived=['COCO xywh to normalized xyxy; image-local identifiers; sparse role links only'])
        else:self.issues.append({'video_id':v,'issue':'no annotated spatial image; A omitted'})
        # B/C: choose longer visible-duration candidates, with a mild inverse-frequency preference.
        pool=[a for a in self.acts if a['end_s']<=limit and .25<=a['end_s']-a['start_s']<=3];assert pool
        counts=collections.Counter(a['verb'] for a in self.acts)
        b=self.rng.choices(pool,weights=[1/math.sqrt(counts[a['verb']]) for a in pool],k=1)[0]
        s,e=self.choose_window((b['start_s']+b['end_s'])/2,V['B']['seconds'],limit)
        if not (s<=b['start_s'] and b['end_s']<=e):s=max(0,min(limit-4,math.floor(b['start_s']*8)/8));e=s+4
        r=self.video_record(s,e,V['B']);q0,q1=roundtime(b['start_s']-s)+s,roundtime(b['end_s']-s)+s;matching=[a for a in self.acts if a['hand']==b['hand'] and intersect(a['start_s'],a['end_s'],q0,q1)>1e-6]
        # All actions of queried hand in the approximate interval, including concurrency. No disambiguation by answer label.
        t=[{k:a[k] for k in ('hand','verb','manipulated_object','affected_object')} for a in matching]
        self.add('B','focused',r,f"Identify the {b['hand']} atomic operations overlapping the query interval {q0-s:.6f}–{q1-s:.6f} seconds. Return hand, verb and object roles for all matching operations, without timestamps.",{'actions':t},[a['source_ref'] for a in matching],derived=['query interval supplied intentionally; recognition not discovery'])
        c=self.rng.choices(pool,weights=[1/math.sqrt(counts[a['verb']]) for a in pool],k=1)[0];s,e=self.choose_window((c['start_s']+c['end_s'])/2,V['C']['seconds'],limit);r=self.video_record(s,e,V['C']);matches=[a for a in self.acts if action_key(a)==action_key(c) and overlap(a,s,e)];assert matches
        self.add('C','grounding',r,f"Find every occurrence of this operation in the window: {compact({k:c[k] for k in ('hand','verb','manipulated_object','affected_object')})}. Return all clip-relative intervals with truncation flags.",{'intervals':[project_interval(a,s,e) for a in matches]},[a['source_ref'] for a in matches])
        # D: only conservative annotation-relative matches, pending visual review; unmatched candidates queue, never auto-reject.
        good=[];ambig=[]
        for a in self.af:
            if a['score_native']<self.cfg['verification']['query_score_min'] or a['start_s']<0 or a['end_s']>limit or a['end_s']-a['start_s']>4:continue
            matching=[g for g in self.acts if roles(g)==roles(a) and tiou(g,a)>=self.cfg['verification']['retain_min_tiou']]
            if len(matching)==1:good.append((a,matching[0]))
            elif not matching:ambig.append(a)
        if good:
            a,g=max(good,key=lambda x:(x[0]['score_native'],tiou(*x)));s,e=self.choose_window((a['start_s']+a['end_s'])/2,V['D']['seconds'],limit);r=self.video_record(s,e,V['D'],a)
            self.add('D','candidate_retain',r,f"Assess the ActionFormer candidate {a['candidate_id']} for its verb, object roles and interval. Return the candidate reference and retain/revise/reject/unresolved assessment. Do not infer an acting hand from ActionFormer alone.",{'verification':[{'candidate_ref':a['candidate_id'],'assessment':'retain'}]},[g['source_ref']],review=True,derived=[{'annotation_match_tiou':round(tiou(a,g),4),'status':'reference_agreement_only'}])
        else:self.issues.append({'video_id':v,'issue':'no uniquely high-overlap candidate; D retain omitted'})
        if ambig:
            a=max(ambig,key=lambda a:a['score_native']);s,e=self.choose_window((a['start_s']+a['end_s'])/2,V['D']['seconds'],limit);r=self.video_record(s,e,V['D'],a);self.review.append({'video_id':v,'record_id':r['record_id'],'type':'candidate_unmatched_or_low_overlap','candidate_ref':a['candidate_id'],'status':'pending_visual_review','target':None,'note':'Not a false positive by default; review and select assessment/correction.'})
        # E: two adjacent non-overlapping uniform windows where possible. First P02 window intentionally smoke-cache aligned.
        n=max(1,int(limit//16));i=0 if limit==self.cfg['pilot']['local_smoke_end_s'] else self.rng.randrange(n);j=(i+1)%max(1,int(self.duration//16))
        for variant,idx in [('joint',i),('atomic',j)]:
            s=16.*idx;e=min(s+16.,self.duration);r=self.video_record(s,e,V['E']);acts,ar=action_targets(self.acts,s,e);tar={'actions':acts};refs=ar;derived=['clip-relative clipped intervals']
            if variant=='joint':
                st,sr=step_targets(self.steps,s,e);step_links(acts,st);tar['steps']=st;refs=ar+sr;derived.append('temporal_action_links are interval overlap only, not functional associations')
            q='Reconstruct the full FineBio-vocabulary atomic action collection within this window, including simultaneous actions and actions missed by candidates. Give clip-relative intervals and truncation flags.'
            if variant=='joint':q+=' Also reconstruct annotated procedural step occurrences; link actions to steps only by temporal overlap, using temporal_action_links.'
            self.add('E',variant,r,q,tar,refs,derived=derived)
        # F: both local and global coverage across protocols. No atomic list in global examples.
        if v.split('_')[1] in ('01','03','05','07'):s,e=0.,roundtime(self.duration);vis=V['F_global'];variant='global'
        else:
            step=self.rng.choice(self.steps);s,e=self.choose_window((step['start_s']+step['end_s'])/2,V['F_local']['seconds']);vis=V['F_local'];variant='local'
        r=self.video_record(s,e,vis);st,refs=step_targets(self.steps,s,e)
        self.add('F',variant,r,'Identify the actual procedural step occurrences in temporal order using the supplied recording context and expected protocol. Do not assume that every expected step occurred. Give labels, clip-relative intervals and truncation flags. Do not enumerate atomic actions.',{'steps':st},refs,derived=['original step intervals, not MS-TCN++ output; expected-instance IDs omitted because repeated steps are not independently resolved'])
    def write(self):
        out=self.a.out;out.mkdir(parents=True,exist_ok=True)
        if any((out/n).exists() for n in ('evidence_records.jsonl','examples.jsonl')):raise FileExistsError('Choose a new output directory; no overwrite')
        for v in self.vids:self.run_recording(v)
        vr=Draft202012Validator(load(HERE/'schemas/evidence_record.schema.json'));ve=Draft202012Validator(load(HERE/'schemas/example.schema.json'));vo=Draft202012Validator(load(HERE/'schemas/output.schema.json'))
        for r in self.records.values():vr.validate(r)
        for e in self.examples:
            ve.validate(e);vo.validate(e['target']);assert set(e['requested_components'])==set(e['target']) and e['record_id'] in self.records
            validate_refs(e['target'])
        jsonl(out/'evidence_records.jsonl',self.records.values());jsonl(out/'examples.jsonl',self.examples);jsonl(out/'review_queue.jsonl',self.review);dump(out/'source_manifest.json',{'config':self.cfg,'config_sha256':sha(self.a.config),'metadata_sources':{n:sha(self.source/n) for n in ('train.split1.bundle.bin','annotations_verb.json','finebio_vocabulary_v1.json','protocol_step_mapping.json','finebio_timebase_audit_v1.json','v1_train_fpv.json')},'recordings':self.sources,'issues':self.issues})
        report={'examples':len(self.examples),'unique_evidence_records':len(self.records),'recordings':len(self.vids),'protocols':len({v.split('_')[1] for v in self.vids}),'families':dict(collections.Counter(e['family'] for e in self.examples)),'variants':dict(collections.Counter(e['family']+'_'+e['variant'] for e in self.examples)),'example_spatial_status':dict(collections.Counter(self.records[e['record_id']]['evidence']['spatial']['status'] for e in self.examples)),'examples_local_media':sum(self.records[e['record_id']]['visual']['local_source_available'] for e in self.examples),'review_queue':len(self.review),'sft_ready':0,'source_issues':self.issues,'status':'inspection_only'};dump(out/'report.json',report);print(json.dumps(report,indent=2))

def validate_refs(target):
    o={x['id'] for x in target.get('objects',[])};a={x['id'] for x in target.get('actions',[]) if 'id' in x};ev={x['id'] for x in target.get('events',[])}
    for x in target.get('actions',[])+target.get('scene',{}).get('relationships',[]):
        assert set(x.get('object_refs',{}).values())<=o
    for x in target.get('steps',[]):
        assert all(l['action_ref'] in a for l in x.get('temporal_action_links',[]));assert set(x.get('action_refs',[]))<=a;assert set(x.get('event_refs',[]))<=ev
    for x in target.get('events',[]):assert set(x.get('action_refs',[]))<=a and set(x.get('object_refs',[]))<=o
    for x in target.get('verification',[]):
        if 'corrected_action_ref' in x:assert x['corrected_action_ref'] in a

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True,help='directory containing metadata files and default source archives');p.add_argument('--out',type=Path,required=True);p.add_argument('--config',type=Path,default=HERE/'config.json');p.add_argument('--recordings',nargs='+');p.add_argument('--annotations-dir',type=Path);p.add_argument('--video-dir',type=Path);p.add_argument('--image-dir',type=Path);p.add_argument('--af',type=Path);p.add_argument('--ms',type=Path);p.add_argument('--sparse',type=Path);p.add_argument('--dense-root',type=Path);p.add_argument('--smoke-spatial',type=Path);a=p.parse_args()
    for k in ('annotations_dir','video_dir','image_dir'):setattr(a,k,getattr(a,k) or a.source)
    for k,model in [('af','actionformer'),('ms','mstcn'),('sparse','deformable_detr')]:setattr(a,k,getattr(a,k) or a.source/f'specialists_train_v3_archives_{model}.tar')
    Builder(a).write()
if __name__=='__main__':main()
