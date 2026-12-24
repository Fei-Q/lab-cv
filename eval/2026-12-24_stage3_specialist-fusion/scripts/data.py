"""Frozen panel and native cache validation; CPU-only stage."""
import collections as C, csv, hashlib, json, math, pathlib, random
HERE=pathlib.Path(__file__).resolve().parent
INPUT=HERE/'inputs'
FIELDS=('verb','manipulated_object','affected_object','hand_side')
HEADS={'verb':'verb','manipulated_object':'manipulated','affected_object':'affected'}
def read(p): return json.loads(pathlib.Path(p).read_text())
def write(p,x):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(p)
def csvwrite(p,rows):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def need(x,msg):
    if not x: raise ValueError(msg)
def tiou(s,e,a,b):
    i=max(0,min(e,b)-max(s,a));return i/(max(e,b)-min(s,a)) if i else 0.
def covers(x,t): return x['start_s']<=t<x['end_s']
def overlap(x,s,e): return x['start_s']<e and x['end_s']>s
def ranked(rows,t,floor=0):
    return sorted((x for x in rows if covers(x,t) and x['score_native']>=floor),key=lambda x:(-x['score_native'],x['candidate_id']))
def select_sequence(rows,s,e,floor,cap,bins):
    q=C.defaultdict(list)
    for x in rows:
        if overlap(x,s,e) and x['score_native']>=floor:
            k=min(bins-1,max(0,int(bins*(max(s,x['start_s'])-s)/(e-s))))
            q[k].append(x)
    for k in q:q[k].sort(key=lambda x:(-x['score_native'],x['candidate_id']))
    out=[]
    while len(out)<cap and any(q.values()):
        for k in sorted(q):
            if q[k] and len(out)<cap:out.append(q[k].pop(0))
    return sorted(out,key=lambda x:(x['start_s'],x['end_s'],x['candidate_id']))
class Dataset:
    def __init__(self):
        self.cfg=read(HERE/'config.json'); self.vocab=read(INPUT/'vocabulary.json')
        self.ns=self.vocab['namespaces'];self.components={x['id']:x for x in self.vocab['crosswalk']['fused_components_by_id']}
        panel=INPUT/'panel'; self.manifest=read(panel/'panel_manifest.json')
        for n,h in self.manifest['files'].items():need(sha(panel/n)==h,f'Panel changed: {n}')
        need(self.manifest['split']=='validation','Wrong split')
        self.clips=read(panel/'clips.json');self.refs={r['id']:r for r in read(panel/'references.json')};self.jobs={j['id']:j for j in read(panel/'jobs.json')}
        need(set(self.refs)==set(self.jobs) and len(self.refs)==576,'Frozen panel jobs mismatch')
        self.receipts=read(panel/'media_receipts.json');need(set(self.receipts)==set(self.clips),'Clip receipt mismatch')
        self.events=sorted(c for c in self.clips if c.startswith('E'));self.seq=sorted(c for c in self.clips if c.startswith('S'))
        self.ids=set(c['video_id'] for c in self.clips.values());need((len(self.events),len(self.seq),len(self.ids))==(60,30,30),'Panel coverage changed')
        self.af_manifest=read(INPUT/'cache/valaf_manifest.json');self.ms_manifest=read(INPUT/'cache/valms_manifest.json')
        self.af_meta=self.af_manifest['records'];self.ms_meta={r['video_id']:r for r in self.ms_manifest['records']}
        need(self.ids==set(self.af_meta)==set(self.ms_meta),'Specialist manifest IDs mismatch')
        need(self.af_manifest['source_split']=='valid' and self.af_manifest['annotations_used_for_inference'] is False,'AF split/leakage')
        need(self.af_manifest['official_split_sha256']==self.ms_manifest['split_sha256'],'Specialist split mismatch')
        need(self.af_manifest['checkpoint_sha256']=='20498a7a50ca028439c8320af73d60525097e38d5ea1e3555b4df3a1ed397fb4','Wrong AF checkpoint')
        need(self.ms_manifest['checkpoint_sha256']=='54332a08f8be319ee81f0e2e98fc04c69dc467468d58a37501499f1e6e27e6df','Wrong MS checkpoint')
        for m in (self.af_manifest,self.ms_manifest):need(m['finebio_commit']=='cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3','Wrong CV revision')
        self.pred={}
        with open(INPUT/'stage2_predictions.jsonl') as f:
            for l in f:
                x=json.loads(l); key=(x['model'],x['id']);need(key not in self.pred,'Duplicate Stage2 prediction')
                r=self.refs[x['id']];need(all(x[k]==r[k] for k in ('case_id','target','answer','source','options')) and x['details']['job']==self.jobs[x['id']],'Stage 2 record mismatch')
                self.pred[key]=x
        need(len(self.pred)==2880,'Stage2 prediction count')
        self.models=sorted(set(k[0] for k in self.pred));self.af={};self.ms={}
        for vid in sorted(self.ids):self.load_record(vid)
    def load_record(self,vid):
        a=self.af_meta[vid];m=self.ms_meta[vid];p=INPUT/'cache/af'/vid;q=INPUT/'cache/ms'/vid
        ar=read(p/'completed.json');mr=read(q/'completed.json')
        need(ar==a and mr==m,f'Completion receipt differs from batch manifest: {vid}')
        need(a['status']==m['status']=='ok' and m['timebase']['verified'] and a['source_metadata_has_no_annotations'],'Incomplete/annotation leakage')
        need(abs(a['duration_s']-m['timebase']['duration_s'])<.001 and abs(a['fps']-30000/1001)<.001 and a['feature_timesteps']==math.ceil(m['num_frames']/4),'Timebase mismatch '+vid)
        need(a['feature_size_bytes']==128+8192*a['feature_timesteps'] and m['feature_size_bytes']==128+8192*m['num_frames'],'Feature byte mismatch')
        f=p/'candidates_all.json';need(f.stat().st_size==a['raw_json_bytes'],'Native candidate file size mismatch')
        raw=read(f);need(len(raw)==a['raw_candidate_count'],'Native count mismatch')
        groups=C.defaultdict(list);seen=set()
        for x in raw:
            h=x['prediction_head'];label=x['label_native'];i=x['native_class_id'];s=x['start_s'];e=x['end_s'];score=x['score_native']
            need(x['recording_id']==vid and x['candidate_id'] not in seen,'Wrong recording/duplicate AF')
            seen.add(x['candidate_id']);ns={'verb':'verb','manipulated':'actionformer_manipulated','affected':'actionformer_affected','atomic_operation':'atomic_operation'}[h]
            need(self.ns[ns][label]==i and math.isfinite(s) and math.isfinite(e) and math.isfinite(score) and -.0001<=s<=e<=a['duration_s']+.001,'Native AF label/time mismatch')
            if not x['temporal_interval_valid'] or e<=s:continue
            y={k:x[k] for k in ('candidate_id','start_s','end_s','score_native','label_native')}
            if h=='atomic_operation':
                c=self.components[i];need(c['label']==label,'Fused tuple crosswalk mismatch'); y.update({k:c[k] for k in FIELDS[:3]})
            groups[h].append(y)
        self.af[vid]=groups
        raw=read(q/'segments_all.json');need(raw['video_id']==vid and raw['timebase']==m['timebase'],'MS recording/time mismatch')
        segments=raw['segments'];need(len(segments)==m['num_segments'],'MS segment count')
        last=0
        for x in segments:
            need(x['start_frame']==last and x['end_frame_exclusive']>last and self.ns['step'][x['label']]==x['native_class_id'],'MS continuity/class error')
            need(abs(x['start_s']-x['start_frame']/(30000/1001))<.002 and abs(x['end_s']-min(x['end_frame_exclusive']/(30000/1001),a['duration_s']))<.002,'MS timestamp mismatch')
            last=x['end_frame_exclusive']
        need(last==m['num_frames'],'MS duration incomplete'); self.ms[vid]=segments
        for c in self.clips.values():
            if c['video_id']==vid:need(c['start']>=0 and c['start']+c['duration']<=a['duration_s']+.01,'Clip outside video')
    def clip(self,c):
        x=self.clips[c];s=x['start'];e=s+x['duration'];return x['video_id'],s,e,(s+e)/2
    def event_gt(self,c):return self.refs[c+'/verb/native']['source']
    def reference(self,c,t):return self.refs.get(c+'/'+t+'/native')
    def verify_media(self,path,needed=None):
        for c in sorted(needed or self.clips):
            p=pathlib.Path(path)/(c+'.mp4');r=self.receipts[c]
            need(p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],f'Frozen Stage2 clip missing/changed: {p}')
