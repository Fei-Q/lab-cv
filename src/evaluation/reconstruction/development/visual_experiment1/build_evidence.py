"""CPU-only source adapters and candidate-driven grouping. No GT in evidence construction."""
import collections, hashlib, json, math, os, re, tarfile
from pathlib import Path

def load(p): return json.loads(Path(p).read_text())
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def overlap(r,s,e): return max(0.,min(r['end_s'],e)-max(r['start_s'],s))
def tiou(a,b):
    i=overlap(a,b['start_s'],b['end_s']); return i/(a['end_s']-a['start_s']+b['end_s']-b['start_s']-i) if i else 0.
def sec(x): return round(float(x),6)
def ordered(rs):return sorted(rs,key=lambda r:(r['start_s'],r['end_s'],str(r.get('id',''))))
def compact_row(r):return {k:r[k] for k in r if k!='source_ref'}

def index_files(base):
    """Index only existing filenames, exclude model weights and test directories."""
    ix=collections.defaultdict(list)
    skip={'hf_cache','media','decoded_rgb','checkpoints','__pycache__','phase1','phase2','execution','test','testing','test_targets','.git'}
    for d,ds,fs in os.walk(base):
        ds[:]=sorted(x for x in ds if x not in skip and not x.startswith(('env_','checkpoint-')) and not x.lower().startswith('test_'))
        for f in fs: ix[f].append(Path(d)/f)
    return ix

def find(ix,name,prefer=None):
    paths=ix.get(name,[])
    if prefer:
        pp=[p for p in paths if prefer in p.parts]
        if pp: paths=pp
    if not paths: raise FileNotFoundError(name+' not found on disk; supply explicit source paths')
    return sorted(paths,key=lambda p:(len(p.parts),str(p)))[0]

def read_cache(ix, model, vids, archive=None, transform=lambda raw,vid:raw,allow_missing=False):
    """Read existing extracted JSON or stream archives. Never read test members."""
    filename={'actionformer':'candidates_all.json','mstcn':'segments_steps_only.json'}[model]
    result={}; provenance={}; vids=set(vids)
    for p in ix.get(filename,[]):
        v=p.parent.name
        if v not in vids or model not in p.parts or v in result: continue
        raw=p.read_bytes();result[v]=transform(json.loads(raw),v);provenance[v]={'path':str(p),'sha256':hashlib.sha256(raw).hexdigest()}
    if archive is not None: archives=[Path(archive)]
    else:
        archives=sorted({p for name,ps in ix.items() if model in name.lower() and ('tar' in name.lower()) and 'test' not in name.lower() for p in ps},key=lambda p:(len(p.parts),str(p)))
    for p in archives:
        if vids<=result.keys():break
        print(f'Reading {model} archive {p}',flush=True)
        with tarfile.open(p,'r|*') as t:
            for m in t:
                parts=Path(m.name).parts
                if not m.isfile() or len(parts)<3 or parts[-1]!=filename or parts[-3]!=model:continue
                v=parts[-2]
                if v not in vids or v in result:continue
                raw=t.extractfile(m).read();result[v]=transform(json.loads(raw),v);provenance[v]={'archive':str(p),'member':m.name,'sha256':hashlib.sha256(raw).hexdigest()}
                if vids<=result.keys():break
    missing=sorted(vids-result.keys())
    if missing and not allow_missing:raise FileNotFoundError(f'{model} missing {len(missing)} development recordings: {missing[:10]}. Supply an archive or extracted cache root.')
    return result,provenance

def normalize_af(rows, components):
    out=[]
    for a in rows:
        if a['prediction_head']!='atomic_operation' or not a['temporal_interval_valid'] or a['end_s']<=a['start_s']:continue
        if a['score_native']<.2:continue
        c=components[a['label_native']]
        if c['id']!=a['native_class_id']:raise ValueError('ActionFormer class crosswalk mismatch')
        out.append({'id':a['candidate_id'],'start_s':sec(a['start_s']),'end_s':sec(a['end_s']),**{k:c[k] for k in ('verb','manipulated_object','affected_object')},'score_native':round(a['score_native'],4)})
    return ordered(out)

def normalize_ms(raw,vid):
    if raw['video_id']!=vid:raise ValueError('MS-TCN recording mismatch')
    return ordered([{'id':r['id'],'label':r['label'],'start_s':sec(r['start_s']),'end_s':sec(r['end_s']),'score_native':round(r['mean_softmax_score'],4)} for r in raw['segments'] if r['end_s']>r['start_s']])

def windows(ms,af,duration):
    """Deterministic proposals from MS-TCN and gaps. No SOP order enforcement.
    Partition by 1–4 neighboring predicted steps, target <=80s where possible;
    add gap proposals with action candidates. Long individual steps are retained.
    """
    real=[r for r in ms if r['label']!='background' and overlap(r,0,duration)>0]
    wins=set()
    for i,a in enumerate(real):
        for n in (1,2,3,4):
            if i+n>len(real):break
            group=real[i:i+n];s=max(0,group[0]['start_s']-1.0);e=min(duration,max(r['end_s'] for r in group)+1.0)
            if n>1 and e-s>80:break
            if e-s>=.25:wins.add((sec(s),sec(e)))
    end=0.
    for r in real+[{'start_s':duration,'end_s':duration}]:
        if r['start_s']-end>=1.0:
            s=max(0,end);e=min(duration,r['start_s'])
            # Cover activity-containing gaps and a sample of otherwise unexplained gaps.
            if any(overlap(a,s,e)>0 for a in af) or e-s>=3:
                for left in range(max(1,math.ceil((e-s)/60))):
                    x=s+left*60;y=min(e,x+60)
                    if y-x>=.25:wins.add((sec(x),sec(y)))
        end=max(end,r['end_s'])
    return sorted(wins)

def local_evidence(ms,af,s,e):
    m=[r for r in ms if overlap(r,s,e)>0]
    a=[r for r in af if overlap(r,s,e)>0]
    # Allocate slots by temporal bins before ranking so longer windows do not
    # lose all lower-score intervals to one dense region. Preserve original IDs.
    bins=collections.defaultdict(list)
    for r in a:
        b=min(7,max(0,int(8*(max(s,r['start_s'])-s)/(e-s))))
        bins[b].append(r)
    for b in bins:bins[b].sort(key=lambda r:(-r['score_native'],r['id']))
    keep=[]
    while len(keep)<48 and any(bins.values()):
        for b in sorted(bins):
            if bins[b] and len(keep)<48:keep.append(bins[b].pop(0))
    keep=ordered(keep)
    groups=[{'step_candidate_id':r['id'],'action_ids':[a['id'] for a in keep if overlap(a,r['start_s'],r['end_s'])>0]} for r in m]
    assigned={i for g in groups for i in g['action_ids'] if next(r for r in m if r['id']==g['step_candidate_id'])['label']!='background'}
    return {'step_candidates':m,'atomic_candidates':keep,'groups':groups,'unassigned_action_ids':[a['id'] for a in keep if a['id'] not in assigned],'atomic_candidates_eligible':len(a),'atomic_candidates_retained':len(keep)}
