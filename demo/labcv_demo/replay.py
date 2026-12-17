"""CPU replay and independent occurrence-level metric recomputation.
No model imports; reference annotations are loaded only for evaluation.
"""
from pathlib import Path
import json, zipfile, tarfile, re, math
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

CASES = {
 'P4_VALID_0003_01': 'Detailed reconstruction (original)',
 'P4_VALID_0007_03': 'Missing-step recovery (artificial corruption)',
 'P4_VALID_0024_01': 'Timing corrections (original)',
}

DEMO_CASE='P4_VALID_0010_02'
CASES[DEMO_CASE]='Lid-closure recovery and explicit correction (Demo example; epoch 3)'


def available_cases(assets):
    return {case: label for case,label in CASES.items() if case!=DEMO_CASE or (Path(assets)/'examples'/case/'metadata.json').is_file()}


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def find_archive(root, archive=None):
    """Explicit path first; otherwise prefer v5 across all supported locations."""
    import os
    root=Path(root).expanduser().resolve()
    override=archive or os.environ.get('LABCV_ASSETS')
    if override:
        p=Path(override).expanduser().resolve()
        if not p.is_file(): raise FileNotFoundError(f'Explicit asset archive does not exist: {p}')
        return p
    asset_root=Path(os.environ.get('LABCV_DATA_ROOT',str(root.parent/'assets'))).expanduser().resolve()
    folders=(asset_root/'archives',root,root.parent)
    names=('LabCV_demo_assets_private_v5_complete.zip','LabCV_demo_assets_private_v5.zip','LabCV_demo_assets_private_v4.zip','LabCV_demo_inputs_private.zip')
    return next((d/n for n in names for d in folders if (d/n).is_file()),None)


def _archive_cases(z, src):
    manifest=json.loads(z.read('asset_manifest.json'))
    declared={x['case_id'] for x in manifest['cases']}
    names=set(z.namelist())
    has_demo=f'examples/{DEMO_CASE}/metadata.json' in names
    if src.name.startswith('LabCV_demo_assets_private_v5') or DEMO_CASE in declared or has_demo:
        if not has_demo or DEMO_CASE not in declared or 'integrity.json' not in names:
            raise ValueError(f'Incomplete v5 archive: {src}')
        return set(CASES)
    return set(CASES)-{DEMO_CASE}


def _check_staged(assets, required):
    for case in CASES:
        if case in required:
            p,_,_=load_example(assets,case)
            replay(p)


def stage_inputs(root, archive=None):
    """Stage authorized inputs; upgrade v4 by adding only the verified fourth case."""
    import hashlib, tempfile
    root=Path(root).expanduser().resolve(); dest=root/'demo_assets'
    src=find_archive(root,archive)
    if (dest/'asset_manifest.json').is_file():
        required=set(available_cases(dest)) | {x['case_id'] for x in read(dest/'asset_manifest.json')['cases'] if x['case_id'] in CASES}
        if src:
            with zipfile.ZipFile(src) as z:
                required |= _archive_cases(z,src)
                if DEMO_CASE in required and DEMO_CASE not in available_cases(dest):
                    prefix=f'examples/{DEMO_CASE}/'; target=dest/'examples'/DEMO_CASE
                    if target.exists():raise FileExistsError(f'Incomplete demo case: {target}')
                    with tempfile.TemporaryDirectory(prefix='.labcv-stage-',dir=root) as tmp:
                        stage=Path(tmp); manifest=json.loads(z.read('integrity.json'))
                        names=[n for n in z.namelist() if n.startswith(prefix) and not n.endswith('/')]
                        if len(names)!=len(set(names)) or set(names)!={n for n in manifest if n.startswith(prefix)}:raise ValueError('Demo case inventory mismatch')
                        for n in names:
                            member=z.getinfo(n); p=stage/n
                            if not p.resolve().is_relative_to(stage.resolve()) or (member.external_attr>>16)&0o170000==0o120000:raise ValueError('Unsafe demo case member')
                            data=z.read(n)
                            if hashlib.sha256(data).hexdigest()!=manifest[n]:raise ValueError(f'Demo case digest mismatch: {n}')
                            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
                        p,_,_=load_example(stage,DEMO_CASE);b,e,_=replay(p);verify_case(b);verify_case(e);p.replace(target)
        _check_staged(dest,required)
        return dest
    if dest.exists(): raise FileExistsError(f'Incomplete asset directory: {dest}. Move it aside before staging.')
    if src is None: raise FileNotFoundError('Authorized asset archive missing. Place LabCV_demo_assets_private_v5_complete.zip in assets/archives/ or beside demo/, or set LABCV_ASSETS. See README.md.')
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.labcv-stage-',dir=root) as tmp:
        stage=Path(tmp)/'assets';stage.mkdir()
        with zipfile.ZipFile(src) as z:
            required=_archive_cases(z,src)
            names=set()
            for member in z.infolist():
                target=stage/member.filename
                if (not target.resolve().is_relative_to(stage.resolve()) or member.filename in names or (member.external_attr>>16)&0o170000==0o120000):
                    raise ValueError('Unsafe or duplicate archive member')
                names.add(member.filename)
            z.extractall(stage)
        if (stage/'integrity.json').is_file():
            manifest=read(stage/'integrity.json')
            actual={str(x.relative_to(stage)) for x in stage.rglob('*') if x.is_file() and x.name!='integrity.json'}
            if actual!=set(manifest): raise ValueError('Asset inventory differs from integrity manifest')
            for rel,digest in manifest.items():
                h=hashlib.sha256()
                with (stage/rel).open('rb') as f:
                    for block in iter(lambda:f.read(1<<20),b''): h.update(block)
                if h.hexdigest()!=digest:raise ValueError(f'Asset digest mismatch: {rel}')
        _check_staged(stage,required)
        stage.replace(dest)
    return dest

def results_archive(root, assets):
    """Find v4 aggregate archive, or the legacy v3 file."""
    folder=Path(assets)/'results'
    if all((folder/'validation'/group/'cases').is_dir() for group in ('B0','full-overview-step-00644')):return folder
    paths=[folder/'LabCV_Epoch5_Results.tar.gz',Path(root)/'LabCV_Epoch5_Results.tar.gz',Path(root).parent/'assets/archives/LabCV_Epoch5_Results.tar.gz']
    return next((p for p in paths if p.is_file()),None)

def load_example(assets, case_id):
    if case_id not in CASES: raise ValueError(f'Unknown example: {case_id}')
    p=Path(assets)/'examples'/case_id
    if not p.is_dir():raise FileNotFoundError(f'{case_id} requires the private v5 asset archive. Place it in assets/archives/ or use --assets.')
    m=read(p/'metadata.json'); x=read(p/'model_inputs/phase4_input.json')
    if x['example_id']!=case_id or m['case_id']!=case_id or x['interval']!=m['interval_seconds']: raise ValueError('Input identity mismatch')
    return p,m,x

def replay(p):
    p=Path(p); e=read(p/'evaluation_only'/('e3_case.json' if p.name==DEMO_CASE else 'e5_case.json')); b=read(p/'evaluation_only/b0_case.json'); ref=read(p/'evaluation_only/reference.json')
    if e['reference']!=ref or b['reference']['steps']!=ref['steps']: raise ValueError('Reference mismatch')
    return b,e,ref

def iou(a,b):
    x,y=a['time'];u,v=b['time']; i=max(0,min(y,v)-max(x,u))
    return i/(max(y,v)-min(x,u)) if i else 0.

def match(p,r,t=.5):
    n,m=len(p),len(r)
    if not n or not m:return []
    w=np.zeros((n+m,n+m));w[:n,:m]=-1; bonus=min(n,m)+1
    for i,a in enumerate(p):
        for j,b in enumerate(r):
            z=iou(a,b)
            if a['step']==b['step'] and z>=t:w[i,j]=bonus+z
    u,v=linear_sum_assignment(w,maximize=True)
    return [(int(i),int(j)) for i,j in zip(u,v) if i<n and j<m and w[i,j]>0]

def counts(p,r):return [sum((p&r).values()),sum(p.values()),sum(r.values())]
def words(s):return Counter(re.findall(r'\w+', (s or '').lower()))
def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(q[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=q
    return d[-1]

def compute(pred,ref):
    p=[x for x in pred if x['time'] is not None];r=[x for x in ref if x['time'] is not None]
    pairs=match(p,r); pm={i for i,j in pairs};rm={j for i,j in pairs}
    z={'n_pred':len(p),'n_ref':len(r),'matches':{str(t):len(match(p,r,t)) for t in (.3,.5,.7)},'seq_edits':edit([x['step'] for x in p],[x['step'] for x in r]),'seq_den':max(len(p),len(r)),'object_counts':[0,0,0],'description_counts':[0,0,0]}
    for field,key,fn in [('objects','object_counts',lambda x:Counter(x or [])),('desc','description_counts',words)]:
        for i,j in pairs:
            if r[j][field] is not None:z[key]=[a+b for a,b in zip(z[key],counts(fn(p[i][field]),fn(r[j][field])))]
        for j,b in enumerate(r):
            if j not in rm:z[key][2]+=sum(fn(b[field]).values())
        for i,a in enumerate(p):
            if i not in pm:z[key][1]+=sum(fn(a[field]).values())
    return z

def f1(m,p,r):return 2*m/(p+r) if p+r else None

def aggregate(scores):
    s=lambda k:sum(x[k] for x in scores);p,r=s('n_pred'),s('n_ref')
    out={f'Step F1 @ {t}':f1(sum(x['matches'][str(t)] for x in scores),p,r) for t in (.3,.5,.7)}
    out['Object F1']=f1(*[sum(x['object_counts'][i] for x in scores) for i in range(3)])
    out['Description token F1']=f1(*[sum(x['description_counts'][i] for x in scores) for i in range(3)])
    out['Sequence edit similarity']=1-s('seq_edits')/max(1,s('seq_den'))
    return out

def verify_case(c):
    z=compute(c['prediction'],c['reference']['steps'])
    for k,v in z.items():
        if c['score'][k]!=v:raise ValueError(f"Archived score mismatch {c['example_id']} {k}: {v} != {c['score'][k]}")
    return z

def aggregate_archive(path):
    """Recompute six metrics from all 272 parsed B0/E5 case logs, not metrics.json."""
    groups={'B0':{},'E5':{}}
    path=Path(path)
    locations=[('B0','validation/B0/cases/'),('E5','validation/full-overview-step-00644/cases/')]
    def add(group,c):
        key=c['example_id']
        if key in groups[group]:raise ValueError('Duplicate case')
        groups[group][key]=c
    if path.is_dir():
        for group,prefix in locations:
            for f in sorted((path/prefix).glob('*.json')):add(group,read(f))
    else:
        with tarfile.open(path,'r:gz') as tar:
            for m in tar:
                for group,prefix in locations:
                    if m.isfile() and m.name.startswith(prefix) and m.name.endswith('.json'):
                        add(group,json.load(tar.extractfile(m)))
    if len(groups['B0'])!=136 or set(groups['B0'])!=set(groups['E5']):raise ValueError('Expected paired 136 cases')
    for k in groups['B0']:
        if groups['B0'][k]['reference']['steps']!=groups['E5'][k]['reference']['steps']:raise ValueError('Paired references differ')
    return {g:aggregate([verify_case(c) for c in cases.values()]) for g,cases in groups.items()}
