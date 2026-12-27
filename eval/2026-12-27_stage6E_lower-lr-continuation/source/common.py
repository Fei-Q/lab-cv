"""Shared Stage 6A utilities. CPU only."""
import hashlib, json, math, os, re, subprocess, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())
PROMPT=('Watch the video and report meaningful laboratory events that are visually supported. '
        'Use concise action descriptions with the relevant objects and relationships. '
        'Do not assume a protocol was followed or infer liquid transfer, quantities, identities or outcomes without evidence. '
        'Distinguish preparation, use and putting equipment down. Preserve repeated and overlapping events. '
        'Use clip-relative seconds, sorted by start time. For events crossing a clip boundary report only the visible interval. '
        'Return only a JSON array of records [[start,end],"event description"], with no markdown. '
        'Example syntax: [[[0.8,1.6],"Pick up pipette"]]. Return [] if no meaningful event can be identified.')
ID_RE=re.compile(r'(?<![A-Za-z0-9])(P\d{2}_\d{2}_\d{2})(?![A-Za-z0-9])',re.I)
def need(cond,msg):
    if not cond: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(compact(x).encode()).hexdigest()
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def atomic(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,t=tempfile.mkstemp(dir=p.parent,prefix='.'+p.name)
    try:
        with os.fdopen(fd,'w') as f:f.write(s)
        os.replace(t,p)
    finally:
        if os.path.exists(t):os.unlink(t)
def write(p,x):atomic(p,json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write_rows(p,x):atomic(p,''.join(compact(r)+'\n' for r in x))
def code_hash():
    # Explicit scientific/execution dependencies. Monitor and unrelated files cannot alter experiment identity.
    paths=['audit.py','build.py','common.py','compare.py','config.json','focus.py','gpu.py','label_cleanup.py','prepare.py','report.py','run_queue.py','reference/finebio_vocabulary_v1.json']
    return digest({name:sha(HERE/name) for name in paths})
def valid_events(x,d):
    if not isinstance(x,list):return False
    prev=-1.
    for r in x:
        if not isinstance(r,list) or len(r)!=2 or not isinstance(r[0],list) or len(r[0])!=2 or not isinstance(r[1],str) or not r[1].strip():return False
        a,b=r[0]
        if any(type(t) not in (int,float) or not math.isfinite(t) for t in (a,b)):return False
        if not (0<=a<b<=d+1e-6 and a>=prev):return False
        prev=a
    return True
def probe(p):
    z=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,duration,start_time:format=duration','-of','json',str(p)]))
    v=z['streams'][0]
    return dict(duration=float(v.get('duration') or z['format']['duration']),width=v['width'],height=v['height'],fps=v['avg_frame_rate'],start=float(v.get('start_time',0)))
def stat_receipt(p):
    s=Path(p).stat();return dict(path=str(Path(p).resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns)
def verify_stat(r):
    p=Path(r['path']);need(p.is_file() and stat_receipt(p)==r,'Source media changed: '+str(p))
def load_plan(run,approval=None):
    p=Path(run)/'plan.json';z=read(p)
    if approval is not None:need(approval==sha(p),'Plan SHA mismatch')
    need(z['code_hash']==code_hash(),'Package code/config changed; prepare a fresh run')
    for name,value in z['files'].items():need(sha(Path(run)/name)==value,'Frozen input changed: '+name)
    if 'initial_adapter' in z:
        init=z['initial_adapter'];p=Path(init['path'])
        need(sha(Path(init['parent_run'])/'plan.json')==init['parent_plan_sha'],'Parent plan changed')
        for f,h in init['hashes'].items():need(sha(p/f)==h,'Initial adapter changed: '+f)
        need(read(p.parent/'receipt.json')==dict(step=init['step'],plan_sha=init['parent_plan_sha']),'Initial receipt changed')
    return z
