import csv, hashlib, json, os, pathlib, subprocess, collections, math, shutil
HERE=pathlib.Path(__file__).resolve().parent
INPUT=HERE/'inputs'
FIELDS=('verb','manipulated_object','affected_object','hand_side')
def read(p): return json.loads(pathlib.Path(p).read_text())
CFG=read(HERE/'config.json')
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def write(p,obj):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(p)
def csvwrite(p,rows,fields=None):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows);fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def csvread(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def verify_inputs():
    for n,h in read(HERE/'INPUT_SHA256.json').items():need(sha(HERE/n)==h,'Frozen input changed: '+n)
    clips=read(INPUT/'clips.json');native=read(INPUT/'native.json')
    need(set(clips)==set(native) and len(clips)==90,'Panel mismatch')
    need(collections.Counter(x[0] for x in clips)=={'E':60,'S':30},'Panel coverage')
    need(len({x['video_id'] for x in clips.values()})==30,'Recording coverage')
    need(read(INPUT/'panel_manifest.json')['split']=='validation','Wrong split')
    return clips,native
def check_space(path,needed=0):
    free=shutil.disk_usage(path).free
    need(free>=needed+CFG['reserve_gib']*2**30,f'Insufficient space: free {free/2**30:.2f} GiB, need {needed/2**30:.2f} GiB plus reserve {CFG["reserve_gib"]} GiB')
def probe(p):
    r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_frames,duration,start_time:format=duration,start_time','-of','json',str(p)],check=True,capture_output=True,text=True)
    x=json.loads(r.stdout);s=x['streams'][0];f=x['format']
    duration=float(s.get('duration') or f['duration']);need(math.isfinite(duration) and duration>0,'Invalid duration: '+str(p))
    return dict(width=s['width'],height=s['height'],fps=s['avg_frame_rate'],frames=s.get('nb_frames'),duration=duration,start_time=s.get('start_time',f.get('start_time')))
def safe_child(root,path):
    p=(root/path).resolve();need(p.is_relative_to(root.resolve()),'Path outside TPV root: '+str(path));return p
def file_receipt(p):return {'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)}
