"""Freeze original V1 validation windows, native candidate evidence, references and exact CFR RGB."""
from util import *
import sys,argparse
sys.path.insert(0,str(HERE/'vendor/native'))
import core,visual_media as vm,prepare_corrections as pc
def code_hashes():
    return {str(p.relative_to(HERE)):sha(p) for p in sorted([*HERE.glob('*.py'),HERE/'config.json',HERE/'INPUT_SHA256.json'])}
def freeze(path,data):
    if path.exists():need(read(path)==data,'Frozen file changed: '+str(path))
    else:write(path,data)
def jobs(windows):
    result=[]
    for w in windows:
        for fmt in CFG['representations']:
            result.append(dict(id=f'{w["id"]}/{fmt}/independent',window=w['id'],recording=w['recording'],index=w['index'],representation=fmt,condition='independent',cap=CFG['cap'],expected_visual_tokens=20736))
    for w in windows:
        if w['index']==0:continue
        for fmt in CFG['history_formats']:
            result.append(dict(id=f'{w["id"]}/{fmt}/history',window=w['id'],recording=w['recording'],index=w['index'],representation=fmt,condition='history',cap=CFG['cap'],expected_visual_tokens=20736))
    return result
def phase_jobs(plan,phase):
    if phase=='full':return plan['jobs']
    return [j for j in plan['jobs'] if j['recording'] in plan['pilot_recordings'] and j['index']<2]
def get_annotation(root,vid,expected):
    candidates=sorted(root.rglob(vid+'.txt'))
    same=[p for p in candidates if sha(p)==expected]
    need(same,'Missing exact Stage2 annotation '+vid+' in '+str(root)+'; use --annotations with original validation annotation directory')
    return same[0]
def prepare(v1,run,source,annotations):
    verify_inputs();run.mkdir(parents=True,exist_ok=True);check_space(run)
    old=read(v1/'plan.json');oldsource=read(v1/'source_manifest.json')
    need(old['schema']=='labcv.stage5.v1' and oldsource['split']=='validation' and old['source_sha']==sha(v1/'source_manifest.json'),'V1 plan source receipt mismatch')
    windows=old['windows'];need(windows==oldsource['windows'] and len(windows)==24 and len({w['recording'] for w in windows})==8,'Invalid V1 panel')
    recids=list(dict.fromkeys(w['recording'] for w in windows))
    for vid in recids:
        ww=[w for w in windows if w['recording']==vid]
        need([w['index'] for w in ww]==[0,1,2] and all(w['duration']==24 and w['start']==ww[0]['start']+24*i and w['id']==f'{vid}_w{i}' for i,w in enumerate(ww)),'Noncontiguous V1 windows')
    sp=read(INPUT/'specialists.json');src=read(INPUT/'sources.json');assets={pathlib.Path(k).stem:v for k,v in src['assets'].items()}
    need(sp['split']=='validation' and set(sp['records'])==set(assets) and sp['af_checkpoint']=='20498a7a50ca028439c8320af73d60525097e38d5ea1e3555b4df3a1ed397fb4' and sp['ms_checkpoint']=='54332a08f8be319ee81f0e2e98fc04c69dc467468d58a37501499f1e6e27e6df','Invalid specialist provenance')
    vocab=read(HERE/'vendor/native/reference/finebio_vocabulary_v1.json')['namespaces'];protocols=read(HERE/'vendor/native/reference/protocols.json')
    evidence={};refs={};receipts={};media={};media_path=run/'media_manifest.json'
    previous=read(media_path) if media_path.exists() else {}
    for vid in recids:
        # All sources must match previously frozen Stage2 receipts. Only validation assets allowed.
        p=(source/(vid+'.mp4')).resolve();a=assets[vid];need(p.is_file() and p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],'Changed source '+vid)
        info=vm.probe(p);r=sp['records'][vid];n=info['native_frames'];need(n==r['native_frames'],'Native frame counts differ '+vid);d=n/core.F
        ann=get_annotation(annotations,vid,src['annotations'][vid]);steps,acts,bg=core.read_annotations(ann,d,vocab)
        rec=dict(vid=vid,n=n,duration=d,steps=steps,acts=acts,bg=bg)
        for typ in ('ms','af'):
            rec[typ]=[dict(z,start_s=max(0,z['start_s']),end_s=min(d,z['end_s'])) for z in r[typ] if min(d,z['end_s'])>max(0,z['start_s'])]
        ww=[w for w in windows if w['recording']==vid]
        receipts[vid]=dict(source=str(p),source_sha256=a['sha256'],annotation=str(ann),annotation_sha256=src['annotations'][vid],native_frames=n,raw_af_sha256=r['raw_af_sha256'],raw_ms_sha256=r['raw_ms_sha256'])
        frames_by={}
        for w in ww:
            s=w['start'];e=s+w['duration'];need(0<=s<e<=d,'Window outside source '+w['id'])
            view=core.edit_view(rec,{'s':s,'e':e},'original')
            ev,_=core.evidence(view['ms'],view['af'],s,e,96)
            inp=dict(protocol=protocols['protocol_'+vid.split('_')[1]],recording_duration_s=core.sec(d),interval=[s,e],**ev,spatial={'status':'unavailable','reason':'No spatial evidence supplied'})
            y,meta=core.targets(view);prov=dict(base_id=w['id'],video_id=vid,condition='original',view='original',reference=meta)
            t,audit=pc.derive(inp,{'target':y},prov)
            evidence[w['id']]=inp;refs[w['id']]=dict(input_window=w['id'],target=t,provenance=prov,correction_target=dict(target=t,correction_supervision_mask=[not z['weak'] for z in audit['corrections']]))
            fr=vm.frame_plan(dict(window=[s,e],timeline=view['tm']),4)
            need(len(fr)==96,'Unexpected frame count '+w['id']);frames_by[w['id']]=fr
        # Decode one recording once using the original exact CFR source-frame selection.
        folder=run/'rgb'/vid;want=sorted({f['source'] for fr in frames_by.values() for f in fr})
        check_space(run,0 if (folder/'frames.rgb').exists() else len(want)*768*576*3)
        receipt=vm.decode(p,info,want,768,576,folder,a['sha256'])
        for w in ww:
            fr=frames_by[w['id']]
            media[w['id']]=dict(path=str(folder/'frames.rgb'),sha256=receipt['rgb_sha256'],bytes=(folder/'frames.rgb').stat().st_size,indices=want,frames=fr,timeline_frames=n,width=768,height=576,fps=4,interval=[w['start'],w['start']+24],source=str(p))
            if w['id'] in previous:need(previous[w['id']]==media[w['id']],'Media changed '+w['id'])
        print('Prepared',vid,[(w['id'],w['start']) for w in ww],flush=True)
    freeze(run/'model_inputs.json',evidence);freeze(run/'references_evaluator_only.json',refs);freeze(media_path,media);freeze(run/'source_manifest.json',dict(split='validation',v1_plan_sha=sha(v1/'plan.json'),v1_source_sha=sha(v1/'source_manifest.json'),records=receipts,windows=windows))
    # First three recordings in the frozen seed-42 order; no performance-based selection.
    plan=dict(schema=CFG['schema'],code_sha=code_hashes(),files={n:sha(run/n) for n in ('model_inputs.json','references_evaluator_only.json','media_manifest.json','source_manifest.json')},jobs=jobs(windows),windows=windows,models=CFG['models'],pilot_recordings=recids[:3])
    freeze(run/'plan.json',plan)
    print('Pilot',len(phase_jobs(plan,'preflight')),'jobs/model; full',len(plan['jobs']),'jobs/model; default full E5 only')
    print('PLAN SHA256:',sha(run/'plan.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--v1',type=pathlib.Path,default=pathlib.Path(CFG['v1']));p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));p.add_argument('--source',type=pathlib.Path,default=pathlib.Path(CFG['source']));p.add_argument('--annotations',type=pathlib.Path,default=pathlib.Path(CFG['annotations']));a=p.parse_args()
    prepare(a.v1.resolve(),a.run.resolve(),a.source.resolve(),a.annotations.resolve())
