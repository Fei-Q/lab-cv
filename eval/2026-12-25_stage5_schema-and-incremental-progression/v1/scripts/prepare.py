"""CPU-only freeze of validation recordings, contiguous windows and matched media."""
from util import *
import argparse,random
from fractions import Fraction
def select(assets,seed=CFG['seed']):
    rng=random.Random(seed);groups=collections.defaultdict(list)
    for r in sorted(assets,key=lambda r:r['id']):
        if r['duration']>=CFG['window_s']*CFG['windows']+1:
            groups[r['protocol']].append(r)
    need(set(groups)=={f'{i:02d}' for i in range(1,8)},'Missing eligible protocol; do not silently change panel')
    for rows in groups.values():rng.shuffle(rows)
    order=sorted(groups);rng.shuffle(order);picked=[];used=collections.Counter()
    while len(picked)<CFG['recordings']:
        for proto in order:
            if len(picked)==CFG['recordings']:break
            candidates=groups[proto]
            if not candidates:continue
            r=min(candidates,key=lambda r:used[r['participant']]);candidates.remove(r);picked.append(r);used[r['participant']]+=1
    return picked
def jobs(windows):
    result=[]
    for w in windows:
        for f in CFG['representations']:
            result.append(dict(id=f'{w["id"]}/{f}/independent',window=w['id'],recording=w['recording'],index=w['index'],offset=w['offset'],representation=f,condition='independent',cap=CFG['cap'],nframes=CFG['window_s']*CFG['fps'],expected_visual_tokens=CFG['window_s']*CFG['fps']//2*(CFG['canvas']//16)**2//4))
    for w in windows:
        if w['index']==0:continue
        for f in CFG['history_formats']:
            result.append(dict(id=f'{w["id"]}/{f}/history',window=w['id'],recording=w['recording'],index=w['index'],offset=w['offset'],representation=f,condition='history',cap=CFG['cap'],nframes=CFG['window_s']*CFG['fps'],expected_visual_tokens=CFG['window_s']*CFG['fps']//2*(CFG['canvas']//16)**2//4))
    return result
def code_hashes():
    return {str(p.relative_to(HERE)):sha(p) for p in sorted([*HERE.glob('*.py'),HERE/'config.json',HERE/'INPUT_SHA256.json',* (HERE/'vendor/stage1').glob('*.py'),HERE/'vendor/stage1/config.json'])}
def prepare(source,run):
    verify_inputs();run.mkdir(parents=True,exist_ok=True);check_space(run)
    source=source.resolve();need(source.is_dir(),'Missing validation video path')
    assets=read(INPUT/'sources.json')['assets'];records=[]
    for old,receipt in sorted(assets.items()):
        name=pathlib.Path(old).name
        if not name.endswith('.mp4'):continue
        p=source/name
        need(p.is_file() and p.stat().st_size==receipt['bytes'],'Missing/changed validation source '+str(p))
        q=probe(p);rid=p.stem;parts=rid.split('_')
        records.append(dict(id=rid,participant=parts[0],protocol=parts[1],source=str(p),expected_sha=receipt['sha256'],**q))
    need(len(records)==30,'Stage2 validation inventory must contain exactly 30 recordings')
    picked=select(records);rng=random.Random(CFG['seed']+1);windows=[];chosen=[]
    for r in picked:
        need(sha(r['source'])==r['expected_sha'],'Source checksum mismatch '+r['id'])
        # Uniform integer-second anchor; no use of annotations, model results or outcome labels.
        start=rng.randrange(0,math.floor(r['duration']-CFG['window_s']*CFG['windows'])+1)
        chosen.append(dict(r,anchor_s=start))
        for i in range(CFG['windows']):
            off=i*CFG['window_s'];windows.append(dict(id=f'{r["id"]}_w{i}',recording=r['id'],index=i,offset=off,source=r['source'],start=start+off,duration=CFG['window_s']))
    manifest=dict(split='validation',seed=CFG['seed'],rule='protocol round-robin; favor lower participant count; random tie order; uniformly selected contiguous integer-second anchor; no annotation use',selected=chosen,windows=windows,eligible_inventory=records)
    source_file=run/'source_manifest.json'
    if source_file.exists():need(read(source_file)==manifest,'Changed sources or selection; use new run')
    else:write(source_file,manifest)
    media_dir=run/'media';media_dir.mkdir(exist_ok=True);mp=run/'media_manifest.json';media=read(mp) if mp.exists() else {}
    for w in windows:
        key=w['id'];p=media_dir/(key+'.mp4')
        if key in media:
            need(p.is_file() and sha(p)==media[key]['sha256'],'Existing media changed '+key);continue
        check_space(run);tmp=p.with_suffix('.tmp.mp4');c=CFG['canvas'];fps=CFG['fps'];n=round(w['duration']*fps)
        vf=f'setpts=PTS-STARTPTS,fps={fps},scale={c}:{c}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={c}:{c}:(ow-iw)/2:(oh-ih)/2,setsar=1'
        subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-ss',str(w['start']),'-i',w['source'],'-t',str(w['duration']),'-map','0:v:0','-vf',vf,'-frames:v',str(n),'-an','-threads','2','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',str(tmp)],check=True)
        q=probe(tmp);need(q['width']==q['height']==c and int(q['frames'] or 0)==n and Fraction(q['fps'])==fps,'Invalid media '+key+str(q))
        tmp.replace(p);media[key]={**file_receipt(p),**q,**w};write(mp,media);print(f'{len(media)}/{len(windows)} {key}',flush=True)
    need(set(media)=={w['id'] for w in windows},'Unexpected media')
    plan={'schema':CFG['schema'],'source_sha':sha(source_file),'media_sha':sha(mp),'code_sha':code_hashes(),'models':CFG['models'],'jobs':jobs(windows),'windows':windows,'preflight_recording':chosen[0]['id']}
    dest=run/'plan.json'
    if dest.exists():need(read(dest)==plan,'Changed plan; use new run')
    else:write(dest,plan)
    review=run/'reference_windows.csv'
    if not review.exists():csvwrite(review,[dict(window=w['id'],clip=media[w['id']]['path'],source=w['source'],source_start=w['start'],duration=w['duration'],complete_review='',reference_fact_count='',notes='') for w in windows])
    facts=run/'reference_facts.csv'
    if not facts.exists():csvwrite(facts,[],['window','fact_id','start_local','end_local','operation','target_or_subject','other_role','observability','notes'])
    print('Selected:',[(r['id'],r['anchor_s']) for r in chosen])
    print('Windows:',len(windows),'jobs per model:',len(plan['jobs']),'total:',len(plan['jobs'])*len(CFG['models']))
    print('PLAN SHA256:',sha(dest))
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--source',type=pathlib.Path,default=pathlib.Path(CFG['source']));p.add_argument('--run',type=pathlib.Path,default=pathlib.Path(CFG['run']));a=p.parse_args();prepare(a.source,a.run.resolve())
if __name__=='__main__':main()
