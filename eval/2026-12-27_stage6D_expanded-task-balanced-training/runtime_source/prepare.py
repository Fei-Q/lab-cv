"""Select windows, export review batches, and finalize only after review/explicit acceptance."""
import argparse, collections as C, random, shutil, zipfile
from common import *
from audit import choose
from label_cleanup import refine_case
def create_case(w,v,audit):
    m=audit['media'][w['vid']][v]
    return dict(id=w['window_id']+'_'+v,window_id=w['window_id'],vid=w['vid'],split=w['split'],protocol=w['protocol'],view=v,
                window=w['window'],duration=w['duration'],origin=w['origin'],kind=w['kind'],target=w['target'],provenance=w['provenance'],media=m,
                annotation=audit['annotations'][w['vid']],label_status='weak_annotation_unverified')
def summaries(cases):
    return dict(examples=len(cases),windows=len({x['window_id'] for x in cases}),trials=len({x['vid'] for x in cases}),views=dict(C.Counter(x['view'] for x in cases)),protocols=dict(C.Counter(x['protocol'] for x in cases)),status=dict(C.Counter(x['label_status'] for x in cases)),mean_events=round(sum(len(x['target']) for x in cases)/max(1,len(cases)),2))
def select(run,train_count,valid_count):
    need(not (run/'plan.json').exists(),'Frozen plan already exists')
    audit=read(run/'audit.json');rng=random.Random(CFG['seed'])
    allcases={};review=[]
    for split,count,review_n in [('train',train_count,CFG['review_train_windows']),('valid',valid_count,CFG['review_valid_windows'])]:
        pool=rows(run/f'{split}_candidates.jsonl')
        wins=choose(pool,count,CFG['seed']+(split=='valid'))
        need(wins,f'No {split} eligible windows. Upload TPV footage and rerun audit.')
        need(len({w['protocol'] for w in wins})==7,f'{split} not all seven protocols available; see audit, complete uploads before training.')
        # One TPV per underlying window; add FPV to 1/3 of windows for ~75:25 examples.
        av=[w for w in wins if 'FPV' in audit['media'][w['vid']]]
        rng.shuffle(av);nfpv=round(len(wins)*(1-CFG['tpv_fraction'])/CFG['tpv_fraction'])
        fpv_ids={w['window_id'] for w in av[:nfpv]}
        chosen=[];counts=C.Counter()
        for w in wins:
            vs=[v for v in CFG['camera_ids'] if v in audit['media'][w['vid']]]
            v=min(vs,key=lambda k:(counts[k],rng.random()));counts[v]+=1
            chosen.append(create_case(w,v,audit))
            if w['window_id'] in fpv_ids:chosen.append(create_case(w,'FPV',audit))
        allcases[split]=chosen
        # Sample from actual selected windows, plus annotation-empty candidates for review ONLY.
        # Reviewed empty clips may become supervised negatives, unreviewed ones do not.
        nempty=min(6,review_n//6)
        selected=choose(wins,review_n-nempty,CFG['seed']+17)
        empty=choose([x for x in pool if not x['target']],nempty,CFG['seed']+18,allow_empty=True)
        bywin=C.defaultdict(list)
        for x in chosen:bywin[x['window_id']].append(x)
        for w in selected+empty:
            vvs=audit['media'][w['vid']]
            # Review primary planned TPV view, plus synchronized FPV where possible.
            primary=next((x['view'] for x in bywin[w['window_id']] if x['view']!='FPV'),None)
            if primary is None:primary=next(v for v in CFG['camera_ids'] if v in vvs)
            review.append(create_case(w,primary,audit))
            if 'FPV' in vvs:review.append(create_case(w,'FPV',audit))
    for k,v in allcases.items():write_rows(run/f'{k}_selected.jsonl',v)
    write_rows(run/'review_cases.jsonl',review)
    print(json.dumps({k:summaries(v) for k,v in allcases.items()},indent=2))
    print(f'Review: {len(review)} camera clips across {len({x["window_id"] for x in review})} underlying windows. No negatives enter unreviewed training.')
def vf(m,fps,edge):
    # Preserve aspect ratio; only pad to a multiple of 32, never stretch.
    w,h=m['width'],m['height'];r=min(1,edge/max(w,h))
    w,h=max(2,round(w*r/2)*2),max(2,round(h*r/2)*2)
    pw,ph=math.ceil(w/32)*32,math.ceil(h/32)*32
    return f'fps={fps},scale={w}:{h},pad={pw}:{ph}:(ow-iw)/2:(oh-ih)/2',pw,ph
def make_clip(x,out):
    verify_stat({k:x['media'][k] for k in ('path','size','mtime_ns')})
    f,w,h=vf(x['media'],CFG['fps'],CFG['long_edge']);out.parent.mkdir(parents=True,exist_ok=True)
    cmd=['ffmpeg','-nostdin','-v','error','-y','-ss',str(x['window'][0]),'-i',x['media']['path'],'-t',str(x['duration']),'-an','-vf',f,'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    subprocess.run(cmd,check=True)
    z=probe(out);need(abs(z['duration']-x['duration'])<=.5,f'Clip duration mismatch {out}')
def review_export(run,batch,first_only=False):
    review=rows(run/'review_cases.jsonl');out=run/'review_exports';out.mkdir(exist_ok=True)
    # Batches by underlying window; keep synchronized views together.
    groups=C.defaultdict(list)
    for x in review:groups[x['window_id']].append(x)
    batches=[]
    for split in ('train','valid'):
        gg=[g for g in groups.values() if g[0]['split']==split]
        for start in range(0,len(gg),batch):batches.append((split,start//batch+1,[r for g in gg[start:start+batch] for r in g]))
    for split,k,part in batches:
        if first_only and k!=1:continue
        d=out/f'batch_{split}_{k:02d}';d.mkdir(exist_ok=True)
        blind=[];key=[]
        for x in part:
            f=d/'clips'/f'{x["id"]}.mp4'
            receipt=f.with_suffix('.receipt.json');signature=digest(dict(media=x['media'],window=x['window'],fps=CFG['fps'],edge=CFG['long_edge']))
            if not f.is_file() or not receipt.is_file() or read(receipt).get('source')!=signature or read(receipt).get('sha256')!=sha(f):
                make_clip(x,f);write(receipt,dict(source=signature,sha256=sha(f)))
            blind.append({k:x[k] for k in ('id','window_id','split','view','duration')}|dict(clip=f'clips/{f.name}',clip_sha256=sha(f)))
            key.append({k:x[k] for k in ('id','vid','window','target','provenance','label_status')})
        write(d/'blind_manifest.json',blind);write(d/'candidate_targets.json',key)
        write(d/'review_template.json',[dict(id=x['id'],decision='pending',events=None,notes='') for x in part])
        (d/'REVIEW.txt').write_text('Inspect clips before candidate targets. Set decision to reviewed or reject; for reviewed, supply a complete list of supported [[start,end],description] events, including [] only if no meaningful event is observable. Use reject for ambiguous/incomplete review. Notes identify occlusion, uncertain timing or sync. Clip-relative seconds. Do not infer absent events from annotation gaps.\n')
        z=out/f'stage6a_review_{split}_{k:02d}.zip'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
            for q in sorted(d.rglob('*')):
                if q.is_file():f.write(q,q.relative_to(d))
        print(z,z.stat().st_size,flush=True)
    # Small CPU audit handoff; no full candidate manifests needed.
    z=out/'stage6a_cpu_audit.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
        for name in ('audit.json','review_cases.jsonl','train_selected.jsonl','valid_selected.jsonl'):f.write(run/name,name)
    print(z,z.stat().st_size)
def finalize(run,review_paths,accept_weak,accept_coarse=False):
    need(not (run/'plan.json').exists(),'Frozen plan exists; choose new run rather than overwrite')
    need(accept_weak,'Explicit --accept-weak-labels required. Review first; unreviewed labels are annotation proxies.')
    audit=read(run/'audit.json');review=rows(run/'review_cases.jsonl');index={x['id']:x for x in review};decisions={}
    for p in review_paths:
        obj=read(p)
        need(isinstance(obj,list),'Review file must be a JSON list')
        for r in obj:
            i=r['id'];need(i in index and i not in decisions,'Unknown or duplicate review ID '+i)
            if r['decision']=='pending':continue
            need(r['decision'] in ('reviewed','coarse_reviewed','reject'),'Unknown decision '+i)
            need(r['decision']=='reject' or valid_events(r['events'],index[i]['duration']),'Invalid reviewed events '+i)
            need(isinstance(r.get('notes',''),str),'Review notes must be text')
            need(r['decision']!='coarse_reviewed' or accept_coarse,'Coarse AI review requires explicit --accept-coarse-review')
            decisions[i]=r
    for split in ('train','valid'):
        n=len({index[i]['window_id'] for i,r in decisions.items() if index[i]['split']==split and r['decision'] in ('reviewed','coarse_reviewed') and index[i]['view']!='FPV'})
        need(n>=10,f'At least 10 reviewed TPV {split} windows required, got {n}; send review clips first.')
    files={}
    for split in ('train','valid'):
        selected={x['id']:x for x in rows(run/f'{split}_selected.jsonl')}
        for i,r in decisions.items():
            x=index[i]
            if x['split']!=split:continue
            if r['decision']=='reject':selected.pop(i,None);continue
            selected[i]=dict(x,raw_annotation_target=x['target'],target=r['events'],label_status='visually_reviewed' if r['decision']=='reviewed' else 'coarse_visual_review',review_notes=r.get('notes',''))
        final=[refine_case(x) if x['label_status']=='weak_annotation_unverified' else x for x in selected.values()]
        removed_empty=[x['id'] for x in final if not x['target'] and x['label_status']=='weak_annotation_unverified']
        final=[x for x in final if x['id'] not in removed_empty]
        write(run/f'{split}_weak_empty_exclusions.json',removed_empty);files[f'{split}_weak_empty_exclusions.json']=sha(run/f'{split}_weak_empty_exclusions.json')
        need(final and all(valid_events(x['target'],x['duration']) for x in final),'Invalid final targets')
        need(all(x['target'] or x['label_status']=='visually_reviewed' for x in final),'Unreviewed negative slipped in')
        need({x['vid'] for x in final}<=set(audit['splits'][split]),'Split leakage')
        need(len({x['protocol'] for x in final})==7,'Missing protocol after review')
        # All final source references still match the audit receipts.
        for x in final:
            verify_stat({k:x['media'][k] for k in ('path','size','mtime_ns')})
        for x in {x['vid']:x for x in final}.values():need(sha(x['annotation']['path'])==x['annotation']['sha256'],'Annotation changed')
        p=run/f'{split}.jsonl';write_rows(p,final);files[p.name]=sha(p)
        print(split,summaries(final))
    write(run/'review_decisions.json',decisions);files['review_decisions.json']=sha(run/'review_decisions.json')
    for name in ['audit.json','review_cases.jsonl','train_selected.jsonl','valid_selected.jsonl']:files[name]=sha(run/name)
    write(run/'plan.json',dict(schema=CFG['version'],config=CFG,prompt=PROMPT,files=files,code_hash=code_hash(),weak_label_accepted=True,coarse_review_accepted=accept_coarse,label_conversion='v2-conservative-tpv',
                                exclusions='No synthetic counterfactuals, no SOP, no specialist, no history, no test footage. Identity TPV timing provisional.'))
    print('PLAN SHA256:',sha(run/'plan.json'))
def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['select','review','finalize']);p.add_argument('--run',type=Path,default=Path(CFG['run']));p.add_argument('--train-count',type=int,default=CFG['train_windows']);p.add_argument('--valid-count',type=int,default=CFG['valid_windows']);p.add_argument('--batch-windows',type=int,default=10);p.add_argument('--first-only',action='store_true',help='Export first train and validation batches only; rerun without flag for all');p.add_argument('--reviews',type=Path,nargs='*',default=[]);p.add_argument('--accept-weak-labels',action='store_true');p.add_argument('--accept-coarse-review',action='store_true');a=p.parse_args();need(a.batch_windows>0 and a.train_count>0 and a.valid_count>0,'Positive counts required')
    if a.command=='select':select(a.run,a.train_count,a.valid_count)
    elif a.command=='review':review_export(a.run,a.batch_windows,a.first_only)
    else:finalize(a.run,a.reviews,a.accept_weak_labels,a.accept_coarse_review)
if __name__=='__main__':main()
