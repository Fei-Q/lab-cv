"""Freeze the exact Stage 6D dataset and parent adapter for Stage 6E."""
import argparse, collections as C, shutil, fcntl
from common import *

def evaluation_fingerprint(plan_hash, base, adapter, weight_hash, panel):
    return digest(dict(plan=plan_hash,model='checkpoint',base=base,adapter=adapter,adapter_hash=weight_hash,condition='video',panel=panel))

def checked_parent(parent):
    pp=parent/'plan.json';h=sha(pp)
    need(h==CFG['expected_parent6d_plan'],'Wrong Stage 6D plan (expected original archived plan)')
    z=read(pp)
    need(z['schema']=='stage6d-v1','Unexpected parent schema')
    for name,want in z['files'].items():need(sha(parent/name)==want,'Changed parent input: '+name)
    for key in ('base','fps','long_edge','rank','alpha','dropout','grad_accum','attention','versions','max_context','max_new_tokens','focus_max_new_tokens','loss_normalization'):
        need(z['config'][key]==CFG[key],'Changed science configuration: '+key)
    need(CFG['decoder_lr']==z['config']['decoder_lr']/2 and CFG['vision_lr']==z['config']['vision_lr']/2,'Expected half LR')
    p=read(parent/'progress.json');need(p['status']=='complete' and p['step']==p['total']==450,'Stage 6D training incomplete')
    log=rows(parent/'train_log.jsonl')
    need([x['step'] for x in log]==list(range(1,451)),'Stage 6D update log incomplete')
    cp=parent/'checkpoints/step-000450';ad=cp/'adapter'
    need(read(cp/'receipt.json')==dict(step=450,plan_sha=h),'Parent checkpoint receipt mismatch')
    hashes={name:sha(ad/name) for name in ('adapter_config.json','adapter_model.safetensors')}
    need(all((ad/name).stat().st_size>0 for name in hashes),'Empty parent adapter')
    train=rows(parent/'train.jsonl');val=rows(parent/'valid.jsonl');focus=rows(parent/'valid_focus.jsonl')
    need(len(train)==3600 and len(val)==120 and len(focus)==60,'Dataset size mismatch')
    need(len({x['id'] for x in train})==3600,'Duplicate training IDs')
    need(C.Counter(x.get('focus',{}).get('task','integrated') for x in train)=={'integrated':2400,'object':300,'action':300,'interaction':300,'temporal':300},'Task mix mismatch')
    need(C.Counter(x['view'] for x in train)=={'T1':900,'T2':900,'T5':900,'FPV':900},'Camera mix mismatch')
    audit=read(parent/'audit.json')
    need({x['vid'] for x in train}==set(audit['splits']['train']) and {x['vid'] for x in val+focus}<=set(audit['splits']['valid']),'Split mismatch')
    need(all(x['split']=='train' for x in train) and all(x['split']=='valid' for x in val+focus),'Incorrect split field')
    for m in {x['media']['path']:x['media'] for x in train+val+focus}.values():verify_stat({k:m[k] for k in ('path','size','mtime_ns')})
    # Match the EXACT 6D-450 evaluated weights by reconstructing the archived prediction fingerprint.
    # The original evaluation adapter path is historical, so use the parent plan's original run path.
    historical_ad=str(Path(z['config']['run'])/'checkpoints/step-000450/adapter')
    baselines={}
    for panel,folder,ref in [('integrated','eval',val),('focused','eval_focus',focus)]:
        rel=f'{folder}/checkpoint-step-000450-video.jsonl';f=parent/rel
        need(sha(f)==CFG['expected_parent6d_eval'][rel],'Archived 6D baseline changed: '+rel)
        rr=rows(f);need(len(rr)==len(ref) and {x['id'] for x in rr}=={x['id'] for x in ref},'Incomplete 6D baseline')
        ef=evaluation_fingerprint(h,z['config']['base'],historical_ad,hashes['adapter_model.safetensors'],panel)
        need({x['fingerprint'] for x in rr}=={ef},'6D baseline does not match local checkpoint weights: '+panel)
        baselines[f'baseline_6D450_{panel}.jsonl']=f
    return z,dict(path=str(ad.resolve()),hashes=hashes,step=450,parent_plan_sha=h,parent_run=str(parent.resolve())),baselines

def main(parent,run):
    parent,run=parent.resolve(),run.resolve()
    need(run!=parent and parent not in run.parents and run not in parent.parents,'Use separate run directory')
    run.mkdir(parents=True,exist_ok=True)
    with (run/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (run/'plan.json').exists():
            p=load_plan(run);need(p['initial_adapter']['parent_run']==str(parent),'Existing parent differs');print('Already prepared; PLAN SHA256:',sha(run/'plan.json'));return
        prev,init,baselines=checked_parent(parent)
        allfiles={name:parent/name for name in prev['files']}
        allfiles.update(baselines)
        # Copy, never modify or symlink parent data. Exact bytes preserve lineage and panel order.
        files={}
        for name,src in allfiles.items():
            dest=run/name;shutil.copyfile(src,dest);files[name]=sha(dest)
        shutil.copyfile(parent/'plan.json',run/'parent6d_plan.json')
        files['parent6d_plan.json']=sha(run/'parent6d_plan.json')
        write(run/'continuation_summary.json',dict(parent='6D-450',examples=3600,epochs=1,updates=450,same_data=True,decoder_lr=CFG['decoder_lr'],vision_lr=CFG['vision_lr'],optimizer='fresh AdamW',shuffle_seed=CFG['seed'],validation=dict(integrated=120,focused=60),coverage=read(run/'selection_summary.json')['after']['temporal_coverage']))
        files['continuation_summary.json']=sha(run/'continuation_summary.json')
        write(run/'plan.json',dict(schema=CFG['version'],config=CFG,prompt=PROMPT,files=files,initial_adapter=init,code_hash=code_hash(),design='One epoch; identical 6D dataset and loss; half peak LR; new AdamW and new epoch shuffle; same validation; no test data.'))
        load_plan(run)
        print(json.dumps(read(run/'continuation_summary.json'),indent=2))
        print('PLAN SHA256:',sha(run/'plan.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--parent',type=Path,default=Path(CFG['root'])/'lsv-stage6d-v1');p.add_argument('--run',type=Path,default=Path(CFG['run']));a=p.parse_args();main(a.parent,a.run)
