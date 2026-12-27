"""Build frozen matched branches from completed Stage 6A."""
import argparse
from collections import Counter
from common import *
from focus import *

def checked_parent(parent,approval,require_complete=True):
    p=parent/'plan.json';need(sha(p)==approval,'Parent plan SHA mismatch');z=read(p)
    need(z['schema']=='stage6a-v2','Expected unchanged Stage6A v2 plan')
    for f,h in z['files'].items():need(sha(parent/f)==h,'Parent input changed: '+f)
    cfg=z['config']
    for k in ('base','fps','long_edge','rank','alpha','dropout','grad_accum','attention','versions','max_context','max_new_tokens'):
        need(cfg[k]==CFG[k],'Unexpected parent setting '+k)
    tr,va=rows(parent/'train.jsonl'),rows(parent/'valid.jsonl')
    need(len(tr)==800 and len(va)==120,'Expected reviewed panel of 800/120; stop rather than change design')
    need(not ({x['vid'] for x in tr}&{x['vid'] for x in va}),'Train/validation overlap')
    need(all(x['split']==s for s,d in [('train',tr),('valid',va)] for x in d),'Split mismatch')
    if not require_complete:return tr,va,None
    info=read(parent/'training_info.json');progress=read(parent/'progress.json')
    total=info['total_updates']
    need(total==200 and info['plan_sha']==approval and progress['status']=='complete' and progress['step']==total and progress['total']==total,'Stage6A not fully complete')
    cp=parent/'checkpoints'/f'step-{total:06d}'
    receipt=read(cp/'receipt.json');need(receipt==dict(step=total,plan_sha=approval),'Parent checkpoint receipt mismatch')
    need((cp/'state.pt').stat().st_size>0,'Parent optimizer state missing')
    ad=cp/'adapter';need(all((ad/f).is_file() for f in ('adapter_config.json','adapter_model.safetensors')),'Missing parent adapter')
    af={f:sha(ad/f) for f in ('adapter_config.json','adapter_model.safetensors')}
    return tr,va,dict(path=str(ad.resolve()),hashes=af,step=total,parent_plan_sha=approval,parent_run=str(parent.resolve()))

def summarize(data):
    return dict(examples=len(data),tasks=dict(Counter(x.get('focus',{}).get('task','integrated') for x in data)),views=dict(Counter(x['view'] for x in data)),protocols=dict(Counter(x['protocol'] for x in data)),durations=dict(Counter(str(x['duration']) for x in data)),status=dict(Counter(x['label_status'] for x in data)),task_by_view=dict(Counter(x['view']+'|'+x.get('focus',{}).get('task','integrated') for x in data)))

def make(root,parent,approval):
    tr,va,init=checked_parent(parent,approval)
    # These exact panels are chosen deterministically from parent references.
    ts=allocate(tr,train_quota(),CFG['seed']);vs=allocate(va,valid_quota(),CFG['seed']+1,prefer_reviewed=True)
    focus_valid=[focused_case(x,vs[x['id']]) for x in va if x['id'] in vs]
    need(len(ts)==400 and len(vs)==60,'Focus quota mismatch')
    root.mkdir(parents=True,exist_ok=True)
    summaries={}
    for branch in ('A','C'):
        d=root/branch;d.mkdir(exist_ok=True)
        data=tr if branch=='A' else [focused_case(x,ts[x['id']]) if x['id'] in ts else x for x in tr]
        need([x.get('source_id',x['id']) for x in data]==[x['id'] for x in tr],'Matched presentation order invalid')
        files={'train.jsonl':data,'valid.jsonl':va,'valid_focus.jsonl':focus_valid}
        summary=dict(train=summarize(data),valid=summarize(va),focus_valid=summarize(focus_valid))
        summaries[branch]=summary
        if (d/'plan.json').exists():
            z=load_plan(d)
            need(z['initial_adapter']==init and z['branch']==branch,'Existing branch plan mismatch')
            need(all(rows(d/f)==v for f,v in files.items()),'Existing branch selection mismatch')
            continue
        for f,v in files.items():write_rows(d/f,v)
        write(d/'selection_summary.json',summary)
        hashes={f:sha(d/f) for f in [*files,'selection_summary.json']}
        write(d/'plan.json',dict(schema=CFG['version'],config=CFG,branch=branch,prompt=PROMPT,files=hashes,code_hash=code_hash(),initial_adapter=init,explicit_design='Matched 800 presentations; same videos/order/seed/optimizer; C replaces exactly 400 with timestamped focused queries. New optimizer both.'))
    write(root/'selection_summary.json',summaries)
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--parent-plan',required=True);p.add_argument('--run',type=Path,default=Path(CFG['run']));a=p.parse_args();make(a.run,a.parent,a.parent_plan)
