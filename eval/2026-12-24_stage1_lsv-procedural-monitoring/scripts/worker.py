import argparse,traceback,gc
from common import *
from backends import load,duration
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--db',required=True);p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--tasks',nargs='+',choices=TASKS,required=True);p.add_argument('--conditions',nargs='+',required=True);p.add_argument('--attention',default='sdpa');p.add_argument('--batch-size',type=int,default=4);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True);p.add_argument('--retry-errors',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    root,_,_,hf=paths(a.root);os.environ.update(HF_HOME=str(hf),HF_HUB_CACHE=str(hf/'hub'),TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    db=db_open(a.db);check_meta(db,a.attention)
    jj=jobs(root,a.tasks,a.conditions,a.preflight)
    jj=[j for k,j in enumerate(jj) if k%a.shards==a.shard and not done(db,a.model,j[0],j[1],key(j[2]),a.retry_errors)]
    if not jj:print('No pending cases',flush=True);return
    import torch
    print(f'Loading {a.model}, {len(jj)} pending, device={torch.cuda.get_device_name(0)}',flush=True)
    backend=load(root,a.model,a.attention);print('Loaded',flush=True)
    get=upstream(root)
    import importlib.metadata as md
    provenance={'transformers':md.version('transformers'),'peft':md.version('peft'),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'gpu_visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'attention':a.attention if CFG['models'][a.model]['backend'] in ('qwen','qwen3') else 'native','requested_batch_size':a.batch_size}
    def run(batch):
        start=time.perf_counter()
        try:outputs=backend.generate(batch)
        except Exception as e:
            msg=traceback.format_exc(); print(msg,flush=True)
            # Leave exception scope before freeing tensors and retrying.
            outputs=None;err=str(e)
        if outputs is None:
            gc.collect();torch.cuda.empty_cache()
            if len(batch)>1:
                k=len(batch)//2;run(batch[:k]);run(batch[k:]);return
            outputs=[{'raw_response':'','error':err,'seconds':time.perf_counter()-start}]
        for (t,c,r,d),out in zip(batch,outputs,strict=True):
            record={**r,**out,'model':a.model,'provenance':provenance,'condition':c,'eval_key':key(r),'donor_id':key(d) if d else None,'donor_target':semantic_target(t,d) if d else None,'input_video':(d or r)['_video_abs'] if c!='text' else None,'input_video_start':(d or r).get('video_start') if c!='text' else None,'input_video_end':(d or r).get('video_end') if c!='text' else None}
            status='error' if out.get('error') else 'ok'
            if a.preflight and status=='ok':
                parsed=get(t).parse_record(dict(record));record['preflight_parse_ok']=parsed.get('pred_parse_ok');print(f'PREFLIGHT RAW {key(r)} parse={record["preflight_parse_ok"]}: {out["raw_response"][:400]}',flush=True)
            save(db,a.model,t,c,key(r),record,status,out.get('seconds',0));print(f'{a.model} {t}/{c} {key(r)} {status} {out.get("seconds",0):.2f}s peak={out.get("peak_allocated_gib","?")}',flush=True)
    groups=collections.defaultdict(list)
    for j in jj:groups[j[:2]].append(j)
    for group,items in groups.items():
        items.sort(key=lambda j:duration(j[3] or j[2]))
        bs=1 if CFG['models'][a.model]['base']=='qwen32' else a.batch_size if CFG['models'][a.model]['backend'] in ('qwen','qwen3') else 1
        for i in range(0,len(items),bs):run(items[i:i+bs])
if __name__=='__main__':main()
