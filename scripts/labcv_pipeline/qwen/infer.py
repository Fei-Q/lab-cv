#!/usr/bin/env python3
"""Matched deterministic B1/B2/M1 inference; raw response preservation; no training."""
import argparse, copy, json, time, re
from pathlib import Path
from data import Dataset, Collator, require, digest
from build import dump, compact
from render_examples import render
from modeling import load_model, seed_all, to_cuda
from train import ids_from

def restricted_record(r,e):
    """B1 only. D needs the candidate as query, not optional evidence. No other CV/protocol.
    Re-render from a copy; never alter the canonical record.
    """
    x=copy.deepcopy(r)
    for k in ('spatial','actionformer','mstcn'):x['evidence'][k]={'status':'unavailable','reason':'not supplied in B1 baseline'}
    x['evidence']['protocol']={'status':'unavailable','reason':'not supplied in B1 baseline'}
    if e['family']=='D':
        # Candidate ID from the *question*, never the target. Fail if ambiguous.
        hits=[c for c in r['evidence']['actionformer'].get('records',[]) if re.search(r'(?<![\w-])'+re.escape(c['id'])+r'(?![\w-])',e['question'])]
        require(len(hits)==1,'D query candidate cannot be uniquely resolved from prompt')
        x['evidence']['actionformer']={'status':'available','records':hits,'reason':'single queried candidate, necessary task input, not auxiliary CV'}
    return x

class BaselineDataset(Dataset):
    def __init__(self,*args,condition,**kwargs):
        super().__init__(*args,**kwargs);self.condition=condition
        if condition=='B1':
            # Preserve frame plan and source data. Base Dataset renders after decoding.
            for i in self.ids:
                e=self.examples[i];rid=e['record_id'];r=self.records[rid];new=restricted_record(r,e)
                # Each task can share a record, but D query projections may differ; duplicate locally.
                new_id=rid+'__'+i;new['record_id']=new_id;self.records[new_id]=new;self.examples[i]=dict(e,record_id=new_id)

def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',choices=['B1','B2','T0','M1'],required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--image-dir',type=Path,required=True);p.add_argument('--ids',type=Path);p.add_argument('--revision',required=True);p.add_argument('--adapter',type=Path,help='checkpoint directory containing adapter/ and run_manifest.json');p.add_argument('--split',choices=['valid','train'],default='valid');p.add_argument('--out',type=Path,required=True);p.add_argument('--attention',choices=['sdpa','flash_attention_2'],default='sdpa');p.add_argument('--max-tokens',type=int,default=32768);p.add_argument('--max-new-tokens',type=int,default=8192);p.add_argument('--local-files-only',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--allow-incomplete-inspection',action='store_true');a=p.parse_args()
    require((a.condition in ('T0','M1'))==bool(a.adapter),'adapter required only for trained conditions')
    if a.adapter:
        mf=json.loads((a.adapter/'run_manifest.json').read_text());require(mf['revision']==a.revision and mf['stage']==a.condition and not mf['allow_unreleased_probe'],'wrong adapter provenance')
    require(a.condition!='T0' or a.split=='train','T0 is training-set sanity check only')
    ids=ids_from(a.ids) if a.ids else None
    # B2/M1 should not be treated as full input when sources are missing. An aligned JPEG may legitimately have no temporal predictions.
    ds=BaselineDataset(a.dataset,a.vocab,a.video_dir,a.image_dir,mode='eval',split=a.split,ids=ids,condition=a.condition)
    if not a.allow_incomplete_inspection:
        from release_dataset import load_release
        ds.release=load_release(a.dataset,a.split,ds.ids,a.revision,a.vocab)
        require(ds.release['max_tokens']==a.max_tokens and ds.release['max_new_tokens']==a.max_new_tokens,'inference token budget differs from release')
    from data import safe_media
    for i in ds.ids:
        e=ds.examples[i];r=ds.records[e['record_id']];v=r['visual'];safe_media(a.video_dir if v['kind']=='video' else a.image_dir,v['source_file'])
        if a.condition!='B1' and not a.allow_incomplete_inspection:
            require(r['evidence']['spatial']['status'] in ('available','empty') and r['evidence']['protocol']['status']=='available',f'{i}: full evidence incomplete')
            if v['kind']=='video':require(all(r['evidence'][k]['status'] in ('available','empty') for k in ('actionformer','mstcn')),f'{i}: temporal evidence incomplete')
    require(a.max_new_tokens>0 and a.max_tokens>a.max_new_tokens,'invalid token limits');require(not a.out.exists(),'refuse overwrite');a.out.mkdir(parents=True)
    import torch
    seed_all(a.seed);m,proc,audit=load_model(a.revision,a.attention,a.local_files_only,False,str(a.adapter/'adapter') if a.adapter else None)
    dump(a.out/'manifest.json',{'condition':a.condition,'split':a.split,'ids':ds.ids,'revision':a.revision,'audit':audit,'max_tokens':a.max_tokens,'max_new_tokens':a.max_new_tokens,'seed':a.seed,'allow_incomplete_inspection':a.allow_incomplete_inspection,'dataset_hashes':{n:digest((a.dataset/n).resolve()) for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')},'adapter_sha256':digest((a.adapter/'adapter'/'adapter_model.safetensors').resolve()) if a.adapter else None,'B1_D_exception':'single queried candidate retained; not pure video-only for verification'})
    # Budget identical for B1/B2/M1; do not silently shrink generation allowance.
    c=Collator(proc,a.max_tokens-a.max_new_tokens,mode='inference');eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
    with (a.out/'responses.jsonl').open('w') as f:
        for i,k in enumerate(ds.ids):
            t=time.perf_counter();torch.cuda.reset_peak_memory_stats();x=ds[i];batch=to_cuda(c([x]));torch.cuda.synchronize();s=time.perf_counter();n=batch['input_ids'].shape[1]
            with torch.inference_mode():y=m.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=a.max_new_tokens,use_cache=True,eos_token_id=eos,pad_token_id=proc.tokenizer.pad_token_id)
            torch.cuda.synchronize();dt=time.perf_counter()-s;tail=y[0,n:].tolist();ended=bool(tail and tail[-1]==eos);raw=proc.tokenizer.decode(tail[:-1] if ended else tail,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            row={'example_id':k,'raw_response':raw,'termination':'eos' if ended else 'generation_limit','generated_tokens':len(tail),'prepare_s':s-t,'generation_s':dt,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'processor':c.last_report};f.write(compact(row)+'\n');f.flush();print(k,len(tail),ended,round(dt,2),flush=True);del y,batch,x
    dump(a.out/'completed.json',{'n_examples':len(ds),'condition':a.condition})
if __name__=='__main__':main()
