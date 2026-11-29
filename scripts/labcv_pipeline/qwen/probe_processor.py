#!/usr/bin/env python3
"""CPU processor audit; loads processor/tokenizer only, never model weights or optimizer."""
import argparse, json, re, time
from pathlib import Path
from data import Dataset, Collator, require
from build import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--image-dir',type=Path,required=True);p.add_argument('--examples',nargs='+',required=True);p.add_argument('--model',default='Qwen/Qwen3-VL-4B-Instruct');p.add_argument('--revision',required=True,help='immutable model commit (or local directory with separate manifest)');p.add_argument('--split',choices=['train','valid'],default='train');p.add_argument('--max-tokens',type=int,default=32768);p.add_argument('--local-files-only',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    import transformers, torch
    require(transformers.__version__=='4.57.3',f'expected tested source contract 4.57.3, got {transformers.__version__}')
    require(re.fullmatch('[0-9a-f]{40}',a.revision) is not None,'require exact 40-hex revision')
    require(not a.out.exists(),'refuse overwrite');a.out.parent.mkdir(parents=True,exist_ok=True)
    proc=transformers.AutoProcessor.from_pretrained(a.model,revision=a.revision,local_files_only=a.local_files_only,trust_remote_code=False)
    dataset=Dataset(a.dataset,a.vocab,a.video_dir,a.image_dir,mode='inspect',split=a.split,ids=a.examples);collator=Collator(proc,a.max_tokens,mode='inspect');report=[]
    for i in range(len(dataset)):
        start=time.perf_counter();item=dataset[i];batch=collator([item]);r=collator.last_report;mask=batch['labels']!=-100
        require(torch.equal(batch['labels'][mask],batch['input_ids'][mask]),'mask alignment failed')
        require(int(mask.sum())==r['supervised_tokens'],'mask count failed')
        require(int(batch['labels'][0,-1])==proc.tokenizer.convert_tokens_to_ids('<|im_end|>'),'EOS not supervised')
        report.append(dict(r,seconds=time.perf_counter()-start,sft_ready=item['sft_ready']));print(item['example_id'],r['visual_tokens'],r['input_tokens'],r['supervised_tokens'],flush=True)
        del item,batch
    a.out.write_text(json.dumps({'model':a.model,'revision':a.revision,'transformers':transformers.__version__,'torch':torch.__version__,'results':report,'dataset_hashes':{n:sha(a.dataset/n) for n in ('examples.jsonl','evidence_records.jsonl','source_manifest.json')},'vocab_sha256':sha(a.vocab),'max_tokens':a.max_tokens,'scope':'processor only, not a forward/backward or training release'},indent=2,allow_nan=False))
if __name__=='__main__':main()
