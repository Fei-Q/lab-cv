#!/usr/bin/env python3
"""CPU-only exact Qwen token-length verification. No video decoding or model weights loaded."""
import argparse, json, math, statistics as S, importlib.metadata as md
from pathlib import Path
from prepare_corrections import rows,read,save,dump,sha,LIMIT
from visual_media import frame_plan,FPS
from a3_media import token_plan
from modeling import MODEL

def messages(r,plans,target=None):
    content=[{'type':'text','text':r['user_text']}]
    for k,p in enumerate(plans):
        a,b=p['interval'];label='Full overview' if k==0 else f'Detailed clip {k}'
        content.extend([{'type':'text','text':f'\n{label}: recording-relative interval [{a:.6f}, {b:.6f}) seconds; nominal {p["fps"]} FPS. Embedded timestamps are recording-relative pair centers.'},{'type':'video'}])
    m=[{'role':'system','content':[{'type':'text','text':r['system']}]},{'role':'user','content':content}]
    if target is not None:m.append({'role':'assistant','content':[{'type':'text','text':dump(target)}]})
    return m

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,default=Path(__file__).parent/'data');a.add_argument('--source-run',type=Path,default=Path('/mnt/disks/labcv/phase4/runs/p4-v1'));a.add_argument('--out',type=Path,required=True);args=a.parse_args();d=args.data
    mf=args.source_run/'manifest.json';assert sha(mf)==read(d/'source_manifest_sha256.json'),'Source manifest changed';manifest=read(mf)
    assert md.version('transformers')==manifest['versions']['transformers']=='4.57.3'
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained(MODEL,revision=manifest['revision'],local_files_only=True,trust_remote_code=False)
    assert (proc.video_processor.patch_size,proc.video_processor.temporal_patch_size,proc.video_processor.merge_size)==(16,2,2)
    edits={x['media_id']:x for x in rows(d/'edit_manifests.jsonl')};out=[]
    for split,planfile,tag in [('train','video_plans.jsonl','train'),('valid','video_plans.jsonl','valid'),('valid','oracle_52_video_plans.jsonl','valid_oracle_52')]:
        prompts={r['example_id']:r for r in rows(d/split/'prompts.jsonl')};targets={r['example_id']:r['target'] for r in rows(d/split/'targets.jsonl')};ps=rows(d/split/planfile)
        for k,p in enumerate(ps,1):
            i=p['example_id'];m=edits[p['media_id']];plans=[]
            for v in [p['overview']]+p['clips']:
                f=frame_plan(dict(m,window=v['interval']),v['fps']);assert len(f)==v['frame_count'] and math.ceil(len(f)/2)*432==v['visual_tokens'];plans.append(dict(v,frames=f))
            prefix=proc.apply_chat_template(messages(prompts[i],plans),tokenize=False,add_generation_prompt=True)
            full=proc.apply_chat_template(messages(prompts[i],plans,targets[i]),tokenize=False,add_generation_prompt=False)
            assert full.startswith(prefix),'Assistant prefix changed; inspect template before training'
            pn=token_plan(proc,prefix,plans);fn=token_plan(proc,full,plans);target_n=fn['input_tokens']-pn['input_tokens'];assert target_n>0 and pn['visual_tokens']==fn['visual_tokens']
            out.append(dict(example_id=i,tag=tag,input_tokens=pn['input_tokens'],visual_tokens=pn['visual_tokens'],target_tokens_with_eos=target_n,total_tokens=fn['input_tokens'],over_context=fn['input_tokens']>LIMIT,over_previous_generation_cap=target_n>1024))
            if k%100==0 or k==len(ps):print(tag,k,len(ps),flush=True)
    args.out.mkdir(parents=True,exist_ok=True);result={}
    for tag in sorted({r['tag'] for r in out}):
        q=[r for r in out if r['tag']==tag];result[tag]=dict(cases=len(q),over_context=[r['example_id'] for r in q if r['over_context']],over_previous_generation_cap=[r['example_id'] for r in q if r['over_previous_generation_cap']],max_target_tokens=max(r['target_tokens_with_eos'] for r in q),max_total_tokens=max(r['total_tokens'] for r in q),mean_total_tokens=S.mean(r['total_tokens'] for r in q))
    save(args.out/'exact_token_counts.json',out);save(args.out/'exact_token_summary.json',result);print(json.dumps(result,indent=2),flush=True)
    if any(r['over_context'] for r in out):raise SystemExit('Over-context examples found; repack detailed clips before GPU training. No records modified.')
if __name__=='__main__':main()
