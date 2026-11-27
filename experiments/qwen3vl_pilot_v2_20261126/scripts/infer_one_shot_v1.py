#!/usr/bin/env python3
"""True multimodal one-shot A1/B1 inference for frozen FineBio Qwen3-VL pilot.
Demo is a separate VIDEO user turn followed by its JSON assistant answer; target is a new video user turn.
No validation labels are loaded. No GPU is used with --dry-run.
"""
import argparse,json,os,platform,random,subprocess,sys,time
from pathlib import Path
from pilot_common import (read_jsonl,file_sha256,write_json,text_sha256,build_prompt,
                          parse_generated,validate_model_json,no_truth_fields)
from stage_inputs import check_package

def extract_final_answer(full_text, raw_text, model_id):
    """Return final answer, retaining full output separately for provenance.

    Qwen Thinking may emit a <think>...</think> preamble. Only the section
    after the final closing tag is the answer to validate. If no delimiter is
    present, leave the output unchanged, so an unfinished reasoning trace is
    still reported as invalid/truncated rather than silently discarded.
    """
    if model_id.endswith('-Thinking'):
        if '</think>' in full_text:
            return full_text.rsplit('</think>', 1)[1].strip(), True
        if '</think>' in raw_text:
            # Some tokenizer versions omit reasoning delimiters when
            # skip_special_tokens=True. Fall back to the raw decoding.
            import re
            suffix=raw_text.rsplit('</think>', 1)[1]
            return re.sub(r'<\|[^>]+\|>', '', suffix).strip(), True
    return full_text.strip(), False

def load_demo_bundle(demo_root, condition):
    """Validate immutable TR_010 training frames and example JSON before inference."""
    if condition not in ('A1', 'B1'):
        raise ValueError('Only genuine A1 or B1 demonstrations are supported')
    manifest_path = demo_root / 'demo_manifest.json'
    demo = json.loads(manifest_path.read_text(encoding='utf-8'))
    if demo.get('source_split') != 'train' or demo.get('case_id') != 'TR_010' or demo.get('video_id') != 'P02_04_01':
        raise ValueError('Unexpected demonstration identity; expected train/TR_010/P02_04_01')
    if (demo.get('fps'), demo.get('expected_frames'), demo.get('expected_height_px')) != (8, 24, 448):
        raise ValueError('Incorrect demonstration frame sampling')
    rows = demo.get('frames', [])
    expected_names = [f'frames/TR_010/frame_{i:04d}.jpg' for i in range(24)]
    if [r.get('file') for r in rows] != expected_names:
        raise ValueError('Demonstration frames are missing, reordered or renamed')
    for entry in rows:
        rel = Path(entry['file'])
        path = (demo_root / rel).resolve()
        if not path.is_relative_to(demo_root) or not path.is_file():
            raise ValueError('Unsafe or missing demonstration frame: ' + str(rel))
        if file_sha256(path) != entry['sha256']:
            raise ValueError('Demonstration frame hash mismatch: ' + str(rel))
    answers = {}
    for shot in ('A1', 'B1'):
        entry = demo['answers'][shot]
        expected_file = f'answers/{shot}_TR_010.json'
        if entry['file'] != expected_file:
            raise ValueError('Wrong demonstration answer path: ' + shot)
        path = (demo_root / entry['file']).resolve()
        if not path.is_relative_to(demo_root) or file_sha256(path) != entry['sha256']:
            raise ValueError('Demonstration answer missing or hash mismatch: ' + shot)
        answer = json.loads(path.read_text(encoding='utf-8'))
        schema = {'A1':'A0','B1':'B0'}[shot]
        errors = validate_model_json(answer, schema)
        if errors:
            raise ValueError('Invalid '+shot+' demonstration JSON: '+str(errors))
        answers[shot] = (path.read_text(encoding='utf-8').strip(), answer)
    if answers['A1'][1]['operations'] != answers['B1'][1]['operations']:
        raise ValueError('A1/B1 operations disagree on the demonstration video')
    if answers['A1'][1]['other_visible_actions'] != answers['B1'][1]['other_visible_actions']:
        raise ValueError('A1/B1 other_visible_actions disagree')
    video_files = [(demo_root / row['file']).resolve().as_uri() for row in rows]
    return demo, file_sha256(manifest_path), video_files, answers[condition][0]


def build_one_shot_messages(example_uris, answer_text, target_uris, task_prompt):
    """Separate Qwen chat turns; never substitute a text-only pseudo-demonstration."""
    return [
        {'role': 'user', 'content': [
            {'type': 'video', 'video': example_uris, 'sample_fps': 8.0},
            {'type': 'text', 'text': task_prompt}]},
        {'role': 'assistant', 'content': answer_text},
        {'role': 'user', 'content': [
            {'type': 'video', 'video': target_uris, 'sample_fps': 8.0},
            {'type': 'text', 'text': task_prompt}]},
    ]

def gpu_run(args):
    # Explicitly reject accidental access to private reference data on the VM.
    package=Path(args.package).resolve();root=Path(args.contract_root).resolve()
    demo_root=Path(args.demo_root).resolve()
    if not (package/'eval_manifest.jsonl').is_file():raise FileNotFoundError('Missing staged eval_manifest.jsonl')
    for p in package.rglob('*'):
        if p.is_file() and any(token in p.name.lower() for token in ('reference','label','answer_key','adjudicat')):
            raise RuntimeError(f'Forbidden reference-looking file in inference package: {p}')
    check=check_package(package,require_45=(not args.preflight))
    manifest=list(read_jsonl(package/'eval_manifest.jsonl'))
    wanted=set(args.case_ids.split(',')) if args.case_ids else None
    if wanted:
        found={x['case_id'] for x in manifest}
        if wanted-found:raise ValueError(f'Unknown case IDs: {wanted-found}')
        manifest=[x for x in manifest if x['case_id'] in wanted]
    if args.max_cases:
        if args.max_cases<1:raise ValueError('max-cases must be positive')
        manifest=manifest[:args.max_cases]
    if not manifest:raise ValueError('No selected cases')
    schema_condition={'A1':'A0','B1':'B0'}[args.condition]
    prompt=build_prompt(root,schema_condition)
    prompt_hash=text_sha256(prompt)
    demo, demo_hash, demo_uris, example_answer = load_demo_bundle(demo_root,args.condition)
    mhash=file_sha256(package/'eval_manifest.jsonl')
    for x in manifest:
        if no_truth_fields(x):raise ValueError('Label leakage in inference manifest')
    info={'condition':args.condition,'schema_condition':schema_condition,'shot_count':1,
          'demo_id':demo['case_id'],'demo_video_id':demo['video_id'],
          'demo_manifest_sha256':demo_hash,
          'demo_answer_sha256':demo['answers'][args.condition]['sha256'],
          'demo_frame_hashes':[frame['sha256'] for frame in demo['frames']],
          'n_selected':len(manifest),'case_ids':[x['case_id'] for x in manifest],
          'source_manifest_sha256':mhash,'prompt_sha256':prompt_hash,'max_new_tokens':args.max_new_tokens,
          'sampling':{'do_sample':False,'temperature':None},'model_id':args.model_id,
          'quantization':args.quantization,'preflight':args.preflight,'input_audit':check}
    if args.dry_run:
        print(json.dumps(info,indent=2));return
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from qwen_vl_utils import process_vision_info
    from huggingface_hub import model_info
    if not torch.cuda.is_available():raise RuntimeError('CUDA not available; use --dry-run or CPU scorer')
    sha=model_info(args.model_id,revision=args.revision).sha
    info.update({'resolved_model_sha':sha,'torch':torch.__version__,
                 'transformers':__import__('transformers').__version__,
                 'qwen_vl_utils':getattr(__import__('qwen_vl_utils'),'__version__','unknown'),
                 'python':platform.python_version(),'cuda':torch.version.cuda,
                 'gpu':torch.cuda.get_device_name()})
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=out/'run_config.json'
    if cfg.exists():
        old=json.loads(cfg.read_text())
        if old!=info:raise RuntimeError('Output directory already has a different run config. Use another path.')
    else:write_json(cfg,info)
    result_path=out/'predictions_raw.jsonl'
    existing=list(read_jsonl(result_path)) if result_path.exists() else []
    cids=[z['case_id'] for z in existing]
    if len(set(cids))!=len(cids):raise ValueError('Duplicate case records in existing results')
    pending=[x for x in manifest if x['case_id'] not in set(cids)]
    if not pending:
        print('All cases already completed in this directory');return
    kwargs={'device_map':'auto','dtype':torch.bfloat16,'attn_implementation':'sdpa','revision':sha}
    if args.quantization=='nf4_4bit':
        kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
    tload=time.perf_counter()
    model=Qwen3VLForConditionalGeneration.from_pretrained(args.model_id,**kwargs)
    processor=AutoProcessor.from_pretrained(args.model_id,revision=sha)
    model.eval()
    write_json(out/'model_load_metrics.json',{'load_seconds':round(time.perf_counter()-tload,3),
        'vram_after_load_gib':round(torch.cuda.memory_allocated()/2**30,3),'model_sha':sha})
    print('Loaded model; pending:',len(pending),flush=True)
    for row in pending:
        cid=row['case_id'];t0=time.perf_counter()
        record={'case_id':cid,'condition':args.condition,'model':args.model_id,
                'model_revision':sha,'prompt_sha256':prompt_hash,
                'source_manifest_sha256':mhash,'status':'runtime_error','frame_count':len(row['frames'])}
        try:
            for frame in row['frames']:
                if file_sha256(package/frame['file'])!=frame['sha256']:
                    raise RuntimeError('Frame hash mismatch: '+frame['file'])
            uris=[(package/f['file']).resolve().as_uri() for f in row['frames']]
            messages=build_one_shot_messages(demo_uris,example_answer,uris,prompt)
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            images,videos,video_kwargs=process_vision_info(messages,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
            if videos is None or len(videos)!=2:raise RuntimeError('Expected 2 videos (train demo and eval clip); refuse text-only/partial input')
            tensors,meta=zip(*videos)
            batch=processor(text=[text],images=images,videos=list(tensors),video_metadata=list(meta),
                            return_tensors='pt',do_resize=False,**video_kwargs)
            if not any(k in batch for k in ('pixel_values_videos','video_grid_thw')):raise RuntimeError('No video tensor')
            input_tokens=int(batch['input_ids'].shape[1]);batch=batch.to(model.device)
            random.seed(args.seed);torch.manual_seed(args.seed)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t1=time.perf_counter()
            with torch.inference_mode():
                tokens=model.generate(**batch,do_sample=False,max_new_tokens=args.max_new_tokens,use_cache=True)
            torch.cuda.synchronize(); infer_time=time.perf_counter()-t1
            ids=tokens[0][input_tokens:];n=len(ids)
            raw=processor.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            cleaned=processor.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            final_text,thinking_split=extract_final_answer(cleaned,raw,args.model_id)
            parsed=parse_generated(final_text,schema_condition)
            status='truncated' if n>=args.max_new_tokens else ('invalid_output' if (not parsed['strict_json'] or parsed['schema_errors']) else 'ok')
            record.update({'status':status,'raw_output':raw,'decoded_clean':cleaned,
                           'final_answer_text':final_text,'thinking_segment_found':thinking_split,
                           'parsed':parsed['parsed'],'strict_json':parsed['strict_json'],
                           'schema_errors':parsed['schema_errors'],'parse_error':parsed['parse_error'],
                           'generated_tokens':n,'input_tokens':input_tokens,
                           'video_count':len(videos),'demonstration_id':demo['case_id'],
                           'inference_seconds':round(infer_time,3),
                           'peak_gpu_gib':round(torch.cuda.max_memory_allocated()/2**30,3),
                           'video_grid_shape':batch['video_grid_thw'].tolist() if 'video_grid_thw' in batch else None})
        except Exception as e:
            record.update({'error_type':type(e).__name__,'error':str(e)[-1000:]})
        record['wall_seconds']=round(time.perf_counter()-t0,3)
        with result_path.open('a',encoding='utf8') as f:
            f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        print(cid,record['status'],round(record['wall_seconds'],2),'s',record.get('generated_tokens',0),'tokens',flush=True)
        if record['status']=='runtime_error' and args.abort_on_error:raise RuntimeError(record['error'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package',required=True)
    ap.add_argument('--contract-root',default=str(Path(__file__).resolve().parents[1]/'prompt_versions/test_v2'))
    ap.add_argument('--demo-root',default='/workspace/pilot_v2/one_shot_demo_v1')
    ap.add_argument('--output',required=True)
    ap.add_argument('--condition',choices=('A1','B1'),required=True)
    ap.add_argument('--case-ids',help='Comma-delimited IDs for technical preflight')
    ap.add_argument('--max-cases',type=int)
    ap.add_argument('--max-new-tokens',type=int,default=4096)
    ap.add_argument('--model-id',default='Qwen/Qwen3-VL-8B-Instruct')
    ap.add_argument('--revision',default='main')
    ap.add_argument('--seed',type=int,default=20261126)
    ap.add_argument('--quantization',choices=['nf4_4bit','bf16'],default='nf4_4bit',
                    help='Explicit quantization selection; NF4 is intended for L4')
    ap.add_argument('--preflight',action='store_true',help='Allow fewer than 45 cases; no label scoring')
    ap.add_argument('--dry-run',action='store_true',help='CPU-only verify input hashes and print plan')
    ap.add_argument('--abort-on-error',action='store_true')
    a=ap.parse_args()
    if a.max_new_tokens<256:ap.error('Output token limit too short for intermediates')
    gpu_run(a)
if __name__=='__main__':main()