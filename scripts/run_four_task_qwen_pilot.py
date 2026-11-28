#!/usr/bin/env python3
"""Run a packaged FineBio four-task Qwen pilot on an existing CUDA GPU.

Requires an existing GPU VM and:
  pip install "transformers>=4.57.1,<5" "accelerate>=1.10,<2" \
              "bitsandbytes>=0.48" pillow safetensors huggingface_hub sentencepiece
and a compatible CUDA-enabled PyTorch installed separately.
No cloud VM, GPU allocation, dataset download or model training is initiated by importing this file.
"""
import argparse
import gc
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def write_atomic(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)

def unpack_checked(bundle, cache):
    digest=sha(bundle.read_bytes())
    root=cache/digest[:16]
    root.mkdir(parents=True,exist_ok=True)
    with ZipFile(bundle) as z:
        assert z.testzip() is None,"Damaged input ZIP"
        for name in z.namelist():
            path=Path(name)
            assert not path.is_absolute() and ".." not in path.parts,"Unsafe ZIP path"
            assert name=="metadata.json" or (len(path.parts)==2 and path.parts[0]=="frames"
                                              and path.suffix.lower()==".jpg")
        z.extractall(root)
    meta=json.loads((root/"metadata.json").read_text(encoding="utf-8"))
    assert meta["schema_version"]=="finebio-mini8-cv-qwen-v1"
    assert meta["reference_labels_passed_to_qwen"] is False
    assert len(meta["anchors"])==2
    assert list(meta["conditions"])==[
        "video_only","steps_actions","full_dino","full_deformable_detr"]
    for name in meta["anchors"]:
        case=meta["cases"][name]
        assert len(case["frames"])==meta["settings"]["num_frames"]
        for frame in case["frames"]:
            p=root/frame["path"]
            assert p.is_file() and sha(p.read_bytes())==frame["sha256"],p
    return digest,root,meta

def messages(root,meta,anchor,condition):
    case=meta["cases"][anchor]
    question=meta["question"]
    body=[{"type":"text","text":question+"\n\nOrdered frames (seconds relative to clip start):"}]
    for frame in case["frames"]:
        body.append({"type":"text","text":f"Frame at t={frame['relative_s']:.3f} seconds"})
        with Image.open(root/frame["path"]) as im:
            body.append({"type":"image","image":im.convert("RGB").copy()})
    body.append({"type":"text","text":case["hints"][condition]})
    return [{"role":"system","content":meta["system_text"]},
            {"role":"user","content":body}]

def signature(bundle_hash,meta,anchor,condition):
    case=meta["cases"][anchor]
    cfg={"bundle_sha256":bundle_hash,
         "model":meta["model_id"],"processor":meta["processor_id"],
         "anchor":anchor,"condition":condition,
         "frames":[[r["relative_s"],r["sha256"]] for r in case["frames"]],
         "hint":case["hints"][condition],
         "system":meta["system_text"],"question":meta["question"],
         "max_new_tokens":meta["settings"]["max_new_tokens"],"sampling":False}
    return sha(json.dumps(cfg,sort_keys=True,ensure_ascii=False).encode("utf-8"))

def run(args):
    bundle=args.bundle.expanduser().resolve()
    assert bundle.is_file(),f"Bundle not found: {bundle}"
    out=args.out.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    bundle_hash,root,meta=unpack_checked(bundle,out/"staged_bundles")
    results=out/"results"/bundle_hash[:16]
    results.mkdir(parents=True,exist_ok=True)
    jobs=[(anchor,condition) for anchor in meta["anchors"]
                             for condition in meta["conditions"]]
    print("Bundle:",bundle_hash,"jobs:",len(jobs),"output:",results,flush=True)
    print("Conditions:",meta["conditions"],flush=True)
    if args.dry_run:
        for anchor,cond in jobs:
            print("INPUT READY",anchor,cond,"sha256",signature(bundle_hash,meta,anchor,cond)[:12])
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Use --dry-run to validate on CPU.")
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    os.environ.setdefault("HF_HOME",str(out/"hf_cache"))
    processor=AutoProcessor.from_pretrained(
        meta["processor_id"],min_pixels=224*224,
        max_pixels=meta["settings"]["max_image_edge"]**2)
    model=Qwen3VLForConditionalGeneration.from_pretrained(
        meta["model_id"],dtype=torch.float16,device_map="auto",
        attn_implementation="sdpa",low_cpu_mem_usage=True)
    model.eval()
    print("GPU",torch.cuda.get_device_name(0),"model",meta["model_id"],flush=True)
    new=0
    for anchor,cond in jobs:
        sig=signature(bundle_hash,meta,anchor,cond)
        target=results/f"{Path(anchor).stem}__{cond}__{sig[:12]}.json"
        if target.exists():
            try:
                record=json.loads(target.read_text())
                if record.get("status")=="ok" and record.get("input_sha256")==sig:
                    print("SKIP",anchor,cond,flush=True)
                    continue
            except (ValueError,OSError):
                pass
        if new>=args.max_new_calls:
            break
        print("RUN",anchor,cond,flush=True)
        start=time.perf_counter()
        prompt=messages(root,meta,anchor,cond)
        inputs=None
        generated=None
        try:
            inputs=processor.apply_chat_template(
                prompt,tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors="pt").to(model.device)
            prompt_n=int(inputs.input_ids.shape[-1])
            with torch.inference_mode():
                generated=model.generate(**inputs,
                                         max_new_tokens=int(meta["settings"]["max_new_tokens"]),
                                         do_sample=False,use_cache=True)
            new_ids=generated[:,prompt_n:]
            answer=processor.batch_decode(
                new_ids,skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]
            record={"status":"ok","input_sha256":sig,"bundle_sha256":bundle_hash,
                    "anchor":anchor,"video_id":meta["cases"][anchor]["video_id"],
                    "clip_start_s":meta["cases"][anchor]["clip_start_s"],
                    "clip_end_s":meta["cases"][anchor]["clip_end_s"],
                    "condition":cond,"model_id":meta["model_id"],
                    "model_revision":getattr(model.config,"_commit_hash",None),
                    "processor_id":meta["processor_id"],
                    "prompt_text":meta["question"],"hint_text":meta["cases"][anchor]["hints"][cond],
                    "num_frames":len(meta["cases"][anchor]["frames"]),
                    "input_tokens":prompt_n,"new_tokens":int(new_ids.shape[-1]),
                    "response_raw":answer,
                    "wall_seconds":round(time.perf_counter()-start,2),
                    "max_gpu_memory_allocated_bytes":int(torch.cuda.max_memory_allocated()),
                    "created_utc":datetime.now(timezone.utc).isoformat()}
            write_atomic(target,record)
            print("SAVED",target,"elapsed",record["wall_seconds"],"seconds",flush=True)
        except Exception as error:
            write_atomic(results/(target.stem+".error.json"),{
                "status":"failed","input_sha256":sig,"anchor":anchor,"condition":cond,
                "exception":repr(error),"wall_seconds":round(time.perf_counter()-start,2)})
            raise
        finally:
            del inputs,generated,prompt
            gc.collect()
            torch.cuda.empty_cache()
        new+=1
    print("New completed this invocation:",new,flush=True)
    print("Results persist at:",results,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--max-new-calls",type=int,default=1,
                   help="Maximum NEW Qwen generations (default one-call GPU smoke test)")
    p.add_argument("--dry-run",action="store_true",
                   help="CPU-only verify input bundle, prompts and SHA256 frame identities")
    a=p.parse_args()
    assert a.max_new_calls>=0
    run(a)

if __name__=="__main__":
    main()
