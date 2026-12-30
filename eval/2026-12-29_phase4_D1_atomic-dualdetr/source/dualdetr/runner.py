#!/usr/bin/env python3
"""Prepare, preflight, train, evaluate, export a paper-based dual-level detector."""
import argparse
import contextlib
import copy
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import zipfile
import numpy as np
from common import HERE,now,read,write,check,prepare,verify
from data import WindowDataset,collate,decode_window,combine_recording,sha
from metrics import score_all,split_joint_predictions

def torch_setup(device,seed):
    import torch
    torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed)
    if device.startswith("cuda"):
        check(torch.cuda.is_available(),"CUDA unavailable")
        torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False
        torch.cuda.set_device(device)
    return torch

def send_batch(batch,device):
    x,mask,grid,targets,hints=batch
    targets=[{k:v.to(device) for k,v in t.items()} if t is not None else None for t in targets]
    return x.to(device),mask.to(device),grid.to(device),targets,hints

def model_create(cfg,device):
    from model import DualDETR
    return DualDETR(**cfg["model"]).to(device)

def runtime_receipt(torch,device):
    return {"python":sys.version,"torch":torch.__version__,"cuda":torch.version.cuda,"device":device,
            "name":torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU"}

def preflight(out,device):
    from losses import loss_all
    p,up,records,vocab,cfg=verify(out)
    torch=torch_setup(device,cfg["train"]["seed"])
    items=read(out/"train_windows.json")
    ds=WindowDataset(records["train"],items,True)
    # High-density real training window tests actual capacity and memory. No validation input.
    ranked=sorted(range(len(items)),key=lambda i:len(items[i]["targets"]),reverse=True)
    chosen=ranked[:cfg["data"]["batch_size"]]
    batch=collate([ds[i] for i in chosen]);x,m,g,t,_=send_batch(batch,device)
    model=model_create(cfg,device)
    if device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(device)
    start=time.monotonic()
    output=model(x,m,g);loss,detail=loss_all(output,t,cfg["loss"]);loss.backward()
    check(torch.isfinite(loss).item(),"Nonfinite preflight loss")
    grads=[v.grad for v in model.parameters() if v.grad is not None]
    check(grads and all(torch.isfinite(z).all().item() for z in grads),"Nonfinite/missing gradient")
    if device.startswith("cuda"):torch.cuda.synchronize(device)
    receipt={"status":"passed","created_at":now(),"plan_sha256":sha(out/"plan.json"),"device":device,
             "runtime":runtime_receipt(torch,device),"batch_shape":list(x.shape),
             "targets":[len(k["labels"]) for k in t],"loss":float(loss.detach()),"seconds":time.monotonic()-start,
             "parameters":sum(v.numel() for v in model.parameters()),
             "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None,
             "optimizer_updates":0}
    write(out/f"preflight_{device.replace(':','_')}.json",receipt)
    print(json.dumps(receipt,indent=2))

def ema_update(ema,model,decay):
    import torch
    with torch.no_grad():
        for e,m in zip(ema.parameters(),model.parameters()):e.mul_(decay).add_(m,alpha=1-decay)
        for e,m in zip(ema.buffers(),model.buffers()):e.copy_(m)

def atomic_save(torch,obj,path):
    temp=path.with_suffix(path.suffix+".tmp");torch.save(obj,temp);os.replace(temp,path)

def load_checkpoint(torch,path,token):
    # Only resume own local checkpoint; verify identity using sidecar before torch.load.
    side=read(path.with_suffix(path.suffix+".json"))
    check(side["sha256"]==sha(path) and side["plan_sha256"]==token,"Checkpoint identity mismatch")
    try: cp=torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:cp=torch.load(path,map_location="cpu") # trusted self-generated file, older PyTorch
    check(cp["plan_sha256"]==token,"Checkpoint belongs to another experiment")
    return cp

def save_checkpoint(torch,obj,path):
    atomic_save(torch,obj,path)
    write(path.with_suffix(path.suffix+".json"),{"sha256":sha(path),"plan_sha256":obj["plan_sha256"],"epoch":obj["epoch"]})

def evaluation(model,ds,records,vocab,cfg,device,folder,progress=None):
    import torch
    from torch.utils.data import DataLoader
    model.eval();raw=[]
    labels={v:k for k,v in vocab["atomic_operation"].items()}
    bs=cfg["data"]["batch_size"];loader=DataLoader(ds,batch_size=bs,shuffle=False,collate_fn=collate,num_workers=0)
    start=time.monotonic();n=0
    with torch.inference_mode():
        for batch in loader:
            x,m,g,_,hints=send_batch(batch,device)
            result=model(x,m,g)["final"]
            segments=result["segments"].cpu().numpy();logits=result["logits"].cpu().numpy();valid=result["valid"].cpu().numpy()
            for j,hint in enumerate(hints):
                raw.extend(decode_window(segments[j],logits[j],valid[j],hint,labels,cfg["inference"]["score_floor"]))
            n+=len(hints)
            if progress:progress(phase="validation",phase_done=n,phase_total=len(ds))
    if device.startswith("cuda"):torch.cuda.synchronize(device)
    elapsed=time.monotonic()-start
    by={}
    for r in raw:by.setdefault(r["video_id"],[]).append(r)
    retained=[]
    for r in records:retained.extend(combine_recording(by.get(r["id"],[]),cfg["inference"]["max_predictions_per_recording"]))
    allpred=retained+split_joint_predictions(retained,vocab)
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/"raw_window_predictions.json",{"windows":len(ds),"score_floor":cfg["inference"]["score_floor"],"rows":raw})
    write(folder/"predictions.json",{"recordings":[r["id"] for r in records],"rows":retained})
    if progress:progress(phase="scoring",phase_done=0,phase_total=1)
    scores=score_all(records,allpred)
    write(folder/"common_metrics.json",{"joint_projected":scores,"window_inference_wall_s":elapsed,
                 "inference_scope":"cold/warm cached input verification+load+forward+decode; excludes extraction, model initialization, scoring",
                 "windows":len(ds),"raw_above_floor":len(raw),"retained":len(retained)})
    return scores["atomic_operation"]["average_mAP"]

def train(args):
    out=args.out.resolve();p,up,records,vocab,cfg=verify(out,args.approve_plan)
    check(re.fullmatch(r"[A-Za-z0-9_-]+",args.run) is not None,"Invalid run ID")
    receipt=read(out/f"preflight_{args.device.replace(':','_')}.json")
    check(receipt["status"]=="passed" and receipt["plan_sha256"]==args.approve_plan and receipt["device"]==args.device,"Matching preflight required first")
    # A lock only coordinates Stage 1A and D1 package workers (same user/device0).
    lock=open(Path("/tmp")/f"labcv-phase4-cuda0-{os.getuid()}.lock","a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("Another Phase 4 worker is active")
    try:_train(args,p,records,vocab,cfg)
    finally:lock.close()

def _train(args,p,records,vocab,cfg):
    from losses import loss_all
    torch=torch_setup(args.device,cfg["train"]["seed"])
    from torch.utils.data import DataLoader
    out=args.out.resolve();work=out/"runs"/args.run;work.mkdir(parents=True,exist_ok=False)
    train_ds=WindowDataset(records["train"],read(out/"train_windows.json"),True)
    val_ds=WindowDataset(records["validation"],read(out/"validation_windows.json"),False)
    tc=cfg["train"];bs=cfg["data"]["batch_size"];steps=math.ceil(len(train_ds)/bs);total=steps*tc["epochs"]
    state={"pid":os.getpid(),"status":"running","phase":"initializing","epoch":0,"epochs":tc["epochs"],
           "completed":0,"total":total,"phase_done":0,"phase_total":0,"mean_update_s":None,"log":str(work/"worker.log")}
    def status(**kw):
        state.update(kw,last_progress_epoch=time.time(),last_progress_utc=now());write(work/"status.json",state)
    status();print(f"Training log: {state['log']}",flush=True)
    write(work/"run_receipt.json",{"started_utc":now(),"plan_sha256":args.approve_plan,
          "runtime":runtime_receipt(torch,args.device),"resume":str(args.resume) if args.resume else None,
          "model":"paper-based D1, not official release","optimizer_updates_per_epoch":steps})
    with open(work/"worker.log","w",buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            model=model_create(cfg,args.device);ema=copy.deepcopy(model).eval()
            for v in ema.parameters():v.requires_grad_(False)
            opt=torch.optim.AdamW(model.parameters(),lr=tc["learning_rate"],weight_decay=tc["weight_decay"])
            start_epoch=0;best=-1.;best_ref=None
            if args.resume:
                cp=load_checkpoint(torch,args.resume.resolve(),args.approve_plan)
                model.load_state_dict(cp["model"],strict=True);ema.load_state_dict(cp["ema"],strict=True);opt.load_state_dict(cp["optimizer"])
                start_epoch=int(cp["epoch"]);best=float(cp["best_metric"]);best_ref=cp["best_reference"]
                torch.set_rng_state(cp["cpu_rng"])
                if args.device.startswith("cuda") and cp["cuda_rng"] is not None:torch.cuda.set_rng_state(cp["cuda_rng"],args.device)
                check(start_epoch<tc["epochs"],"Checkpoint already completed all epochs")
                del cp
            done=start_epoch*steps;status(completed=done)
            if args.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(args.device)
            average_elapsed=0.;n_new=0
            for ep in range(start_epoch,tc["epochs"]):
                gen=torch.Generator().manual_seed(tc["seed"]+ep)
                loader=DataLoader(train_ds,batch_size=bs,shuffle=True,generator=gen,num_workers=0,collate_fn=collate)
                lr=tc["learning_rate"]*(.1 if tc["lr_drop_last_epochs"] and ep>=tc["epochs"]-tc["lr_drop_last_epochs"] else 1)
                for pg in opt.param_groups:pg["lr"]=lr
                model.train();epoch_loss=[]
                status(phase="training",epoch=ep+1,phase_done=0,phase_total=steps)
                for bi,batch in enumerate(loader):
                    t0=time.monotonic();x,m,g,targets,_=send_batch(batch,args.device)
                    opt.zero_grad(set_to_none=True)
                    output=model(x,m,g);loss,parts=loss_all(output,targets,cfg["loss"])
                    check(torch.isfinite(loss).item(),"Nonfinite loss")
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),tc["grad_clip"],error_if_nonfinite=True)
                    opt.step();ema_update(ema,model,tc["ema_decay"])
                    if args.device.startswith("cuda"):torch.cuda.synchronize(args.device)
                    sec=time.monotonic()-t0;n_new+=1;average_elapsed+=(sec-average_elapsed)/n_new
                    done+=1;value=float(loss.detach());epoch_loss.append(value)
                    row={"epoch":ep+1,"batch":bi+1,"update":done,"loss":value,"grad_norm":float(norm),
                         "lr":lr,"seconds":sec,**{k:float(v.detach()) for k,v in parts.items()}}
                    with open(work/"train.jsonl","a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
                    status(completed=done,phase_done=bi+1,mean_update_s=average_elapsed)
                    if bi==0 or (bi+1)%10==0 or bi+1==steps:print(f"Epoch {ep+1}/{tc['epochs']} batch {bi+1}/{steps} loss {value:.4f}",flush=True)
                metric=None
                if (ep+1)%tc["eval_every"]==0 or ep+1==tc["epochs"]:
                    metric=evaluation(ema,val_ds,records["validation"],vocab,cfg,args.device,work/"validation"/f"epoch_{ep+1:03d}",status)
                    print(f"Validation avg joint mAP: {metric:.6f}",flush=True)
                improved=metric is not None and metric>best
                if improved:best=metric;best_ref=str(work/"best.pt")
                checkpoint={"plan_sha256":args.approve_plan,"epoch":ep+1,"model":model.state_dict(),"ema":ema.state_dict(),
                            "optimizer":opt.state_dict(),"cpu_rng":torch.get_rng_state(),
                            "cuda_rng":torch.cuda.get_rng_state(args.device) if args.device.startswith("cuda") else None,
                            "best_metric":best,"best_reference":best_ref,"val_metric":metric}
                status(phase="checkpoint",phase_done=0,phase_total=1)
                save_checkpoint(torch,checkpoint,work/"last.pt")
                if improved:save_checkpoint(torch,checkpoint,work/"best.pt")
                write(work/"epoch_summaries"/f"epoch_{ep+1:03d}.json",{"epoch":ep+1,"mean_training_loss":float(np.mean(epoch_loss)),"validation_average_joint_mAP":metric,"best_metric":best,"best_reference":best_ref})
                status(phase_done=1)
            write(work/"summary.json",{"status":"completed","optimizer_updates":done,"best_validation_average_joint_mAP":best,
                                       "best_checkpoint":best_ref,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None,
                                       "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(args.device) if args.device.startswith("cuda") else None})
            status(status="completed",phase="completed")
        except BaseException as e:
            traceback.print_exc(file=log);status(status="failed",error=f"{type(e).__name__}: {e}");raise

def score_native(args):
    # No model or GPU required. Use pinned upstream FineBio scorer on saved validation rows.
    import pandas as pd
    out=args.out.resolve();p,up,records,vocab,cfg=verify(out)
    f=args.predictions.resolve()
    rows=read(f);check(set(rows["recordings"])=={r["id"] for r in records["validation"]},"Prediction scope is not all official validation recordings")
    pred=rows["rows"];check(all(x["video_id"] in set(rows["recordings"]) and x["head"]=="atomic_operation" for x in pred),"Invalid prediction scope/type")
    pred=pred+split_joint_predictions(pred,vocab)
    root=Path(up["repo"])/"atomic_operation_detection/actionformer2"
    target=root/"libs/utils/metrics.py"
    check(sha(target)==up["upstream_source_hashes"]["libs/utils/metrics.py"],"Native evaluator differs from Stage1A source hash")
    spec=importlib.util.spec_from_file_location("native_metrics",target);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    result={}
    from metrics import HEADS,THRESHOLDS
    for head in HEADS:
        gt=tuple({"id":r["id"],"segments":np.asarray([[e["start_s"],e["end_s"]] for e in r["events"]],dtype=np.float32).reshape(-1,2),
                  "labels":np.asarray([e["ids"][head] for e in r["events"]],dtype=np.int64)} for r in records["validation"])
        frame=pd.DataFrame([{"video-id":x["video_id"],"t-start":x["start_s"],"t-end":x["end_s"],"label":x["label_id"],"score":x["score"]} for x in pred if x["head"]==head],
                           columns=["video-id","t-start","t-end","label","score"])
        ev=m.ANETdetection(gt,split="validation",tiou_thresholds=np.asarray(THRESHOLDS),num_workers=1,dataset_name=head)
        a,avg,r=ev.evaluate(frame,verbose=True)
        result[head]={"tiou":list(THRESHOLDS),"mAP":a.tolist(),"average_mAP":float(avg),"recall_at_kx":r.tolist()}
    dest=f.parent/"native_metrics.json";check(not dest.exists(),"Native metrics already exist; preserve previous result")
    write(dest,{"joint_projected":result,"source_sha256":sha(target),"prediction_sha256":sha(f)})
    print(dest)

def export(args):
    out=args.out.resolve();check(re.fullmatch(r"[A-Za-z0-9_-]+",args.run) is not None,"Invalid run ID")
    work=out/"runs"/args.run
    check(read(work/"status.json")["status"] in {"completed","failed"},"Worker not finished")
    dest=args.archive.resolve();check(not dest.exists(),"Export exists")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
        for n in ("plan.json","resolved_config.json","window_audit.json"):z.write(out/n,n)
        for f in sorted(work.rglob("*")):
            if not f.is_file() or (f.suffix==".pt" and not args.include_weights):continue
            z.write(f,str(f.relative_to(out)))
    print(f"{dest} | SHA256 {sha(dest)}")

def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("prepare");a.add_argument("--stage1-out",type=Path,required=True);a.add_argument("--config",type=Path,default=HERE/"config.json");a.add_argument("--out",type=Path,required=True)
    for cmd in ("verify","preflight","train","monitor","score-native","export"):
        a=s.add_parser(cmd);a.add_argument("--out",type=Path,required=True)
        if cmd in ("preflight","train"):a.add_argument("--device",choices=("cpu","cuda:0"),default="cuda:0")
        if cmd in ("train","monitor","export"):a.add_argument("--run",default="d1")
        if cmd=="train":a.add_argument("--approve-plan",required=True);a.add_argument("--resume",type=Path)
        if cmd=="score-native":a.add_argument("--predictions",type=Path,required=True)
        if cmd=="export":a.add_argument("--archive",type=Path,required=True);a.add_argument("--include-weights",action="store_true")
    args=p.parse_args();args.out=args.out.resolve()
    try:
        if args.cmd=="prepare":prepare(args.stage1_out,args.out,args.config)
        elif args.cmd=="verify":verify(args.out);print("Verified immutable plan and Stage1A inputs.")
        elif args.cmd=="preflight":preflight(args.out,args.device)
        elif args.cmd=="train":train(args)
        elif args.cmd=="monitor":
            from monitor import show
            show(args.out,args.run)
        elif args.cmd=="score-native":score_native(args)
        elif args.cmd=="export":export(args)
    except (ValueError,OSError,RuntimeError,KeyError) as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(2)
if __name__=="__main__":cli()
