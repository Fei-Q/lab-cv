#!/usr/bin/env python3
"""D0 frozen released FineBio ActionFormer: per-recording outputs and official scorer."""
import argparse
import contextlib
import fcntl
import importlib.util
import os
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np
from stage1 import CFG,HERE,NATIVE,HEADS,read,write,sha,require,verify_plan,now
from metrics import reference_rows,score_all,split_joint_predictions

def native_score(root,records,rows):
    # Import the pinned evaluator by file, not an unrelated environment package.
    import pandas as pd
    spec=importlib.util.spec_from_file_location("finebio_native_metrics", root/"libs/utils/metrics.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result={}
    for head in HEADS:
        gt=tuple({"id":r["id"],
                  "segments":np.asarray([[e["start_s"],e["end_s"]] for e in r["events"]],dtype=np.float32).reshape(-1,2),
                  "labels":np.asarray([e["ids"][head] for e in r["events"]],dtype=np.int64)} for r in records)
        pred=pd.DataFrame([{"video-id":x["video_id"],"t-start":x["start_s"],"t-end":x["end_s"],
                            "label":x["label_id"],"score":x["score"]} for x in rows if x["head"]==head],
                          columns=["video-id","t-start","t-end","label","score"])
        ev=module.ANETdetection(gt,split="validation",tiou_thresholds=np.asarray(CFG["tiou_thresholds"]),
                                num_workers=1,dataset_name=head)
        m,avg,recall=ev.evaluate(pred,verbose=True)
        result[head]={"tiou":CFG["tiou_thresholds"],"mAP":m.tolist(),"average_mAP":float(avg),"recall_at_kx":recall.tolist()}
    return result

def load_model(plan,work):
    import torch,yaml
    root=Path(plan["repo"])/NATIVE
    os.chdir(root);sys.path.insert(0,str(root));sys.path.insert(0,str(root/"libs/utils"))
    from libs.core import load_config
    from libs.modeling import make_meta_arch
    from libs.utils.inference import inference_multi_prediction_each
    from nms_1d_cpu import softnms
    require(torch.cuda.is_available(),"CUDA unavailable; use original temporal GPU env")
    torch.manual_seed(CFG["seed"]);torch.cuda.manual_seed_all(CFG["seed"])
    torch.backends.cudnn.benchmark=False
    segs=torch.tensor([[0.,1.],[.1,1.1],[2.,3.]])
    scores=torch.tensor([.9,.8,.7]);dets=torch.empty((3,3))
    idx=softnms(segs,scores,dets,.1,.4,.001,2)
    require(idx.ndim==1 and len(idx)>0,"Native NMS extension smoke check failed")
    config=yaml.safe_load((root/"configs/finebio_i3d_multi.yaml").read_text())
    config["val_split"]=["validation"];config["loader"]={"batch_size":1,"num_workers":0}
    config["devices"]=["cuda:0"]
    config["dataset"]["feat_folder"]=plan["features_root"]
    cfgfile=work/"actionformer_config.yaml"; cfgfile.write_text(yaml.safe_dump(config,sort_keys=False))
    cfg=load_config(str(cfgfile))
    require(cfg["dataset"]["feat_stride"]==4 and cfg["dataset"]["num_frames"]==16
            and cfg["dataset"]["downsample_rate"]==1 and cfg["dataset"]["default_fps"] is None,
            "Native feature alignment mismatch")
    cfg["model"].update(num_classes=[10,35,36],with_op_pred=True,op_pred_method="cls_head",apply_op_graph_modeling=False)
    # Only load the hash-verified, previously recorded trusted local checkpoint.
    cp=plan["checkpoint"]["path"]
    try: saved=torch.load(cp,map_location="cpu",weights_only=False)
    except TypeError: saved=torch.load(cp,map_location="cpu") # PyTorch 1.12
    require("state_dict_ema" in saved,"Missing EMA checkpoint weights")
    state={k.removeprefix("module."):v for k,v in saved["state_dict_ema"].items()}
    require([state[f"cls_head.{i}.cls_head.conv.weight"].shape[0] for i in range(3)]==[10,35,36],"Unexpected checkpoint heads")
    require(any(k.startswith("op_cls_head.") for k in state) and not any(k.startswith(("op_grpe_net.","refine_op_cls_head.")) for k in state),"Unexpected learned operation head")
    del saved
    model=make_meta_arch(cfg["model_name"],**cfg["model"])
    model.load_state_dict(state,strict=True);del state
    model.cuda().eval()
    write(work/"resolved_config.json",cfg)
    write(work/"runtime.json",{"python":sys.version,"torch":torch.__version__,"cuda":torch.version.cuda,
          "device":torch.cuda.get_device_name(0),"feature_stride":4,"feature_width":16,
          "checkpoint_sha256":plan["checkpoint"]["sha256"],"source_commit":plan["source_commit"]})
    return model,cfg,inference_multi_prediction_each

def infer_one(model,cfg,infer,r,vocab):
    import torch
    f=Path(r["feature"]["path"])
    require(sha(f)==r["feature"]["sha256"],f"Feature changed: {r['id']}")
    x=np.load(f,allow_pickle=False).astype(np.float32)
    require(list(x.shape)==r["feature"]["shape"] and np.isfinite(x).all(),"Feature shape/finite mismatch")
    sample={"video_id":r["id"],"feats":torch.from_numpy(np.ascontiguousarray(x.T)),
            "segments":None,"labels":None,"fps":r["fps"],"duration":r["duration_s"],"feat_stride":4,"feat_num_frames":16}
    with torch.inference_mode():
        points,masks,logits,offsets=model([sample])
        decoded=infer(cfg["test_cfg"],model.num_classes,[sample],points,masks,logits,[offsets]*len(logits))
    require(len(decoded)==4,"Unexpected decoded head count")
    rows=[]
    for h,head in zip(HEADS,decoded):
        require(len(head)==1 and head[0]["video_id"]==r["id"],"Decoded video mismatch")
        item=head[0]; inv={i:k for k,i in vocab[h].items()}
        segments=item["segments"].detach().cpu().numpy();labels=item["labels"].detach().cpu().numpy();scores=item["scores"].detach().cpu().numpy()
        require(len(segments)==len(labels)==len(scores)<=cfg["test_cfg"]["max_seg_num"],"Unexpected native count")
        for (s,e),label,score in zip(segments,labels,scores):
            s,e,score=float(s),float(e),float(score);label=int(label)
            require(np.isfinite([s,e,score]).all() and label in inv and 0<=label<CFG["classes"][h],"Invalid native output")
            require(-1e-4<=s<=e<=r["duration_s"]+1e-4,"Invalid native segment interval")
            rows.append({"video_id":r["id"],"head":h,"label_id":label,"label":inv[label],
                         "start_s":s,"end_s":e,"score":score,"degenerate":e<=s})
    torch.cuda.synchronize()
    return rows

def run(args):
    # Prevent overlapping GPU runs launched by this package under the same VM account.
    lock_path=Path("/tmp")/f"labcv-phase4-cuda0-{os.getuid()}.lock"
    lock=open(lock_path,"a")
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError("Another Phase 4 baseline worker holds the local GPU lock")
    try: _run(args)
    finally: lock.close()

def _run(args):
    out=args.out.resolve()
    plan=verify_plan(out,args.approve_plan,checkpoint=True)
    require(re.fullmatch(r"[A-Za-z0-9_-]+",args.run) is not None,"Unsafe run name")
    work=out/"runs"/args.run
    work.mkdir(parents=True,exist_ok=False)
    rows=read(out/"validation.json")["records"];vocab=read(out/"vocabulary.json")
    require(len(rows)==CFG["partitions"]["validation"] and all(r["split"]=="validation" for r in rows),"Not official validation input")
    state={"pid":os.getpid(),"status":"running","phase":"initializing","completed":0,"total":len(rows),
           "current":None,"log":str(work/"worker.log"),"mean_recording_s":0.0}
    def status(**kw):
        state.update(kw,last_progress_epoch=time.time(),last_progress_utc=now())
        write(work/"status.json",state)
    status()
    print(f"Worker log: {state['log']}",flush=True)
    write(work/"run_plan.json",{"plan_sha256":args.approve_plan,"run":args.run,"started":now(),"experiment":plan["experiment"]})
    with open(work/"worker.log","w",buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            model,cfg,infer=load_model(plan,work)
            status(phase="inference")
            raw=[];timings=[]
            for i,r in enumerate(rows):
                # start of a new recording is real progress; dashboard refresh never updates this file.
                status(current=r["id"])
                t=time.monotonic()
                pred=infer_one(model,cfg,infer,r,vocab)
                sec=time.monotonic()-t
                write(work/"predictions"/f"{r['id']}.json",{"rows":pred,"elapsed_s":sec,"video_id":r["id"]})
                raw.extend(pred);timings.append(sec)
                status(completed=i+1,mean_recording_s=float(np.mean(timings)))
                print(f"[{i+1}/{len(rows)}] {r['id']} {len(pred)} candidates {sec:.2f}s",flush=True)
            status(phase="scoring",current=None)
            write(work/"raw_predictions.json",{"records":[r["id"] for r in rows],"rows":raw})
            native=score_all(rows,raw)
            projected=score_all(rows,[r for r in raw if r["head"]=="atomic_operation"]+split_joint_predictions(raw,vocab))
            write(work/"common_metrics.json",{"native_heads":native,"joint_projected":projected,
                    "wall_infer_s":sum(timings),"per_recording_mean_s":float(np.mean(timings)),
                    "timing_scope":"per-recording feature hash + load + model + native postprocessing; excludes extraction/model load/scoring"})
            # Native evaluator cross-check. Keep common metrics on disk if dependencies fail.
            official=native_score(Path(plan["repo"])/NATIVE,rows,raw)
            official_projected=native_score(Path(plan["repo"])/NATIVE,rows,
                              [r for r in raw if r["head"]=="atomic_operation"]+split_joint_predictions(raw,vocab))
            write(work/"native_metrics.json",{"native_heads":official,"joint_projected":official_projected,
                   "source":"FineBio pinned libs/utils/metrics.py","tolerance_note":"native casts reference intervals to float32; ties and boundary threshold precision can differ"})
            deltas={h:max(abs(a-b) for a,b in zip(native[h]["mAP"],official[h]["mAP"])) for h in HEADS}
            write(work/"metric_crosscheck.json",{"max_abs_map_delta":deltas,
                   "warning": any(d>1e-4 for d in deltas.values())})
            import torch
            write(work/"compute.json",{"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(0),
                                       "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(0)})
            status(status="completed",phase="completed",current=None)
        except BaseException as e:
            traceback.print_exc(file=log)
            status(status="failed",error=f"{type(e).__name__}: {e}")
            raise

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--run",required=True);p.add_argument("--approve-plan",required=True)
    run(p.parse_args())
