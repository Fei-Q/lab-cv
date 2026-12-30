"""Immutable plan and safety preflight, stdlib-only apart from data utilities."""
import datetime as dt
import json
import os
import math
from pathlib import Path
import re
from data import sha,build_windows,coverage

HERE=Path(__file__).resolve().parent
FILES=("model.py","losses.py","data.py","metrics.py","common.py","runner.py","semantics.py","D1_REFERENCE.json")
SPLIT_COUNTS={"train":161,"validation":30}
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n");os.replace(tmp,p)
def check(c,m):
    if not c:raise ValueError(m)
def source_hashes():return {x:sha(HERE/x) for x in FILES}

def validate_config(cfg):
    check(cfg["schema"]=="labcv.phase4.d2a.v1","Invalid config schema")
    m,d,t,l,i=[cfg[x] for x in ("model","data","train","loss","inference")]
    check(m["input_dim"]==2048 and m["num_classes"]==244,"Require official Stage1 I3D and full-action vocabulary")
    check(all(type(m[k]) is int and m[k]>0 for k in ("hidden_dim","encoder_layers","decoder_layers","heads","points","num_queries","ffn_factor")) and m["hidden_dim"]%(4*m["heads"])==0,"Invalid branch dimensions")
    check(0<m["initial_duration"]<1 and 0<=m["dropout"]<1,"Invalid model scalar")
    check(type(d["window_features"]) is int and d["window_features"]>=2 and type(d["batch_size"]) is int and d["batch_size"]>=1,"Invalid data dimensions")
    check(0<d["train_stride_ratio"]<=1 and 0<d["eval_stride_ratio"]<=1,"Invalid crop stride")
    check(t["epochs"]>=1 and t["eval_every"]>=1 and 0<=t["lr_drop_last_epochs"]<t["epochs"] and t["learning_rate"]>0 and 0<=t["ema_decay"]<1 and t["grad_clip"]>0,"Invalid training settings")
    check(0<l["focal_alpha"]<1 and l["focal_gamma"]>=0 and all(math.isfinite(v) and v>=0 for v in l.values()),"Invalid loss settings")
    check(i["score_floor"]==0.0 and i["max_predictions_per_recording"]>0 and i["prediction_policy"]=="factorized_top1_official_tuple_center_ownership","Invalid inference policy")
    return cfg

def upstream_inputs(stage1):
    plan=read(stage1/"plan.json")
    check(plan["schema"]=="labcv.phase4.stage1.v1","Not a Stage1A plan")
    for name,h in plan["prepared_hashes"].items():check(sha(stage1/name)==h,f"Stage1 artifact changed: {name}")
    check(read(stage1/"audit.json")["status"]=="ready","Stage1 audit not ready")
    result={}
    seen=set()
    for part,count in SPLIT_COUNTS.items():
        records=read(stage1/f"{part}.json")["records"]
        check(len(records)==count and all(r["split"]==part for r in records),f"Wrong official {part} count")
        for r in records:
            check(re.fullmatch(r"P\d{2}_\d{2}_\d{2}",r["id"]) is not None and r["id"] not in seen,"Invalid or overlapping recording ID")
            seen.add(r["id"])
            check(r["feature"]["shape"][1]==2048 and Path(r["feature"]["path"]).is_file(),f"Missing/wrong I3D {r['id']}")
            check(Path(r["feature"]["path"]).stat().st_size==r["feature"]["bytes"],f"Feature size changed {r['id']}")
            for e in r["events"] if part=="train" else []:
                check(0<=int(e["ids"]["atomic_operation"])<244,"Invalid training label")
        result[part]=records
    vocab=read(stage1/"vocabulary.json")
    check(len(vocab["atomic_operation"])==244 and sorted(vocab["atomic_operation"].values())==list(range(244)),"Invalid vocabulary")
    return plan,result,vocab

def prepare(stage1,out,config,d1=None,initialization="scratch"):
    stage1=stage1.resolve();out=out.resolve()
    check(not (out/"plan.json").exists() and not (out/"runs").exists(),"Existing plan/runs; use new directory")
    out.mkdir(parents=True,exist_ok=True)
    p,records,v=upstream_inputs(stage1)
    cfg=validate_config(read(config));d=cfg["data"]
    from semantics import role_table,validate_event_roles
    table=role_table(v)
    validate_event_roles(records["train"],table)
    validate_event_roles(records["validation"],table)
    check(initialization in ("scratch","warm"),"Invalid initialization")
    init={"mode":initialization}
    if d1 is not None:
        d1=Path(d1).resolve();ref=read(HERE/"D1_REFERENCE.json")
        check(sha(d1/"plan.json")==ref["plan_sha256"],"D1 reference plan mismatch")
        dp=read(d1/"plan.json")
        check(dp["stage1_plan_sha256"]==sha(stage1/"plan.json"),"D1 Stage1 input mismatch")
        for n,h in dp["artifact_hashes"].items():check(sha(d1/n)==h,f"D1 input changed: {n}")
        old=read(d1/"resolved_config.json")
        for k in ("model","data","train"):check(old[k]==cfg[k],f"D2A {k} differs from D1")
        init["d1_plan_sha256"]=ref["plan_sha256"]
        if initialization=="warm":
            cp=d1/"runs/d1/best.pt";side=read(cp.with_suffix(".pt.json"))
            check(side==ref["best_checkpoint"] and sha(cp)==side["sha256"],"Wrong D1 best checkpoint")
            init.update(checkpoint=str(cp),checkpoint_sha256=side["sha256"],checkpoint_epoch=side["epoch"],weights="ema")
    else:
        check(initialization=="scratch","Warm start requires verified D1 directory")
        check(SPLIT_COUNTS!={"train":161,"validation":30},"Real runs must use the completed D1 directory")
    
    train=build_windows(records["train"],d["window_features"],d["train_stride_ratio"],True)
    # Evaluation geometry uses metadata only (no validation label-informed window selection).
    val=build_windows(records["validation"],d["window_features"],d["eval_stride_ratio"],False)
    audit=coverage(records["train"],train,cfg["model"]["num_queries"])
    audit["validation_windows"]=len(val)
    audit["warnings"]=[]
    if audit["events_not_fully_contained_in_any_train_window"]:
        audit["warnings"].append("Some training events have no fully containing crop. Clipped targets retained; consider longer explicit crop if many.")
    write(out/"window_audit.json",audit)
    if audit["capacity_overflows"]:raise ValueError(f"Query capacity insufficient in {len(audit['capacity_overflows'])} training windows; inspect window_audit.json, increase queries or change window config and reprepare")
    write(out/"train_windows.json",train);write(out/"validation_windows.json",val)
    write(out/"resolved_config.json",cfg)
    write(out/"role_table.json",table)
    if d1 is not None:
        for n in ("train_windows.json","validation_windows.json"):
            check(sha(out/n)==dp["artifact_hashes"][n],f"D2A windows differ from D1: {n}")
    final={"schema":cfg["schema"],"created_at":now(),"experiment":"D2A-factorized-DualDETR","stage1":str(stage1),
           "stage1_plan_sha256":sha(stage1/"plan.json"),"source_hashes":source_hashes(),
           "artifact_hashes":{n:sha(out/n) for n in ("window_audit.json","train_windows.json","validation_windows.json","resolved_config.json","role_table.json")},
           "training_scope":"161 official FPV train; 30 official validation; no test",
           "initialization":init,"paper":"https://arxiv.org/html/2404.00653v1"}
    write(out/"plan.json",final)
    print(json.dumps(audit,indent=2));print("PLAN_SHA256="+sha(out/"plan.json"))
    return final

def verify(out,token=None):
    p=read(out/"plan.json");check(p["schema"]=="labcv.phase4.d2a.v1","Wrong plan schema")
    if token is not None:check(token==sha(out/"plan.json"),"Incorrect approval hash")
    check(p["source_hashes"]==source_hashes(),"Scientific source changed; reprepare new plan")
    for n,h in p["artifact_hashes"].items():check(sha(out/n)==h,f"Artifact changed: {n}")
    s=Path(p["stage1"]);check(sha(s/"plan.json")==p["stage1_plan_sha256"],"Stage1 plan changed")
    upstream,records,vocab=upstream_inputs(s)
    cfg=validate_config(read(out/"resolved_config.json"))
    from semantics import role_table
    check(read(out/"role_table.json")==role_table(vocab),"Role mapping changed")
    init=p["initialization"]
    if init["mode"]=="warm":check(sha(Path(init["checkpoint"]))==init["checkpoint_sha256"],"D1 checkpoint changed")
    return p,upstream,records,vocab,cfg
