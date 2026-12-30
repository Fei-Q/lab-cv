#!/usr/bin/env python3
"""Phase 4 Stage 1: strict local input audit and guarded D0 execution."""
import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
NATIVE = Path("atomic_operation_detection/actionformer2")
HEADS = ("verb", "manipulated", "affected", "atomic_operation")
SPLIT = {"train": "train", "training": "train", "valid": "validation", "val": "validation",
         "validation": "validation", "test": "test", "testing": "test"}
VID = re.compile(r"^P\d{2}_\d{2}_\d{2}$")

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, p)

def read(p):
    return json.loads(Path(p).read_text())

def require(cond, message):
    if not cond:
        raise ValueError(message)

def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

def source_fingerprint():
    names = ["stage1.py", "baseline_worker.py", "metrics.py", "config.json"]
    return {n: sha(HERE/n) for n in names}

def inspect_repo(repo):
    require(git(repo, "rev-parse", "HEAD") == CFG["finebio_commit"], "FineBio checkout does not match pinned commit")
    require(not git(repo, "status", "--porcelain", "--untracked-files=no"), "FineBio tracked files are modified; use clean pinned checkout")
    root = repo/NATIVE
    required = ["configs/finebio_i3d_multi.yaml", "libs/datasets/finebio.py",
                "libs/modeling/meta_archs.py", "libs/utils/inference.py", "libs/utils/metrics.py",
                "data/annotations/atomic_operation_to_int.json", "data/annotations/verb_to_int.json",
                "data/annotations/object_to_int.json", "data/annotations/fuse_matrix.npy"]
    for x in required:
        require((root/x).is_file(), f"FineBio missing required source/input {root/x}")
    return root, {x: sha(root/x) for x in required}

def read_vocab(root):
    p = root/"data/annotations"
    vb, ob, op = (read(p/f"{x}_to_int.json") for x in ("verb", "object", "atomic_operation"))
    for d, n in ((vb,10),(ob,36),(op,244)):
        require(len(d)==n and all(type(v) is int for v in d.values()) and sorted(d.values())==list(range(n)), "Unexpected vocabulary: expected exact official contiguous IDs")
    require(ob.get("none")==35, "Expected official null-target label 'none' ID 35")
    return {"verb":vb, "manipulated":ob, "affected":ob, "atomic_operation":op}

def event_from_annotation(a, vocab, duration):
    labels = {h: a[h+"_label"] for h in HEADS}
    ids = {}
    for h, label in labels.items():
        require(label in vocab[h], f"Unknown {h} label: {label}")
        ids[h] = vocab[h][label]
        require(ids[h] < CFG["classes"][h], f"Out-of-range {h} label {label}")
    expected = "-".join([labels["verb"], labels["manipulated"]] +
                       ([] if labels["affected"]=="none" else [labels["affected"]]))
    require(labels["atomic_operation"] == expected, f"Atomic tuple mismatch: {labels}")
    s,e = map(float, a["segment"])
    require(math.isfinite(s) and math.isfinite(e) and 0 <= s < duration and s < e <= duration+CFG.get("annotation_end_rounding_tolerance_s",0.25),
            f"Invalid annotation interval {[s,e]} duration {duration}")
    require(a.get("hand_label") in ("left","right"), "Unexpected/missing hand label")
    return {"start_s":s,"end_s":e,"labels":labels,"ids":ids,"hand":a["hand_label"],
            "end_exceeds_recording_s":max(0.,e-duration)}

def inspect_feature(p, duration, fps):
    require(p.is_file(), f"Feature missing: {p}")
    x = np.load(p, mmap_mode="r", allow_pickle=False)
    require(x.ndim==2 and x.shape[1]==CFG["feature_dim"] and x.shape[0]>0,
            f"Expected T x 2048 atomic I3D, got {x.shape}")
    require(x.dtype.kind=="f", f"Expected floating-point I3D, got {x.dtype}")
    for k in range(0,len(x),512):
        require(np.isfinite(x[k:k+512]).all(), f"Non-finite feature values: {p}")
    expected = math.ceil(round(duration*fps)/CFG["feature_stride_frames"])
    require(abs(len(x)-expected)<=CFG["max_feature_length_error"],
            f"Unexpected feature length {len(x)} vs ~{expected}; check view, stride, FPS, duration")
    return {"path":str(p.resolve()),"shape":list(x.shape),"dtype":str(x.dtype),
            "bytes":p.stat().st_size,"sha256":sha(p),"expected_length":expected,
            "length_delta":len(x)-expected}

def event_density(records):
    """Train-only diagnostic for sizing candidate windows; not a new model setting."""
    result={str(w):0 for w in (16,32,64,128)}
    max_concurrent=0
    for r in records:
        unique={(e["start_s"],e["end_s"],e["ids"]["atomic_operation"]) for e in r["events"]}
        intervals=[(s,e) for s,e,_ in sorted(unique)]
        if not intervals: continue
        points=sorted([(s,1) for s,e in intervals]+[(e,-1) for s,e in intervals])
        active=0
        for _,delta in points:
            active+=delta;max_concurrent=max(max_concurrent,active)
        # Maximum overlap with a width-W window. Anchor epsilon inside each event
        # entry time and at zero; this estimates upper capacity when windows clip.
        for w in (16,32,64,128):
            for left in {0.0,*[max(0.0,s-w+1e-7) for s,e in intervals]}:
                if left>max(0.0,r["duration_s"]-w)+1e-7: continue
                n=sum(s<left+w and e>left for s,e in intervals)
                result[str(w)]=max(result[str(w)],n)
    return {"max_concurrent":max_concurrent,"maximum_events_intersecting_window_s":result,
            "note":"Exact joint-event duplicate removal; exploratory capacity diagnostic, not a selected window/query setting."}

def audit(repo, annotations, features, ckpt, out):
    root, srchashes = inspect_repo(repo)
    vocab = read_vocab(root)
    raw = read(annotations)
    require(isinstance(raw.get("database"),dict), "annotation_all.json must contain a database")
    require({h:raw["type_info"][h]["num_classes"] for h in HEADS}==CFG["classes"], "Unexpected type_info")
    errors, rows, counts, native_splits = [], [], collections.Counter(), collections.defaultdict(set)
    # Count test membership only. No held-out annotations or features are inspected/exported.
    for vid, rec in raw["database"].items():
        try:
            require(VID.fullmatch(vid) is not None, f"Not an expected FPV recording ID: {vid}")
            rawsplit = rec["subset"].lower()
            require(rawsplit in SPLIT, f"Unknown subset {rawsplit}")
            part = SPLIT[rawsplit]
            counts[part] += 1
            native_splits[part].add(rawsplit)
            if part == "test":
                continue
            fps,duration = float(rec["fps"]),float(rec["duration"])
            require(math.isfinite(fps) and fps>0 and math.isfinite(duration) and duration>0, "Invalid FPS/duration")
            require(isinstance(rec.get("annotations"),list), "Missing annotation list")
            events = [event_from_annotation(a,vocab,duration) for a in rec["annotations"]]
            f = inspect_feature(features/f"{vid}.npy",duration,fps)
            rows.append({"id":vid,"split":part,"native_split":rawsplit,"fps":fps,"duration_s":duration,"feature":f,
                         "events":events})
            print(f"[audit {len(rows)}/{CFG['partitions']['train']+CFG['partitions']['validation']}] {vid} {part} T={f['shape'][0]} events={len(events)}", flush=True)
        except (ValueError,KeyError,TypeError,OSError,OverflowError) as e:
            errors.append({"recording_id":vid,"error":str(e)})
    if dict(counts)!=CFG["partitions"]:
        errors.append({"error":f"Split counts {dict(counts)} differ from official {CFG['partitions']}"})
    # Validate partition trial IDs, use official membership rather than any random reassignment.
    for part, vals in native_splits.items():
        if len(vals)!=1: errors.append({"error":f"Multiple native spellings for {part}: {sorted(vals)}"})
    ckpt_info=None
    if ckpt is not None:
        try:
            require(ckpt.is_file(),f"Checkpoint missing: {ckpt}")
            require(ckpt.stat().st_size==CFG["actionformer_checkpoint_bytes"],"Checkpoint byte size differs from recorded release")
            require(sha(ckpt)==CFG["actionformer_checkpoint_sha256"],"Checkpoint SHA256 differs from recorded release")
            ckpt_info={"path":str(ckpt.resolve()),"sha256":CFG["actionformer_checkpoint_sha256"],"bytes":ckpt.stat().st_size}
        except (ValueError,OSError) as e:
            errors.append({"error":str(e)})
    stats={}
    for part in ("train","validation"):
        subset=[r for r in rows if r["split"]==part]
        unique=[len({(e["start_s"],e["end_s"],e["ids"]["atomic_operation"]) for e in r["events"]}) for r in subset]
        raw_n=sum(len(r["events"]) for r in subset)
        stats[part]={"audited_recordings":len(subset),"events_raw":raw_n,"events_exact_deduplicated":sum(unique),
                     "maximum_events_per_recording":max(unique,default=0),
                     "max_feature_length":max((r["feature"]["shape"][0] for r in subset),default=0),
                     "total_feature_bytes":sum(r["feature"]["bytes"] for r in subset)}
    report={"created_at":now(),"official_split_counts":dict(counts),"audited":stats,
            "native_split_names":{k:sorted(v) for k,v in native_splits.items()},
            "annotation_duration_warnings":[{"recording_id":r["id"],"split":r["split"],"start_s":e["start_s"],"end_s":e["end_s"],"duration_s":r["duration_s"],"overrun_s":e["end_exceeds_recording_s"]} for r in rows for e in r["events"] if e.get("end_exceeds_recording_s",0)>0],
            "errors":errors,"checkpoint_verified":ckpt_info is not None,
            "train_event_density":event_density([r for r in rows if r["split"]=="train"]),
            "status":"ready" if not errors else "blocked"}
    write(out/"audit.json",report)
    print(json.dumps(report,indent=2))
    if errors:
        raise ValueError(f"Audit blocked: {len(errors)} issue(s); see {out/'audit.json'}")
    return rows,vocab,srchashes,ckpt_info

def prepare(args):
    out=args.out.resolve()
    require(not (out/"plan.json").exists(),"Plan already exists; use a new --out folder to preserve immutable inputs")
    require(not (out/"runs").exists(),"Existing runs; choose another --out")
    repo, annotations, features = (p.resolve() for p in (args.repo,args.annotations,args.features))
    out.mkdir(parents=True,exist_ok=True)
    rows,vocab,source,ckpt=audit(repo,annotations,features,args.checkpoint,out)
    # No test records, labels, or paths in the prepared manifests.
    for part in ("train","validation"):
        write(out/f"{part}.json",{"schema":"labcv.phase4.recordings.v1",
              "records":sorted([r for r in rows if r["split"]==part],key=lambda r:r["id"])})
    write(out/"vocabulary.json",vocab)
    plan={"schema":CFG["schema"],"created_at":now(),"stage":"1A","experiment":"D0-pretrained-actionformer-validation",
          "scope":"official FPV train/validation; test untouched",
          "repo":str(repo),"source_commit":CFG["finebio_commit"],"upstream_source_hashes":source,
          "annotation_file":str(annotations),"annotation_sha256":sha(annotations),
          "features_root":str(features),"checkpoint":ckpt,"science_hashes":source_fingerprint(),
          "prepared_hashes":{n:sha(out/n) for n in ("train.json","validation.json","vocabulary.json","audit.json")},
          "baseline":{"checkpoint_kind":"released EMA learned operation head","score":"native postprocessing unchanged",
                      "pivot":None,"device":"cuda:0","seed":CFG["seed"],"evaluation":"validation only"},
          "coverage":{"width_frames":16,"stride_frames":4,"center_offset_frames":8},
          "dual_detr_status":"D1 paper-based implementation available; Stage1A remains input/baseline preparation"}
    write(out/"plan.json",plan)
    print("\nPLAN_SHA256="+sha(out/"plan.json"))
    print("Prepared input manifests only. No training or inference performed.")

def verify_plan(out, token=None, checkpoint=False, all_features=False):
    p=out/"plan.json"
    require(p.is_file(),"Run prepare first")
    plan=read(p)
    require(plan["schema"]==CFG["schema"],"Plan schema mismatch")
    if token is not None: require(token==sha(p),"Approval hash does not match plan.json")
    require(plan["science_hashes"]==source_fingerprint(),"Science code/config changed; prepare a new plan")
    for n,h in plan["prepared_hashes"].items(): require(sha(out/n)==h,f"Prepared artifact changed: {n}")
    root, src=inspect_repo(Path(plan["repo"]))
    require(src==plan["upstream_source_hashes"],"Upstream source hash changed")
    require(sha(Path(plan["annotation_file"]))==plan["annotation_sha256"],"Source annotation file changed")
    if checkpoint:
        cp=plan["checkpoint"]
        require(cp is not None,"Plan has no verified checkpoint; prepare again with --checkpoint")
        require(sha(Path(cp["path"]))==cp["sha256"],"Checkpoint changed")
    if all_features:
        for part in ("train","validation"):
            for r in read(out/f"{part}.json")["records"]:
                require(sha(Path(r["feature"]["path"]))==r["feature"]["sha256"],f"Feature changed: {r['id']}")
    return plan

def discover(args):
    paths=set()
    for root in args.root:
        root=root.resolve()
        if not root.is_dir(): continue
        for directory, dirs, files in os.walk(root,followlinks=False):
            p=Path(directory)
            if len(p.relative_to(root).parts)>=args.max_depth: dirs[:]=[]
            dirs[:]=[d for d in dirs if d not in {".git","__pycache__","site-packages","node_modules","hf_cache","media","runs","venv","envs"}]
            for name in files:
                if name in {"annotation_all.json","actionformer.pth.tar","finebio_i3d_multi.yaml"}:
                    paths.add(str(p/name))
            for d in dirs:
                if d in {"finebio_rgbflow_features","i3d_features_atomic_operation_detection_fpv"}:
                    paths.add(str(p/d))
                    # No need to walk hundreds of arrays.
            dirs[:]=[d for d in dirs if d not in {"finebio_rgbflow_features","i3d_features_atomic_operation_detection_fpv"}]
    print("\n".join(sorted(paths)) or "No known names found; supply absolute paths manually.")

def export_run(args):
    out=args.out.resolve()
    require(re.fullmatch(r"[A-Za-z0-9_-]+",args.run) is not None,"Unsafe run name")
    work=out/"runs"/args.run
    state=read(work/"status.json")
    require(state["status"] in ("completed","failed"),"Worker still running; do not export partial live results")
    target=args.archive.resolve()
    require(not target.exists(),"Archive exists; choose new name")
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("plan.json","audit.json","vocabulary.json"):
            z.write(out/name,name)
        for f in sorted(work.rglob("*")):
            if f.is_file(): z.write(f,str(f.relative_to(out)))
        if args.include_reference: z.write(out/"validation.json","validation.json")
    print(f"Private results archive: {target} | sha256={sha(target)}")

def run_baseline(args):
    out=args.out.resolve(); verify_plan(out,args.approve_plan,checkpoint=True)
    require(re.fullmatch(r"[A-Za-z0-9_-]+",args.run) is not None,"Unsafe run name")
    # Worker verifies again, and protects run output against overwriting/relaunch.
    cmd=[sys.executable,str(HERE/"baseline_worker.py"),"--out",str(out),"--run",args.run,
         "--approve-plan",args.approve_plan]
    subprocess.run(cmd,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    d=sub.add_parser("discover");d.add_argument("--root",type=Path,action="append",required=True);d.add_argument("--max-depth",type=int,default=7)
    a=sub.add_parser("prepare")
    for key in ("repo","annotations","features","out"): a.add_argument("--"+key,type=Path,required=True)
    a.add_argument("--checkpoint",type=Path)
    v=sub.add_parser("verify");v.add_argument("--out",type=Path,required=True);v.add_argument("--all-features",action="store_true")
    b=sub.add_parser("baseline");b.add_argument("--out",type=Path,required=True);b.add_argument("--run",default="d0");b.add_argument("--approve-plan",required=True)
    m=sub.add_parser("monitor");m.add_argument("--out",type=Path,required=True);m.add_argument("--run",default="d0")
    x=sub.add_parser("export");x.add_argument("--out",type=Path,required=True);x.add_argument("--run",default="d0");x.add_argument("--archive",type=Path,required=True);x.add_argument("--include-reference",action="store_true")
    args=p.parse_args()
    try:
        if args.cmd=="discover": discover(args)
        elif args.cmd=="prepare": prepare(args)
        elif args.cmd=="verify":
            verify_plan(args.out.resolve(),all_features=args.all_features);print("Plan and prepared artifacts verified.")
        elif args.cmd=="baseline": run_baseline(args)
        elif args.cmd=="monitor":
            from monitor import monitor
            monitor(args)
        elif args.cmd=="export": export_run(args)
    except (ValueError, OSError, subprocess.CalledProcessError, KeyError) as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(2)
if __name__=="__main__": main()
