#!/usr/bin/env python3
"""Find cached inputs, audit, prepare, CUDA preflight, and optionally train."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "stage1a/config.json").read_text())
NATIVE = Path("atomic_operation_detection/actionformer2")
ANNOT = NATIVE / "data/annotations/annotation_all.json"
PRUNE = {".git", ".cache", "__pycache__", "node_modules", "site-packages", "envs",
         "venv", ".venv", "media", "models", "checkpoints", "runs", "hf_cache"}
def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)
def run(*args):
    print("+", " ".join(map(str,args)), flush=True)
    subprocess.run(list(map(str,args)), check=True)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()
def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args],text=True,stderr=subprocess.DEVNULL).strip()
def walk(roots):
    visited=set()
    for root in roots:
        if not root.is_dir(): continue
        for p,dirs,files in os.walk(root,followlinks=False):
            p=Path(p).resolve()
            if p in visited:
                dirs[:]=[]; continue
            visited.add(p)
            dirs[:]=sorted(d for d in dirs if d not in PRUNE and not d.startswith("."))
            yield p,files
def correct_repo(p):
    try:
        return (p/ANNOT).is_file() and git(p,"rev-parse","HEAD")==CFG["finebio_commit"] and not git(p,"status","--porcelain","--untracked-files=no")
    except (OSError,subprocess.CalledProcessError): return False
def find_repo(args, roots):
    if args.repo:
        p=args.repo.resolve()
        require(correct_repo(p),f"Not a clean pinned FineBio checkout: {p}")
        return p
    dest=args.out/"source/FineBio"
    if correct_repo(dest): return dest
    for p,files in walk(roots):
        if "annotation_all.json" not in files: continue
        if len(p.parents)<len(ANNOT.parts)-1: continue
        candidate=p.parents[len(ANNOT.parts)-2]
        if correct_repo(candidate): return candidate
    require(args.fetch_source,"Pinned FineBio repository not found; use --repo PATH or --fetch-source.")
    require(not dest.exists(),f"Existing incomplete source checkout {dest}; inspect or choose new --out.")
    dest.parent.mkdir(parents=True,exist_ok=True)
    run("git","clone","--depth","1","--filter=blob:none","--sparse",CFG["finebio_repo"]+".git",dest)
    if git(dest,"rev-parse","HEAD")!=CFG["finebio_commit"]:
        run("git","-C",dest,"fetch","--depth","1","origin",CFG["finebio_commit"])
        run("git","-C",dest,"checkout","--detach","FETCH_HEAD")
    run("git","-C",dest,"sparse-checkout","set",NATIVE)
    require(correct_repo(dest),"Pinned source checkout verification failed.")
    return dest
def find_features(db,roots,out):
    expected={v:math.ceil(round(float(r["duration"])*float(r["fps"]))/4) for v,r in db.items() if r["subset"].lower() in ("train","training","valid","val","validation")}
    matches={v:[] for v in expected}
    for p,files in walk(roots):
        for name in files:
            if not name.endswith(".npy") or name[:-4] not in expected: continue
            v=name[:-4]; f=(p/name).resolve()
            try:
                x=np.load(f,mmap_mode="r",allow_pickle=False)
                valid=x.ndim==2 and x.shape[1]==2048 and abs(len(x)-expected[v])<=2 and x.dtype.kind=="f"
                del x
            except (OSError,ValueError,EOFError): valid=False
            if valid:
                if f not in matches[v]: matches[v].append(f)
    chosen={}; conflicts={}
    for v,paths in matches.items():
        # Do not choose between distinct numeric feature files automatically.
        candidates=paths
        if not candidates: continue
        if len(candidates)>1 and len({sha(p) for p in candidates})>1:
            conflicts[v]=[str(p) for p in candidates]; continue
        chosen[v]=sorted(candidates)[0]
    missing=sorted(set(expected)-set(chosen)-set(conflicts))
    report={"expected":len(expected),"found":len(chosen),"missing":missing,"conflicts":conflicts,
            "paths":{v:str(f) for v,f in chosen.items()}}
    out.mkdir(parents=True,exist_ok=True)
    (out/"input_discovery.json").write_text(json.dumps(report,indent=2)+"\n")
    require(not missing and not conflicts, f"I3D discovery blocked: {len(missing)} missing, {len(conflicts)} conflicting. See {out/'input_discovery.json'}; supply --features PATH (repeat for multiple roots).")
    links=out/"feature_links"; links.mkdir(exist_ok=True)
    for v,f in chosen.items():
        link=links/(v+".npy")
        if link.is_symlink() and link.resolve()==f: continue
        require(not link.exists() and not link.is_symlink(),f"Existing feature link differs: {link}; choose a new --out.")
        link.symlink_to(f)
    return links
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/mnt/disks/labcv/phase4-atomic/ready-v2"))
    p.add_argument("--repo",type=Path)
    p.add_argument("--fetch-source",action="store_true")
    p.add_argument("--features",type=Path,action="append",help="Existing extracted atomic-operation FPV RGB+flow I3D feature directory; repeat if split across directories.")
    p.add_argument("--launch",action="store_true",help="Actually start GPU training after successful preparation and preflight.")
    p.add_argument("--config",type=Path,default=HERE/"dualdetr/config.json")
    a=p.parse_args(); a.out=a.out.resolve()
    print("Python:",sys.executable,flush=True)
    if a.launch:
        import torch, scipy
        require(torch.cuda.is_available(),"CUDA unavailable in selected Python; use PYTHON=/path/to/gpu/python.")
        print("GPU:",torch.cuda.get_device_name(0),"Torch:",torch.__version__,"SciPy:",scipy.__version__,flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    s=a.out/"stage1a"; d=a.out/"d1"
    stage=HERE/"stage1a/stage1.py"; dual=HERE/"dualdetr/runner.py"
    require(not (d/"runs/d1").exists(),"Run d1 already exists; inspect monitor or resume explicitly; do not overwrite.")
    roots=[Path("/mnt/disks/labcv"),Path.home()]
    if a.features:
        require(all(x.is_dir() for x in a.features),"All --features paths must be existing directories.")
    if (s/"plan.json").exists():
        require(not a.features and not a.repo,"Input plan exists; use new --out to change source paths.")
        run(sys.executable,stage,"verify","--out",s,"--all-features")
    else:
        repo=find_repo(a,roots)
        annot=repo/ANNOT
        receipt=json.loads((HERE/"ANNOTATION_CHECK.json").read_text())
        require(sha(annot)==receipt["annotation_sha256"],"Annotation file differs from verified official release.")
        db=json.loads(annot.read_text())["database"]
        features=find_features(db,a.features or roots,a.out)
        run(sys.executable,stage,"prepare","--repo",repo,"--annotations",annot,"--features",features,"--out",s)
    if (d/"plan.json").exists():
        require(json.loads(a.config.read_text())==json.loads((d/"resolved_config.json").read_text()),"Existing plan config differs. Use a new --out.")
        run(sys.executable,dual,"verify","--out",d)
    else:
        run(sys.executable,dual,"prepare","--stage1-out",s,"--config",a.config,"--out",d)
    if not a.launch:
        print("Preparation complete. Re-run with --launch (same --out, omit --repo and --features). No optimizer updates.")
        return
    run(sys.executable,dual,"preflight","--out",d,"--device","cuda:0")
    print("Preflight passed. Starting actual model training.",flush=True)
    run(sys.executable,dual,"train","--out",d,"--run","d1","--device","cuda:0","--approve-plan",sha(d/"plan.json"))
if __name__=="__main__":
    try: main()
    except (RuntimeError,ValueError,OSError,subprocess.CalledProcessError,ImportError) as e:
        print(f"Launch stopped: {e}",file=sys.stderr,flush=True);sys.exit(1)
