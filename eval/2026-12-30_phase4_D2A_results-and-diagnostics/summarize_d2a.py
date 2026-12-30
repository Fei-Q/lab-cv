#!/usr/bin/env python3
"""Reproduce public D2A aggregates from the private, compact VM export. CPU only."""
import argparse
import collections
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

def digest(data):
    return hashlib.sha256(data).hexdigest()

def summarize(path):
    with zipfile.ZipFile(path) as z:
        def read(name):
            return json.loads(z.read(name))
        def hash_member(name):
            return digest(z.read(name))
        refs = {p: hash_member(p) for p in ("d1/plan.json", "stage1a/plan.json")}
        result = {"archive": {"name": path.name, "sha256": digest(path.read_bytes()), "bytes": path.stat().st_size},
                  "reference_plan_hashes": refs, "variants": {}}
        for variant in ("scratch", "warm"):
            root = variant + "/"
            run = root + "runs/d2a/"
            plan = read(root + "plan.json")
            status, summary, receipt = (read(run + n) for n in ("status.json", "summary.json", "run_receipt.json"))
            init = read(run + "initialization.json")
            best = read(run + "best.pt.json")
            plan_sha = hash_member(root + "plan.json")
            assert plan_sha == receipt["plan_sha256"] == best["plan_sha256"]
            assert plan["stage1_plan_sha256"] == refs["stage1a/plan.json"]
            assert plan["initialization"]["d1_plan_sha256"] == refs["d1/plan.json"]
            assert status["status"] == summary["status"] == "completed"
            assert status["completed"] == status["total"] == summary["optimizer_updates"] == 22170
            for name in ("resolved_config.json", "window_audit.json"):
                assert hash_member(root + name) == plan["artifact_hashes"][name]
            rows = [json.loads(line) for line in z.read(run + "train.jsonl").splitlines()]
            assert [r["update"] for r in rows] == list(range(1, 22171))
            chunks = collections.defaultdict(list)
            for row in rows:
                chunks[row["epoch"]].append(row)
            keys = ("loss", "cls", "eventness", "l1", "iou", "branch", "encoder", "manipulated", "verb", "affected", "grad_norm")
            def means(rr):
                return {k: statistics.mean(x[k] for x in rr) for k in keys}
            epochs = []
            for epoch in range(5, 31, 5):
                m = read(run + f"validation/epoch_{epoch:03d}/common_metrics.json")
                def compact(x):
                    return {k:v for k,v in x.items() if k != "per_class"}
                j = m["joint_projected"]
                epochs.append({"epoch": epoch,
                    "joint_projected": {k:compact(v) for k,v in j.items()},
                    "native_roles": {k:compact(v) for k,v in m["native_roles"].items()},
                    "class_agnostic_final": compact(m["class_agnostic_final"]),
                    "joint_score_floor_0_001": compact(m["joint_score_floor_0_001"]),
                    "free_tuple_outside_vocabulary":m["free_tuple_outside_vocabulary"], "free_tuple_total":m["free_tuple_total"],
                    "raw_valid":m["raw_valid"], "retained":m["retained"], "windows":m["windows"],
                    "window_inference_wall_s":m["window_inference_wall_s"],
                    "joint_present_classes_predicted":sum(v["n_pred"]>0 for v in j["atomic_operation"]["per_class"].values()),
                    "joint_present_classes_nonzero_AP":sum(max(v["ap"])>0 for v in j["atomic_operation"]["per_class"].values())})
            assert max(e["joint_projected"]["atomic_operation"]["average_mAP"] for e in epochs) == summary["best_validation_average_joint_mAP"]
            result["variants"][variant] = {"plan_sha256":plan_sha,"source_hashes":plan["source_hashes"],"artifact_hashes":plan["artifact_hashes"],
                "initialization":init,"best_checkpoint_receipt":best,"summary":summary,"run_receipt":receipt,"status":status,
                "window_audit":read(root+"window_audit.json"),"config":read(root+"resolved_config.json"),"validation":epochs,
                "training_epoch_means":{str(e):means(rr) for e,rr in sorted(chunks.items())},
                "early_training_means":[{"from_update":a+1,"through_update":b,**means(rows[a:b])} for a,b in ((0,25),(25,100),(100,200),(200,400),(400,739),(739,1478))]}
        return result

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path)
    args=p.parse_args()
    data=json.dumps(summarize(args.archive),sort_keys=True,indent=2,allow_nan=False)+"\n"
    if args.output: args.output.write_text(data)
    else: print(data,end="")
