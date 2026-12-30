"""Common temporal detection scorer. Native FineBio evaluator cross-check is separate."""
from collections import defaultdict
import numpy as np

HEADS=("verb","manipulated","affected","atomic_operation")
THRESHOLDS=(.3,.4,.5,.6,.7)

def reference_rows(records, head):
    # Same exact class-specific dedup rule as FineBio metrics.py.
    rows=[]
    for r in records:
        seen=set()
        for e in r["events"]:
            key=(float(np.float32(e["start_s"])),float(np.float32(e["end_s"])),e["ids"][head])
            if key in seen: continue
            seen.add(key)
            rows.append({"video_id":r["id"],"start_s":key[0],"end_s":key[1],"label_id":key[2]})
    return rows

def iou(p, g):
    s,e=p["start_s"],p["end_s"]
    x,y=g["start_s"],g["end_s"]
    inter=max(0.,min(e,y)-max(s,x))
    union=max(0.,e-s)+max(0.,y-x)-inter
    return inter/union if union>0 else 0.

def ap_from_flags(flags,n):
    if not flags or not n: return 0.
    tp=np.cumsum(flags,dtype=float)
    prec=tp/np.arange(1,len(flags)+1)
    rec=tp/n
    p=np.r_[0.,prec,0.];r=np.r_[0.,rec,1.]
    p=np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(r)*p[1:]))

def score(gt, preds, thresholds=THRESHOLDS):
    """Class macro AP over reference-present classes; one-to-one per class/video.
    Sort scores descending; ties use input order reversed, as native argsort()[::-1]
    with numpy's default sort. Predictions for absent classes tracked separately.
    """
    groups=defaultdict(list);pg=defaultdict(list)
    for a in gt: groups[a["label_id"]].append(a)
    for a in preds: pg[a["label_id"]].append(a)
    per_class={};matched_counts={str(t):0 for t in thresholds}
    boundary=[]
    for cls,g in sorted(groups.items()):
        p=pg.get(cls,[])
        order=np.argsort([x["score"] for x in p])[::-1]
        gvid=defaultdict(list)
        for j,x in enumerate(g): gvid[x["video_id"]].append(j)
        aps=[]
        for t in thresholds:
            used=set();flags=[]
            for i in order:
                pred=p[i];indices=gvid.get(pred["video_id"],[])
                overlaps=np.array([iou(pred,g[j]) for j in indices])
                matched=None
                for k in overlaps.argsort()[::-1]:
                    j=indices[k]
                    if overlaps[k]<t:break
                    if j not in used:
                        matched=j;break
                flags.append(int(matched is not None))
                if matched is not None:
                    used.add(matched)
                    if abs(t-.5)<1e-6:
                        ref=g[matched]
                        boundary.append([abs(pred["start_s"]-ref["start_s"]),abs(pred["end_s"]-ref["end_s"]),iou(pred,ref)])
            aps.append(ap_from_flags(flags,len(g)))
            matched_counts[str(t)]+=sum(flags)
        per_class[str(cls)]={"n_gt":len(g),"n_pred":len(p),"ap":aps}
    m=[float(np.mean([x["ap"][i] for x in per_class.values()])) if per_class else None for i in range(len(thresholds))]
    return {"tiou":list(thresholds),"mAP":m,"average_mAP":float(np.mean(m)) if per_class else None,
            "GT":len(gt),"predictions":len(preds),"reference_present_classes":len(groups),
            "absent_class_predictions":sum(len(v) for c,v in pg.items() if c not in groups),
            "matched_counts":matched_counts,
            "boundary_error_at_0.5":{"count":len(boundary),
                "mean_abs_start_s":float(np.mean([b[0] for b in boundary])) if boundary else None,
                "mean_abs_end_s":float(np.mean([b[1] for b in boundary])) if boundary else None,
                "mean_tiou":float(np.mean([b[2] for b in boundary])) if boundary else None},
            "per_class":per_class}

def score_all(records, rows):
    return {h:score(reference_rows(records,h),[x for x in rows if x["head"]==h]) for h in HEADS}

def split_joint_predictions(rows, vocab):
    """For flat joint heads: use official label mapping, one record per prediction.
    Separate native marginal-head scores are NOT equivalent to projected joint scores.
    """
    op_rev={v:k for k,v in vocab["atomic_operation"].items()}
    result=[]
    for r in rows:
        if r["head"]!="atomic_operation":continue
        v=op_rev[r["label_id"]].split("-")
        require_len=len(v) in (2,3)
        if not require_len: raise ValueError(f"Unexpected atomic label: {v}")
        for h,label in zip(HEADS[:3],[v[0],v[1],v[2] if len(v)==3 else "none"]):
            result.append({**r,"head":h,"label_id":vocab[h][label],"label":label})
    return result
