"""Official vocabulary mapping, independent role scores and constrained joint decode."""
import numpy as np
ROLES=("manipulated","verb","affected")
COUNTS={"manipulated":35,"verb":10,"affected":36}

def role_table(vocab):
    for h,n in COUNTS.items():
        ids=sorted(v for k,v in vocab[h].items() if not (h=="manipulated" and k=="none"))
        if ids!=list(range(n)):raise ValueError(f"Unexpected {h} vocabulary")
    if vocab["affected"].get("none")!=35:raise ValueError("Expected null affected ID 35")
    ops=vocab["atomic_operation"]
    if sorted(ops.values())!=list(range(244)):raise ValueError("Unexpected joint vocabulary")
    result=[None]*244
    for name,j in ops.items():
        parts=name.split("-")
        if len(parts) not in (2,3):raise ValueError(f"Bad joint label {name}")
        v,o=parts[:2];t=parts[2] if len(parts)==3 else "none"
        ids=[vocab["manipulated"][o],vocab["verb"][v],vocab["affected"][t]]
        if any(not 0<=i<COUNTS[h] for h,i in zip(ROLES,ids)):raise ValueError(f"Out-of-range role {name}")
        result[j]=ids
    if len({tuple(x) for x in result})!=244:raise ValueError("Non-unique joint-to-role mapping")
    return result

def validate_event_roles(records,table):
    for r in records:
        for e in r["events"]:
            ids=e["ids"]
            if table[ids["atomic_operation"]]!=[ids[h] for h in ROLES]:
                raise ValueError(f"Inconsistent role annotations in {r['id']}")

def probabilities(result, table):
    """Raw role probabilities + eventness; no temperature calibration or tuple prior."""
    import torch
    e=result["eventness"].sigmoid()
    probs={k:result["roles"][k].softmax(-1) for k in ROLES}
    tab=torch.as_tensor(table,device=e.device)
    joint=e[...,None]
    for k,h in enumerate(ROLES):joint=joint*probs[h][...,tab[:,k]]
    return e,probs,joint

def decode(result,hints,vocab,table):
    """One candidate/query per task. Keep all valid queries for diagnostics."""
    e,prob,joint=probabilities(result,table)
    e=e.cpu().numpy();joint=joint.cpu().numpy()
    prob={k:v.cpu().numpy() for k,v in prob.items()}
    seg=result["segments"].cpu().numpy();valid=result["valid"].cpu().numpy()
    inv={h:{v:k for k,v in vocab[h].items()} for h in (*ROLES,"atomic_operation")}
    compatible={tuple(x) for x in table}
    raw=[]
    for b,w in enumerate(hints):
        for q in np.flatnonzero(valid[b]):
            a,c=map(float,seg[b,q]);left,right=w["left_s"],w["right_s"]
            if not 0<=a<c<=1+1e-6:raise ValueError("Invalid segment")
            start=left+a*(right-left);end=left+min(c,1)*(right-left);center=(start+end)/2
            owned=w["owner_left_s"]<=center and (center<w["owner_right_s"] or (w["owner_last"] and center<=w["owner_right_s"]))
            j=int(joint[b,q].argmax());free=[int(prob[h][b,q].argmax()) for h in ROLES]
            raw.append({"video_id":w["video_id"],"head":"atomic_operation","label_id":j,"label":inv["atomic_operation"][j],
                        "start_s":start,"end_s":end,"score":float(joint[b,q,j]),"query":int(q),
                        "window_lo":w["lo"],"window_hi":w["hi"],"owned":bool(owned),
                        "eventness":float(e[b,q]),"free_tuple":free,"free_tuple_in_vocabulary":tuple(free) in compatible,
                        "native_roles":{h:{"label_id":i,"label":inv[h][i],"score":float(e[b,q]*prob[h][b,q,i])} for h,i in zip(ROLES,free)},
                        "role_probabilities":{h:prob[h][b,q].tolist() for h in ROLES}})
    return raw
