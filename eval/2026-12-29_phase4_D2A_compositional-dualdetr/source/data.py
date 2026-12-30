"""Stage 1A manifests -> timebase-preserving overlapping feature windows."""
import hashlib
import math
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def unique_events(record):
    seen=set();result=[]
    for e in record["events"]:
        k=(float(e["start_s"]),float(e["end_s"]),int(e["ids"]["atomic_operation"]))
        if k in seen:continue
        seen.add(k);result.append(k)
    return result

def windows(record,width,stride_ratio,training):
    n=record["feature"]["shape"][0];fps=record["fps"];duration=record["duration_s"]
    if n<1 or not math.isfinite(fps) or fps<=0 or duration<=0:raise ValueError("Invalid recording metadata")
    stride=max(1,round(width*stride_ratio));last=max(0,n-width)
    starts=list(range(0,last+1,stride))
    if starts[-1]!=last:starts.append(last)
    result=[]
    for lo in starts:
        hi=min(n,lo+width)
        # Centers are (4*j+8)/fps; interior crop edges are midpoints.
        left=0. if lo==0 else min(duration,(4*lo+6)/fps)
        right=duration if hi==n else min(duration,(4*hi+6)/fps)
        if not right>left:raise ValueError(f"Empty physical window in {record['id']}")
        # Real sample coordinate (relative to crop) + .5:
        # (((left+u*span)*fps-8)/4)-lo+.5
        grid=[(right-left)*fps/4.,(left*fps-8)/4.-lo+.5]
        result.append({"video_id":record["id"],"lo":lo,"hi":hi,"left_s":left,"right_s":right,
                       "grid_map":grid})
    centers=[(w["left_s"]+w["right_s"])/2 for w in result]
    for i,w in enumerate(result):
        w["owner_left_s"]=0. if i==0 else (centers[i-1]+centers[i])/2
        w["owner_right_s"]=duration if i==len(result)-1 else (centers[i]+centers[i+1])/2
        w["owner_last"]=i==len(result)-1
        if training:
            # Include every intersecting reference, clip only to crop. Preserve
            # unmodified full-recording annotations in original Stage 1A manifests.
            a,b=w["left_s"],w["right_s"]
            events=[]
            for s,e,label in unique_events(record):
                x,y=max(s,a),min(e,b)
                if y>x:events.append({"segment":[(x-a)/(b-a),(y-a)/(b-a)],"label":label,"clipped":s<a or e>b})
            w["targets"]=events
    return result

def build_windows(records,width,stride_ratio,training):
    items=[]
    for r in records:items.extend(windows(r,width,stride_ratio,training))
    return items

def coverage(records,items,num_queries):
    groups={}
    for w in items:groups.setdefault(w["video_id"],[]).append(w)
    overflow=[];long=0;total=0;max_targets=0;max_windows=0;empty=0;clipped=0
    for r in records:
        ws=groups[r["id"]];max_windows=max(max_windows,len(ws))
        for w in ws:
            count=len(w["targets"]);max_targets=max(max_targets,count);empty+=count==0
            clipped+=sum(e["clipped"] for e in w["targets"])
            capacity=min(num_queries,w["hi"]-w["lo"])
            if count>capacity:overflow.append({"video_id":r["id"],"lo":w["lo"],"targets":count,"capacity":capacity})
        for s,e,_ in unique_events(r):
            total+=1
            if not any(w["left_s"]<=s+1e-6 and w["right_s"]>=min(e,r["duration_s"])-1e-6 for w in ws):long+=1
    return {"windows":len(items),"max_windows_per_video":max_windows,"max_targets_per_window":max_targets,
            "empty_windows":empty,"clipped_target_occurrences":clipped,"whole_event_count":total,
            "events_not_fully_contained_in_any_train_window":long,"capacity_overflows":overflow}

class WindowDataset:
    """Source-byte verified on first access; no label exposure in eval items."""
    def __init__(self,records,items,training):
        self.records={r["id"]:r for r in records};self.items=items;self.training=training
        self.cache={};self.signatures={}
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        import torch
        w=self.items[i];r=self.records[w["video_id"]];f=Path(r["feature"]["path"])
        st=f.stat();sig=(st.st_size,st.st_mtime_ns)
        if r["id"] not in self.cache:
            if sha(f)!=r["feature"]["sha256"]:raise ValueError(f"Changed I3D feature {f}")
            x=np.load(f,mmap_mode="r",allow_pickle=False)
            if list(x.shape)!=r["feature"]["shape"]:raise ValueError(f"Changed shape {f}")
            self.cache[r["id"]]=x;self.signatures[r["id"]]=sig
        if sig!=self.signatures[r["id"]]:raise ValueError(f"Feature changed during run {f}")
        x=np.array(self.cache[r["id"]][w["lo"]:w["hi"]],dtype=np.float32,copy=True)
        if not np.isfinite(x).all():raise ValueError(f"Nonfinite cached feature {f}")
        target=None
        if self.training:
            ev=w["targets"]
            target={"segments":torch.tensor([e["segment"] for e in ev],dtype=torch.float32).reshape(-1,2),
                    "labels":torch.tensor([e["label"] for e in ev],dtype=torch.long)}
        return torch.from_numpy(x),torch.tensor(w["grid_map"],dtype=torch.float32),target,w

def collate(batch):
    import torch
    features,grid,targets,hints=zip(*batch);n=max(len(x) for x in features)
    x=torch.zeros((len(batch),n,features[0].shape[-1]),dtype=torch.float32)
    mask=torch.zeros((len(batch),n),dtype=torch.bool)
    for i,f in enumerate(features):x[i,:len(f)]=f;mask[i,:len(f)]=True
    return x,mask,torch.stack(grid),list(targets),list(hints)

def decode_window(segments,logits,valid,w,vocab,score_floor):
    """One most likely joint label/query, all raw candidates, ownership filtering later."""
    # Accept NumPy arrays to enable CPU tests independent of Torch.
    prob=1/(1+np.exp(-np.clip(logits,-60,60)))
    rows=[]
    for i in np.flatnonzero(valid):
        p=prob[i];lab=int(p.argmax());score=float(p[lab])
        if score<score_floor:continue
        a,b=map(float,segments[i])
        if not (0<=a<b<=1+1e-6):raise ValueError("Invalid normalized model segment")
        left,right=w["left_s"],w["right_s"]
        start=left+min(a,1)*(right-left);end=left+min(b,1)*(right-left)
        center=(start+end)/2
        owned=(center>=w["owner_left_s"] and (center<w["owner_right_s"] or (w["owner_last"] and center<=w["owner_right_s"])))
        rows.append({"video_id":w["video_id"],"head":"atomic_operation","label_id":lab,"label":vocab[lab],
                     "start_s":start,"end_s":end,"score":score,"query":int(i),"window_lo":w["lo"],"window_hi":w["hi"],"owned":bool(owned)})
    return rows

def combine_recording(rows,max_predictions):
    # Ownership partition, then deterministic score cap. No NMS or label/time merging.
    return sorted((r for r in rows if r["owned"]),key=lambda r:(-r["score"],r["window_lo"],r["query"]))[:max_predictions]
