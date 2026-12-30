"""Whole-event Hungarian matching, focal loss, normalized temporal L1 and IoU."""
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

def pairwise_iou(x,y):
    inter=(torch.minimum(x[:,None,1],y[None,:,1])-torch.maximum(x[:,None,0],y[None,:,0])).clamp_min(0)
    union=(x[:,None,1]-x[:,None,0]).clamp_min(0)+(y[None,:,1]-y[None,:,0]).clamp_min(0)-inter
    return inter/union.clamp_min(1e-7)

@torch.no_grad()
def match(output,targets,cfg):
    result=[]
    for ix,target in enumerate(targets):
        valid=torch.where(output["valid"][ix])[0]
        labels=target["labels"];gt=target["segments"]
        if len(gt)>len(valid):raise ValueError(f"Insufficient candidate capacity: {len(gt)} targets, {len(valid)} valid slots")
        if not len(gt):
            empty=valid[:0];result.append((empty,empty));continue
        p=output["logits"][ix,valid].sigmoid().clamp(1e-6,1-1e-6)
        a,g=cfg["focal_alpha"],cfg["focal_gamma"]
        pos=-a*(1-p).pow(g)*p.log()
        neg=-(1-a)*p.pow(g)*(1-p).log()
        cls=(pos-neg)[:,labels]
        seg=output["segments"][ix,valid]
        cost=cfg["match_cls"]*cls+cfg["match_l1"]*torch.cdist(seg,gt,p=1)+cfg["match_iou"]*(1-pairwise_iou(seg,gt))
        q,t=linear_sum_assignment(cost.detach().cpu().numpy())
        result.append((valid[torch.as_tensor(q,device=valid.device)],torch.as_tensor(t,device=valid.device,dtype=torch.long)))
    return result

def stage_loss(out,targets,cfg):
    logits=out["logits"]
    assignment=match(out,targets,cfg)
    onehot=torch.zeros_like(logits);norm=max(1,sum(len(t["labels"]) for t in targets))
    l1=logits.sum()*0;iou=logits.sum()*0;branch=logits.sum()*0
    for b,(q,t) in enumerate(assignment):
        if not len(q):continue
        truth=targets[b]["segments"][t];lab=targets[b]["labels"][t]
        onehot[b,q,lab]=1
        pred=out["segments"][b,q]
        l1=l1+F.l1_loss(pred,truth,reduction="sum")
        iou=iou+(1-pairwise_iou(pred,truth).diagonal()).sum()
        if "raw_instance" in out:
            branch=branch+.5*(F.l1_loss(out["raw_instance"][b,q],truth,reduction="sum")+
                              F.l1_loss(out["raw_boundary"][b,q],truth,reduction="sum"))
    p=logits.sigmoid()
    ce=F.binary_cross_entropy_with_logits(logits,onehot,reduction="none")
    pt=p*onehot+(1-p)*(1-onehot)
    alpha=cfg["focal_alpha"]*onehot+(1-cfg["focal_alpha"])*(1-onehot)
    focal=(ce*alpha*(1-pt).pow(cfg["focal_gamma"])*out["valid"][...,None]).sum()/norm
    vals={"cls":focal,"l1":l1/norm,"iou":iou/norm,"branch":branch/norm}
    total=cfg["cls"]*vals["cls"]+cfg["l1"]*vals["l1"]+cfg["iou"]*vals["iou"]+cfg["branch_l1"]*vals["branch"]
    return total,vals

def loss_all(outputs,targets,cfg):
    enc,_=stage_loss(outputs["encoder"],targets,cfg)
    layers=[stage_loss(x,targets,cfg) for x in outputs["layers"]]
    final,detail=layers[-1]
    aux=torch.stack([x[0] for x in layers[:-1]]).mean() if len(layers)>1 else final*0
    total=final+cfg["aux"]*aux+cfg["encoder"]*enc
    return total,{"final":final,"encoder":enc,"aux":aux,**detail}
