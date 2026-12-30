"""Paper-based DualDETR temporal detector; original PyTorch implementation."""
import math
import torch
from torch import nn
from torch.nn import functional as F

EPS=1e-5

def inverse_sigmoid(x):
    return torch.logit(x.clamp(EPS,1-EPS))

def valid_bounds(se):
    """Project to ordered normalized endpoints with a nonzero minimum width."""
    center=se.mean(-1).clamp(EPS/2,1-EPS/2)
    width=(se[...,1]-se[...,0]).clamp(EPS,1)
    width=torch.minimum(width,2*torch.minimum(center,1-center)).clamp_min(EPS)
    return torch.stack((center-width/2,center+width/2),-1).clamp(0,1)

def cd_to_se(cd):
    return torch.stack((cd[...,0]-cd[...,1]/2,cd[...,0]+cd[...,1]/2),-1)

def se_to_cd(se):
    return torch.stack((se.mean(-1),se[...,1]-se[...,0]),-1)

def mutual_refinement(instance_cd,start,end):
    # Equations 6 and 7, simultaneous (not sequential).
    raw_i=cd_to_se(instance_cd)
    raw_b=torch.cat((start,end),-1)
    fused=valid_bounds((raw_i+raw_b)*.5)
    return se_to_cd(fused),fused[...,0:1],fused[...,1:2],fused

def mlp(d_in,d,d_out):
    return nn.Sequential(nn.Linear(d_in,d),nn.ReLU(),nn.Linear(d,d),nn.ReLU(),nn.Linear(d,d_out))

def regression(d,out):
    x=mlp(d,d,out)
    nn.init.zeros_(x[-1].weight);nn.init.zeros_(x[-1].bias)
    return x

def classifier(d,classes):
    x=nn.Linear(d,classes);nn.init.constant_(x.bias,math.log(.01/.99));return x

def temporal_pos(ref,d):
    f=torch.exp(torch.arange(0,d,2,device=ref.device,dtype=ref.dtype)*(-math.log(10000)/d))
    angle=ref.unsqueeze(-1)*2*math.pi*f
    return torch.stack((angle.sin(),angle.cos()),-1).flatten(-2)[...,:d]

class Deform1D(nn.Module):
    """Equation 1: learned head/sample offsets and weights, linear interpolation.
    grid_map transforms normalized physical time to padded sample-grid coordinates:
    grid_index + 0.5 = normalized_time * slope + intercept.
    """
    def __init__(self,d,heads,points):
        super().__init__()
        assert d%heads==0
        self.d=d;self.h=heads;self.k=points;self.dh=d//heads
        self.value=nn.Linear(d,d)
        self.offset=nn.Linear(d,heads*points)
        self.weight=nn.Linear(d,heads*points)
        self.out=nn.Linear(d,d)
        nn.init.zeros_(self.offset.weight)
        # Alternating directions; increasing radii, standard deformable-attention-style init.
        direction=torch.where(torch.arange(heads)%2==0,1.,-1.)
        bias=direction[:,None]*torch.arange(1,points+1,dtype=torch.float32)[None,:]
        with torch.no_grad():self.offset.bias.copy_(bias.flatten())
        nn.init.zeros_(self.weight.weight);nn.init.zeros_(self.weight.bias)

    def forward(self,query,memory,reference,lengths,grid_map,valid_memory,width=None):
        b,q,_=query.shape;t=memory.shape[1]
        offsets=self.offset(query).reshape(b,q,self.h,self.k)
        weights=self.weight(query).reshape(b,q,self.h,self.k).softmax(-1)
        if width is None:
            # For point queries units are feature steps. Physical slope is samples per window.
            step=1/grid_map[:,0].clamp_min(1e-5)
            offsets=offsets*step[:,None,None,None]
        else:
            # Instance queries sample relative to proposal duration.
            offsets=offsets*width[...,None,None]/(2*self.k)
        loc=reference[...,None,None]+offsets
        ix=loc*grid_map[:,None,None,None,0]+grid_map[:,None,None,None,1]
        gx=2*ix/t-1
        # grid_sample treats T as width and the singleton spatial axis as height.
        grid=torch.stack((gx,torch.zeros_like(gx)),-1).permute(0,2,1,3,4).reshape(b*self.h,q,self.k,2)
        value=self.value(memory).masked_fill(~valid_memory[...,None],0)
        value=value.reshape(b,t,self.h,self.dh).permute(0,2,3,1).reshape(b*self.h,self.dh,1,t)
        sampled=F.grid_sample(value,grid,mode="bilinear",padding_mode="zeros",align_corners=False)
        sampled=sampled.reshape(b,self.h,self.dh,q,self.k).permute(0,3,1,4,2)
        # Zero samples outside physical support; padded values are also zero.
        support=(loc>=0)&(loc<=1)
        result=(sampled*weights[...,None]*support[...,None]).sum(-2).reshape(b,q,self.d)
        return self.out(result)

class EncoderLayer(nn.Module):
    def __init__(self,d,h,k,f,drop):
        super().__init__()
        self.att=Deform1D(d,h,k);self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,d*f),nn.GELU(),nn.Dropout(drop),nn.Linear(d*f,d))
        self.drop=nn.Dropout(drop)
    def forward(self,x,pos,ref,lengths,grid,mask):
        x=self.n1(x+self.drop(self.att(x+pos,x,ref,lengths,grid,mask)))
        x=self.n2(x+self.drop(self.ff(x)))
        return x.masked_fill(~mask[...,None],0)

class DecoderBranch(nn.Module):
    def __init__(self,d,posdim,h,k,f,drop):
        super().__init__()
        self.pos=mlp(posdim,d,d)
        self.self_att=nn.MultiheadAttention(d,h,dropout=drop,batch_first=True)
        self.cross=Deform1D(d,h,k)
        self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.n3=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,d*f),nn.GELU(),nn.Dropout(drop),nn.Linear(d*f,d))
        self.drop=nn.Dropout(drop)
    def forward(self,x,p,memory,lengths,grid,mem_mask,qmask):
        pos=self.pos(p);q=x+pos
        a=self.self_att(q,q,x,key_padding_mask=~qmask,need_weights=False)[0]
        x=self.n1(x+self.drop(a))
        width=p[...,1] if p.shape[-1]==2 else None
        x=self.n2(x+self.drop(self.cross(x+pos,memory,p[...,0],lengths,grid,mem_mask,width)))
        x=self.n3(x+self.drop(self.ff(x)))
        return x.masked_fill(~qmask[...,None],0)

class DualLayer(nn.Module):
    def __init__(self,d,classes,h,k,f,drop):
        super().__init__()
        self.instance=DecoderBranch(d//2,2,h,k,f,drop)
        self.start=DecoderBranch(d//4,1,h,k,f,drop)
        self.end=DecoderBranch(d//4,1,h,k,f,drop)
        self.role_heads=nn.ModuleDict({k:nn.Linear(d//2,n) for k,n in (("manipulated",35),("verb",10),("affected",36))})
        self.eventness=nn.Linear(d//2,1)
        nn.init.constant_(self.eventness.bias,math.log(.1/.9))
        self.reg_i=regression(d//2,2);self.reg_s=regression(d//4,1);self.reg_e=regression(d//4,1)
    def forward(self,content,positions,mem,lengths,grid,mask,qmask):
        zi,zs,ze=content;pi,ps,pe=positions;mi,ms,me=mem
        zi=self.instance(zi,pi,mi,lengths,grid,mask,qmask)
        zs=self.start(zs,ps,ms,lengths,grid,mask,qmask)
        ze=self.end(ze,pe,me,lengths,grid,mask,qmask)
        i=torch.sigmoid(inverse_sigmoid(pi)+self.reg_i(zi))
        s=torch.sigmoid(inverse_sigmoid(ps)+self.reg_s(zs));e=torch.sigmoid(inverse_sigmoid(pe)+self.reg_e(ze))
        pi,ps,pe,fused=mutual_refinement(i,s,e)
        out={"roles":{k:head(zi) for k,head in self.role_heads.items()},"eventness":self.eventness(zi).squeeze(-1),"segments":fused,"valid":qmask,
             "raw_instance":cd_to_se(i),"raw_boundary":torch.cat((s,e),-1),
             "event_embedding":zi}
        return (zi,zs,ze),(pi,ps,pe),out

class DualDETR(nn.Module):
    def __init__(self,input_dim=2048,hidden_dim=256,num_classes=244,encoder_layers=6,
                 decoder_layers=5,heads=4,points=4,num_queries=150,ffn_factor=4,dropout=.1,initial_duration=.12):
        super().__init__()
        d=hidden_dim
        assert d%(4*heads)==0 and min(encoder_layers,decoder_layers,heads,points,num_queries)>0
        assert 0<initial_duration<1
        self.d=d;self.num_queries=num_queries;self.initial_duration=initial_duration
        self.project=nn.Sequential(nn.Linear(input_dim,d),nn.LayerNorm(d))
        self.encoder=nn.ModuleList([EncoderLayer(d,heads,points,ffn_factor,dropout) for _ in range(encoder_layers)])
        self.enc_cls=classifier(d,num_classes);self.enc_reg=regression(d,2)
        self.decoder=nn.ModuleList([DualLayer(d,num_classes,heads,points,ffn_factor,dropout) for _ in range(decoder_layers)])

    def forward(self,x,mask,grid_map):
        """x B,T,C; mask B,T True for real samples; grid_map B,2."""
        b,t,_=x.shape
        lengths=mask.sum(-1)
        if torch.any(lengths<1):
            raise ValueError("Every temporal sequence needs at least one actual feature")
        indices=torch.arange(t,device=x.device,dtype=x.dtype)[None,:]+.5
        ref=((indices-grid_map[:,1:2])/grid_map[:,0:1]).clamp(EPS,1-EPS)
        pos=temporal_pos(ref,self.d)
        memory=self.project(x).masked_fill(~mask[...,None],0)
        for layer in self.encoder:memory=layer(memory,pos,ref,lengths,grid_map,mask)
        anchor=torch.stack((ref,torch.full_like(ref,self.initial_duration)),-1)
        enc_cd=torch.sigmoid(inverse_sigmoid(anchor)+self.enc_reg(memory))
        enc_se=valid_bounds(cd_to_se(enc_cd))
        enc_logits=self.enc_cls(memory)
        enc={"logits":enc_logits,"segments":enc_se,"valid":mask}
        # Same content and interval for all three aligned roles.
        score=enc_logits.sigmoid().amax(-1).masked_fill(~mask,float("-inf"))
        idx=score.topk(min(t,self.num_queries),dim=1).indices
        qmask=mask.gather(1,idx)
        sel=memory.gather(1,idx[...,None].expand(-1,-1,self.d))
        se=enc_se.gather(1,idx[...,None].expand(-1,-1,2)).detach()
        content=sel.split((self.d//2,self.d//4,self.d//4),-1)
        mem=memory.split((self.d//2,self.d//4,self.d//4),-1)
        positions=(se_to_cd(se),se[...,0:1],se[...,1:2])
        outs=[]
        for layer in self.decoder:
            content,positions,out=layer(content,positions,mem,lengths,grid_map,mask,qmask)
            outs.append(out)
            # Common iterative-reference stabilization. Auxiliary losses train each stage.
            positions=tuple(p.detach() for p in positions)
        return {"encoder":enc,"layers":outs,"final":outs[-1],
                "proposal_indices":idx,"initial_segments":se,"query_mask":qmask}
