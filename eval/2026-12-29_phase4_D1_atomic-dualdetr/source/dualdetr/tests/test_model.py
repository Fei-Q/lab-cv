import copy
import json
from pathlib import Path
import unittest
import torch
import numpy as np

from model import DualDETR,Deform1D,mutual_refinement,se_to_cd,valid_bounds
from losses import loss_all,match
from data import windows,coverage,collate,decode_window,combine_recording

CFG=json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())
torch.set_num_threads(1)

def tiny():
    return DualDETR(input_dim=8,hidden_dim=32,num_classes=3,encoder_layers=2,decoder_layers=2,
                    heads=2,points=3,num_queries=5,ffn_factor=2,dropout=0.)
def inputs():
    torch.manual_seed(42)
    x=torch.randn(2,12,8)
    mask=torch.ones(2,12,dtype=torch.bool);mask[1,3:]=False
    grid=torch.tensor([[12.,0.],[3.,0.]])
    targets=[{"segments":torch.tensor([[.18,.5],[.4,.8]]),"labels":torch.tensor([0,2])},
             {"segments":torch.tensor([[.1,.4]]),"labels":torch.tensor([1])}]
    return x,mask,grid,targets

class TestModel(unittest.TestCase):
    def test_parallel_mutual_refinement(self):
        i=torch.tensor([[[.5,.4]]]);s=torch.tensor([[[.2]]]);e=torch.tensor([[[.8]]])
        cd,ss,ee,f=mutual_refinement(i,s,e)
        self.assertTrue(torch.allclose(f,torch.tensor([[[.25,.75]]])))
        self.assertTrue(torch.allclose(cd,torch.tensor([[[.5,.5]]])))
        self.assertTrue(torch.allclose(ss,f[...,:1]) and torch.allclose(ee,f[...,1:]))
        self.assertTrue((valid_bounds(torch.tensor([[.9,.1]]))[:,1]>valid_bounds(torch.tensor([[.9,.1]]))[:,0]).all())
    def test_linear_sampling_exact(self):
        # Identity value and out transforms, zero offset, single weight.
        a=Deform1D(1,1,1)
        with torch.no_grad():
            for l in (a.value,a.out):l.weight.fill_(1);l.bias.zero_()
            a.offset.weight.zero_();a.offset.bias.zero_()
        mem=torch.tensor([[[0.],[2.],[4.],[6.]]])
        query=torch.zeros(1,2,1)
        ref=torch.tensor([[.375,.5]])
        out=a(query,mem,ref,torch.tensor([4]),torch.tensor([[4.,0.]]),torch.ones(1,4,dtype=torch.bool))
        self.assertTrue(torch.allclose(out.flatten(),torch.tensor([2.,3.]),atol=1e-6),out)
    def test_forward_alignment_padding_and_gradients(self):
        model=tiny()
        x,mask,grid,targets=inputs()
        output=model(x,mask,grid)
        self.assertEqual(output["final"]["logits"].shape,(2,5,3))
        self.assertEqual(output["query_mask"].sum(-1).tolist(),[5,3])
        a=output["encoder"]["segments"].gather(1,output["proposal_indices"][...,None].expand(-1,-1,2))
        self.assertTrue(torch.allclose(a,output["initial_segments"]))
        for layer in output["layers"]:
            seg=layer["segments"];self.assertTrue(((seg>=0)&(seg<=1)).all() and (seg[...,1]>seg[...,0]).all())
        # Masked arbitrary padding cannot affect valid final query predictions.
        x2=x.clone();x2[1,3:]=1e4
        other=model(x2,mask,grid)
        for k in ("logits","segments"):
            self.assertTrue(torch.allclose(output["final"][k][output["query_mask"]],other["final"][k][other["query_mask"]],atol=1e-5))
        loss,_=loss_all(output,targets,CFG["loss"]);self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (model.project,model.encoder[0],model.enc_cls,model.enc_reg,model.decoder[-1].instance,model.decoder[-1].reg_s,model.decoder[-1].reg_e):
            grads=[p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads) and sum(g.abs().sum().item() for g in grads)>0)
        # Zero-initialized offset heads intentionally delay boundary-content gradient
        # by one optimizer update. Confirm it reaches both boundary branches afterward.
        opt=torch.optim.AdamW(model.parameters(),lr=.003);opt.step();opt.zero_grad()
        loss_all(model(x,mask,grid),targets,CFG["loss"])[0].backward()
        for module in (model.decoder[0].start,model.decoder[0].end):
            gs=[p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(gs and all(torch.isfinite(g).all() for g in gs) and sum(g.abs().sum().item() for g in gs)>0)
    def test_empty_and_overflow_matching(self):
        model=tiny();x,mask,grid,targets=inputs()
        o=model(x,mask,grid)
        empty=[{"segments":torch.empty(0,2),"labels":torch.empty(0,dtype=torch.long)}]*2
        l,_=loss_all(o,empty,CFG["loss"]);self.assertTrue(torch.isfinite(l));l.backward()
        bad=copy.deepcopy(targets);bad[1]={"segments":torch.rand(4,2).sort(-1).values,"labels":torch.zeros(4,dtype=torch.long)}
        with self.assertRaisesRegex(ValueError,"capacity"):match(o["final"],bad,CFG["loss"])
    def test_one_batch_learning_sanity(self):
        torch.manual_seed(17);model=tiny()
        x,mask,grid,targets=inputs()
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        initial=float(loss_all(model(x,mask,grid),targets,CFG["loss"])[0])
        for _ in range(35):
            opt.zero_grad();l,_=loss_all(model(x,mask,grid),targets,CFG["loss"]);l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        final=float(loss_all(model(x,mask,grid),targets,CFG["loss"])[0])
        print(f"synthetic tiny fit loss {initial:.4f} -> {final:.4f}")
        self.assertLess(final,initial*.8)
    def test_window_geometry_ownership_and_dedup(self):
        r={"id":"P01_01_01","fps":30.,"duration_s":10.,"feature":{"shape":[75,2048]},
           "events":[{"start_s":1.,"end_s":3.,"ids":{"atomic_operation":0}},{"start_s":1.,"end_s":3.,"ids":{"atomic_operation":0}}]}
        ws=windows(r,32,.75,True)
        self.assertEqual(ws[0]["left_s"],0)
        self.assertEqual(ws[-1]["right_s"],10)
        self.assertEqual(ws[0]["grid_map"][1],-1.5)
        for a,b in zip(ws,ws[1:]):self.assertAlmostEqual(a["owner_right_s"],b["owner_left_s"])
        self.assertEqual(coverage([r],ws,5)["whole_event_count"],1)
        ev=windows(r,32,.25,False);self.assertTrue(all("targets" not in w for w in ev))
        # Same physical center predicted from each overlapping window: only one owns it.
        rows=[]
        for w in ev:
            a,b=w["left_s"],w["right_s"]
            if a<4 and b>5:
                rows+=decode_window(np.array([[(4-a)/(b-a),(5-a)/(b-a)]]),np.array([[2.,-1.]]),np.array([True]),w,{0:"a",1:"b"},.001)
        self.assertGreater(len(rows),1)
        self.assertEqual(len(combine_recording(rows,100)),1)

if __name__=="__main__":unittest.main()
