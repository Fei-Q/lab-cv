"""Entire runner on artificial Stage1A-shaped inputs. No real data or deployment GPU."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

import common
from common import write,read
from data import sha
from runner import preflight,train,load_checkpoint
from model import DualDETR
from losses import loss_all

BASE=read(Path(__file__).resolve().parents[1]/"config.json")

class TestPipeline(unittest.TestCase):
    def test_default_architecture_forward_backward(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        m=DualDETR(**BASE["model"])
        x=torch.randn(2,256,2048)
        mask=torch.ones(2,256,dtype=torch.bool);mask[1,120:]=False
        grid=torch.tensor([[256.,0.],[120.,0.]])
        out=m(x,mask,grid)
        self.assertEqual(tuple(out["final"]["logits"].shape),(2,150,244))
        self.assertEqual(len(out["layers"]),5)
        self.assertEqual(out["query_mask"].sum(-1).tolist(),[150,120])
        t=[{"segments":torch.tensor([[.10,.12],[.3,.45]]),"labels":torch.tensor([4,30])},
           {"segments":torch.tensor([[.2,.3]]),"labels":torch.tensor([100])}]
        loss,_=loss_all(out,t,BASE["loss"]);loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        print("default model parameters:",sum(p.numel() for p in m.parameters()),"synthetic loss:",float(loss.detach()))
    def test_end_to_end_small_cpu_run(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);s1=root/"stage1";s1.mkdir();out=root/"d1"
            verbs={f"v{i}":i for i in range(10)};objects={f"o{i}":i for i in range(35)}
            ops={f"v{i//35}-o{i%35}":i for i in range(244)}
            vocab={"verb":verbs,"manipulated":objects,"affected":{**objects,"none":35},"atomic_operation":ops}
            write(s1/"vocabulary.json",vocab);write(s1/"audit.json",{"status":"ready"})
            rng=np.random.default_rng(0)
            for part,n in (("train",2),("validation",1)):
                records=[]
                for j in range(n):
                    vid=f"P0{j+1 if part=='train' else 3}_01_01"
                    f=Path(root)/f"{vid}.npy";np.save(f,rng.normal(size=(12,2048)).astype(np.float32))
                    rec={"id":vid,"split":part,"fps":30.,"duration_s":1.6,
                         "feature":{"shape":[12,2048],"path":str(f),"bytes":f.stat().st_size,"sha256":sha(f)},
                         "events":[{"start_s":.3,"end_s":.8,"ids":{"verb":0,"manipulated":0,"affected":35,"atomic_operation":0}}]}
                    records.append(rec)
                write(s1/f"{part}.json",{"records":records})
            write(s1/"plan.json",{"schema":"labcv.phase4.stage1.v1","prepared_hashes":{n:sha(s1/n) for n in ("train.json","validation.json","vocabulary.json","audit.json")}})
            cfg=copy.deepcopy(BASE);cfg["model"].update(hidden_dim=32,encoder_layers=1,decoder_layers=1,heads=2,points=2,num_queries=4,ffn_factor=2)
            cfg["data"].update(window_features=8,batch_size=2)
            cfg["train"].update(epochs=2,lr_drop_last_epochs=0,eval_every=1,ema_decay=.9)
            write(root/"config.json",cfg)
            with patch.dict(common.SPLIT_COUNTS,{"train":2,"validation":1}):
                common.prepare(s1,out,root/"config.json")
                p=sha(out/"plan.json");preflight(out,"cpu")
                train(argparse.Namespace(out=out,approve_plan=p,device="cpu",run="synthetic",resume=None))
                work=out/"runs"/"synthetic"
                self.assertEqual(read(work/"status.json")["status"],"completed")
                self.assertEqual(read(work/"summary.json")["optimizer_updates"],4)
                self.assertTrue((work/"validation"/"epoch_002"/"common_metrics.json").is_file())
                cp=load_checkpoint(torch,work/"last.pt",p);self.assertEqual(cp["epoch"],2)
                self.assertTrue((work/"best.pt").exists())
                # Guard rejects tampered plan (no GPU).
                with self.assertRaisesRegex(ValueError,"approval"):common.verify(out,"wrong")
if __name__=="__main__":unittest.main()
