import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import stage1 as s
import metrics as m

VOCAB={"verb":{"take":0},"manipulated":{"tube":0},"affected":{"rack":1,"none":35},
       "atomic_operation":{"take-tube-rack":0,"take-tube":1}}
def event(s0=1.,e=2.,target="rack",hand="left"):
    return {"segment":[s0,e],"hand_label":hand,"verb_label":"take","manipulated_label":"tube",
            "affected_label":target,"atomic_operation_label":"take-tube"+("-rack" if target=="rack" else "")}

class TestCPU(unittest.TestCase):
    def test_tuple_optional_target_and_consistency(self):
        e=s.event_from_annotation(event(target="none"),VOCAB,10)
        self.assertEqual(e["ids"]["affected"],35)
        bad=event();bad["atomic_operation_label"]="take-tube"
        with self.assertRaises(ValueError): s.event_from_annotation(bad,VOCAB,10)
    def test_feature_orientation_finite_timebase(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"P01_01_01.npy"
            np.save(p,np.zeros((75,2048),dtype=np.float32))
            self.assertEqual(s.inspect_feature(p,10,30)["shape"],[75,2048])
            np.save(p,np.zeros((2048,75),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,"T x 2048"): s.inspect_feature(p,10,30)
            np.save(p,np.zeros((750,2048),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,"feature length"): s.inspect_feature(p,10,30)
            a=np.zeros((75,2048),dtype=np.float32);a[30,3]=np.nan;np.save(p,a)
            with self.assertRaisesRegex(ValueError,"Non-finite"): s.inspect_feature(p,10,30)
    def test_audit_and_plan_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);f=root/"features";f.mkdir();out=root/"out"
            db={}
            for i,split in enumerate(("train","val","test"),1):
                vid=f"P0{i}_01_01"
                if split=="test":
                    db[vid]={"subset":"test","annotations":"DO NOT READ","fps":"bad"}
                else:
                    np.save(f/f"{vid}.npy",np.zeros((75,2048),dtype=np.float32))
                    db[vid]={"subset":split,"duration":10,"fps":30,"annotations":[event(),event(hand="right")]}
            annotation=root/"annotation_all.json"
            s.write(annotation,{"database":db,"type_info":{h:{"num_classes":n} for h,n in s.CFG["classes"].items()}})
            a=argparse.Namespace(out=out,repo=root,annotations=annotation,features=f,checkpoint=None)
            with patch.dict(s.CFG,{"partitions":{"train":1,"validation":1,"test":1}}),patch.object(s,"inspect_repo",return_value=(root,{"source":"sha"})),patch.object(s,"read_vocab",return_value=VOCAB):
                s.prepare(a)
                plan=s.verify_plan(out,s.sha(out/"plan.json"),all_features=True)
                self.assertIsNone(plan["checkpoint"])
                self.assertFalse((out/"test.json").exists())
                self.assertEqual(s.read(out/"validation.json")["records"][0]["id"],"P02_01_01")
                self.assertEqual(s.read(out/"audit.json")["audited"]["train"]["events_exact_deduplicated"],1)
                with self.assertRaisesRegex(ValueError,"Approval hash"): s.verify_plan(out,"bad")
                with self.assertRaisesRegex(ValueError,"no verified checkpoint"): s.verify_plan(out,checkpoint=True)
                with self.assertRaisesRegex(ValueError,"Plan already exists"): s.prepare(a)
                (out/"validation.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"Prepared artifact changed"): s.verify_plan(out)
    def test_scoring_dedup_joint_and_wrong_order(self):
        e=s.event_from_annotation(event(),VOCAB,10)
        g=m.reference_rows([{"id":"a","events":[e,{**e,"hand":"right"}]}],"atomic_operation")
        self.assertEqual(len(g),1)
        same={**g[0],"head":"atomic_operation","score":.7}
        fp={**same,"start_s":3.,"end_s":4.,"score":.9}
        self.assertAlmostEqual(m.score(g,[fp,same])["average_mAP"],.5)
        self.assertEqual(m.score(g,[same,{**same,"score":.1}])["average_mAP"],1)
        self.assertEqual(m.score(g,[])["average_mAP"],0)
        self.assertEqual({r["head"] for r in m.split_joint_predictions([same],VOCAB)},set(m.HEADS[:3]))
        # Wrong video cannot match.
        self.assertEqual(m.score(g,[{**same,"video_id":"b"}])["average_mAP"],0)
    def test_overlap_density(self):
        e1=s.event_from_annotation(event(1,3),VOCAB,50)
        e2=s.event_from_annotation(event(2,4,target="none"),VOCAB,50)
        r=s.event_density([{"duration_s":50,"events":[e1,e2]}])
        self.assertEqual(r["max_concurrent"],2)
        self.assertEqual(r["maximum_events_intersecting_window_s"]["16"],2)
if __name__=="__main__": unittest.main()
