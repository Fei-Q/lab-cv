"""CPU-only regression tests for the controller; no model downloads or GPU work.
Optionally set LABCV_PINNED_QWEN to the absolute pinned source directory to exercise the actual overlay.
"""
import ast
import collections
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from labcv_training_control import Plateau,primary_score,warm_start_lineage,sha,require
from labcv_overlay import patch_train,patch_infer,blob

class MonitorTests(unittest.TestCase):
    def feed(self, scores, patience=3, min_delta=0.):
        p=Plateau(patience,min_delta)
        for i,x in enumerate(scores,1):
            if p.update(i,i*63,x,f'checkpoint-{i*63:05d}'): break
        return p

    def test_plateau_stops_after_three_non_improving(self):
        p=self.feed([.25,.30,.30,.29,.30,.40]);self.assertTrue(p.stopped)
        self.assertEqual(len(p.history),5);self.assertEqual(p.best['epoch'],2)

    def test_improvement_resets_patience(self):
        p=self.feed([.25,.24,.25,.27,.27,.26,.28]);self.assertFalse(p.stopped)
        self.assertEqual(p.bad,0);self.assertEqual(p.best['epoch'],7)

    def test_min_delta_controls_patience_not_best(self):
        p=self.feed([.30,.304,.307,.309],min_delta=.01);self.assertTrue(p.stopped)
        self.assertEqual(p.best['epoch'],4)

    def test_patience_two(self):
        p=self.feed([.10,.10,.10],patience=2);self.assertTrue(p.stopped);self.assertEqual(len(p.history),3)

    def test_no_stop_during_monotonic_progress(self):
        p=self.feed([i/20 for i in range(10)]);self.assertFalse(p.stopped);self.assertEqual(p.best['epoch'],10)

    def test_resume_history(self):
        p=self.feed([.25,.30,.30,.29]);p.history[-1]['train_loss']=.9
        q=Plateau(3,0.,p.state()['history']);self.assertEqual(q.state(),p.state())
        self.assertTrue(q.update(5,315,.30,'checkpoint-00315'));self.assertEqual(q.best['epoch'],2)

    def test_nonfinite_missing_metric_fail(self):
        for v in (None,float('nan'),float('inf'),-.1,1.1):
            with self.assertRaises(ValueError):primary_score({'by_family':{'E':{'metrics':{'action/complete@0.5':{'ref':1,'f1':v}}}}})
        with self.assertRaises(ValueError):primary_score({'by_family':{'E':{'metrics':{'action/complete@0.5':{'ref':0,'f1':0.}}}}})
        self.assertEqual(primary_score({'by_family':{'E':{'metrics':{'action/complete@0.5':{'ref':20,'f1':.42}}}}}),.42)

    def test_warm_start_requires_matching_model_and_adapter(self):
        # Synthetic unit-test fixture only; never a real dataset, model or review receipt.
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);v=p/'vocab.json';v.write_text('{}');ck=p/'checkpoint-00063';ck.mkdir();ad=ck/'adapter';ad.mkdir()
            cfg={'rank':16,'alpha':32,'lora_dropout':.05,'attention':'sdpa'}
            (ad/'adapter_config.json').write_text(json.dumps({'r':16,'lora_alpha':32,'lora_dropout':.05,'bias':'none','peft_type':'LORA'}));(ad/'adapter_model.safetensors').write_bytes(b'synthetic fixture')
            m={'stage':'M1','allow_unreleased_probe':False,'revision':'a'*40,'config':cfg,'hashes':{v.name:sha(v)},'ids':['example']};(ck/'run_manifest.json').write_text(json.dumps(m))
            lineage=warm_start_lineage(ck,'a'*40,cfg,v);self.assertEqual(lineage['parent_adapter_sha256'],sha(ad/'adapter_model.safetensors'))
            self.assertEqual(lineage['policy'],'adapter_weights_only_new_optimizer_scheduler_rng')
            # No optimizer pickle is needed for warm start.
            self.assertFalse((ck/'trusted_local_state.pt').exists())
            with self.assertRaises(ValueError):warm_start_lineage(ck,'b'*40,cfg,v)
            with self.assertRaises(ValueError):warm_start_lineage(ck,'a'*40,dict(cfg,rank=8),v)
            m['stage']='T0';(ck/'run_manifest.json').write_text(json.dumps(m))
            with self.assertRaises(ValueError):warm_start_lineage(ck,'a'*40,cfg,v)

    @unittest.skipUnless(os.getenv('LABCV_PINNED_QWEN'),'Set LABCV_PINNED_QWEN for pinned-source overlay regression')
    def test_actual_pinned_overlay_and_schedule(self):
        root=Path(os.environ['LABCV_PINNED_QWEN']);tr=(root/'train.py').read_bytes();inf=(root/'infer.py').read_bytes()
        self.assertEqual(blob(tr),'c1a2b66151dea224f45da587aa2061ef25f35dcc');self.assertEqual(blob(inf),'47dfa5ef43340b48c3f082caa85b9ea471c117e3')
        code=patch_train(tr.decode());compile(code,'train.py','exec');compile(patch_infer(inf.decode()),'infer.py','exec')
        # Run real patched pure scheduling and stage eligibility functions without importing GPU stack.
        names={'check_stage','order_for_epoch','chunks','schedule'}
        tree=ast.parse(code);tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        ns={'collections':collections,'random':random,'require':require};exec(compile(tree,'train_schedule.py','exec'),ns)
        for counts,expected in [({'A':50,'B':75,'C':75,'D':75,'E':150,'F':75},630),({'A':100,'B':150,'C':150,'D':150,'E':300,'F':150},1250)]:
            es={f'{g}{i}':{'family':g,'eligibility':{'sft_ready':True},'supervision':{'status':'human_verified'}} for g,n in counts.items() for i in range(n)}
            ids=list(es);cfg={'accumulation':8,'seed':42,'stages':{'M1':{'examples':len(ids),'epochs':10,'family_counts':counts}}}
            self.assertEqual(ns['check_stage']('M1',ids,es,cfg,False),counts)
            plan=ns['schedule'](ids,cfg,'M1');self.assertEqual(len(plan),expected);self.assertEqual(sum(x[2] for x in plan),10)
            self.assertEqual(sum(len(x[1]) for x in plan),len(ids)*10)
            self.assertEqual(plan,ns['schedule'](ids,cfg,'M1'))
            es[ids[0]]['eligibility']['sft_ready']=False
            with self.assertRaises(ValueError):ns['check_stage']('M1',ids,es,cfg,False)

if __name__=='__main__':unittest.main(verbosity=2)
