import collections
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (load_annotations, clip_events, extract_final_json, normalize_prediction,
                    tiou, f1, sha256_file, write_jsonl)
from prepare import build_candidates, select, COUNTS
from score import matched_atomic, edit_distance, evaluate_case, summarize

VOCAB = {"verbs": ["take", "put", "press", "release"], "objects": ["blue_pipette", "micro_tube"],
         "steps": ["pipetting", "spindown"]}


class TestContracts(unittest.TestCase):
    def test_annotation_parser(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"P05_01_01.txt"
            p.write_text("start_sec,end_sec,task,hand_side,verb,manipulated_object,affected_object\n"
                         "1,4,pipetting,,,,\n1.2,1.9,,right,take,blue_pipette,\n"
                         "1.3,2.3,,left,put,micro_tube,\n")
            data = load_annotations(p)
            self.assertEqual(len(data["steps"]), 1)
            self.assertEqual(len(data["operations"]), 2)
            rel = clip_events(data["operations"], 1., 2.)
            self.assertTrue(rel[1]["partial"])
            self.assertEqual(rel[0]["start"], .2)

    def test_thinking_final_json(self):
        raw = '<think>maybe {"operations":[{"verb":"put"}]}</think>\n{"operations": []}'
        self.assertEqual(extract_final_json(raw), {"operations": []})
        self.assertEqual(normalize_prediction(raw, "atomic", 3, VOCAB), {"operations": []})
        with self.assertRaises(ValueError):
            normalize_prediction('<think>test</think>no event', "atomic", 3, VOCAB)
        with self.assertRaises(ValueError):
            normalize_prediction('{"operations":[{"verb":"press","hand":"unknown"}]}', "atomic", 3, VOCAB)

    def test_atomic_one_to_one_and_role_metrics(self):
        truth = [{"hand": "right", "verb": "press", "manipulated": "blue_pipette", "affected": None},
                 {"hand": "right", "verb": "press", "manipulated": "blue_pipette", "affected": None}]
        predicted = [truth[0], {**truth[0], "hand": "left"}, truth[0]]
        matches, misses, extras = matched_atomic(truth, predicted)
        self.assertEqual((len(matches), len(misses), len(extras)), (2, 0, 1))
        self.assertAlmostEqual(f1(2, 1, 0)["f1"], .8)

    def test_temporal_and_procedure_scoring(self):
        self.assertAlmostEqual(tiou({"start":1,"end":3},{"start":2,"end":4}), 1/3)
        self.assertEqual(edit_distance(["a", "b"], ["b", "a"]), 2)
        row = {"case_id":"B_001", "kind":"temporal_positive", "task":"grounding",
               "participant":"P05", "protocol":"01", "start_s":0,"end_s":8}
        lbl = {"ground_truth":{"target_present":True,"intervals":[{"start":1.0,"end":3.0}]}}
        pred = {"status":"ok", "raw_output":'{"status":"present","intervals":[{"start":2,"end":4}]}',
                "wall_seconds":1.0, "generated_tokens":40}
        self.assertAlmostEqual(evaluate_case(row,lbl,pred,VOCAB)["tiou"],1/3)

    def test_negative_invalid_not_tn(self):
        row = {"case_id":"A_001", "kind":"negative", "task":"atomic",
               "participant":"P05", "protocol":"01", "start_s":0,"end_s":2}
        lbl = {"ground_truth":{"operations":[]}}
        rec = evaluate_case(row,lbl,{"status":"truncated","raw_output":"", "wall_seconds":1},VOCAB)
        self.assertFalse(rec["valid"])
        self.assertFalse(rec["false_positive_negative_window"])
        self.assertEqual(rec["gt_count"],0)

    def test_selection_seed_and_diversity(self):
        pools={k:[] for k in COUNTS}
        for k in COUNTS:
            for i in range(75):
                person = f"P{(i%5)+1:02d}"
                vid = f"{person}_{(i%7)+1:02d}_{(i%2)+1:02d}"
                pools[k].append({"kind":k,"video_id":vid,"participant":person,
                                 "protocol":f"{(i%7)+1:02d}","start_s":i*7.,"end_s":i*7.+3,
                                 "task":"atomic" if k in ("clear","hard","negative") else "grounding"})
        a = select(pools, seed=123)
        b = select(pools, seed=123)
        self.assertEqual([x["case_id"] for x in a], [x["case_id"] for x in b])
        self.assertEqual([(x["video_id"],x["start_s"]) for x in a],
                         [(x["video_id"],x["start_s"]) for x in b])
        self.assertEqual(len(a),28)
        self.assertGreaterEqual(len(set(x["participant"] for x in a)),3)
        self.assertLessEqual(max(collections.Counter(x["video_id"] for x in a).values()),3)


if __name__ == "__main__":
    unittest.main()