import collections
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (load_annotations, clip_events, extract_final_json, normalize_prediction,
                    tiou, f1, sha256_file, write_jsonl)
from prepare import build_candidates, choose_recordings, select, DEFAULT_PER_VIDEO
from score import matched_atomic, edit_distance, evaluate_case, summarize
from infer import video_message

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

    def test_video_frame_list_uses_sample_fps(self):
        msg = video_message(["file:///tmp/0.jpg", "file:///tmp/1.jpg"], 8, "describe")
        payload = msg[0]["content"][0]
        self.assertEqual(payload["sample_fps"], 8.)
        self.assertNotIn("fps", payload)
        self.assertEqual(len(payload["video"]), 2)

    def test_thinking_final_json(self):
        raw = '<think>maybe {"operations":[{"verb":"put"}]}</think>\n{"operations": []}'
        self.assertEqual(extract_final_json(raw), {"operations": []})
        self.assertEqual(normalize_prediction(raw, "atomic", 3, VOCAB), {"operations": []})
        with self.assertRaises(ValueError):
            normalize_prediction('<think>test</think>no event', "atomic", 3, VOCAB)
        with self.assertRaises(ValueError):
            normalize_prediction('<think>{"operations":[]}', "atomic", 3, VOCAB)
        self.assertEqual(
            normalize_prediction('<think>{"operations":[]}</think>\n{"operations": []}<|im_end|>',
                                 "atomic", 3, VOCAB),
            {"operations": []})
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
        sources=[]
        pools={k:[] for k in ("clear","hard","negative","temporal_positive","temporal_negative","procedure")}
        for pi in range(5):
            pid=f"P{pi+1:02d}"
            for prot in range(2):
                vid=f"{pid}_{prot+1:02d}_01"
                sources.append({"video_id":vid,"participant":pid,"protocol":f"{prot+1:02d}"})
                for kind in pools:
                    for j in range(10):
                        start=j*50. + (list(pools).index(kind)*6.)
                        pools[kind].append({"kind":kind,"video_id":vid,"participant":pid,
                                            "protocol":f"{prot+1:02d}","start_s":start,
                                            "end_s":start+(24 if kind=="procedure" else 3),
                                            "task":"atomic" if kind in ("clear","hard","negative")
                                                   else "procedure" if kind=="procedure" else "grounding"})
        selected_videos=choose_recordings(sources,pools,seed=123,n=5)
        a=select(pools,selected_videos,seed=123)
        b=select(pools,selected_videos,seed=123)
        self.assertEqual([(x["video_id"],x["start_s"],x["kind"]) for x in a],
                         [(x["video_id"],x["start_s"],x["kind"]) for x in b])
        self.assertEqual(len(a),25)
        self.assertEqual(len(set(x["video_id"] for x in a)),5)
        self.assertEqual(len(set(x["participant"] for x in a)),5)
        self.assertEqual(collections.Counter(x["task"] for x in a),
                         {"atomic":15,"grounding":5,"procedure":5})

    def test_selection_metadata_not_in_inference_manifest(self):
        from check import validate
        from common import write_jsonl
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cases=[]; labels=[]
            for idx in range(5):
                vid=f"P{idx+1:02d}_01_01"
                for task, pref in (("atomic","A"),("grounding","B"),("procedure","C")):
                    row={"case_id": f"{pref}_{idx+1:03d}","video_id":vid,
                         "participant":vid[:3],"protocol":"01","task":task,
                         "start_s":0.,"end_s":3.,"fps":2.}
                    cases.append(row)
                    labels.append({"case_id":row["case_id"],"task":task,
                         "reference_source":"finebio_official_unreviewed",
                         "kind":"clear" if task=="atomic" else "procedure" if task=="procedure" else "temporal_positive",
                         "ground_truth":{"target_present":True,"intervals":[{"start":0.5,"end":1.5}]}
                                        if task=="grounding" else {"operations":[]}
                                        if task=="atomic" else {"steps":["pipetting"]}})
            write_jsonl(root/"eval_manifest.jsonl",cases)
            write_jsonl(root/"eval_labels.jsonl",labels)
            (root/"selection_policy.json").write_text(json.dumps({"recordings":5,"per_video":{
                "atomic":1,"grounding":1,"procedure":1}}))
            (root/"vocabulary.json").write_text(json.dumps(VOCAB))
            self.assertEqual(validate(root,require_frames=False)["examples"],15)
            cases[0]["kind"]="negative"
            write_jsonl(root/"eval_manifest.jsonl",cases)
            with self.assertRaises(ValueError):
                validate(root,require_frames=False)

    def test_per_verb_metrics_do_not_match_across_clips(self):
        rows = [
            {"task":"atomic", "valid":True, "status":"ok", "wall_seconds":1.,
             "generated_tokens":10, "gt_verbs":["press"], "pred_verbs":[],
             "tp":0,"fp":0,"fn":1,"matches":0,"no_action_window":False,
             "false_positive_negative_window":False,"object_manipulated_correct":0,"object_affected_correct":0},
            {"task":"atomic", "valid":True, "status":"ok", "wall_seconds":1.,
             "generated_tokens":10, "gt_verbs":[], "pred_verbs":["press"],
             "tp":0,"fp":1,"fn":0,"matches":0,"no_action_window":True,
             "false_positive_negative_window":True,"object_manipulated_correct":0,"object_affected_correct":0}
        ]
        summary = summarize(rows, [])
        self.assertEqual(summary["atomic"]["verb_multiset_f1"]["press"]["f1"], 0.0)
        self.assertEqual(summary["atomic"]["micro_hand_verb"]["f1"], 0.0)

    def test_scoring_rejects_wrong_manifest_and_prompt(self):
        from score import score
        from infer import MODELS, prompt
        from common import sha256_file, sha256_obj
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            manifest = []
            labels = []
            for i in range(5):
                vid = f"P{i+1:02d}_01_01"
                for task, pre in (("atomic", "A"), ("grounding", "B"), ("procedure", "C")):
                    case_id = f"{pre}_{i+1:03d}"
                    row = {"case_id": case_id, "task": task, "video_id": vid,
                           "participant": vid[:3], "protocol": "01", "start_s": 0.,
                           "end_s": 3., "fps": 2., "frames": [],
                           "query": "right hand takes a micro_tube" if task == "grounding" else None}
                    manifest.append(row)
                    gt = ({"operations": []} if task == "atomic" else
                          {"target_present": False, "intervals": []} if task == "grounding" else
                          {"steps": []})
                    labels.append({"case_id": case_id, "task": task, "kind": "test",
                                   "reference_source": "finebio_official_unreviewed", "ground_truth": gt})
            write_jsonl(package / "eval_manifest.jsonl", manifest)
            write_jsonl(package / "eval_labels.jsonl", labels)
            (package / "vocabulary.json").write_text(json.dumps(VOCAB))
            (package / "selection_policy.json").write_text(json.dumps({"recordings": 5,
                "per_video": {"atomic": 1, "grounding": 1, "procedure": 1}}))
            manifest_hash = sha256_file(package / "eval_manifest.jsonl")
            paths = {}
            for variant in ("instruct", "thinking"):
                out = root / "runs" / "A" / variant
                out.mkdir(parents=True)
                model = MODELS[variant]
                (out / "run_config.json").write_text(json.dumps({"variant": variant,
                    "model": model, "run_condition": "A", "manifest_sha256": manifest_hash,
                    "revision": "test_sha"}))
                answer = {"atomic": {"operations": []},
                          "grounding": {"status": "absent", "intervals": []},
                          "procedure": {"steps": []}}
                write_jsonl(out / "predictions_raw.jsonl", [{"case_id": row["case_id"],
                    "model": model, "revision": "test_sha", "status": "ok",
                    "raw_output": json.dumps(answer[row["task"]]),
                    "prompt_sha256": sha256_obj(prompt(row, VOCAB)),
                    "wall_seconds": 1., "generated_tokens": 10} for row in manifest])
                paths[variant] = out / "predictions_raw.jsonl"
            outcome = score(package, paths, root / "scores")
            self.assertEqual(outcome["instruct"]["complete_valid"], 15)
            self.assertTrue(outcome["thinking"]["coverage"]["complete"])
            # Optional Condition B evaluates only 8 PRESELECTED cases, not all 15.
            eight = set([f"A_{i:03d}" for i in range(1, 5)] +
                        [f"B_{i:03d}" for i in range(1, 3)] +
                        [f"C_{i:03d}" for i in range(1, 3)])
            b_paths = {}
            for variant in ("instruct", "thinking"):
                b_root = root / "runs" / "B" / variant
                b_root.mkdir(parents=True)
                cfg = json.loads((paths[variant].parent / "run_config.json").read_text())
                cfg["run_condition"] = "B"
                (b_root / "run_config.json").write_text(json.dumps(cfg))
                chosen = [json.loads(t) for t in paths[variant].read_text().splitlines()
                          if json.loads(t)["case_id"] in eight]
                write_jsonl(b_root / "predictions_raw.jsonl", chosen)
                b_paths[variant] = b_root / "predictions_raw.jsonl"
            result_b = score(package, b_paths, root / "b_scores", condition="B")
            self.assertEqual(result_b["thinking"]["count"], 8)
            self.assertTrue(result_b["thinking"]["coverage"]["complete"])
            # Bad JSON is an observed model failure, not an incomplete inference request.
            records = [json.loads(t) for t in paths["thinking"].read_text().splitlines()]
            records[0]["raw_output"] = "invalid JSON"
            records[0]["status"] = "invalid_output"
            write_jsonl(paths["thinking"], records)
            outcome_bad_answer = score(package, paths, root / "bad_answer_scores")
            self.assertTrue(outcome_bad_answer["thinking"]["coverage"]["complete"])
            self.assertEqual(outcome_bad_answer["thinking"]["coverage"]["invalid_model_answers"], 1)
            self.assertEqual(outcome_bad_answer["thinking"]["complete_valid"], 14)
            # Tampering with one prompt is a hard error, not an ignored mismatch.
            records = [json.loads(t) for t in paths["thinking"].read_text().splitlines()]
            records[0]["prompt_sha256"] = "wrong"
            write_jsonl(paths["thinking"], records)
            with self.assertRaisesRegex(ValueError, "Mismatched prompt"):
                score(package, paths, root / "bad_scores")
            # A different frozen manifest can never be compared against old outputs.
            manifest[0]["start_s"] = 0.1
            write_jsonl(package / "eval_manifest.jsonl", manifest)
            with self.assertRaisesRegex(ValueError, "Mismatched model, condition or manifest"):
                score(package, paths, root / "bad_manifest_scores")

    def test_inference_archive_has_no_answers(self):
        import tarfile
        from stage import stage
        from check import validate
        from common import sha256_file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"source"
            export = Path(tmp)/"inference.tar.gz"
            root.mkdir()
            cases, labels = [], []
            for i in range(5):
                vid = f"P{i+1:02d}_01_01"
                for task, prefix in (("atomic", "A"), ("grounding", "B"), ("procedure", "C")):
                    case_id = f"{prefix}_{i+1:03d}"
                    dst = root/"frames"/case_id/"frame_0001.jpg"
                    dst.parent.mkdir(parents=True)
                    dst.write_bytes(b"synthetic frame, NOT a real JPEG")
                    row = {"case_id": case_id, "video_id": vid, "participant": vid[:3],
                           "protocol": "01", "task": task, "start_s": 0.0, "end_s": 3.0,
                           "fps": 2, "frames": [{"file": str(dst.relative_to(root)),
                           "time_s": 0.0, "sha256": sha256_file(dst)}]}
                    cases.append(row)
                    truth = {"operations": []} if task == "atomic" else (
                            {"steps": ["pipetting"]} if task == "procedure" else
                            {"target_present": False, "intervals": []})
                    labels.append({"case_id": case_id, "task": task,
                                   "kind": "negative" if task == "atomic" else
                                           "temporal_negative" if task == "grounding" else "procedure",
                                   "reference_source": "finebio_official_unreviewed",
                                   "ground_truth": truth})
            write_jsonl(root/"eval_manifest.jsonl", cases)
            write_jsonl(root/"eval_labels.jsonl", labels)
            (root/"vocabulary.json").write_text(json.dumps(VOCAB))
            (root/"selection_policy.json").write_text(json.dumps({"recordings":5,
                "per_video":{"atomic":1,"grounding":1,"procedure":1}}))
            stage(root, export)
            with tarfile.open(export) as tar:
                names = tar.getnames()
                self.assertNotIn("eval_labels.jsonl",names)
                self.assertIn("selection_policy.json",names)
                dest = Path(tmp)/"inference_only"
                dest.mkdir()
                tar.extractall(dest)
                self.assertEqual(validate(dest, require_labels=False)["examples"],15)


if __name__ == "__main__":
    unittest.main()