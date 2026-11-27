#!/usr/bin/env python3
"""CPU-only synthetic tests. Never downloads model weights or reads actual labels."""
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_4b_a0 as ev


def prediction(cid, model="4B", status="ok", ops=None):
    parsed = {
        "operations": ops if ops is not None else [],
        "other_visible_actions": [],
    }
    return {
        "case_id": cid, "model": ev.FOUR_B if model == "4B" else ev.EIGHT_B,
        "condition": "A0", "prompt_sha256": ev.PROMPT_SHA,
        "source_manifest_sha256": "same-input-manifest",
        "status": status, "strict_json": True, "parsed": parsed,
        "schema_errors": [], "generated_tokens": 40, "input_tokens": 1000,
        "inference_seconds": 1.2, "peak_gpu_gib": 5.0,
    }


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = ev.selection(ROOT / "config" / "selected_cases_v1.json")

    def test_frozen_case_selection(self):
        self.assertEqual(len(self.ids), 10)
        self.assertEqual(len(set(self.ids)), 10)
        self.assertIn("VC_086", self.ids)

    def test_duplicate_operation_diagnostic_and_validity(self):
        op = {"verb": "press", "hand": "right", "manipulated": "pipette", "affected": None}
        self.assertEqual(ev.dupe_count([op, dict(op), dict(op)]), 2)
        r = prediction("VC_003", ops=[op])
        self.assertEqual(len(ev.valid_operations(r)["operations"]), 1)
        r["status"] = "truncated"
        self.assertIsNone(ev.valid_operations(r))
        r["status"] = "ok"
        r["strict_json"] = False
        self.assertIsNone(ev.valid_operations(r))

    def test_missing_cases_reported_not_dropped(self):
        only = {"VC_003": prediction("VC_003")}
        summary, per_case, claims = ev.describe(only, self.ids)
        self.assertFalse(summary["complete_case_set"])
        self.assertEqual(summary["expected_cases"], 10)
        self.assertEqual(summary["saved_cases"], 1)
        self.assertEqual(summary["statuses"]["missing_output"], 9)
        self.assertEqual(len(per_case), 10)
        self.assertEqual(claims, [])

    def test_reject_wrong_model_and_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "preds.jsonl"
            r = prediction("VC_003")
            r["prompt_sha256"] = "different"
            path.write_text(json.dumps(r) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ev.read_predictions(path, "4B", self.ids)
            r["prompt_sha256"] = ev.PROMPT_SHA
            r["model"] = ev.EIGHT_B
            path.write_text(json.dumps(r) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ev.read_predictions(path, "4B", self.ids)

    def test_8b_full_baseline_is_filtered_without_dropping_valid_cases(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "8b.jsonl"
            rows = [prediction(cid, "8B") for cid in self.ids]
            rows.append(prediction("VC_999", "8B"))
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            selected = ev.read_predictions(path, "8B", self.ids)
            self.assertEqual(set(selected), set(self.ids))

    def test_templates_and_end_to_end_cpu_summary(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            four = folder / "4b.jsonl"
            base = folder / "8b.jsonl"
            op = {"verb": "press", "hand": "right", "manipulated": "pipette", "affected": None}
            rows4 = [prediction(cid, ops=[op] if cid == "VC_003" else []) for cid in self.ids]
            rows8 = [prediction(cid, "8B", ops=[op, op] if cid == "VC_003" else []) for cid in self.ids]
            four.write_text("".join(json.dumps(r) + "\n" for r in rows4))
            base.write_text("".join(json.dumps(r) + "\n" for r in rows8))
            out = folder / "report"
            ev.main(["--predictions", str(four), "--baseline-8b", str(base),
                     "--output-dir", str(out)])
            report = json.loads((out / "summary.json").read_text())
            self.assertTrue(report["paired"]["complete_4b_run"])
            self.assertTrue(report["paired"]["complete_8b_reference"])
            self.assertEqual(report["models"]["8B"]["identical_duplicate_ops_diagnostic"], 1)
            self.assertEqual(report["models"]["4B"]["operations_valid_rows"], 1)
            self.assertIsNone(report["atomic_temporal_iou"])
            with (out / "claim_review_template.csv").open(newline="") as f:
                claims = list(csv.DictReader(f))
            self.assertEqual(len(claims), 3)
            self.assertTrue(all(c["visual_support"] == "unreviewed" for c in claims))
            # Existing review sheets are not silently overwritten.
            with (out / "claim_review_template.csv").open("a") as f:
                f.write("# A reviewer modified this file\n")
            with self.assertRaises(FileExistsError):
                ev.main(["--predictions", str(four), "--baseline-8b", str(base),
                         "--output-dir", str(out)])

    def test_independent_complete_review_coverage(self):
        op = {"verb": "press", "hand": "right", "manipulated": "pipette", "affected": None}
        _, _, claims = ev.describe({"VC_003": prediction("VC_003", ops=[op])}, self.ids)
        expected = ev.claims_template([("4B", claims[0])])
        reviewed = copy.deepcopy(expected)
        reviewed[0].update({
            "visual_support": "supported", "action_tier": "exact",
            "hand_tier": "exact", "manipulated_tier": "parent",
            "affected_tier": "not_applicable", "matched_event_id": "E1",
            "source_rate_checked": "yes", "reviewer": "test",
        })
        with tempfile.TemporaryDirectory() as d:
            events = Path(d) / "events.csv"
            casefile = Path(d) / "cases.csv"
            ev.write_csv(events, ev.EVENT_FIELDS, [{
                "case_id": "VC_003", "event_id": "E1", "kind": "atomic",
                "observable": "visible", "start_s": "0.2", "end_s": "0.4",
                "description": "press plunger", "reviewer": "test",
            }])
            ev.write_csv(casefile, ev.CASE_FIELDS, [{
                "case_id": cid, "complete_video_review": "yes" if cid == "VC_003" else "no",
                "sampled_frames_reviewed": "yes" if cid == "VC_003" else "no",
                "source_rate_reviewed": "yes" if cid == "VC_003" else "no",
            } for cid in self.ids])
            result = ev.visual_metrics(reviewed, {r["claim_id"]: r for r in expected},
                                       self.ids, events, casefile)
            self.assertEqual(result["4B"]["supported_predicted_event_coverage_fraction"], 1.0)
            self.assertEqual(result["4B"]["semantic_tiers_among_supported_claims"]["manipulated_tier"]["parent"], 1)
            self.assertIsNone(result["8B"]["supported_fraction_of_resolvable_reviewed_claims"])
            altered = copy.deepcopy(reviewed)
            altered[0]["claim_json"] = "tampered"
            with self.assertRaises(ValueError):
                ev.visual_metrics(altered, {r["claim_id"]: r for r in expected}, self.ids, events, casefile)

    def test_independent_unknown_events_cannot_be_matched(self):
        op = {"verb": "press", "hand": "right", "manipulated": "pipette", "affected": None}
        _, _, claims = ev.describe({"VC_003": prediction("VC_003", ops=[op])}, self.ids)
        template = ev.claims_template([("4B", claims[0])])
        reviewed = copy.deepcopy(template)
        reviewed[0].update({"visual_support": "supported", "matched_event_id": "NOT_IN_REFERENCE"})
        with tempfile.TemporaryDirectory() as d:
            events, cases = Path(d) / "events.csv", Path(d) / "cases.csv"
            ev.write_csv(events, ev.EVENT_FIELDS, [])
            ev.write_csv(cases, ev.CASE_FIELDS, [
                {"case_id": x, "complete_video_review": "no"} for x in self.ids])
            with self.assertRaises(ValueError):
                ev.visual_metrics(reviewed, {r["claim_id"]: r for r in template},
                                  self.ids, events, cases)


if __name__ == "__main__":
    unittest.main()
