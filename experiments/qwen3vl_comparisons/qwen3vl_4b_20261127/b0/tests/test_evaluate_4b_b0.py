#!/usr/bin/env python3
"""Synthetic, CPU-only B0 runner/evaluator tests. No checkpoint or private labels."""
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_4b_b0 as ev
import run_4b_b0 as runner

OBS = {"start_s": 0.2, "end_s": 1.2, "description": "The right hand holds a pipette.",
       "certainty": "visible"}
OP = {"verb": "take", "hand": "right", "manipulated": "pipette", "affected": None}


def predicted(case_id, model="4B", observations=None, operations=None, status="ok"):
    return {
        "case_id": case_id, "model": ev.FOUR_B if model == "4B" else ev.EIGHT_B,
        "condition": "B0", "prompt_sha256": ev.PROMPT_SHA,
        "source_manifest_sha256": "frozen_manifests_equal",
        "status": status, "strict_json": True, "schema_errors": [],
        "parsed": {"observations": list(observations if observations is not None else [OBS]),
                   "operations": list(operations if operations is not None else [OP]),
                   "other_visible_actions": []},
        "generated_tokens": 90, "input_tokens": 1400, "inference_seconds": 2.1,
        "peak_gpu_gib": 4.5,
    }


class B0Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = ev.selection(runner.SELECTION)

    def test_frozen_prompt_and_case_set(self):
        self.assertEqual(len(self.ids), 10)
        self.assertEqual(len(set(self.ids)), 10)
        self.assertEqual(
            runner.text_sha256(runner.build_prompt(runner.CONTRACT, "B0")),
            ev.PROMPT_SHA
        )
        self.assertEqual(runner.PROMPT_FILE, "B0_description_first.txt")
        self.assertTrue((runner.CONTRACT / "prompts" / runner.PROMPT_FILE).is_file())

    def test_temporal_coverage_and_order_are_structural_only(self):
        o = [{"start_s": 0, "end_s": 1.3},
             {"start_s": 1.1, "end_s": 2.4},
             {"start_s": 2.6, "end_s": 3.0}]
        self.assertAlmostEqual(ev.observation_coverage_seconds(o), 2.8)
        self.assertEqual(ev.observation_order_inversions(o), 0)
        self.assertEqual(ev.observation_order_inversions([o[2], o[0], o[1]]), 1)
        self.assertEqual(ev.observation_coverage_seconds([]), 0.0)

    def test_invalid_final_verb_still_available_for_visual_review(self):
        item = predicted("VC_003", operations=[{**OP, "verb": "rotate"}])
        self.assertIsNone(ev.valid_operations(item))
        summary, cases, claims = ev.describe({"VC_003": item}, self.ids)
        self.assertEqual(cases[0]["operation_count"], 0)
        self.assertEqual(cases[0]["parseable_operations_all_statuses"], 1)
        self.assertEqual(cases[0]["parseable_observations_all_statuses"], 1)
        self.assertEqual(len(claims), 2)
        self.assertEqual({c["record_type"] for c in claims},
                         {"observation", "operation"})
        self.assertEqual(summary["strict_schema_valid"], 0)

    def test_missing_cases_and_schema_validity(self):
        rows = {"VC_003": predicted("VC_003")}
        report, cases, claims = ev.describe(rows, self.ids)
        self.assertEqual(report["expected_cases"], 10)
        self.assertEqual(report["saved_cases"], 1)
        self.assertFalse(report["complete_case_set"])
        self.assertEqual(report["statuses"]["missing_output"], 9)
        self.assertEqual(report["observations_valid_rows"], 1)
        self.assertEqual(report["observations_visible_valid_rows"], 1)
        self.assertEqual(len(cases), 10)
        self.assertEqual(len(claims), 2)

    def test_reject_wrong_condition_and_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "out.jsonl"
            row = predicted("VC_003")
            row["condition"] = "A0"
            p.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                ev.read_predictions(p, "4B", self.ids)
            row["condition"] = "B0"
            row["prompt_sha256"] = "wrong"
            p.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                ev.read_predictions(p, "4B", self.ids)

    def test_full_8b_reference_can_be_filtered_to_selected_ten(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "out.jsonl"
            rows = [predicted(cid, "8B") for cid in self.ids]
            rows += [predicted("VC_999", "8B")]
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(set(ev.read_predictions(p, "8B", self.ids)), set(self.ids))


    def test_optional_paired_4b_a0_b0_without_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            a0_path, b0_path = folder / "a0.jsonl", folder / "b0.jsonl"
            b0 = [predicted(cid) for cid in self.ids]
            a0 = []
            for cid in self.ids:
                item = predicted(cid)
                item["condition"] = "A0"
                item["prompt_sha256"] = runner.text_sha256(
                    runner.build_prompt(runner.CONTRACT, "A0"))
                del item["parsed"]["observations"]
                a0.append(item)
            a0_path.write_text("".join(json.dumps(x) + "\n" for x in a0))
            b0_path.write_text("".join(json.dumps(x) + "\n" for x in b0))
            out = folder / "paired"
            ev.main(["--predictions", str(b0_path),
                     "--baseline-4b-a0", str(a0_path),
                     "--output-dir", str(out)])
            summary = json.loads((out / "summary.json").read_text())
            self.assertTrue(summary["paired"]["has_4b_a0_baseline"])
            self.assertEqual(summary["within_4b_a0_b0"]["a0"]["operations_valid_rows"], 10)
            self.assertEqual(summary["within_4b_a0_b0"]["b0"]["observations_valid_rows"], 10)
            self.assertEqual(len(summary["within_4b_a0_b0"]["per_case"]), 10)
            self.assertNotIn("official_hand_verb_f1_delta_b0_minus_a0",
                             summary["within_4b_a0_b0"])

            bad = copy.deepcopy(a0)
            bad[0]["source_manifest_sha256"] = "different"
            a0_path.write_text("".join(json.dumps(x) + "\n" for x in bad))
            with self.assertRaises(ValueError):
                ev.main(["--predictions", str(b0_path),
                         "--baseline-4b-a0", str(a0_path),
                         "--output-dir", str(folder / "mismatch")])

    def test_end_to_end_operational_and_csv_review_templates(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            p4, p8 = d / "b0_4b.jsonl", d / "b0_8b.jsonl"
            four = [predicted(cid) for cid in self.ids]
            eight = [predicted(cid, "8B", observations=[OBS, OBS]) for cid in self.ids]
            p4.write_text("".join(json.dumps(r) + "\n" for r in four))
            p8.write_text("".join(json.dumps(r) + "\n" for r in eight))
            out = d / "evaluation"
            ev.main(["--predictions", str(p4), "--baseline-8b", str(p8),
                     "--output-dir", str(out)])
            summary = json.loads((out / "summary.json").read_text())
            self.assertTrue(summary["paired"]["complete_4b_run"])
            self.assertTrue(summary["paired"]["complete_8b_reference"])
            self.assertEqual(summary["models"]["4B"]["observations_valid_rows"], 10)
            self.assertEqual(summary["models"]["8B"]["observations_valid_rows"], 20)
            self.assertIsNone(summary["atomic_temporal_iou"])
            with (out / "claim_review_template.csv").open(newline="") as file:
                claims = list(csv.DictReader(file))
            self.assertEqual(len(claims), 50)
            self.assertEqual(sum(x["record_type"] == "observation" for x in claims), 30)
            self.assertTrue(all(x["visual_support"] == "unreviewed" for x in claims))
            with (out / "per_case_operational.csv").open(newline="") as file:
                cols = next(csv.DictReader(file))
            self.assertIn("observation_coverage_seconds", cols)
            # Existing edited reviewer artifact must never be overwritten.
            with (out / "claim_review_template.csv").open("a") as file:
                file.write("reviewer edited\n")
            with self.assertRaises(FileExistsError):
                ev.main(["--predictions", str(p4), "--baseline-8b", str(p8),
                         "--output-dir", str(out)])

    def test_observation_cannot_count_as_recovered_atomic_event(self):
        report, cases, claims = ev.describe({"VC_003": predicted("VC_003")}, self.ids)
        template = ev.claims_template([("4B", item) for item in claims])
        edited = copy.deepcopy(template)
        for row in edited:
            row["source_rate_checked"] = "yes"
            if row["record_type"] == "observation":
                row["visual_support"] = "supported"
                row["matched_event_id"] = "atomic_1"
            else:
                row["visual_support"] = "insufficient_evidence"
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            events = d / "events.csv"
            reviewed_cases = d / "cases.csv"
            ev.write_csv(events, ev.EVENT_FIELDS, [{
                "case_id": "VC_003", "event_id": "atomic_1", "kind": "atomic",
                "observable": "visible", "start_s": "0.2", "end_s": "1.2",
                "description": "take pipette", "reviewer": "test",
            }])
            ev.write_csv(reviewed_cases, ev.CASE_FIELDS, [{
                "case_id": cid, "complete_video_review": "yes" if cid == "VC_003" else "no",
                "sampled_frames_reviewed": "yes", "source_rate_reviewed": "yes",
            } for cid in self.ids])
            visual = ev.visual_metrics(
                edited, {c["claim_id"]: c for c in template},
                self.ids, events, reviewed_cases)
            self.assertEqual(
                visual["4B"]["supported_predicted_event_coverage_fraction"], 0.0)
            self.assertEqual(
                visual["4B"]["visual_support_by_record_type"]["observation"]["supported"], 1)
            edited[0]["claim_json"] = "tampered"
            with self.assertRaises(ValueError):
                ev.visual_metrics(edited, {c["claim_id"]: c for c in template},
                                  self.ids, events, reviewed_cases)


if __name__ == "__main__":
    unittest.main()
