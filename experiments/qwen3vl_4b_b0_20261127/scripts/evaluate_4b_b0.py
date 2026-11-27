#!/usr/bin/env python3
"""CPU-only 4B B0 evaluation: observations, operations, 8B pairing, and video review.

Runs WITHOUT reference labels on the GPU VM. Optional private FineBio references and
independent video-adjudication CSVs are used only on a CPU/research machine.

NO output is called a hallucination solely because it is absent from FineBio.
NO semantic/object hierarchy is automatically inferred from string heuristics.
Atomic operations in frozen B0 contain NO timestamps: do not report temporal IoU.
"""
import argparse
import collections
import csv
import io
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "qwen3vl_pilot_v2_20261126"
sys.path.insert(0, str(BASE / "scripts"))
from pilot_common import read_jsonl, validate_model_json, write_json  # noqa: E402
A0_EVAL_DIR = ROOT.parent / "qwen3vl_4b_a0_20261127" / "scripts"
sys.path.insert(0, str(A0_EVAL_DIR))
import evaluate_4b_a0 as a0_eval  # noqa: E402

PROMPT_SHA = "5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1"
FOUR_B = "Qwen/Qwen3-VL-4B-Instruct"
EIGHT_B = "Qwen/Qwen3-VL-8B-Instruct"
CLAIM_FIELDS = [
    "claim_id", "case_id", "model", "record_type", "record_index",
    "claim_json", "source_model_status", "visual_support", "action_tier", "hand_tier",
    "manipulated_tier", "affected_tier", "matched_event_id",
    "source_rate_checked", "reviewer", "notes",
]
EVENT_FIELDS = ["case_id", "event_id", "kind", "observable", "start_s",
                "end_s", "description", "reviewer", "notes"]
CASE_FIELDS = ["case_id", "complete_video_review", "sampled_frames_reviewed",
               "source_rate_reviewed", "reviewer", "notes"]
SUPPORT = {"unreviewed", "supported", "contradicted", "insufficient_evidence"}
TIERS = {"unreviewed", "exact", "parent", "related", "incorrect", "unknown",
         "not_applicable"}
YES_NO = {"yes", "no", ""}


def selection(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data["case_ids"]
    if not ids or len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Frozen selection must have exactly ten distinct IDs")
    return ids


def read_predictions(path, model, expected):
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f"Prediction file is empty: {path}")
    found = [r.get("case_id") for r in rows]
    if len(set(found)) != len(found) or any(x not in expected for x in found):
        if len(set(found)) != len(found):
            raise ValueError(f"Duplicate case IDs in {path}")
        # 8B reference runs legitimately contain all 45 original cases.
        if model != "8B":
            raise ValueError(f"Unexpected case IDs in {path}")
        rows = [r for r in rows if r.get("case_id") in expected]
    for r in rows:
        if r.get("condition") != "B0":
            raise ValueError(f"Non-B0 prediction in {path}")
        if r.get("model") != (FOUR_B if model == "4B" else EIGHT_B):
            raise ValueError(f"Wrong model in {path}: {r.get('model')}")
        if r.get("prompt_sha256") != PROMPT_SHA:
            raise ValueError(f"Prompt mismatch in {path}, case {r.get('case_id')}")
    if len(set(r["case_id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate selected case IDs")
    return {r["case_id"]: r for r in rows}


def valid_operations(row):
    if row is None or row.get("status") != "ok" or row.get("strict_json") is not True:
        return None
    parsed = row.get("parsed")
    if validate_model_json(parsed, "B0"):
        return None
    if row.get("schema_errors"):
        return None
    return parsed


def dupe_count(operations):
    keys = [json.dumps([o.get("verb"), o.get("hand"), o.get("manipulated"),
                        o.get("affected")], ensure_ascii=False) for o in operations]
    return len(keys) - len(set(keys))



def observation_coverage_seconds(observations, clip_duration=3.0):
    """Union duration of reported B0 observation intervals, a structural metric ONLY."""
    spans = []
    for o in observations:
        if not isinstance(o, dict):
            continue
        a, b = o.get("start_s"), o.get("end_s")
        if (isinstance(a, (int, float)) and not isinstance(a, bool) and
            isinstance(b, (int, float)) and not isinstance(b, bool) and
            0 <= a <= b <= clip_duration + 1e-5):
            spans.append((max(0.0, float(a)), min(clip_duration, float(b))))
    spans.sort()
    union = 0.0
    end = 0.0
    for a, b in spans:
        if b > end:
            union += b - max(a, end)
            end = b
    return round(union, 6)


def observation_order_inversions(observations):
    """Consecutive decreases of observation start times; overlapping intervals are allowed."""
    starts = [o["start_s"] for o in observations if isinstance(o, dict) and
              isinstance(o.get("start_s"), (int, float)) and
              not isinstance(o["start_s"], bool)]
    return sum(a > b for a, b in zip(starts, starts[1:]))

def describe(model_rows, ids):
    cases = []
    claim_rows = []
    statuses = collections.Counter()
    for cid in ids:
        row = model_rows.get(cid)
        status = row.get("status", "missing_output") if row else "missing_output"
        statuses[status] += 1
        parsed = valid_operations(row)
        ops = parsed["operations"] if parsed is not None else []
        other = parsed["other_visible_actions"] if parsed is not None else []
        observations = parsed["observations"] if parsed is not None else []
        raw_parsed = row.get("parsed") if row and isinstance(row.get("parsed"), dict) else None
        review_ops = [x for x in raw_parsed.get("operations", []) if isinstance(x, dict)] if (
            raw_parsed and isinstance(raw_parsed.get("operations"), list)) else []
        review_other = [x for x in raw_parsed.get("other_visible_actions", []) if isinstance(x, dict)] if (
            raw_parsed and isinstance(raw_parsed.get("other_visible_actions"), list)) else []
        review_observations = [x for x in raw_parsed.get("observations", []) if isinstance(x, dict)] if (
            raw_parsed and isinstance(raw_parsed.get("observations"), list)) else []
        case = {
            "case_id": cid, "status": status, "schema_valid": parsed is not None,
            "operation_count": len(ops), "other_visible_count": len(other),
            "observation_count": len(observations),
            "observation_visible_count": sum(x.get("certainty") == "visible" for x in observations),
            "observation_uncertain_count": sum(x.get("certainty") == "uncertain" for x in observations),
            "observation_coverage_seconds": observation_coverage_seconds(observations),
            "observation_order_inversions": observation_order_inversions(observations),
            "parseable_observations_all_statuses": len(review_observations),
            "parseable_operations_all_statuses": len(review_ops),
            "parseable_other_actions_all_statuses": len(review_other),
            "identical_duplicate_ops": dupe_count(ops),
            "generated_tokens": row.get("generated_tokens") if row else None,
            "input_tokens": row.get("input_tokens") if row else None,
            "inference_seconds": row.get("inference_seconds") if row else None,
            "peak_gpu_gib": row.get("peak_gpu_gib") if row else None,
        }
        cases.append(case)
        # Semantic review includes parseable claims even in schema-invalid outputs.
        # E.g., 8B's visible "hold" and "write" are out of the ten-verb contract,
        # but cannot be dismissed as visually wrong solely for failing that schema.
        for kind, entries in (("observation", review_observations),
                              ("operation", review_ops), ("other_visible_action", review_other)):
            for index, entry in enumerate(entries):
                claim_rows.append({
                    "case_id": cid, "record_type": kind, "record_index": index,
                    "source_model_status": status,
                    "claim_json": json.dumps(entry, ensure_ascii=False, sort_keys=True),
                })
    def number(key):
        return [c[key] for c in cases if isinstance(c[key], (int, float))]
    secs = number("inference_seconds")
    report = {
        "expected_cases": len(ids), "saved_cases": len(model_rows),
        "complete_case_set": set(ids) == set(model_rows),
        "statuses": dict(sorted(statuses.items())),
        "strict_schema_valid": sum(c["schema_valid"] for c in cases),
        "operations_valid_rows": sum(c["operation_count"] for c in cases),
        "other_visible_actions_valid_rows": sum(c["other_visible_count"] for c in cases),
        "observations_valid_rows": sum(c["observation_count"] for c in cases),
        "observations_visible_valid_rows": sum(c["observation_visible_count"] for c in cases),
        "observations_uncertain_valid_rows": sum(c["observation_uncertain_count"] for c in cases),
        "total_observation_order_inversions": sum(c["observation_order_inversions"] for c in cases),
        "median_observation_temporal_coverage_seconds": (
            statistics.median(c["observation_coverage_seconds"] for c in cases if c["schema_valid"])
            if any(c["schema_valid"] for c in cases) else None),
        "parseable_observations_all_statuses": sum(c["parseable_observations_all_statuses"] for c in cases),
        "parseable_operations_all_statuses": sum(c["parseable_operations_all_statuses"] for c in cases),
        "parseable_other_actions_all_statuses": sum(c["parseable_other_actions_all_statuses"] for c in cases),
        "identical_duplicate_ops_diagnostic": sum(c["identical_duplicate_ops"] for c in cases),
        "total_generation_tokens": sum(number("generated_tokens")),
        "total_measured_inference_seconds": sum(secs),
        "median_inference_seconds": statistics.median(secs) if secs else None,
        "mean_inference_seconds": statistics.mean(secs) if secs else None,
        "max_reported_peak_gpu_gib": max(number("peak_gpu_gib"), default=None),
        "scope_caution": "Only valid final B0 operations/observations counted for automatic metrics; review retains parseable invalid claims. Duplicates may be genuine repeats. Missing/invalid outputs are not silently dropped.",
    }
    return report, cases, claim_rows


def claims_template(all_claims):
    result = []
    for model, claim in all_claims:
        row = {key: "" for key in CLAIM_FIELDS}
        row.update({
            "claim_id": f"{model}:{claim['case_id']}:{claim['record_type']}:{claim['record_index']}",
            "model": model, **claim, "visual_support": "unreviewed",
            "action_tier": "unreviewed", "hand_tier": "unreviewed",
            "manipulated_tier": "unreviewed", "affected_tier": "unreviewed",
        })
        result.append(row)
    return result


def write_csv(path, fields, rows):
    """Never silently overwrite a review sheet or a different evaluation version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    new_text = buffer.getvalue()
    if path.exists():
        if path.read_bytes() != new_text.encode("utf-8"):
            raise FileExistsError(
                f"Refusing to overwrite changed review/evaluation CSV {path}; "
                "use a new versioned --output-dir")
    else:
        path.write_text(new_text, encoding="utf-8")


def read_csv(path, required):
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not set(required) <= set(reader.fieldnames):
            raise ValueError(f"Missing required CSV headers in {path}")
        return list(reader)


def visual_metrics(claims, expected_claims, ids, event_file=None, case_file=None):
    """Reviewer-grounded statistics only; do not turn absence of judgments into negatives."""
    by_id = {}
    for c in claims:
        key = c["claim_id"]
        if key not in expected_claims or key in by_id:
            raise ValueError(f"Unknown or duplicate claim ID {key}")
        original = expected_claims[key]
        for field in ("model", "case_id", "record_type", "record_index", "claim_json", "source_model_status"):
            if c[field] != str(original[field]):
                raise ValueError(f"Modified identifying field {field} for {key}")
        if c["visual_support"] not in SUPPORT:
            raise ValueError(f"Unrecognized visual_support in {key}")
        for field in ("action_tier", "hand_tier", "manipulated_tier", "affected_tier"):
            if c[field] not in TIERS:
                raise ValueError(f"Unrecognized {field} in {key}")
        if c["source_rate_checked"] not in YES_NO:
            raise ValueError(f"Invalid source_rate_checked for {key}")
        by_id[key] = c

    events = {}
    complete = set()
    if event_file or case_file:
        if not (event_file and case_file):
            raise ValueError("Provide reviewed-events AND reviewed-cases together for coverage")
        for e in read_csv(event_file, EVENT_FIELDS):
            if e["case_id"] not in ids or not e["event_id"]:
                raise ValueError("Unknown case or empty event_id in reviewed events")
            key = (e["case_id"], e["event_id"])
            if key in events:
                raise ValueError(f"Duplicate reviewed event ID: {key}")
            if e["kind"] not in ("atomic", "other") or e["observable"] not in (
                    "visible", "uncertain", "unrecoverable"):
                raise ValueError(f"Invalid reviewed event type/observability: {key}")
            events[key] = e
        seen_cases = set()
        for c in read_csv(case_file, CASE_FIELDS):
            if c["case_id"] not in ids or c["case_id"] in seen_cases:
                raise ValueError("Duplicate or unknown case in case review")
            seen_cases.add(c["case_id"])
            if c["complete_video_review"] not in ("yes", "no"):
                raise ValueError("complete_video_review must be yes or no")
            if c["complete_video_review"] == "yes":
                complete.add(c["case_id"])
        for c in by_id.values():
            eid = c["matched_event_id"]
            if eid and (c["case_id"], eid) not in events:
                raise ValueError(f"Unknown independently reviewed event for {c['claim_id']}: {eid}")
        if not complete and any(e["observable"] == "visible" for e in events.values()):
            raise ValueError("Visible event reference supplied, but no case marked complete")

    summary = {}
    for model in ("4B", "8B"):
        relevant = [c for c in by_id.values() if c["model"] == model]
        status = collections.Counter(c["visual_support"] for c in relevant)
        graded = [c for c in relevant if c["visual_support"] == "supported"]
        by_record_type = {}
        for record_type in ("observation", "operation", "other_visible_action"):
            sub = [c for c in relevant if c["record_type"] == record_type]
            by_record_type[record_type] = dict(collections.Counter(
                c["visual_support"] for c in sub))
        semantic = {}
        for field in ("action_tier", "hand_tier", "manipulated_tier", "affected_tier"):
            semantic[field] = dict(collections.Counter(c[field] for c in graded))
        judgeable = status["supported"] + status["contradicted"]
        out = {
            "claims_with_review_rows": len(relevant),
            "claims_with_any_visual_decision": sum(status[s] for s in (
                "supported", "contradicted", "insufficient_evidence")),
            "visual_support_counts": dict(status),
            "visual_support_by_record_type": by_record_type,
            "supported_fraction_of_resolvable_reviewed_claims": (
                status["supported"] / judgeable if judgeable else None),
            "semantic_tiers_among_supported_claims": semantic,
            "caution": "Reviewer coverage can be nonrandom; no model-level hallucination rate without a comprehensive, unbiased visual review.",
        }
        if event_file and case_file:
            eligible = {key for key, e in events.items()
                        if e["observable"] == "visible" and key[0] in complete}
            matched = {(c["case_id"], c["matched_event_id"]) for c in relevant
                       if c["record_type"] in ("operation", "other_visible_action")
                       and c["visual_support"] == "supported" and c["matched_event_id"]
                       and (c["case_id"], c["matched_event_id"]) in eligible}
            out["visually_reviewed_complete_case_count"] = len(complete)
            out["visually_confirmed_events_in_complete_cases"] = len(eligible)
            out["supported_predicted_event_coverage_count"] = len(matched)
            out["supported_predicted_event_coverage_fraction"] = (
                len(matched) / len(eligible) if eligible else None)
            out["coverage_caution"] = (
                "One-to-one event IDs deduplicate claims. Coverage is not a semantic-correctness F1. "
                "Only cases marked complete and independently reviewed visible events count in denominator."
            )
        summary[model] = out
    return summary


def official_metrics(model_rows, refs, ids):
    # Strict FineBio diagnostic only; original source annotations, no automatic visual truth.
    from score import evaluate
    selected = [r for r in refs if r["case_id"] in ids]
    if len(selected) != len(ids) or len(set(r["case_id"] for r in selected)) != len(ids):
        raise ValueError("Private official reference must contain all ten selected cases")
    predictions = [model_rows[x] for x in ids if x in model_rows]
    if not predictions:
        return None
    report, review_queue = evaluate(predictions, selected)
    return {
        "official_annotation_agreement": {
            k: v for k, v in report.items() if k != "per_case"
        },
        "per_case": report["per_case"],
        "official_review_queue_count": len(review_queue),
        "interpretation": "Unadjudicated FineBio label agreement only. The existing scorer's coarse object_family mapping is NOT a reviewed semantic taxonomy. Atomic B0 has no event timestamps: temporal IoU is unmeasured.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--baseline-8b", type=Path, help="Archived frozen 8B Instruct B0 predictions_raw.jsonl; optional")
    ap.add_argument("--baseline-4b-a0", type=Path, help="Current frozen 4B A0 predictions_raw.jsonl; optional, for matched A0/B0 diagnostics")
    ap.add_argument("--selection", type=Path, default=ROOT.parent / "qwen3vl_4b_a0_20261127" / "config" / "selected_cases_v1.json")
    ap.add_argument("--reference", type=Path, help="PRIVATE official_reference_45.jsonl. CPU-only, never upload to GPU VM.")
    ap.add_argument("--reviewed-claims", type=Path, help="Completed, versioned claim_review_template.csv copy")
    ap.add_argument("--reviewed-events", type=Path, help="Independently reviewed visible event inventory CSV")
    ap.add_argument("--reviewed-cases", type=Path, help="CSV marking which videos were fully reviewed")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    ids = selection(args.selection)
    four = read_predictions(args.predictions, "4B", ids)
    baseline = read_predictions(args.baseline_8b, "8B", ids) if args.baseline_8b else {}
    four_a0 = (a0_eval.read_predictions(args.baseline_4b_a0, "4B", ids)
               if args.baseline_4b_a0 else {})
    if baseline or four_a0:
        hashes = {r.get("source_manifest_sha256") for r in (
            list(four.values()) + list(baseline.values()) + list(four_a0.values()))}
        if len(hashes) != 1:
            raise ValueError("Input manifest hashes differ between compared runs. Cannot claim paired input comparison.")

    models = {"4B": four}
    if args.baseline_8b:
        models["8B"] = baseline
    metrics = {}
    all_cases = []
    all_claims = []
    for model, rows in models.items():
        metrics[model], cases, claims = describe(rows, ids)
        all_cases.extend({"model": model, **c} for c in cases)
        all_claims.extend((model, c) for c in claims)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    template = claims_template(all_claims)
    template_map = {c["claim_id"]: c for c in template}
    write_csv(out / "claim_review_template.csv", CLAIM_FIELDS, template)
    write_csv(out / "case_review_template.csv", CASE_FIELDS, [
        {"case_id": cid, "complete_video_review": "no",
         "sampled_frames_reviewed": "no", "source_rate_reviewed": "no"}
        for cid in ids
    ])
    write_csv(out / "reviewed_events_template.csv", EVENT_FIELDS, [])
    write_csv(out / "per_case_operational.csv", ["model", "case_id", "status",
        "schema_valid", "operation_count", "other_visible_count", "observation_count",
        "observation_visible_count", "observation_uncertain_count",
        "observation_coverage_seconds", "observation_order_inversions",
        "identical_duplicate_ops", "parseable_observations_all_statuses",
        "parseable_operations_all_statuses", "parseable_other_actions_all_statuses",
        "generated_tokens", "input_tokens", "inference_seconds", "peak_gpu_gib"], all_cases)

    final = {
        "experiment": "Qwen3-VL-4B B0 diagnostic 2026-11-27",
        "selected_case_ids": ids,
        "frozen_prompt_sha256": PROMPT_SHA,
        "models": metrics,
        "paired": {
            "has_8b_baseline": bool(args.baseline_8b),
            "has_4b_a0_baseline": bool(args.baseline_4b_a0),
            "complete_4b_run": metrics["4B"]["complete_case_set"],
            "complete_8b_reference": metrics.get("8B", {}).get("complete_case_set", False),
            "paired_interpretation": (
                "Targeted, nonrandom diagnostic. 8B baseline only valid with identical input source manifest and frozen B0 prompt."
            ),
        },
        "semantic_review_status": "not_adjudicated",
        "atomic_temporal_iou": None,
        "atomic_temporal_iou_reason": "Frozen B0 atomic operations do not include event timestamps. Observation intervals cannot be assumed to be atomic event boundaries.",
        "review_notes": [
            "Original FineBio references are neither exhaustive nor always visibly recoverable.",
            "B0 observation intervals measure generated description structure, not externally verified atomic event localization.",
            "Annotation-empty cases are not verified no-action negatives.",
            "Visual factuality, parent/subtype correctness and omissions require independent reviewed evidence.",
            "Case selection enriches known 8B errors; do not infer population model superiority.",
            "Reviewer files are generated, not automatically filled. Do not equate blanks with correctness.",
        ],
    }

    if args.baseline_4b_a0:
        a0_metrics, a0_cases, _ = a0_eval.describe(four_a0, ids)
        b0_cases = {c["case_id"]: c for c in describe(four, ids)[1]}
        final["within_4b_a0_b0"] = {
            "a0": a0_metrics, "b0": metrics["4B"],
            "per_case": [
                {
                    "case_id": cid,
                    "a0_status": a["status"], "b0_status": b0_cases[cid]["status"],
                    "a0_valid_operations": a["operation_count"],
                    "b0_valid_operations": b0_cases[cid]["operation_count"],
                    "a0_inference_seconds": a["inference_seconds"],
                    "b0_inference_seconds": b0_cases[cid]["inference_seconds"],
                    "a0_generated_tokens": a["generated_tokens"],
                    "b0_generated_tokens": b0_cases[cid]["generated_tokens"],
                } for a in a0_cases for cid in [a["case_id"]]
            ],
            "interpretation": (
                "Same 4B backbone and selected source clips, different frozen A0/B0 prompts. "
                "Counts and seconds are descriptive, not proof of semantic improvement; "
                "B0 observations are extra text in a single generation."
            ),
        }
    if args.reference:
        refs = list(read_jsonl(args.reference))
        final["official"] = {m: official_metrics(rows, refs, ids) for m, rows in models.items()}
        if args.baseline_4b_a0:
            a0_official = official_metrics(four_a0, refs, ids)
            final["within_4b_a0_b0"]["a0_official_annotation_agreement"] = a0_official
            if (metrics["4B"]["complete_case_set"] and
                    final["within_4b_a0_b0"]["a0"]["complete_case_set"]):
                a = final["official"]["4B"]["official_annotation_agreement"]["official_strict_complete_positive"]
                b = a0_official["official_annotation_agreement"]["official_strict_complete_positive"]
                final["within_4b_a0_b0"]["official_hand_verb_f1_delta_b0_minus_a0"] = (
                    a["hand_verb"]["f1"] - b["hand_verb"]["f1"]
                    if a["hand_verb"]["f1"] is not None and b["hand_verb"]["f1"] is not None else None)
        if "8B" in final["official"] and all(metrics[m]["complete_case_set"] for m in ("4B", "8B")):
            a = final["official"]["4B"]["official_annotation_agreement"]["official_strict_complete_positive"]
            b = final["official"]["8B"]["official_annotation_agreement"]["official_strict_complete_positive"]
            final["paired"]["official_hand_verb_f1_delta_4b_minus_8b"] = (
                a["hand_verb"]["f1"] - b["hand_verb"]["f1"]
                if a["hand_verb"]["f1"] is not None and b["hand_verb"]["f1"] is not None else None)
        final["official_caveat"] = (
            "Strict annotation agreement uses the existing frozen scorer. This does not establish "
            "visual semantic correctness or provide hierarchical partial-credit weights."
        )

    if args.reviewed_claims:
        claim_csv = read_csv(args.reviewed_claims, CLAIM_FIELDS)
        final["reviewed"] = visual_metrics(
            claim_csv, template_map, ids, args.reviewed_events, args.reviewed_cases)
        final["semantic_review_status"] = "reviewed_subset_only"
    elif args.reviewed_events or args.reviewed_cases:
        ap.error("--reviewed-events/--reviewed-cases require --reviewed-claims")

    write_json(out / "summary.json", final)
    print(json.dumps({
        "output": str(out / "summary.json"),
        "models": metrics,
        "official_labels_scored": bool(args.reference),
        "visual_claims_scored": bool(args.reviewed_claims),
        "atomic_temporal_iou": None,
    }, indent=2))
    print("Review templates:", out / "claim_review_template.csv",
          out / "reviewed_events_template.csv", out / "case_review_template.csv")


if __name__ == "__main__":
    main()
