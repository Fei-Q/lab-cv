#!/usr/bin/env python3
"""CPU-only checks for task clips selected from five FineBio validation videos."""
import argparse
import json
from pathlib import Path
from common import read_jsonl, sha256_file, TASKS



def validate(root, require_frames=True, require_labels=True):
    root = Path(root)
    manifest = read_jsonl(root / "eval_manifest.jsonl")
    labels = read_jsonl(root / "eval_labels.jsonl") if require_labels else []
    vocab = json.loads((root / "vocabulary.json").read_text())
    policy = json.loads((root / "selection_policy.json").read_text())
    ids = [x["case_id"] for x in manifest]
    expected_videos = int(policy["recordings"])
    per_video = policy["per_video"]
    videos = {x["video_id"] for x in manifest}
    participants = {x["participant"] for x in manifest}
    expected_count = expected_videos * sum(per_video.values())
    if len(ids) != expected_count or len(set(ids)) != len(ids):
        raise ValueError(f"Expected {expected_count} unique cases from selection policy")
    if len(videos) != expected_videos or len(participants) != expected_videos:
        raise ValueError(f"Expected {expected_videos} videos from distinct participants")
    if any(x.get("kind") is not None or x.get("gt") is not None or x.get("ground_truth") is not None for x in manifest):
        raise ValueError("Answer-linked strata or ground truth leaked into inference manifest")
    if require_labels and (len(labels) != len(ids) or {x["case_id"] for x in labels} != set(ids)):
        raise ValueError("Labels do not match case IDs")
    if not all(x["task"] in TASKS for x in manifest):
        raise ValueError("Unknown task")
    for vid in videos:
        rows = [x for x in manifest if x["video_id"] == vid]
        if any(sum(x["task"] == task for x in rows) != n for task, n in per_video.items()):
            raise ValueError(f"Unexpected task count in {vid}")
    if not vocab.get("verbs") or not vocab.get("objects") or not vocab.get("steps"):
        raise ValueError("Empty training-derived vocabulary")
    for item in manifest:
        if not (item["end_s"] > item["start_s"] >= 0 and item["fps"] > 0):
            raise ValueError(f"Invalid time in {item['case_id']}")
        if item["video_id"].split("_")[0] != item["participant"]:
            raise ValueError("Participant ID inconsistent")
        frames = item.get("frames", [])
        if require_frames and not frames:
            raise ValueError(f"Missing frames for {item['case_id']}; run prepare.py --resume --extract")
        for f in frames:
            path = root / f["file"]
            if not path.is_file() or sha256_file(path) != f["sha256"]:
                raise ValueError(f"Missing/corrupt frame: {path}")
            if not (item["start_s"] - .02 <= f["time_s"] <= item["end_s"] + .02):
                raise ValueError(f"Frame timestamp out of bounds {item['case_id']}")
    for item in labels:
        if item["task"] not in TASKS or item.get("reference_source") not in (
                "finebio_official_unreviewed", "finebio_manual_adjudicated", "supplemental_verified"):
            raise ValueError("Unknown annotation provenance or task")
        if item["task"] == "grounding":
            gt = item["ground_truth"]
            if gt["target_present"] is not bool(gt["intervals"]):
                raise ValueError("Inconsistent grounding labels")
    return {"examples": len(manifest), "frames": sum(len(x.get("frames", [])) for x in manifest),
            "participants": sorted({x["participant"] for x in manifest}),
            "protocols": sorted({x["protocol"] for x in manifest}),
            "source_videos": sorted(videos), "selection_policy": policy}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True)
    p.add_argument("--allow-missing-frames", action="store_true")
    p.add_argument("--inference-only", action="store_true", help="Check an export without ground truth")
    a = p.parse_args()
    print(json.dumps(validate(a.package, not a.allow_missing_frames, not a.inference_only), indent=2))