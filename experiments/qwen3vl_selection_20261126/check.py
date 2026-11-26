#!/usr/bin/env python3
"""CPU-only checks for the frozen 28-case inference package."""
import argparse
import collections
import json
from pathlib import Path
from common import read_jsonl, sha256_file, TASKS

EXPECTED = {"clear": 6, "hard": 6, "negative": 6,
            "temporal_positive": 4, "temporal_negative": 2, "procedure": 4}


def validate(root, require_frames=True, require_labels=True):
    root = Path(root)
    manifest = read_jsonl(root / "eval_manifest.jsonl")
    labels = read_jsonl(root / "eval_labels.jsonl") if require_labels else []
    vocab = json.loads((root / "vocabulary.json").read_text())
    ids = [x["case_id"] for x in manifest]
    if len(ids) != 28 or len(set(ids)) != 28:
        raise ValueError("Expected 28 unique cases")
    if collections.Counter(x["kind"] for x in manifest) != EXPECTED:
        raise ValueError("Unexpected stratum counts")
    if require_labels and {x["case_id"] for x in labels} != set(ids):
        raise ValueError("Labels do not match case IDs")
    if not all(x["task"] in TASKS for x in manifest):
        raise ValueError("Unknown task")
    if any(x.get("gt") or x.get("ground_truth") for x in manifest):
        raise ValueError("Ground-truth labels leaked into inference manifest")
    if len({x["participant"] for x in manifest}) < 3:
        raise ValueError("Fewer than three validation participants")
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
        if item["task"] == "grounding":
            gt = item["ground_truth"]
            if gt["target_present"] is not bool(gt["intervals"]):
                raise ValueError("Inconsistent grounding labels")
    return {"examples": len(manifest), "frames": sum(len(x.get("frames", [])) for x in manifest),
            "participants": sorted({x["participant"] for x in manifest}),
            "protocols": sorted({x["protocol"] for x in manifest}),
            "source_videos": sorted({x["video_id"] for x in manifest})}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True)
    p.add_argument("--allow-missing-frames", action="store_true")
    p.add_argument("--inference-only", action="store_true", help="Check an export without ground truth")
    a = p.parse_args()
    print(json.dumps(validate(a.package, not a.allow_missing_frames, not a.inference_only), indent=2))