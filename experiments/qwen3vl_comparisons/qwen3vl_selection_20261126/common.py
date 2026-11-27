"""Standalone, stdlib-only FineBio and evaluation contracts for Qwen3-VL selection.

No imports from legacy lab-cv scripts. Inference never imports or reads labels.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import re
from pathlib import Path

SPLITS = {"train": 161, "valid": 30, "test": 35}
TASKS = {"atomic", "grounding", "procedure"}
VERBS = {"close", "detach", "eject", "insert", "open", "press", "put", "release", "shake", "take"}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_annotations(path):
    """Return the step and atomic records from one FineBio annotation CSV/TXT.

    FineBio rows contain both step annotations ('task') and atomic annotations ('verb').
    """
    steps, ops = [], []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"start_sec", "end_sec", "task", "hand_side", "verb", "manipulated_object", "affected_object"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Unexpected FineBio header in {path}: {reader.fieldnames}")
        for row in reader:
            a, b = float(row["start_sec"]), float(row["end_sec"])
            if not math.isfinite(a) or not math.isfinite(b) or a < 0 or b <= a:
                raise ValueError(f"Invalid annotation interval in {path}: {a}, {b}")
            if row["task"].strip():
                steps.append({"start": a, "end": b, "label": row["task"].strip()})
            if row["verb"].strip():
                hand = row["hand_side"].strip().lower() or None
                if hand not in ("left", "right", None):
                    raise ValueError(f"Unexpected hand {hand} in {path}")
                ops.append({"start": a, "end": b, "hand": hand,
                            "verb": row["verb"].strip().lower(),
                            "manipulated": row["manipulated_object"].strip() or None,
                            "affected": row["affected_object"].strip() or None})
    return {"steps": sorted(steps, key=lambda e: e["start"]),
            "operations": sorted(ops, key=lambda e: e["start"])}


def clip_events(events, start, end, min_overlap=0.04):
    """Clipped ground-truth spans; mark whether the original event crosses a boundary."""
    out = []
    for e in events:
        a, b = max(start, e["start"]), min(end, e["end"])
        if b - a < min_overlap:
            continue
        out.append({**{k: v for k, v in e.items() if k not in ("start", "end")},
                    "start": round(a - start, 5), "end": round(b - start, 5),
                    "partial": e["start"] < start or e["end"] > end})
    return out


def extract_final_json(raw):
    """Parse final JSON, excluding any Qwen Thinking <think> section.

    Never treat a missing/invalid answer as an empty prediction.
    """
    if not isinstance(raw, str):
        raise ValueError("Nontext output")
    # Reject unfinished reasoning rather than mistaking a JSON example in
    # the model's scratchpad for its final answer.
    if "<think>" in raw and "</think>" not in raw:
        raise ValueError("Incomplete <think> block; no final answer")
    final = raw.rsplit("</think>", 1)[-1] if "</think>" in raw else raw
    final = re.sub(r"^\s*```(?:json)?\s*", "", final, flags=re.I)
    final = re.sub(r"\s*```\s*$", "", final)
    try:
        obj = json.loads(final.strip())
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for pos, ch in enumerate(final):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(final[pos:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid final JSON object")


def normalize_prediction(raw, task, duration, vocab):
    """Strict task schema. Invalid content fails visibly and is not scored as abstention."""
    data = extract_final_json(raw)
    if task == "atomic":
        rows = data.get("operations")
        if not isinstance(rows, list):
            raise ValueError("'operations' must be an array")
        out = []
        for item in rows:
            if not isinstance(item, dict):
                raise ValueError("Non-object atomic prediction")
            v, hand = item.get("verb"), item.get("hand")
            if v not in vocab["verbs"] or hand not in ("left", "right", None):
                raise ValueError(f"Out-of-vocabulary hand/verb: {hand}, {v}")
            manip, affect = item.get("manipulated"), item.get("affected")
            if manip not in (None, *vocab["objects"]) or affect not in (None, *vocab["objects"]):
                raise ValueError("Out-of-vocabulary object")
            out.append({"verb": v, "hand": hand, "manipulated": manip, "affected": affect})
        return {"operations": out}
    if task == "grounding":
        status = data.get("status")
        if status not in ("present", "absent", "uncertain"):
            raise ValueError("Grounding status must be present/absent/uncertain")
        intervals = data.get("intervals", [])
        if not isinstance(intervals, list) or (status != "present" and intervals):
            raise ValueError("Incorrect grounding intervals")
        if status == "present" and not intervals:
            raise ValueError("Present grounding without interval")
        out = []
        for it in intervals:
            if not isinstance(it, dict):
                raise ValueError("Non-object interval")
            a, b = float(it["start"]), float(it["end"])
            if not all(map(math.isfinite, (a, b))) or not (0 <= a < b <= duration + 0.02):
                raise ValueError("Invalid grounding interval")
            out.append({"start": a, "end": min(b, duration)})
        return {"status": status, "intervals": out}
    if task == "procedure":
        steps = data.get("steps")
        if not isinstance(steps, list) or any(not isinstance(s, str) or s not in vocab["steps"] for s in steps):
            raise ValueError("Invalid procedural step array")
        return {"steps": steps}
    raise ValueError(f"Unknown task {task}")


def tiou(x, y):
    inter = max(0., min(x["end"], y["end"]) - max(x["start"], y["start"]))
    union = max(x["end"], y["end"]) - min(x["start"], y["start"])
    return inter / union if union > 0 else 0.


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else (1. if fn == 0 else 0.)
    r = tp / (tp + fn) if tp + fn else 1.
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2*p*r/(p+r) if p+r else 0.}