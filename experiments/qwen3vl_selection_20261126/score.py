#!/usr/bin/env python3
"""CPU-only FineBio selection scoring; never loads model weights or original videos."""
import argparse
import collections
import csv
import json
import math
import statistics
from pathlib import Path
from common import read_jsonl, atomic_json, normalize_prediction, f1, tiou, sha256_file, sha256_obj


def matched_atomic(truth, pred):
    """One-to-one matching on hand+verb; prefer object-compatible GT matches."""
    left, right, pairs = set(range(len(truth))), set(range(len(pred))), []
    candidates = []
    for i, a in enumerate(truth):
        for j, b in enumerate(pred):
            if a.get("hand") != b.get("hand") or a.get("verb") != b.get("verb"):
                continue
            role = sum(a.get(k) == b.get(k) for k in ("manipulated", "affected"))
            candidates.append((role, i, j))
    candidates.sort(key=lambda t: -t[0])
    for role, i, j in candidates:
        if i in left and j in right:
            pairs.append((i, j, role))
            left.remove(i)
            right.remove(j)
    return pairs, left, right


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def percentile(xs, pct):
    if not xs:
        return None
    vals = sorted(xs)
    idx = (len(vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    return vals[lo] * (hi - idx) + vals[hi] * (idx - lo) if hi != lo else vals[lo]


def evaluate_case(row, label, prediction, vocab):
    task = row["task"]
    answer = None
    if prediction and prediction.get("status") not in ("runtime_error", "truncated"):
        try:
            answer = normalize_prediction(prediction["raw_output"], task,
                                          row["end_s"] - row["start_s"], vocab)
        except (ValueError, TypeError, KeyError):
            pass
    record = {"case_id": row["case_id"], "task": task, "kind": label.get("kind", "unspecified"),
              "participant": row["participant"], "protocol": row["protocol"],
              "reference_source": label.get("reference_source", "unspecified"),
              "valid": answer is not None,
              "status": prediction.get("status", "missing") if prediction else "missing",
              "wall_seconds": prediction.get("wall_seconds") if prediction else None,
              "generated_tokens": prediction.get("generated_tokens") if prediction else None}
    gt = label["ground_truth"]
    if task == "atomic":
        truth = gt["operations"]
        predicted = answer["operations"] if answer is not None else []
        pairs, missed, extras = matched_atomic(truth, predicted)
        result = f1(len(pairs), len(extras), len(missed))
        record.update(result)
        record["no_action_window"] = not truth
        record["false_positive_negative_window"] = bool(extras) and not truth
        record["object_manipulated_correct"] = sum(truth[i]["manipulated"] == predicted[j]["manipulated"] for i,j,_ in pairs)
        record["object_affected_correct"] = sum(truth[i]["affected"] == predicted[j]["affected"] for i,j,_ in pairs)
        record["matches"] = len(pairs)
        record["gt_count"] = len(truth)
        record["pred_count"] = len(predicted) if answer is not None else None
        record["gt_verbs"] = [x["verb"] for x in truth]
        record["pred_verbs"] = [x["verb"] for x in predicted]
    elif task == "grounding":
        truth = gt["intervals"]
        predicted = answer["intervals"] if answer is not None and answer["status"] == "present" else []
        if truth and predicted:
            candidates = sorted(((tiou(a, b), a, b) for a in truth for b in predicted), key=lambda t: -t[0])
            best, actual, guess = candidates[0]
            record.update({"tiou": best, "start_abs_error": abs(actual["start"] - guess["start"]),
                           "end_abs_error": abs(actual["end"] - guess["end"]),
                           "duration_abs_error": abs((actual["end"]-actual["start"])-(guess["end"]-guess["start"]))})
        else:
            record.update({"tiou": 0.0 if truth else None, "start_abs_error": None,
                           "end_abs_error": None, "duration_abs_error": None})
        record["target_present"] = bool(truth)
        record["predicted_present"] = bool(predicted) if answer is not None else None
        record["grounding_status"] = answer["status"] if answer is not None else None
        record["gt_count"] = len(truth)
        record["pred_count"] = len(predicted) if answer is not None else None
    elif task == "procedure":
        truth = gt["steps"]
        pred_steps = answer["steps"] if answer is not None else []
        gt_counts, pr_counts = collections.Counter(truth), collections.Counter(pred_steps)
        tp = sum((gt_counts & pr_counts).values())
        record.update(f1(tp, len(pred_steps) - tp, len(truth) - tp))
        record["sequence_exact"] = answer is not None and truth == pred_steps
        record["edit_distance"] = edit_distance(truth, pred_steps) if answer is not None else None
        record["gt_count"] = len(truth)
        record["pred_count"] = len(pred_steps) if answer is not None else None
    return record


def summarize(rows, raw):
    out = {"count": len(rows), "complete_valid": sum(r["valid"] for r in rows),
           "invalid_or_missing": sum(not r["valid"] for r in rows),
           "by_status": dict(collections.Counter(r["status"] for r in rows))}
    rt = [r["wall_seconds"] for r in rows if isinstance(r.get("wall_seconds"), (int, float))]
    tokens = [r["generated_tokens"] for r in rows if isinstance(r.get("generated_tokens"), (int, float))]
    out.update({"total_wall_seconds": sum(rt), "median_wall_seconds": statistics.median(rt) if rt else None,
                "p90_wall_seconds": percentile(rt, .9), "total_generated_tokens": sum(tokens),
                "median_generated_tokens": statistics.median(tokens) if tokens else None,
                "peak_gpu_gib": max((x.get("peak_gpu_gib") or 0 for x in raw), default=None)})
    atomic = [r for r in rows if r["task"] == "atomic"]
    if atomic:
        counts = f1(sum(r["tp"] for r in atomic), sum(r["fp"] for r in atomic), sum(r["fn"] for r in atomic))
        matched = sum(r["matches"] for r in atomic)
        out["atomic"] = {"micro_hand_verb": counts,
            "false_positive_negative_windows": sum(r["false_positive_negative_window"] for r in atomic),
            "negative_window_count": sum(r["no_action_window"] for r in atomic),
            "manipulated_accuracy_on_matched": sum(r["object_manipulated_correct"] for r in atomic) / matched if matched else None,
            "affected_accuracy_on_matched": sum(r["object_affected_correct"] for r in atomic) / matched if matched else None,
            "gpu_wall_seconds_per_correct_event": sum(r["wall_seconds"] or 0 for r in atomic) / matched if matched else None}
        # Sum event counts WITHIN the same clip. Pooling verbs globally can
        # falsely credit a label predicted in a different video window.
        verb_counts = collections.defaultdict(lambda: [0, 0, 0])
        for row in atomic:
            g = collections.Counter(row["gt_verbs"])
            p = collections.Counter(row["pred_verbs"])
            for v in g.keys() | p.keys():
                tp = min(g[v], p[v])
                verb_counts[v][0] += tp
                verb_counts[v][1] += max(0, p[v] - g[v])
                verb_counts[v][2] += max(0, g[v] - p[v])
        out["atomic"]["verb_multiset_f1"] = {v: f1(*c) for v, c in sorted(verb_counts.items())}
        out["atomic"]["verb_macro_f1"] = (statistics.mean(x["f1"] for x in out["atomic"]["verb_multiset_f1"].values())
                                             if verb_counts else None)
    temporal = [r for r in rows if r["task"] == "grounding"]
    if temporal:
        pos = [r for r in temporal if r["target_present"]]
        neg = [r for r in temporal if not r["target_present"]]
        out["grounding"] = {"positives": len(pos), "negatives": len(neg),
            "mean_positive_tiou": statistics.mean(r["tiou"] for r in pos) if pos else None,
            "positive_at_tiou": {str(th): sum(r["tiou"] >= th for r in pos)/len(pos) if pos else None
                                for th in (.3, .5, .7)},
            "absent_target_false_positive_count": sum(r["predicted_present"] is True for r in neg),
            "uncertain_count": sum(r["grounding_status"] == "uncertain" for r in temporal),
            "median_start_abs_error": statistics.median([r["start_abs_error"] for r in pos if r["start_abs_error"] is not None])
                    if any(r["start_abs_error"] is not None for r in pos) else None,
            "median_end_abs_error": statistics.median([r["end_abs_error"] for r in pos if r["end_abs_error"] is not None])
                    if any(r["end_abs_error"] is not None for r in pos) else None}
    steps = [r for r in rows if r["task"] == "procedure"]
    if steps:
        out["procedure"] = {"micro_step": f1(sum(r["tp"] for r in steps),sum(r["fp"] for r in steps),sum(r["fn"] for r in steps)),
                            "exact_sequence_count": sum(r["sequence_exact"] for r in steps),
                            "mean_edit_distance": statistics.mean([r["edit_distance"] for r in steps if r["edit_distance"] is not None])
                                if any(r["edit_distance"] is not None for r in steps) else None}
    return out


def write_csv(path, rows):
    if not rows:
        return
    cols = sorted(set().union(*(r.keys() for r in rows)))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k,v in row.items()} for row in rows)


def score(package, runs, out, labels_path=None, condition="A"):
    if condition not in ("A", "B"):
        raise ValueError("Condition must be A or B")
    package, out = Path(package), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_jsonl(package / "eval_manifest.jsonl")
    label_file = Path(labels_path) if labels_path else package / "eval_labels.jsonl"
    label_rows = read_jsonl(label_file)
    labels = {x["case_id"]: x for x in label_rows}
    if len(label_rows) != len(manifest) or set(labels) != {x["case_id"] for x in manifest}:
        raise ValueError("Reference labels must exactly cover the frozen evaluation manifest")
    vocab = json.loads((package / "vocabulary.json").read_text())
    result = {}
    manifest_hash = sha256_file(package / "eval_manifest.jsonl")
    valid_ids = {x["case_id"] for x in manifest}
    # Condition B is optional. It must compare exactly the SAME eight cases
    # across models, while the reference labels still cover the 25-case source.
    b_ids = None
    if condition == "B":
        for name, path in runs.items():
            ids = {r["case_id"] for r in read_jsonl(path)}
            if len(ids) != 8 or not ids.issubset(valid_ids):
                raise ValueError(f"Condition B {name} must contain exactly 8 valid case IDs")
            if b_ids is None:
                b_ids = ids
            elif ids != b_ids:
                raise ValueError("Condition B models must use the identical eight cases")
        composition = collections.Counter(r["task"] for r in manifest if r["case_id"] in b_ids)
        if composition != {"atomic": 4, "grounding": 2, "procedure": 2}:
            raise ValueError(f"Condition B expected 4/2/2 atomic/grounding/procedure, got {composition}")
    selected = [r for r in manifest if condition == "A" or r["case_id"] in b_ids]
    for name, path in runs.items():
        path = Path(path)
        run_cfg = path.parent / "run_config.json"
        if not run_cfg.is_file():
            raise ValueError(f"Missing run_config.json beside predictions: {path}")
        cfg = json.loads(run_cfg.read_text())
        expected_model = {"instruct": "Qwen/Qwen3-VL-8B-Instruct", "thinking": "Qwen/Qwen3-VL-8B-Thinking"}[name]
        if (cfg.get("variant") != name or cfg.get("model") != expected_model or
                cfg.get("run_condition") != condition or cfg.get("manifest_sha256") != manifest_hash):
            raise ValueError(f"Mismatched model, condition or manifest in {run_cfg}")
        raw = read_jsonl(path)
        if any(x["case_id"] not in valid_ids or x.get("model") != expected_model or
               x.get("revision") != cfg["revision"] for x in raw):
            raise ValueError(f"Unexpected case/model/revision in {path}")
        # Verify identical prompt contract rather than silently comparing a
        # stale version of one model's run against a different task prompt.
        from infer import prompt as inference_prompt
        expected_prompts = {row["case_id"]: sha256_obj(inference_prompt(row, vocab))
                            for row in manifest}
        if any(x.get("prompt_sha256") != expected_prompts[x["case_id"]] for x in raw):
            raise ValueError(f"Mismatched prompt version in {path}")
        by_id = {x["case_id"]: x for x in raw}  # last attempt wins; retain all attempts as audit trail
        if len(by_id) < len(raw):
            print(f"NOTE: {len(raw)-len(by_id)} retries in {name}; scoring last attempt per case")
        rows = [evaluate_case(r, labels[r["case_id"]], by_id.get(r["case_id"]), vocab) for r in selected]
        result[name] = summarize(rows, list(by_id.values()))
        result[name]["condition"] = condition
        result[name]["case_ids"] = [r["case_id"] for r in selected]
        missing = len(selected) - len(by_id)
        runtime_failures = sum(r["status"] == "runtime_error" for r in rows)
        truncations = sum(r["status"] == "truncated" for r in rows)
        invalid_answers = sum(r["status"] == "invalid_output" for r in rows)
        result[name]["coverage"] = {"recorded_case_rows": len(by_id),
                                    "expected_cases": len(selected),
                                    "complete": missing == 0,
                                    "runtime_errors": runtime_failures,
                                    "truncated_outputs": truncations,
                                    "invalid_model_answers": invalid_answers}
        if missing or runtime_failures or truncations:
            print(f"WARNING: {name} has {missing} missing cases, {runtime_failures} runtime errors, "
                  f"{truncations} truncations. Investigate or retry before selecting a winner.")
        if invalid_answers:
            print(f"NOTE: {name} produced {invalid_answers} invalid final answers. "
                  "These are measured model-output failures, not missing inference cases.")
        load_metrics = path.parent / "model_load_metrics.json"
        result[name]["model_load_metrics"] = json.loads(load_metrics.read_text()) if load_metrics.exists() else None
        result[name]["run_config"] = cfg
        result[name]["reference_file"] = str(label_file)
        result[name]["reference_sources"] = dict(collections.Counter(
            r.get("reference_source", "unspecified") for r in label_rows))
        result[name]["retry_attempts"] = len(raw) - len(by_id)
        write_csv(out / f"per_case_{name}.csv", rows)
    atomic_json(out / "scorecard.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True)
    ap.add_argument("--instruct", required=True, help=".../A/instruct/predictions_raw.jsonl")
    ap.add_argument("--thinking", required=True, help=".../A/thinking/predictions_raw.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--condition", choices=["A", "B"], default="A", help="B only when explicitly triggered")
    ap.add_argument("--labels", help="Optional expert-reviewed replacement labels for these SAME case IDs. "
                    "Save a separate scorecard; never overwrite original FineBio reference labels.")
    a = ap.parse_args()
    score(a.package, {"instruct": a.instruct, "thinking": a.thinking}, a.output, a.labels, a.condition)