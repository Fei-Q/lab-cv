#!/usr/bin/env python3
"""Select five distinct validation researchers and extract task-specific Qwen3-VL clips.

Standalone CPU-only preparation from original FineBio files, with no dependency on
old benchmark helpers. Uses validation videos and train-only label vocabulary;
never opens test videos. The selected cases are a *development screen*, not a
comprehensive definition of SteMy correctness.
"""
import argparse
import collections
import json
import random
import shutil
import subprocess
from pathlib import Path
from common import (load_annotations, clip_events, atomic_json, write_jsonl,
                    read_jsonl, sha256_file, sha256_obj)

SEED = 20261126
DEFAULT_RECORDINGS = 5
DEFAULT_PER_VIDEO = {"atomic": 3, "grounding": 1, "procedure": 1}
CONFIG = {"clear": (3., 8., 448), "hard": (3., 8., 448),
          "negative": (2., 8., 448), "temporal_positive": (8., 4., 448),
          "temporal_negative": (8., 4., 448), "procedure": (24., 2., 448)}


def probe_duration(video):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nokey=1:noprint_wrappers=1", str(video)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    value = float(result.stdout.strip())
    if not 0 < value < 36000:
        raise ValueError(f"Bad duration for {video}: {value}")
    return value


def find_source_records(root):
    videos = root / "videos_fpv" / "videos_fpv_valid"
    ann = root / "annotations" / "action_annotations"
    if not videos.is_dir() or not ann.is_dir():
        raise FileNotFoundError("Expected FineBio videos_fpv/videos_fpv_valid/ and annotations/action_annotations/")
    movie_files = sorted(videos.glob("*.mp4"))
    if len(movie_files) != 30:
        raise RuntimeError(f"Expected 30 validation MP4s, found {len(movie_files)}")
    data = []
    for movie in movie_files:
        txt = ann / (movie.stem + ".txt")
        if not txt.exists():
            raise FileNotFoundError(f"Missing annotation {txt}")
        vid = movie.stem
        if len(vid.split("_")) != 3 or not vid.startswith("P"):
            raise ValueError(f"Invalid FineBio ID {vid}")
        parts = vid.split("_")
        data.append({"video": movie, "video_id": vid, "participant": parts[0],
                     "protocol": parts[1], "duration": probe_duration(movie),
                     **load_annotations(txt)})
    return data


def train_vocab(root):
    ann = root / "annotations" / "action_annotations"
    vids = root / "videos_fpv" / "videos_fpv_train"
    names = sorted(p.stem for p in vids.glob("*.mp4"))
    if len(names) != 161:
        raise RuntimeError(f"Expected 161 training videos, found {len(names)}")
    v, s, o = set(), set(), set()
    for name in names:
        d = load_annotations(ann / f"{name}.txt")
        v.update(x["verb"] for x in d["operations"])
        s.update(x["label"] for x in d["steps"])
        for x in d["operations"]:
            o.update(value for value in (x["manipulated"], x["affected"]) if value)
    return {"verbs": sorted(v), "steps": sorted(s), "objects": sorted(o)}


def overlaps(a, b):
    return max(a["start"], b["start"]) < min(a["end"], b["end"])


def build_candidates(sources):
    pools = collections.defaultdict(list)
    for rec in sources:
        n = rec["duration"]
        for kind in ("clear", "hard", "negative", "procedure", "temporal_negative"):
            width, fps, height = CONFIG[kind]
            stride = 0.5 if kind in ("clear", "hard", "negative") else (3. if kind == "procedure" else 6.)
            if n < width:
                continue
            starts = [round(i * stride, 3) for i in range(int((n - width) / stride) + 1)]
            for start in starts:
                end = start + width
                op = clip_events(rec["operations"], start, end)
                step = clip_events(rec["steps"], start, end)
                partial = any(e["partial"] for e in op)
                if kind in ("clear", "hard", "negative"):
                    if kind == "negative":
                        good = not op
                    elif kind == "clear":
                        good = (not partial and 1 <= len(op) <= 3 and
                                any(e["end"] - e["start"] >= .55 for e in op) and
                                all(e["end"] - e["start"] >= .25 for e in op))
                    else:
                        short = any(e["end"] - e["start"] < .35 for e in op)
                        simult = any(a["hand"] != b["hand"] and overlaps(a, b)
                                     for i, a in enumerate(op) for b in op[i + 1:])
                        good = not partial and 2 <= len(op) <= 12 and (short or simult)
                    if not good:
                        continue
                    gt = {"operations": op}
                    query = None
                elif kind == "procedure":
                    ordered = [s["label"] for s in step]
                    collapse = [e for i, e in enumerate(ordered) if i == 0 or e != ordered[i-1]]
                    if len(collapse) < 2 or len(set(collapse)) < 2 or len(collapse) > 6:
                        continue
                    gt = {"steps": collapse}
                    query = None
                else:  # query-conditioned temporal negatives
                    # A target must have been used elsewhere in this recording but be
                    # absent in this window. This avoids contrived, unrelated queries.
                    all_outside = [e for e in rec["operations"] if e["end"] <= start - 1 or e["start"] >= end + 1]
                    if not all_outside:
                        continue
                    target = all_outside[(int(start * 2) + len(all_outside)) % len(all_outside)]
                    query = {"verb": target["verb"], "hand": target["hand"],
                             "manipulated": target["manipulated"]}
                    if any(all(e.get(k) == query[k] for k in query) for e in op):
                        continue
                    gt = {"target_present": False, "intervals": []}
                pools[kind].append({"kind": kind, "task": "atomic" if kind in ("clear", "hard", "negative") else
                                    "procedure" if kind == "procedure" else "grounding",
                                    "video_id": rec["video_id"], "participant": rec["participant"],
                                    "protocol": rec["protocol"], "start_s": start, "end_s": end,
                                    "fps": fps, "height": height, "query": query, "gt": gt})

        # Positive temporal localization: exactly one fully contained matching target
        # (same hand + verb + manipulated object) in the 8 s window.
        width, fps, height = CONFIG["temporal_positive"]
        for e in rec["operations"]:
            if e["end"] - e["start"] < .3 or e["end"] - e["start"] > 2.5:
                continue
            start = max(0., min(rec["duration"] - width, (e["start"] + e["end"]) / 2 - width / 2))
            end = start + width
            if start < 0 or e["start"] < start + .2 or e["end"] > end - .2:
                continue
            query = {"verb": e["verb"], "hand": e["hand"], "manipulated": e["manipulated"]}
            other = [o for o in rec["operations"] if all(o[k] == query[k] for k in query)
                     and min(end, o["end"]) - max(start, o["start"]) >= .04]
            if len(other) != 1:
                continue
            pools["temporal_positive"].append({"kind": "temporal_positive", "task": "grounding",
                "video_id": rec["video_id"], "participant": rec["participant"], "protocol": rec["protocol"],
                "start_s": round(start, 4), "end_s": round(end, 4), "fps": fps, "height": height,
                "query": query, "gt": {"target_present": True, "intervals": [
                    {"start": round(e["start"] - start, 5), "end": round(e["end"] - start, 5)}]}})
    return pools


def choose_recordings(sources, pools, seed=SEED, n=DEFAULT_RECORDINGS):
    """Seeded sampling of one validation recording per participant.

    Prefer different *protocols* after ensuring the candidate tasks are available.
    Each choice is metadata-driven, not based on either model's predictions.
    """
    if n < 1:
        raise ValueError("--recordings must be positive")
    available = collections.defaultdict(set)
    for kind, rows in pools.items():
        for x in rows:
            available[x["video_id"]].add(kind)
    required = {"procedure", "temporal_positive"}
    candidates = [r for r in sources
                  if required.issubset(available[r["video_id"]]) and
                  any(k in available[r["video_id"]] for k in ("clear", "hard", "negative"))]
    distinct = {r["participant"] for r in candidates}
    if len(distinct) < n:
        raise RuntimeError(f"Need {n} participants with usable validation footage, found {len(distinct)}")
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = []
    while len(chosen) < n:
        taken = {r["participant"] for r in chosen}
        protocols = {r["protocol"] for r in chosen}
        remaining = [r for r in candidates if r["participant"] not in taken]
        if not remaining:
            raise RuntimeError("Insufficient different validation participants")
        # Diverse procedures first; tie-break on availability of difficult/negative
        # examples, with RNG-shuffled ordering as the final reproducible tie-break.
        remaining.sort(key=lambda r: (
            r["protocol"] not in protocols,
            "hard" in available[r["video_id"]],
            "negative" in available[r["video_id"]]), reverse=True)
        chosen.append(remaining[0])
    return chosen


def select(pools, recordings, seed=SEED, per_video=None):
    """Choose short/long task windows *within* the five selected videos.

    Default: 3 atomic + 1 query-grounding + 1 step-sequence per recording,
    not fixed positive/negative quotas. A case is only selected if its
    underlying annotations support the specified diagnostic task.
    """
    per_video = dict(per_video or DEFAULT_PER_VIDEO)
    if set(per_video) != {"atomic", "grounding", "procedure"} or any(v < 0 for v in per_video.values()):
        raise ValueError(f"Invalid per-video task counts: {per_video}")
    rng = random.Random(seed)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for kind, cases in pools.items():
        for c in cases:
            groups[c["video_id"]][kind].append(c)
    chosen = []
    for vi, rec in enumerate(recordings):
        vid = rec["video_id"]
        pool = {k: list(rows) for k, rows in groups[vid].items()}
        for rows in pool.values():
            rng.shuffle(rows)
        already = []

        def draw(kinds):
            for kind in kinds:
                for x in pool.get(kind, []):
                    if any(x["start_s"] < y["end_s"] + 0.5 and
                           y["start_s"] < x["end_s"] + 0.5 for y in already):
                        continue
                    already.append(x)
                    chosen.append(dict(x))
                    return
            raise RuntimeError(f"No suitable non-overlapping {kinds} window in {vid}. "
                               "Choose different recordings or lower --*-per-video counts.")

        # Allocate long windows first, then short windows around them.
        for _ in range(per_video["procedure"]):
            draw(["procedure"])
        for j in range(per_video["grounding"]):
            preferred = "temporal_positive" if (vi + j) % 2 == 0 else "temporal_negative"
            fallback = "temporal_negative" if preferred == "temporal_positive" else "temporal_positive"
            draw([preferred, fallback])
        # Encourage three distinct atomic scenarios without requiring fixed
        # proportions. If a kind cannot be sampled safely, use another kind.
        atomic_order = ["hard", "clear", "negative"]
        for j in range(per_video["atomic"]):
            preference = atomic_order[j % len(atomic_order)]
            draw([preference] + [kind for kind in atomic_order if kind != preference])
    task_i = collections.Counter()
    for case in chosen:
        prefix = {"atomic": "A", "grounding": "B", "procedure": "C"}[case["task"]]
        task_i[prefix] += 1
        case["case_id"] = f"{prefix}_{task_i[prefix]:03d}"
    return sorted(chosen, key=lambda c: c["case_id"])


def extract_frames(video, case, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("frame_*.jpg"):
        old.unlink()
    span = case["end_s"] - case["start_s"]
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
           "-ss", f"{case['start_s']:.5f}", "-i", str(video), "-t", f"{span:.5f}",
           "-an", "-vf", f"fps={case['fps']:g}:start_time=0,scale=-2:{case['height']}",
           "-q:v", "4", str(dst / "frame_%04d.jpg")]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    paths = sorted(dst.glob("frame_*.jpg"))
    if not paths:
        raise RuntimeError(f"ffmpeg extracted no frames for {case['case_id']}")
    result = []
    for i, f in enumerate(paths):
        result.append({"file": str(f.relative_to(dst.parent.parent)),
                       "time_s": round(case["start_s"] + i / case["fps"], 5),
                       "sha256": sha256_file(f)})
    return result


def prepare(root, out, extract=False, resume=False, seed=SEED,
            exclude_video="P05_01_01", recordings=DEFAULT_RECORDINGS, per_video=None):
    root, out = Path(root), Path(out)
    per_video = dict(per_video or DEFAULT_PER_VIDEO)
    public_path = out / "eval_manifest.jsonl"
    gt_path = out / "eval_labels.jsonl"
    if public_path.exists() != gt_path.exists():
        raise RuntimeError("Manifest and labels must both exist or neither exist")
    if public_path.exists():
        if not resume:
            raise RuntimeError("Selection already exists. Use --resume to extract the existing cases, "
                               "or a fresh --output for a changed selection policy.")
        manifest, labels = read_jsonl(public_path), read_jsonl(gt_path)
        policy = json.loads((out / "selection_policy.json").read_text())
        if policy["seed"] != seed or policy["recordings"] != recordings or policy["per_video"] != per_video or policy["excluded_video"] != exclude_video:
            raise RuntimeError("--resume settings differ from frozen selection_policy.json")
    else:
        src = [r for r in find_source_records(root) if r["video_id"] != exclude_video]
        vocab = train_vocab(root)
        pools = build_candidates(src)
        videos = choose_recordings(src, pools, seed=seed, n=recordings)
        cases = select(pools, videos, seed=seed, per_video=per_video)
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / "vocabulary.json", vocab)
        manifest, labels = [], []
        for case in cases:
            # 'kind' is deliberately excluded: clear/hard/negative or
            # present/absent is an answer-linked selection stratum.
            manifest.append({k: v for k, v in case.items() if k not in ("gt", "kind")})
            labels.append({"case_id": case["case_id"], "task": case["task"],
                           "kind": case["kind"], "reference_source": "finebio_official_unreviewed",
                           "ground_truth": case["gt"]})
        policy = {"seed": seed, "recordings": recordings, "per_video": per_video,
                  "excluded_video": exclude_video, "source_split": "FineBio validation",
                  "status": "candidate_requires_visual_review",
                  "purpose": "frozen pretrained-VLM selection screen; never train on these videos",
                  "reference_limitation": "FineBio annotations are a primary reference, not an exhaustive definition of SteMy correctness"}
        atomic_json(out / "selection_policy.json", policy)
        write_jsonl(public_path, manifest)
        write_jsonl(gt_path, labels)
        atomic_json(out / "selection_report.json", {"policy": policy,
            "case_count": len(manifest), "kinds": dict(collections.Counter(x["kind"] for x in labels)),
            "participants": sorted({x["participant"] for x in manifest}),
            "protocols": sorted({x["protocol"] for x in manifest}),
            "videos": sorted({x["video_id"] for x in manifest}),
            "selection_method": "seeded one-video-per-participant with protocol diversity; annotation-guided task clips"})
    if extract:
        updated = []
        for row in manifest:
            v = root / "videos_fpv" / "videos_fpv_valid" / (row["video_id"] + ".mp4")
            if not v.is_file():
                raise FileNotFoundError(v)
            fdir = out / "frames" / row["case_id"]
            frames = extract_frames(v, row, fdir)
            updated.append({**row, "frames": frames})
        write_jsonl(public_path, updated)
        manifest = updated
    print(json.dumps({"cases": len(manifest), "videos": len({x['video_id'] for x in manifest}),
                      "participants": sorted({x['participant'] for x in manifest}),
                      "frames_prepared": sum(len(x.get("frames", [])) for x in manifest),
                      "manifest": str(public_path), "labels_eval_only": str(gt_path)}, indent=2))


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Retain selected videos/cases, only recreate frames")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--recordings", type=int, default=DEFAULT_RECORDINGS,
                    help="Number of official-validation videos; require distinct researchers (default 5)")
    ap.add_argument("--atomic-per-video", type=int, default=3)
    ap.add_argument("--grounding-per-video", type=int, default=1)
    ap.add_argument("--procedure-per-video", type=int, default=1)
    ap.add_argument("--exclude-video", default="P05_01_01",
                    help="Previously inspected diagnostic video excluded by default; empty string disables")
    a = ap.parse_args()
    for tool in ("ffprobe", "ffmpeg"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool}")
    per_video = {"atomic": a.atomic_per_video, "grounding": a.grounding_per_video,
                 "procedure": a.procedure_per_video}
    prepare(a.dataset_root, a.output, a.extract, a.resume, a.seed,
            a.exclude_video, a.recordings, per_video)


if __name__ == "__main__":
    cli()