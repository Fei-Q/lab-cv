#!/usr/bin/env python3
"""Read-only monitor for labcv_full_cv_v1 dense inference.

Run: watch -n 10 python3 monitor_cv.py
Override output root with --out. Avg is stage compute/video; ETA is
wall-clock extrapolation from recent receipt intervals in the latest run.
No checksum validation, model loading, or prediction inspection.
"""
import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


def fmt(seconds):
    if seconds is None:
        return '--'
    s = max(0, round(seconds))
    return f'{s//3600}h {s%3600//60:02d}m {s%60:02d}s'


def load(path):
    return json.loads(path.read_text())


def latest_run(root):
    logs = sorted((root / 'logs').glob('*.log'), key=lambda p: p.name.rsplit('_', 1)[-1])
    for p in reversed(logs):
        try:
            scope, mode, stamp = p.stem.split('_')
            start = datetime.strptime(stamp, '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc).timestamp()
            if scope in ('train', 'valid', 'test', 'smoke', 'all') and mode in ('all', 'detect', 'track'):
                return scope, mode, start
        except ValueError:
            continue
    return None, None, None


def receipts(root, split, kind, videos, field):
    result = {}
    for v in videos:
        vid = v['video_id']
        folder = root / split / kind / vid
        p = folder / 'receipt.json'
        try:
            r = load(p)
            if (r['split'] != split or r['video_id'] != vid or not r['data_sha256']
                    or not (folder / 'data.npz').is_file()):
                continue
            n, ms = r['n_frames'], r[field]
            if n > 0 and math.isfinite(ms) and ms >= 0:
                result[vid] = (p.stat().st_mtime, n, n * ms / 1000)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result


def wall_rate(rows, start, window):
    """Seconds per sampled frame, including interleaved stages and I/O."""
    ordered = sorted(r for r in rows.values() if r[0] >= start)[-(window + 1):]
    if len(ordered) < 2:
        return None
    elapsed = ordered[-1][0] - ordered[0][0]
    return elapsed / sum(r[1] for r in ordered[1:]) if elapsed > 0 else None


def remaining_frames(videos, rows, fps, known):
    fallback = mean(r[1] for r in rows.values()) if rows else known
    return sum(math.ceil(v['duration_s'] * fps) if v.get('duration_s') is not None else fallback
               for v in videos if v['video_id'] not in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path.home() / 'labcv-results/dense_spatial_v1')
    p.add_argument('--window', type=int, default=5, help='Recent completion intervals')
    a = p.parse_args()
    if a.window < 1:
        p.error('--window must be positive')
    manifest = a.out / 'dense_manifest.json'
    if not manifest.is_file():
        print(f'Waiting for {manifest}')
        return
    plan = load(manifest)
    splits = plan['splits']
    fps = plan['fps']
    kinds = {'detections': 'mean_detector_ms', 'tracks': 'mean_tracking_ms'}
    scope, mode, start = latest_run(a.out)
    print(f'Latest run: {scope or "unknown"} / {mode or "unknown"}')
    known = mean(math.ceil(v['duration_s'] * fps) for vs in splits.values() for v in vs if v.get('duration_s') is not None)
    cache = {(s, k): receipts(a.out, s, k, vs, f) for s, vs in splits.items() for k, f in kinds.items()}
    rates = {}
    for s in splits:
        for k in kinds:
            if start is not None and scope != 'smoke' and (scope == s or scope == 'all') and (mode == 'all' or mode == ('detect' if k == 'detections' else 'track')):
                rates[s, k] = wall_rate(cache[s, k], start, a.window)
    for s in ('train', 'valid', 'test'):
        vs = splits[s]
        print(f'\n=== {s} ===')
        for k in kinds:
            rows = cache[s, k]
            n, total = len(rows), len(vs)
            avg = mean(r[2] for r in rows.values()) if rows else None
            rate = rates.get((s, k))
            eta = 0 if n == total else rate * remaining_frames(vs, rows, fps, known) if rate is not None else None
            print(f'{k:12} {n:3}/{total:<3} ({100*n/total:5.1f}%) | Avg: {fmt(avg):>12} | ETA: {fmt(eta):>12}')
    print('\n=== Overall dense ===')
    total = sum(map(len, splits.values()))
    for k in kinds:
        n = sum(len(cache[s, k]) for s in splits)
        print(f'{k:12} {n:3}/{total:<3} ({100*n/total:5.1f}%)')
    # Track completion marks the end of each sequential detect+track cycle.
    pending = sum(remaining_frames(vs, cache[s, 'tracks'], fps, known) for s, vs in splits.items())
    # Pick the most recently completed split with a measured full-cycle rate.
    available = [(max(r[0] for r in cache[s, 'tracks'].values()), rates[s, 'tracks']) for s in splits if rates.get((s, 'tracks')) is not None]
    eta = 0 if pending == 0 else pending * max(available)[1] if mode == 'all' and available else None
    print(f'Dense ETA: {fmt(eta)} (assumes sequential detect+track; excludes sparse test runs and final verification)')
    print('ETA uses recent wall-clock intervals; -- = insufficient current-run samples.')
    print('Counts are receipt-based, not checksum-verified; pauses can inflate ETA.')


if __name__ == '__main__':
    main()
