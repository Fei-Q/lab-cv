#!/usr/bin/env python3
"""FineBio raw-video manifest, VLM SFT examples, and diagnostic evaluation.

Requires Python >=3.9; standard library only. Video clipping/probing uses ffmpeg/ffprobe.
Source video files are never modified. Held-out test scores are opt-in.

Examples:
 python scripts/finebio_vlm_data_eval.py audit --root /content/drive/MyDrive/FineBio --out /content/finebio_work
 python scripts/finebio_vlm_data_eval.py prepare --root ... --out ... --split valid --task atomic --window 6 --stride 3 --max-videos 2 --max-samples 8 --materialize
 python scripts/finebio_vlm_data_eval.py evaluate --samples /content/finebio_work/atomic_valid/samples.jsonl --predictions /content/predictions.jsonl --out /content/eval.json
"""
import argparse
import collections
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

COLS = ('start_sec', 'end_sec', 'task', 'hand_side', 'verb', 'manipulated_object', 'affected_object')
SPLITS = ('train', 'valid', 'test')
EXPECTED = {'train': 161, 'valid': 30, 'test': 35}
NAME_RE = re.compile(r'^P(\d{2})_(\d{2})_(\d{2})$')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{line_no}: {exc}') from exc


def parse_annotation(path):
    steps, operations = [], []
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLS:
            raise ValueError(f'{path}: expected {COLS}, got {reader.fieldnames}')
        for row_no, row in enumerate(reader, 2):
            try:
                s, e = float(row['start_sec']), float(row['end_sec'])
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{path}:{row_no}: nonnumeric interval') from exc
            if not (math.isfinite(s) and math.isfinite(e) and 0 <= s < e):
                raise ValueError(f'{path}:{row_no}: invalid interval {s}, {e}')
            task = (row['task'] or '').strip()
            verb = (row['verb'] or '').strip()
            if bool(task) == bool(verb):
                raise ValueError(f'{path}:{row_no}: expected exactly one of task or verb')
            base = {'start': round(s, 5), 'end': round(e, 5)}
            if task:
                steps.append({**base, 'label': task})
            else:
                hand = (row['hand_side'] or '').strip().lower()
                if hand not in ('left', 'right'):
                    raise ValueError(f'{path}:{row_no}: invalid hand_side {hand!r}')
                operations.append({**base, 'hand': hand, 'verb': verb,
                                   'manipulated': (row['manipulated_object'] or '').strip() or None,
                                   'affected': (row['affected_object'] or '').strip() or None})
    steps.sort(key=lambda x: (x['start'], x['end']))
    operations.sort(key=lambda x: (x['start'], x['end'], x['hand']))
    return steps, operations


def roots(dataset_root):
    root = Path(dataset_root).expanduser().resolve()
    vr = root / 'videos_fpv'
    ar = root / 'annotations' / 'action_annotations'
    if not vr.is_dir() or not ar.is_dir():
        raise FileNotFoundError(f'Expected {vr}/videos_fpv_{{train,valid,test}} and {ar}. '
                                'Set --root to the FineBio folder, not its parent.')
    return root, vr, ar


def audit(root, out, check_counts=True):
    _, vr, ar = roots(root)
    annotations = {p.stem: p for p in ar.glob('*.txt')}
    issues = []
    records = []
    present_names = set()
    participants = {}
    for split in SPLITS:
        vids = sorted((vr / f'videos_fpv_{split}').glob('*.mp4'))
        if check_counts and len(vids) != EXPECTED[split]:
            issues.append(f'{split}: found {len(vids)} videos; expected {EXPECTED[split]}')
        participants[split] = set()
        for video in vids:
            stem = video.stem
            match = NAME_RE.fullmatch(stem)
            if not match:
                issues.append(f'Unexpected filename: {video.name}')
                continue
            if stem in present_names:
                issues.append(f'Duplicate video ID: {stem}')
            present_names.add(stem)
            participants[split].add(match.group(1))
            ann = annotations.get(stem)
            if ann is None:
                issues.append(f'Missing annotation: {stem}')
                continue
            try:
                steps, operations = parse_annotation(ann)
            except ValueError as exc:
                issues.append(str(exc))
                continue
            records.append({'video_id': stem, 'split': split, 'participant': match.group(1),
                            'protocol': match.group(2), 'video_path': str(video),
                            'annotation_path': str(ann), 'steps': steps, 'operations': operations})
    extra = sorted(set(annotations) - present_names)
    if extra:
        issues.append(f'{len(extra)} annotations have no matching video (examples: {extra[:8]})')
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            overlap = participants[a] & participants[b]
            if overlap:
                issues.append(f'Participant leakage {a}/{b}: {sorted(overlap)}')
    by_split = {s: sum(r['split'] == s for r in records) for s in SPLITS}
    per_protocol = dict(sorted(collections.Counter(r['protocol'] for r in records).items()))
    verbs = collections.Counter(x['verb'] for r in records for x in r['operations'])
    tasks = collections.Counter(x['label'] for r in records for x in r['steps'])
    lengths = [x['end'] - x['start'] for r in records for x in r['operations']]
    summary = {'videos_by_split': by_split, 'annotation_count': len(annotations),
               'step_count': sum(len(r['steps']) for r in records),
               'operation_count': sum(len(r['operations']) for r in records),
               'protocol_counts': per_protocol, 'step_categories': dict(tasks.most_common()),
               'verb_categories': dict(verbs.most_common()),
               'atomic_duration_under_0_25s': sum(x < 0.25 for x in lengths),
               'issues': issues, 'passed': not issues}
    out = Path(out)
    write_jsonl(out / 'manifest.jsonl', records)
    write_json(out / 'audit.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('step_categories', 'verb_categories')}, indent=2))
    return records, summary


def probe_duration(video_path):
    if shutil.which('ffprobe') is None:
        raise RuntimeError('ffprobe is required for accurate video durations. Install ffmpeg.')
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
           '-of', 'json', str(video_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    duration = float(json.loads(proc.stdout)['format']['duration'])
    if not (math.isfinite(duration) and duration > 0):
        raise ValueError(f'Cannot read duration of {video_path}')
    return duration


def windows(duration, window, stride):
    if window <= 0 or stride <= 0 or stride > window:
        raise ValueError('Require 0 < stride <= window')
    if duration <= window:
        return [(0., duration)]
    starts = [i * stride for i in range(math.ceil((duration - window) / stride))
              if i * stride + window < duration]
    starts.append(max(0., duration - window))
    return [(round(s, 5), round(min(s + window, duration), 5))
            for s in sorted(set(round(x, 5) for x in starts))]


def relative_events(events, clip_start, clip_end):
    result = []
    for ev in events:
        s, e = max(ev['start'], clip_start), min(ev['end'], clip_end)
        if e - s <= 1e-6:
            continue
        row = {k: v for k, v in ev.items() if k not in ('start', 'end')}
        row.update(start=round(s - clip_start, 5), end=round(e - clip_start, 5),
                   truncated_start=ev['start'] < clip_start - 1e-6,
                   truncated_end=ev['end'] > clip_end + 1e-6)
        result.append(row)
    return result


def materialize_clip(source, destination, start, end, fps=None, height=None):
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg is required when --materialize is set')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    if fps is not None:
        filters.append(f'fps={fps:g}')
    if height is not None:
        filters.append(f'scale=-2:{height}')
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-ss', str(start),
           '-i', str(source), '-t', str(end - start), '-an']
    if filters:
        cmd += ['-vf', ','.join(filters)]
    cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-pix_fmt', 'yuv420p', str(destination)]
    subprocess.run(cmd, check=True)
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(f'Empty ffmpeg output: {destination}')


def prepare(root, out, split, task, window, stride, max_videos=None, max_samples=None,
            materialize=False, fps=None, height=None):
    if split == 'test':
        raise ValueError('Test preparation is deliberately blocked for routine development.')
    records, summary = audit(root, Path(out) / 'audit')
    if not summary['passed']:
        raise ValueError('Dataset audit failed; inspect audit/audit.json before preparing clips')
    entries = [r for r in records if r['split'] == split]
    if max_videos is not None:
        entries = entries[:max_videos]
    out = Path(out)
    samples, sft = [], []
    stop = False
    for rec in entries:
        dur = probe_duration(rec['video_path'])
        for idx, (start, end) in enumerate(windows(dur, window, stride)):
            sid = f"{rec['video_id']}__{task}__{idx:04d}"
            target = {'steps': relative_events(rec['steps'], start, end) if task in ('step', 'joint') else [],
                      'operations': relative_events(rec['operations'], start, end) if task in ('atomic', 'joint') else []}
            dst = out / 'clips' / f'{sid}.mp4'
            if materialize:
                materialize_clip(rec['video_path'], dst, start, end, fps, height)
            sample = {'sample_id': sid, 'video_id': rec['video_id'], 'split': split,
                      'task': task, 'clip_start_s': start, 'clip_end_s': end,
                      'source_video_path': rec['video_path'], 'clip_path': str(dst) if materialize else None,
                      'target': target}
            samples.append(sample)
            if materialize:
                question = ('Identify only actions visible in this clip. Return a JSON object with '
                            '"steps" and "operations" lists, using seconds relative to clip start. '
                            'Preserve overlapping actions and use null for absent object roles; '
                            'do not infer expected protocol actions from context.')
                sft.append({'messages': [{'role': 'user', 'content': question + ' <video>'},
                                         {'role': 'assistant', 'content': json.dumps(target, separators=(',', ':'))}],
                            'videos': [str(dst)]})
            if max_samples is not None and len(samples) >= max_samples:
                stop = True
                break
        if stop:
            break
    write_jsonl(out / 'samples.jsonl', samples)
    if materialize:
        write_jsonl(out / 'ms_swift_sft.jsonl', sft)
    print(json.dumps({'samples': len(samples), 'materialized': materialize, 'split': split,
                      'task': task, 'out': str(out)}, indent=2))
    return samples


def tiou(a, b):
    overlap = max(0., min(a['end'], b['end']) - max(a['start'], b['start']))
    union = max(a['end'], b['end']) - min(a['start'], b['start'])
    return overlap / union if union > 0 else 0.


def event_label(ev, kind):
    if kind == 'step':
        return ev.get('label')
    if kind == 'operation':
        return (ev.get('verb'), ev.get('manipulated'), ev.get('affected'))
    return ev.get(kind)


def match_events(gt, pred, threshold, kind):
    """Greedy max-IoU one-to-one event matches, exact requested labels."""
    pairs = sorted(((tiou(g, p), gi, pi) for gi, g in enumerate(gt)
                    for pi, p in enumerate(pred)
                    if event_label(g, kind) == event_label(p, kind)), reverse=True)
    used_g, used_p, matched = set(), set(), []
    for overlap, gi, pi in pairs:
        if overlap < threshold or gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, overlap))
    return matched


def prf(tp, n_pred, n_gt):
    prec = tp / n_pred if n_pred else (1. if n_gt == 0 else 0.)
    rec = tp / n_gt if n_gt else 1.
    return {'precision': round(prec, 5), 'recall': round(rec, 5),
            'f1': round(2 * prec * rec / (prec + rec), 5) if prec + rec else 0.,
            'tp': tp, 'predicted': n_pred, 'ground_truth': n_gt}


def frame_labels(events, duration, fps=10., background='background'):
    n = max(1, math.ceil(duration * fps))
    labels = [background] * n
    for ev in events:
        lo = max(0, math.floor(ev['start'] * fps))
        hi = min(n, math.ceil(ev['end'] * fps))
        for i in range(lo, hi):
            labels[i] = ev['label']
    return labels


def segments(labels, background='background'):
    result = []
    if not labels:
        return result
    previous, start = labels[0], 0
    for i in range(1, len(labels) + 1):
        label = labels[i] if i < len(labels) else None
        if label != previous:
            if previous != background:
                result.append((previous, start, i))
            start, previous = i, label
    return result


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]


def step_summary(gt, pred, duration, fps):
    gl, pl = frame_labels(gt, duration, fps), frame_labels(pred, duration, fps)
    total = len(gl)
    gt_s, pr_s = segments(gl), segments(pl)
    edit = 100. * (1 - levenshtein([x[0] for x in gt_s], [x[0] for x in pr_s]) /
                    max(len(gt_s), len(pr_s), 1))
    return {'frame_accuracy': round(sum(a == b for a,b in zip(gl, pl))/total, 5),
            'edit_score': round(edit, 3),
            'f1_at_tiou': {str(t): prf(len(match_events(gt, pred, t, 'step')),len(pred),len(gt))
                           for t in (0.10, 0.25, 0.50)}}


def evaluate(samples_path, predictions_path, out, fps=10., threshold=0.5):
    samples = {r['sample_id']: r for r in read_jsonl(samples_path)}
    predictions = list(read_jsonl(predictions_path))
    seen, totals = set(), collections.defaultdict(lambda: [0, 0, 0])
    score_rows = []
    for pred in predictions:
        sid = pred.get('sample_id')
        if sid not in samples:
            raise ValueError(f'Unknown sample ID: {sid}')
        if sid in seen:
            raise ValueError(f'Duplicate prediction for sample ID: {sid}')
        seen.add(sid)
        sample = samples[sid]
        duration = sample['clip_end_s'] - sample['clip_start_s']
        row = {'sample_id': sid, 'task': sample['task']}
        for field, kind in [('steps', 'step'), ('operations', 'operation')]:
            gt, pp = sample['target'][field], pred.get(field, [])
            if not isinstance(pp, list):
                raise ValueError(f'{sid}: {field} must be a list')
            for p in pp:
                if not isinstance(p, dict) or 'start' not in p or 'end' not in p:
                    raise ValueError(f'{sid}: malformed event {p}')
                if not (0 <= float(p['start']) < float(p['end']) <= duration + 1e-3):
                    raise ValueError(f'{sid}: prediction interval outside clip: {p}')
            n_match = len(match_events(gt, pp, threshold, kind))
            totals[field][0] += n_match
            totals[field][1] += len(pp)
            totals[field][2] += len(gt)
            row[field] = prf(n_match,len(pp),len(gt))
            if field == 'steps' and sample['task'] in ('step', 'joint'):
                row['step_segmentation'] = step_summary(gt, pp, duration, fps)
            if field == 'operations' and sample['task'] in ('atomic', 'joint'):
                row['operation_components'] = {}
                for name in ('verb', 'manipulated', 'affected', 'hand'):
                    matched = match_events(gt, pp, threshold, name)
                    row['operation_components'][name] = prf(len(matched),len(pp),len(gt))
        score_rows.append(row)
    score = {'evaluation_unit': 'clip', 'tiou_threshold': threshold, 'eval_fps': fps,
             'samples_scored': len(score_rows), 'samples_expected': len(samples),
             'missing_samples': len(samples) - len(seen),
             'metrics': {field: prf(tp, np_, ng) for field,(tp,np_,ng) in totals.items()},
             'warning': ('Diagnostic clip-level scores, not the official FineBio video-level '
                         'frame/Edit/segmental F1 or confidence-ranked temporal mAP. '
                         'Overlapping windows are not independent; compare matched samples only.')}
    write_json(out, {'summary': score, 'per_sample': score_rows})
    print(json.dumps(score, indent=2))
    return score



def class_ap(all_gt, all_pred, threshold, key):
    """101-point interpolated AP, averaged over GT-present classes.

    Both arguments are lists of (recording_id, event); predictions MUST have
    numeric confidence values. Unlike FineBio's official evaluator, this
    diagnostic implementation is not guaranteed identical in tie policy.
    """
    gt_by_class = collections.defaultdict(list)
    for video_id, event in all_gt:
        gt_by_class[event_label(event, key)].append((video_id, event))
    pred_by_class = collections.defaultdict(list)
    for video_id, event in all_pred:
        pred_by_class[event_label(event, key)].append((video_id, event))
    class_scores = {}
    for label, gt_events in gt_by_class.items():
        remaining = {(video_id, idx) for idx, (video_id, _) in enumerate(gt_events)}
        candidates = sorted(pred_by_class.get(label, []),
                            key=lambda item: float(item[1]['confidence']), reverse=True)
        tp, fp, precisions, recalls = 0, 0, [], []
        for video_id, pred in candidates:
            matches = [(tiou(pred, g), (vid, idx)) for idx, (vid, g) in enumerate(gt_events)
                       if vid == video_id and (vid, idx) in remaining]
            match = max(matches, default=(0., None), key=lambda item: item[0])
            if match[0] >= threshold and match[1] is not None:
                remaining.remove(match[1]); tp += 1
            else:
                fp += 1
            precisions.append(tp / (tp + fp))
            recalls.append(tp / len(gt_events))
        class_scores[str(label)] = sum(max((p for p, r in zip(precisions, recalls)
                                             if r >= cutoff), default=0.)
                                       for cutoff in (i / 100 for i in range(101))) / 101
    return (sum(class_scores.values()) / len(class_scores) if class_scores else 0.,
            class_scores)


def evaluate_recordings(manifest_path, predictions_path, out, split='valid', fps=10., threshold=0.5):
    """Evaluate GLOBAL timestamps on whole recordings; keeps test opt-in blocked."""
    if split == 'test':
        raise ValueError('Held-out test is locked in this development evaluator.')
    reference = {r['video_id']: r for r in read_jsonl(manifest_path) if r['split'] == split}
    predictions = list(read_jsonl(predictions_path))
    used, per_video = set(), []
    gt_steps, pred_steps, gt_ops, pred_ops = [], [], [], []
    totals = collections.defaultdict(lambda: [0, 0, 0])
    frame_correct = frame_total = 0
    edits = []
    for prediction in predictions:
        vid = prediction.get('video_id')
        if vid not in reference or vid in used:
            raise ValueError(f'Unknown/duplicate {split} prediction video_id: {vid}')
        used.add(vid)
        rec = reference[vid]
        duration = probe_duration(rec['video_path'])
        step_gt, op_gt = rec['steps'], rec['operations']
        step_pred, op_pred = prediction.get('steps', []), prediction.get('operations', [])
        for field, events in [('steps', step_pred), ('operations', op_pred)]:
            if not isinstance(events, list):
                raise ValueError(f'{vid}: {field} must be an array')
            for event in events:
                if not isinstance(event, dict) or not (0 <= float(event['start']) <
                    float(event['end']) <= duration + .01):
                    raise ValueError(f'{vid}: malformed/out-of-bounds {field} event: {event}')
        step_info = step_summary(step_gt, step_pred, duration, fps)
        nframes = max(1, math.ceil(duration * fps))
        frame_correct += round(step_info['frame_accuracy'] * nframes)
        frame_total += nframes
        edits.append(step_info['edit_score'])
        per_video.append({'video_id': vid, 'steps': step_info,
                          'operations': prf(len(match_events(op_gt, op_pred, threshold, 'operation')),
                                            len(op_pred), len(op_gt))})
        gt_steps.extend((vid, x) for x in step_gt)
        pred_steps.extend((vid, x) for x in step_pred)
        gt_ops.extend((vid, x) for x in op_gt)
        pred_ops.extend((vid, x) for x in op_pred)
        for name, kind, gg, pp in [
            ('steps','step',step_gt,step_pred),
            ('operations','operation',op_gt,op_pred),
            *[(f'operation_{key}',key,op_gt,op_pred)
              for key in ('verb','manipulated','affected','hand')]]:
            t = totals[name]
            t[0] += len(match_events(gg, pp, threshold, kind))
            t[1] += len(pp)
            t[2] += len(gg)
    if not used:
        raise ValueError(f'No predictions from {split} split')
    complete_confidences = all('confidence' in e and isinstance(e['confidence'], (int,float))
                               and math.isfinite(e['confidence']) and 0 <= e['confidence'] <= 1
                               for _, e in pred_ops)
    op_map = None
    if pred_ops and complete_confidences:
        op_map = {}
        for metric, key in [('verb','verb'),('manipulated','manipulated'),
                            ('affected','affected'),('operation','operation')]:
            op_map[metric] = {str(t): round(class_ap(gt_ops, pred_ops, t, key)[0], 5)
                              for t in (0.3,0.4,0.5,0.6,0.7)}
            op_map[metric]['average'] = round(sum(op_map[metric].values()) / 5, 5)
    score = {'split': split, 'videos_scored': len(used), 'videos_expected': len(reference),
             'missing_video_count': len(reference) - len(used),
             'step_frame_accuracy_approx': round(frame_correct/frame_total, 5),
             'step_edit_mean': round(sum(edits)/len(edits), 3),
             'metrics': {key: prf(*value) for key,value in totals.items()},
             'atomic_mAP_101pt_if_confidence': op_map,
             'note': ('Whole-recording diagnostic evaluation. Uses a configured temporal sample grid '
                      'and 101-point AP, but is not a substitute for verifying parity with the '
                      'official FineBio evaluation scripts. Test split is intentionally blocked.')}
    write_json(out, {'summary': score, 'per_video': per_video})
    print(json.dumps(score, indent=2))
    return score

def command_line(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('audit', help='Validate file coverage, splits, annotations and create manifest')
    a.add_argument('--root', required=True)
    a.add_argument('--out', required=True)
    p = sub.add_parser('prepare', help='Generate VLM windows, optional ffmpeg clips and MS-SWIFT JSONL')
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', choices=('train','valid'), default='valid')
    p.add_argument('--task', choices=('step','atomic','joint'), default='joint')
    p.add_argument('--window', type=float, default=16.)
    p.add_argument('--stride', type=float, default=8.)
    p.add_argument('--max-videos', type=int)
    p.add_argument('--max-samples', type=int)
    p.add_argument('--materialize', action='store_true')
    p.add_argument('--fps', type=float)
    p.add_argument('--height', type=int)
    e = sub.add_parser('evaluate', help='Score per-sample JSONL predictions (clip-local seconds)')
    e.add_argument('--samples', required=True)
    e.add_argument('--predictions', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--fps', type=float, default=10.)
    e.add_argument('--tiou', type=float, default=0.5)
    r = sub.add_parser('evaluate-recordings', help='Whole-video global-time predictions on validation')
    r.add_argument('--manifest', required=True)
    r.add_argument('--predictions', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--split', choices=('train','valid'), default='valid')
    r.add_argument('--fps', type=float, default=10.)
    r.add_argument('--tiou', type=float, default=.5)
    args = parser.parse_args(argv)
    if args.cmd == 'audit':
        _, summary = audit(args.root, args.out)
        if not summary['passed']:
            return 2
    elif args.cmd == 'prepare':
        prepare(args.root,args.out,args.split,args.task,args.window,args.stride,
                args.max_videos,args.max_samples,args.materialize,args.fps,args.height)
    elif args.cmd == 'evaluate':
        evaluate(args.samples,args.predictions,args.out,args.fps,args.tiou)
    else:
        evaluate_recordings(args.manifest,args.predictions,args.out,args.split,args.fps,args.tiou)
    return 0


if __name__ == '__main__':
    sys.exit(command_line())
