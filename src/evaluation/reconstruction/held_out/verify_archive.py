#!/usr/bin/env python3
"""Read-only CPU regression of the completed held-out evaluation; no generation.

Requires the exact historical scorer and an authorized extracted test archive.
This verification utility is new, not part of the original frozen runner.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import final_test as ft

EXPECTED_MANIFEST = '8d5414602b75bf0e6657de7f4c319a53ad0fdef32c0c166a6bab8a194736807e'


def equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return type(b) in (int, float) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trainer', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True, help='extracted original test archive root')
    a = p.parse_args(); root = a.archive.resolve(); trainer = a.trainer.resolve()
    mf = ft.load(root / 'frozen_manifest.json')
    ft.need(ft.sha(root / 'frozen_manifest.json') == EXPECTED_MANIFEST, 'Not the completed frozen test manifest')
    ft.need(mf['runner_sha256'] == ft.sha(ft.ROOT / 'final_test.py'), 'Runner changed')
    ft.need(mf['config_sha256'] == ft.sha(ft.ROOT / 'frozen_config.json'), 'Config changed')
    ft.need(all(ft.sha(root / k) == v for k, v in mf['files'].items()), 'Frozen dataset changed')
    ft.init(SimpleNamespace(trainer=trainer))
    import correction_eval as ce
    refs = {r['id']: r for r in ft.load(root / 'references_evaluator_only.json')}
    natural = {k for k, v in refs.items() if v['provenance']['condition'] == 'original'}
    ft.need(len(refs) == 152 and len(natural) == 105, 'Frozen scope mismatch')
    n = reused = aggregate_count = condition_count = 0
    for model in ('M0', 'E0', 'E3', 'E5'):
        for scope in ('natural', 'all'):
            d = root / 'results' / scope / model
            meta = ft.load(d / 'manifest.json'); ids = meta['ids']
            expected = natural if scope == 'natural' else set(refs)
            ft.need(meta['frozen_sha256'] == EXPECTED_MANIFEST and meta['model'] == model and meta['adapter'] == ft.CFG['adapters'].get(model), f'Model lineage mismatch: {d}')
            ft.need(len(ids) == len(expected) and set(ids) == expected, f'Case IDs mismatch: {d}')
            ft.need({f.stem for f in (d / 'cases').glob('*.json')} == expected, f'Case files mismatch: {d}')
            cases = []
            for i in ids:
                f = d / 'cases' / (i + '.json'); z = ft.load(f); r = refs[i]
                ft.need(z['example_id'] == i, f'Case ID mismatch: {f}')
                recomputed = ce.case(z['raw_response'], z['termination'], r, r['correction_target'])
                ft.need(all(equal(z[k], v) for k, v in recomputed.items()), f'Case scoring mismatch: {f}')
                cases.append({**z, **recomputed}); n += 1
                if scope == 'all' and i in natural:
                    ft.need(ft.sha(f) == ft.sha(root / 'results' / 'natural' / model / 'cases' / f.name), f'Natural reuse mismatch: {f}')
                    reused += 1
            ft.need(equal(ce.aggregate_new(cases), ft.load(d / 'metrics.json')), f'Aggregate mismatch: {d}')
            aggregate_count += 1
            by = ft.load(d / 'metrics_by_condition.json')
            ft.need(set(by) == {z['condition'] for z in cases}, f'Condition mismatch: {d}')
            for k, v in by.items():
                ft.need(equal(ce.aggregate_new([z for z in cases if z['condition'] == k]), v), f'Condition score mismatch: {d}/{k}')
                condition_count += 1
    print(json.dumps(dict(frozen_manifest=EXPECTED_MANIFEST, trainer_source_hashes=len(ft.CFG['source_hashes']), frozen_data_hashes=len(mf['files']), case_records=n, unique_model_cases=n-reused, byte_identical_reused_natural=reused, aggregate_tables=aggregate_count, condition_tables=condition_count, numeric_tolerance=1e-12, status='passed'), indent=2))


if __name__ == '__main__':
    main()
