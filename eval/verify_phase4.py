#!/usr/bin/env python3
"""Validate archived Phase 4 source, receipts and aggregate metrics (CPU only)."""
import hashlib, json
from pathlib import Path
root = Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (root/'PHASE4_SHA256SUMS.txt').read_text().splitlines():
    digest, name = line.split('  ', 1)
    assert sha(root/name) == digest, name
d = root/'2026-12-29_phase4_D1_atomic-dualdetr'
plan = json.loads((d/'results/plan.json').read_text())
for name, digest in plan['source_hashes'].items():
    assert sha(d/'source/dualdetr'/name) == digest, name
ref = json.loads((root/'2026-12-29_phase4_D2A_compositional-dualdetr/source/D1_REFERENCE.json').read_text())
assert sha(d/'results/plan.json') == ref['plan_sha256']
assert json.loads((d/'results/best.pt.json').read_text()) == ref['best_checkpoint']
summary = json.loads((d/'results/summary.json').read_text())
assert summary['status'] == 'completed' and summary['optimizer_updates'] == 22170
metrics = json.loads((d/'results/validation/epoch_030/common_metrics.json').read_text())
assert summary['best_validation_average_joint_mAP'] == metrics['joint_projected']['atomic_operation']['average_mAP']
print('Phase 4 archive hashes, D1 plan/checkpoint identity and completion metrics verified.')
