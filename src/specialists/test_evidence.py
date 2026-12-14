"""Synthetic CPU contract tests against the final hash-pinned evidence builder."""
import json
import sys
import unittest
from pathlib import Path

TRAINER = Path(__file__).resolve().parents[1] / 'training/correction_supervised/base'
sys.path.insert(0, str(TRAINER))
from build_evidence import normalize_ms, normalize_af
from core import evidence


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocab = json.loads((TRAINER / 'reference/finebio_vocabulary_v1.json').read_text())
        cls.components = {x['label']: x for x in vocab['crosswalk']['fused_components_by_id']}
        cls.component = next(iter(cls.components.values()))

    def atomic(self, i, **changes):
        row = dict(candidate_id=f'a{i}', prediction_head='atomic_operation',
                   temporal_interval_valid=True, start_s=2., end_s=3., score_native=.8,
                   label_native=self.component['label'], native_class_id=self.component['id'])
        return dict(row, **changes)

    def test_atomic_filter_and_crosswalk(self):
        self.assertEqual(len(self.components), 244)
        rows = [self.atomic(0), self.atomic(1, score_native=.19),
                self.atomic(2, prediction_head='verb'), self.atomic(3, end_s=2.),
                self.atomic(4, temporal_interval_valid=False)]
        a = normalize_af(rows, self.components)
        self.assertEqual(len(a), 1)
        for key in ('verb', 'manipulated_object', 'affected_object'):
            self.assertEqual(a[0][key], self.component[key])
        with self.assertRaises(ValueError):
            normalize_af([self.atomic(0, native_class_id=-1)], self.components)

    def test_step_identity(self):
        with self.assertRaises(ValueError):
            normalize_ms({'video_id': 'X', 'segments': []}, 'Y')

    def test_temporal_grouping(self):
        raw = {'video_id': 'X', 'segments': [
            dict(id='b', label='background', start_s=0, end_s=1, mean_softmax_score=.9),
            dict(id='s', label='pipetting', start_s=1, end_s=5, mean_softmax_score=.8)]}
        m = normalize_ms(raw, 'X')
        a = normalize_af([self.atomic(0)], self.components)
        ev, n = evidence(m, a, 1, 4)
        self.assertEqual(n, 1)
        self.assertEqual(ev['local']['groups'], [{'step_candidate_id': 'S2', 'action_ids': ['A1']}])
        self.assertEqual(ev['local']['unassigned_action_ids'], [])
        self.assertEqual(len(ev['global_step_candidates']), 1)
        self.assertNotIn('background', json.dumps(ev))

    def test_capacity_and_allowlist(self):
        a = normalize_af([self.atomic(i, start_s=i/10, end_s=i/10+.05)
                          for i in range(100)], self.components)
        for row in a:
            row['source_ref'] = 'PRIVATE_PROVENANCE'
        ev, n = evidence([], a, 0, 10)
        self.assertEqual(n, 100)
        self.assertEqual(len(ev['local']['atomic_candidates']), 96)
        self.assertEqual(len(ev['local']['unassigned_action_ids']), 96)
        self.assertNotIn('PRIVATE_PROVENANCE', json.dumps(ev))


if __name__ == '__main__':
    unittest.main(verbosity=2)
