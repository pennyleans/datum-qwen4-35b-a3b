import json
import unittest
from unittest.mock import patch

import copy_review as review


class CopyReview(unittest.TestCase):
    def test_results(self):
        report = review.inspect()
        self.assertTrue(report['screen_only'])
        self.assertEqual(report['evidence']['exact_matches'], 14)
        self.assertEqual(report['prompt_tokens'] + report['timed_decode_steps'], 65536)
        pairs = report['earlier_pairs']
        self.assertEqual(pairs['measured'], [1, 2, 3])
        self.assertAlmostEqual(pairs['stats']['ratios']['prefill'], 0.966761855)
        self.assertAlmostEqual(pairs['stats']['ratios']['decode'], 1.036062823)
        scan = report['scan']
        self.assertAlmostEqual(scan['cp12_end_vs_start_pct']['prefill'], 0.050082196)
        self.assertEqual(scan['fastest_alternative'], 'c4')
        self.assertTrue(scan['faster_than_both_cp12'])
        self.assertAlmostEqual(scan['seconds_to_prior_base'], 0.784165244)
        cp4 = scan['trials'][1]
        self.assertAlmostEqual(cp4['prefill_pct_vs_cp12'], 2.461212554)
        self.assertAlmostEqual(cp4['prefill_pct_vs_prior_base'], -0.937133783)
        self.assertEqual({r['peak_mib'] for r in scan['trials']}, {13774})

    def test_changed_index(self):
        with patch.dict(review.PINS, {'copies.manifest': '0' * 64}):
            with self.assertRaisesRegex(ValueError, 'changed receipt index'):
                review.pins()

    def test_changed_order_or_outcome(self):
        log = (review.COPIES / 'run.log').read_text()
        for old, new in [('c4 exit 0', 'c4 exit 1'), ('match c8 reference\n', ''),
                         ('again cp12', 'again cp4'), ('14:27:30', '14:25:35'),
                         ('c32 cp32', 'c8 cp8')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                review.order(log.replace(old, new))

    def test_replay_mismatch_or_bad_latency(self):
        ref = json.loads((review.COPIES / 'results/c12.jsonl').read_bytes())
        task = {k: ref[k] for k in ('n', 'budget', 'prompt')}
        ids = ref['ids'].copy()
        ids[0] ^= 1
        for key, value in [('ids', ids), ('ids', ids[:-1]), ('prompt', '0' * 64),
                           ('last', '0' * 64), ('n', 65536), ('budget', 256),
                           ('prefill_s', float('nan')), ('decode_s', 0)]:
            raw = json.dumps({**ref, key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                review.measure(raw, task, [ref])

    def test_missing_or_replaced_end_control(self):
        rows = [dict(name=name, blocks=n) for name, n in review.SCAN]
        for bad in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaisesRegex(ValueError, 'incomplete copy scan'):
                review.compare(bad, {})


if __name__ == '__main__':
    unittest.main()
