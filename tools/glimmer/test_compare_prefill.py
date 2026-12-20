import tempfile
from pathlib import Path
import unittest

from compare_prefill import compare, digest


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.inputs = d / 'questions.ids'
        self.inputs.write_text('7 8\n')
        self.ref, self.trial = d / 'a', d / 'b'
        self.save(self.ref)
        self.save(self.trial)

    def save(self, base, ids=(10, 11), logits='a'):
        base.with_suffix('.ids').write_text(' '.join(map(str, ids)) + '\n')
        base.with_suffix('.log').write_text(
            'device=test layers=52 batch=64\nweights verified in 1 s\n'
            f'input=2 generated={len(ids)} prefill_s=1 decode_s=1 prompt_tps=2 '
            f'decode_tps={len(ids)-1} prompt_sha={digest([7,8])} '
            f'logits_sha={logits * 64} output_sha={digest(ids)}\n')

    def report(self):
        return compare(self.inputs, self.ref, self.trial)

    def test_match(self):
        self.assertTrue(self.report()['exact'])

    def test_changed_logits(self):
        self.save(self.trial, logits='b')
        self.assertFalse(self.report()['exact'])

    def test_token_and_length(self):
        for seq in [(10, 9), (10, 11, 12)]:
            self.save(self.trial, seq)
            r = self.report()
            self.assertFalse(r['exact'])
            self.assertEqual(r['rows'][0]['first_difference'], len(seq)-1)

    def test_stale_file(self):
        self.trial.with_suffix('.ids').write_text('10 9\n')
        with self.assertRaises(ValueError):
            self.report()


if __name__ == '__main__':
    unittest.main()
