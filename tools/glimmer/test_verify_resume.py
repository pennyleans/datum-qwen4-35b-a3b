from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from verify_resume import compare, digest


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.cold = d / 'base'
        self.resume = d / 'resume'
        self.args = (d/'prompts', self.cold, d/'targets', self.resume)
        self.write(self.cold, d/'prompts', 0, [([2], [8, 7, 6, 5])])
        self.trials = [([2], [8, 7, 6]), ([2, 8], [7, 6, 5])]
        self.update()

    def write(self, base, questions, restored, rows):
        with questions.open('w') as q, base.with_suffix('.ids').open('w') as out, \
                base.with_suffix('.log').open('w') as log:
            print('device=fake\nweights verified in 1 s', file=log)
            for xs, ys in rows:
                print(*xs, file=q)
                print(*ys, file=out)
                print(f'input={len(xs)} restored={restored} suffix={len(xs)-restored} '
                      f'generated={len(ys)} prompt_sha={digest(xs)} output_sha={digest(ys)} '
                      f'logits_sha={digest(xs)} top={ys[0]} margin=0 min_step=0 '
                      'restore_s=0 suffix_s=0 first_s=0 decode_s=0', file=log)
                print('margins', *([0]*len(ys)), file=log)

    def update(self):
        self.write(self.resume, self.args[2], 1, self.trials)

    def test_overlap(self):
        result = compare(*self.args)
        self.assertEqual((result['distinct_positions'], result['comparisons']), (4, 6))

    def test_wrong_suffix(self):
        self.trials[1][0][-1] = 3
        self.update()
        with self.assertRaisesRegex(ValueError, 'wrong branch'):
            compare(*self.args)

    def test_changed_margin(self):
        log = self.resume.with_suffix('.log')
        log.write_text(log.read_text().replace('margins 0 0 0', 'margins 0 1 0'))
        with self.assertRaisesRegex(ValueError, 'changed margin'):
            compare(*self.args)

    def test_changed_token(self):
        self.trials[1][1][-1] = 9
        self.update()
        with self.assertRaisesRegex(ValueError, 'changed output'):
            compare(*self.args)

    def test_missing_tail(self):
        self.trials.pop()
        self.update()
        with self.assertRaisesRegex(ValueError, 'missing output'):
            compare(*self.args)


if __name__ == '__main__':
    unittest.main()
