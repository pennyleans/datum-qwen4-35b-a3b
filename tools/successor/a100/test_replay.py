import json
import tempfile
from pathlib import Path
import unittest
import replay


class Replay(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.q=replay.prompt('2 4 1 2')
        self.path=Path(self.tmp.name)/'arm.jsonl'
        self.row=dict(row=0,n=2,prompt=self.q[2],last='c'*64,ids=[77,248046],budget=4,
                      prefill_s=0.1,decode_s=0.1,hits=0,loss_sum=0)

    def read(self,**fields):
        self.path.write_text(json.dumps(dict(self.row,**fields))+'\n')
        return replay.rows(self.path,[self.q])

    def test_prompt(self):
        self.assertEqual(self.read(),[self.row])
        self.assertNotEqual(self.q,replay.prompt('2 4 2 1'))
        with self.assertRaises(ValueError):
            replay.prompt('2 4 1')

    def test_early_and_late(self):
        for ids in ([],[77],[248046,77],[77,248044,248044],[1,2,3,4,5],[True,248044]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.read(ids=ids)
        self.read(ids=[1,2,3,4])

    def test_first_difference(self):
        lhs=self.read()
        self.assertIsNone(replay.compare(lhs,self.read(decode_s=3.3)))
        self.assertEqual(replay.compare(lhs,self.read(ids=[77,3,248046]))['offset'],1)
        self.assertEqual(replay.compare(lhs,self.read(last='a'*64))['field'],'last')
        self.assertTrue(replay.compare(lhs,[]))

    def test_bad_rows(self):
        for k,v in dict(last=None,budget=-4,n=5,prompt='d'*64,decode_s=0.0,prefill_s=float('nan'),
                        hits=1,loss_sum=0.2).items():
            with self.subTest(key=k), self.assertRaises(ValueError):
                self.read(**{k:v})


if __name__ == '__main__':
    unittest.main()
