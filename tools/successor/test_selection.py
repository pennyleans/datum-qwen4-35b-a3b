"""Check the timing design, control identity and partial-panel behavior."""
import json
from pathlib import Path
import tempfile
import unittest

from launch_review import order,report
from selection import DATA,evaluate,timing


class GridTests(unittest.TestCase):
    def test_archived(self):
        self.assertEqual(evaluate(),json.loads((DATA/'report.json').read_bytes()))

    def test_reject_incomplete_corrupt_or_reordered(self):
        header,*lines=(DATA/'dot.csv').read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'changed.csv'
            for wrong in [lines[:-1],lines+lines[:1],lines[::-1],
                          [lines[0].rsplit(',',1)[0]+',nan']+lines[1:]]:
                f.write_text('\n'.join([header]+wrong))
                self.assertRaises(ValueError,timing,f,2,True)

    def test_order(self):
        sample='''2026-12-20T10:00:00Z base0 base ctx 65536 batch 64 w65536.ids
base0 exit 0
2026-12-20T10:02:00Z tier0 tier ctx 65536 batch 64 w65536.ids
tier0 exit 0
match base0 tier0
panel finished 0'''
        order(sample,1,64)
        for wrong in [sample[:-2],sample.replace('10:02','10:00'),sample.replace('exit 0','exit 1'),
                      sample.replace('batch 64','batch 128')]:
            self.assertRaises(ValueError,order,wrong,1,64)

    def test_warmup_is_not_a_win(self):
        pair=[dict(prefill=1000,decode=100,last='h',picks='p',peak_mib=15800),
              dict(prefill=1100,decode=104,last='h',picks='p',peak_mib=13600)]
        self.assertIsNone(report('5060',[pair])['checks'])
        for n in (1,2,3,5):self.assertRaises(ValueError,report,'4060',[pair]*n)
        losses=[pair[0],dict(pair[1],prefill=999)]
        result=report('4060',[pair,losses,pair,losses])
        self.assertEqual(result['checks'],dict(memory=True,prefill=False,decode=True))
