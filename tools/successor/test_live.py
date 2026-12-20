"""Fail closed on mixed inputs, replay drift, partial pairs and bad memory samples."""
import copy
import tempfile
import unittest
from pathlib import Path

from live_panel import check_pairs, repeated, meters, verify_files
from run import sha


class LiveTests(unittest.TestCase):
    def test_replay(self):
        a=dict(prompt='A',last='B',hits=0,loss_sum=1.0,ids=[20],n=1,budget=4)
        check_pairs([a],[dict(a,row=2)])
        for key in a:
            self.assertRaises(ValueError,check_pairs,[a],[dict(a,**{key:None})])
        self.assertRaises(ValueError,check_pairs,[a],[])

    def test_ordered_pairs(self):
        a=dict(peak_mib=15000,prefill=1000.,decode=70.,picks='ids',last='last')
        b=dict(a,peak_mib=12800,prefill=800.,decode=72.)
        runs=[[a,dict(b,prefill=2000.)]]+[[a,b] for _ in range(3)]
        result=repeated(runs)
        self.assertEqual(result['ratios']['prefill'],.8)
        self.assertEqual(result['saved_mib'],2200)
        self.assertRaises(ValueError,repeated,runs[:-1])
        bad=copy.deepcopy(runs)
        bad[1][1]['last']='different'
        self.assertRaises(ValueError,repeated,bad)

    def test_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'a.log').write_text('queued 0\n3 of 3 steps ran as one recorded graph\nup to 128 in a pass\n')
            (d/'a.csv').write_text('13270,3030\n'*10+'13722,2578\n')
            rows=[dict(ids=[3,2,1,0])]
            r=meters(d,'a',False,128,rows)
            self.assertEqual((r['peak_mib'],r['free_mib']),(13722,2578))
            self.assertRaises(ValueError,meters,d,'a',True,128,rows)
            self.assertRaises(ValueError,meters,d,'a',False,64,rows)
            self.assertRaises(ValueError,meters,d,'a',False,128,rows*2)
            (d/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in d.glob('a.*')))
            verify_files(d)
            (d/'a.csv').write_text('0,0\n')
            self.assertRaises(ValueError,verify_files,d)
            self.assertRaises(ValueError,meters,d,'a',False,128,rows)


class PhysicalEvidence(unittest.TestCase):
    def test_different_schedules(self):
        from hardware import LIVE,source
        from live_panel import schedule
        for name,key in [('4060','serial'),('4060-pipe','overlap'),('5070-retry','overlap')]:
            d=source(LIVE/name,name[:4],key)
            self.assertEqual(schedule(d),key)
            self.assertRaises(ValueError,source,LIVE/name,name[:4],'other')

    def test_matching_ids_do_not_override_logit_failure(self):
        import json
        from hardware import LIVE
        from live_panel import check_pairs
        def rows(card,key):
            data=(LIVE/card/'results'/(key+'.jsonl')).read_text().splitlines()
            return list(map(json.loads,data))
        trial=rows('5070-first','live')
        failed=rows('5070-first','control')
        self.assertEqual(len(failed),14)
        self.assertTrue(all(a['ids']==b['ids'] and a['last']!=b['last'] for a,b in zip(trial,failed)))
        self.assertRaisesRegex(ValueError,'last',check_pairs,trial,failed)
        check_pairs(trial,rows('5070-retry','control'))
        check_pairs(trial,rows('5070-retry','small'))

    def test_same_questions_when_batch_changes(self):
        import json
        from hardware import LIVE
        for a,b in [('4060/results/base0','4060-room/results/batch768'),
                    ('5070-retry/results/big96','5070-slim/results/slim')]:
            pair=[[json.loads((LIVE/(k+'.jsonl')).read_text())] for k in (a,b)]
            check_pairs(*pair)
