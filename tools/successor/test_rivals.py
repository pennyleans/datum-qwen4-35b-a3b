import copy
from pathlib import Path
import sys
import unittest

from rivals.physical import schedule,command,ARMS,DEPTHS
from rivals_inputs import answer
from rivals_review import compare,summarize
sys.path.insert(0,str(Path(__file__).resolve().parent/'rivals'))
from speculative import parse


class Comparisons(unittest.TestCase):
    def test_interleave(self):
        design=list(schedule())
        self.assertEqual(len(design),len(set(design)))
        for depth in DEPTHS:
            for arm in ARMS:
                places=[]
                for i in range(3):
                    names=[a for a,w,k in design if w==depth and k==f'p{depth}-{i}' and a in ARMS]
                    self.assertEqual(set(names),set(ARMS))
                    places.append(names.index(arm))
                self.assertEqual(sorted(places),[0,1,2])
                self.assertEqual(int(command(arm,depth,'4060')[3]),depth)

    def test_no_credit_after_stop(self):
        t=dict(group='code',expected={'pack':3})
        v=[b'(n+2)//3',b'0']
        self.assertTrue(answer(t,[0,248044,1],v)['correct'])
        self.assertFalse(answer(t,[1,248046,0],v)['correct'])

    def test_ordinary(self):
        row=dict(batch=64,cpu_moe=0,prefill=100,decode=90,ttft_s=1,peak_mib=12000,rss_mib=3500,
                 correct=True,recall=True,last='0'*64,choices='1'*64)
        arms={k:[row.copy() for i in range(3)] for k in (*ARMS,'gt1')}
        code={k:[True]*12 for k in arms}
        self.assertIsNone(summarize(arms['fit'][:-1]))
        for r in arms['stock']:r.update(prefill=80,decode=70)
        self.assertTrue(compare(arms,code)['stock']['stretch'])
        code['datum'][-1]=False
        self.assertFalse(compare(arms,code)['stock']['stretch'])
        del arms['fit'][0]
        self.assertNotIn('fit',compare(arms,code))
        arms['gt1'][1]['choices']='2'*64
        self.assertRaises(ValueError,compare,arms,code)

    def test_no_silent_draft_fallback(self):
        stats=dict(cache_n=0,prompt_n=14,predicted_n=3,draft_n=4,draft_n_accepted=2)
        events=[(.22,dict(tokens=[2])),(.3,dict(tokens=[5,6])),(.31,dict(stop=True,timings=stats))]
        self.assertEqual(parse(events,14,-3)['ttft_s'],.22)
        for wrong in [dict(cache_n=2),dict(prompt_n=1),dict(draft_n=0),dict(predicted_n=5)]:
            bad=copy.deepcopy(events)
            bad[-1][1]['timings'].update(wrong)
            self.assertRaises(ValueError,parse,bad,14,-3)
        self.assertRaises(ValueError,parse,events[:-1],14,-3)
