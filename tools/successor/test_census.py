"""Small exact controls for byte budgets, stable ranking and warm traffic."""
import unittest
import numpy as np

from census import choose, cache, load, SIZE, MIB


class TestCache(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(SIZE.sum(),12360*MIB)
        gains=np.array([[0,2,4],[2,1,0]])
        scores=np.array([[0,4,8],[2,2,0]])
        np.testing.assert_array_equal(choose(scores,gains,4),[[False,True,False],[True,False,False]])
        for x in (0,-1,10):
            self.assertRaises(ValueError,choose,scores,gains,x)

    def test_evictions(self):
        seq=[[0,1],[0,2],[2],[1,0]]
        np.testing.assert_array_equal(cache(seq,[3,3,2],6),[6,2,0,6])
        np.testing.assert_array_equal(cache(seq,[3,3,2],8),[6,2,0,0])
        self.assertRaises(ValueError,cache,seq,[3,3,2],2)

    def test_refuse_truncated_trace(self):
        from pathlib import Path
        self.assertRaises(ValueError,load,Path(__file__),None)


class TestTier(unittest.TestCase):
    def test_overflow_then_return(self):
        from placement import Slots
        # Four host experts. Two cache slots. The last two IDs always stay hot.
        s=Slots([0,1,2,3,4,5],2,4)
        self.assertEqual(s.visit([0,1,4]),([(0,1),(1,0)],0))
        self.assertEqual(s.visit([3,1,2,5,2]),([(3,1),(2,2)],1))
        self.assertEqual(s.visit([1,3,1]),([],0))
        self.assertEqual(s.visit([2]),([(2,0)],0))

    def test_bursts(self):
        from placement import Slots
        rng=np.random.default_rng(501)
        order=rng.permutation(256).tolist()
        for n in (1,17,45,67):
            s=Slots(order,n,70)
            backing=set(order[:70])
            hot=set(order[70:])
            resident={}
            for k in range(90):
                req=rng.integers(0,256,8*(1,64,128)[k%3]).tolist()
                copies,extra=s.visit(req)
                self.assertLessEqual(extra,n)
                self.assertEqual(len({v for _,v in copies}),len(copies))
                for key,dst in copies:
                    self.assertIn(key,backing)
                    resident[dst]=key
                self.assertTrue(set(req)<=hot|set(resident.values()))
                resident={i:k for i,k in resident.items() if i<70-n}
                self.assertEqual(resident,{i:k for k,i in s.live.items()})

    def test_replay_receipts(self):
        from transfers import summarize
        from pathlib import Path
        import tempfile
        import json
        d=Path(__file__).parent/'receipts'/'activation'
        report=json.loads((d/'transfers.json').read_text())
        self.assertEqual(report,summarize(d/'warm.json',d/'warm.csv'))
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp)/'truncated.csv'
            bad.write_bytes((d/'warm.csv').read_bytes().splitlines(keepends=True)[0])
            self.assertRaises(ValueError,summarize,d/'warm.json',bad)
