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
