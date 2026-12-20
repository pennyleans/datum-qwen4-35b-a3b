"""Check the traffic bound against all choices of cache contents on tiny traces."""
from itertools import combinations,product
import unittest

from reuse import policy,future_floor


def subsets(ids,n):
    for k in range(min(n,len(ids))+1):
        yield from map(frozenset,combinations(ids,k))


def all_evictions(passes,n,warm):
    seen={e for pos,ids in passes if pos<warm for e in ids}
    states={s:0 for s in subsets(seen,n)}
    for pos,ids in passes:
        if pos<warm:continue
        new={}
        for prev,cost in states.items():
            now=cost+len(set(ids)-prev)
            for nxt in subsets(prev.union(ids),n):
                new[nxt]=min(new.get(nxt,10**6),now)
        states=new
    return min(states.values())


class ReuseTests(unittest.TestCase):
    def test_floor(self):
        choices=((0,),(1,),(2,),(2,0),(1,2))
        for pattern in product(choices,repeat=4):
            trace=list(enumerate(pattern))
            for n in (1,2):
                for warm in (0,2):
                    opt=all_evictions(trace,n,warm)
                    self.assertEqual(future_floor(trace,n,warm),opt)
                    for bonus in (0,2):
                        self.assertGreaterEqual(policy(trace,n,warm,bonus),opt)

    def test_protect_hits(self):
        # The first miss uses scratch when all resident slots are requested.
        trace=[(0,(2,)),(1,(0,2)),(2,(2,))]
        self.assertEqual(policy(trace,1,1,0),1)
        # A repeat hit with a bonus survives two intervening arrivals.
        trace=list(enumerate(((0,),(0,),(1,),(2,),(0,))))
        self.assertEqual(policy(trace,2,2,0),3)
        self.assertEqual(policy(trace,2,2,8),2)
