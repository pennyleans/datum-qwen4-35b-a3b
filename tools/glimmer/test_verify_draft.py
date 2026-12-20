"""Checks for top-k proposal reporting and the natural/forced distinction."""
import unittest
from verify_draft import validate_round


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.row=dict(rounds=2,issued=30,accepted=17,tried=18,stop=4,
                      stop_s=0.3,stop_hits=2,stop_rounds=1,stop_tried=3,
                      decode_s=1,draft_s=0.2,verify_s=0.6,init_s=0.2)
        self.hist=[0]*16
        self.hist[2]=self.hist[15]=1

    def test_full(self):
        validate_round(self.row,self.hist,19,4)

    def test_last_proposal_at_cap(self):
        validate_round(self.row,self.hist,18,4)

    def test_bad_stop(self):
        for key, bad in [('accepted',19),('tried',17),('rounds',1),('stop_hits',4),
                         ('issued',31),('stop_s',0),('stop',7),('init_s',float('nan'))]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_round({**self.row,key:bad},self.hist,19,4)


if __name__=='__main__':
    unittest.main()
