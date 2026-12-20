"""The replay comparison must distinguish token and full-score mismatches."""
import unittest

from metal_review import compare


class Compare(unittest.TestCase):
    def setUp(self):
        self.row=dict(ids=[43,7,8,5],prompt='1'*64,last='2'*64,n=130817,budget=-4)

    def test_reference(self):
        compare(self.row,dict(self.row,prefill_s=1.1),'fixture')

    def test_failure_position_is_one_based(self):
        with self.assertRaisesRegex(ValueError,'first different choice 2, expected 7, got 1'):
            compare(self.row,dict(self.row,ids=[43,1,6,9]),'fixture')

    def test_other_evidence(self):
        for field,value in [('last','3'*64),('n',130816),('budget',4),
                            ('ids',[43,7,8]),('prompt','3'*64)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(self.row,dict(self.row,**{field:value}),'fixture')


if __name__=='__main__':
    unittest.main()
