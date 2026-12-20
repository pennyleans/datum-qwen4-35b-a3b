"""Regression cases for the archival checker. No device or weights needed."""
import unittest
from verify_panel import prove
from ask import final


class ProofTest(unittest.TestCase):
    def test_integer_arithmetic(self):
        for expr in ['(51*n+17-1)//17','(51*n+16)//17','n*3','3*n']:
            self.assertTrue(prove('def capacity(n): return '+expr, 'capacity', 3))

    def test_off_by_one(self):
        for expr in ['(51*n+17)//17','(51*n-1)//17','n+2']:
            self.assertFalse(prove('def capacity(n): return '+expr, 'capacity', 3))

    def test_no_execution(self):
        for src in ['def capacity(n): return 1/0', 'def capacity(n): return 3*n if n else bad()',
                    'def wrong(n): return n*3', 'def capacity(n): return int(3*n)',
                    'def capacity(n): return n*n', 'def capacity(n): return n*3\nprint(1)',
                    '@x\ndef capacity(n): return n*3', 'def capacity(n=x()): return 3*n']:
            with self.assertRaises(ValueError):
                prove(src, 'capacity', 3)

    def test_fail_closed(self):
        for ids in [[328,76976,200023,1], [200001], [1,200001], [200001,200008],
                    [328,76976,200023,200091,200001]]:
            with self.assertRaises(ValueError):
                final(ids, None)


if __name__ == '__main__':
    unittest.main()
