"""Exercise paired, single-request diagnostic captures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spot import compare, evaluate, grid, prompt

PROBE=Path(__file__).resolve().parent/'receipts/live/spots'


class Spots(unittest.TestCase):
    def test_tiny(self):
        args=(PROBE/'short.ids',13,73,8,PROBE/'rows-base32.log',PROBE/'rows-base64.log')
        for b in (32,64):
            result=evaluate(*args,control=PROBE/f'base{b}.jsonl')
            self.assertTrue(result['outputs_match'])
            self.assertEqual((result['samples'],result['differences']),(480,0))
        self.assertRaises(ValueError,evaluate,*args[:-1],PROBE/'rows-base32.jsonl')
        self.assertRaises(ValueError,evaluate,args[0],13,74,*args[3:])

    def test_order_and_drift(self):
        lines=[f'spot {i} {l} '+('a'*64) for i in (7,8) for l in (0,1)]
        a=grid(lines,7,9,2)
        b=grid(reversed(lines),7,9,2)
        self.assertEqual(compare(a,b)['differences'],0)
        b[7,1]='b'*64
        b[8,0]='c'*64
        self.assertEqual(compare(a,b),dict(samples=4,differences=2,
                                         earliest_position=(7,1),lowest_layer=0))
        for invalid in [lines+lines[:1],lines[1:],lines+['spot 9 0 '+'a'*64],lines+['spot 6 X']]:
            self.assertRaises(ValueError,grid,invalid,7,9,2)
        del b[7,1]
        self.assertRaises(ValueError,compare,a,b)

    def test_one_prompt(self):
        with TemporaryDirectory() as scratch:
            p=Path(scratch)/'two.ids'
            p.write_bytes((PROBE/'short.ids').read_bytes()*2)
            self.assertRaises(ValueError,prompt,p)
