"""Exercise projection widths, row alignment, and pre-registered run order."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from columns import MODES, hist, occupancy, measurements
from hardware import LIVE
from narrow import trial_order, sequence


class ColumnTests(unittest.TestCase):
    def test_hist(self):
        h=hist([0,1,8,9,16,17,31,32,33,64,1024])
        self.assertEqual(h[32],36)
        self.assertEqual(h[1],2)
        self.assertEqual(h.sum(),43)
        for x in ([],[-1],[1025],[2.5]):
            self.assertRaises(ValueError,hist,x)

    def test_no_counts_cross_batch_or_layer(self):
        picks=np.broadcast_to(np.arange(8,dtype=np.uint8),(1,2048,40,8)).copy()
        full=occupancy(picks,128)
        self.assertEqual(full['skipped'],0)
        self.assertEqual(full['width_bins'],[0,0,2048*40*8//32])
        picks+=np.arange(2048,dtype=np.uint8)[None,:,None,None]*8
        small=occupancy(picks,128)
        self.assertEqual(small['width_bins'],[16*40*256,0,0])
        self.assertEqual(small['skipped'],.75)
        for bad in [picks[:,:,:39],picks.astype(int),picks[:,:2047]]:
            self.assertRaises(ValueError,occupancy,bad,128)
        self.assertRaises(ValueError,occupancy,picks,30)

    def test_timing_order(self):
        path=LIVE/'columns/split.csv'
        rows=path.read_text().splitlines()
        measurements(path,MODES)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'timings.csv'
            for fail in (rows[:-1],rows+[rows[-1]],rows[:1]+[rows[2],rows[1]]+rows[3:]):
                f.write_text('\n'.join(fail)+'\n')
                self.assertRaises(ValueError,measurements,f,MODES)

    def test_schedule(self):
        log=(LIVE/'5060/run.log').read_text()
        trial_order(log,1)
        for old,new in [('tier1 exit 0','tier1 exit 1'),('edit1.ids','edit0.ids'),
                        ('match base3 tier3',''),('panel finished 0',''),('batch 64','batch 128'),
                        ('tier1 tier','base1 base')]:
            self.assertIn(old,log)
            self.assertRaises(ValueError,trial_order,log.replace(old,new),1)
        self.assertRaises(ValueError,trial_order,log,2)
        self.assertEqual(len(list(sequence(0))),14)
