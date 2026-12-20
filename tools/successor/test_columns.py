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


class UnfoldTests(unittest.TestCase):
    def test_replay(self):
        from unfold import micro
        d=LIVE/'columns'
        self.assertEqual(micro(d)['down']['early']['registers'],48)
        rows=(d/'graph.csv').read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            (dest/'graph.sha').write_bytes((d/'graph.sha').read_bytes())
            for bad in (rows[1:],rows[:1]+[rows[2],rows[1]]+rows[3:],
                        rows[:1]+['0,0,0,nan,4096,40']+rows[2:]):
                (dest/'graph.csv').write_text('\n'.join(bad))
                self.assertRaises(ValueError,micro,dest)

    def test_order(self):
        from unfold import verify_order
        text='''2026-12-20T11:10:00Z audit audit newptx 16384 128 sanity.ids
2026-12-20T11:11:00Z baseA base ptx8 4096 64 generation.ids
2026-12-20T11:12:00Z tierA tier ptx 4096 64 generation.ids
match baseA tierA
2026-12-20T11:13:00Z nibA tier newptx 4096 64 generation.ids
match baseA nibA
2026-12-20T11:14:00Z nibB tier newptx 4096 64 generation.ids
match baseA nibB
2026-12-20T11:15:00Z tierB tier ptx 4096 64 generation.ids
match baseA tierB
2026-12-20T11:16:00Z baseB base ptx8 4096 64 generation.ids
match baseA baseB
panel finished 0'''
        verify_order(text)
        for old,new in [('newptx','ptx'),('tierA','tierB'),('match baseA nibB',''),('finished 0','finished 1')]:
            self.assertRaises(ValueError,verify_order,text.replace(old,new))


class DriftTests(unittest.TestCase):
    def test_id_or_logit_drift_alone_fails(self):
        from narrow import differences
        row=dict(n=8,budget=4,loss_sum=0.0,hits=0,ids=[5,8,11],last='b',prompt='p')
        self.assertEqual(differences([row],[row]),{})
        drift=differences([dict(row,last='c')],[row])
        self.assertTrue(drift)
        self.assertEqual(drift['changed_ids'],0)
        self.assertIsNone(drift['first_changed'])
        for ids in ([5,9,11],[5]):
            drift=differences([dict(row,ids=ids)],[row])
            self.assertEqual(drift['first_changed'],1)
            self.assertEqual(drift['changed_ids'],1 if len(ids)==3 else 2)
        self.assertRaises(ValueError,differences,[dict(row,prompt='x')],[row])


class TraceTests(unittest.TestCase):
    def test_boundaries(self):
        from pass_state import stamps,compare
        lines=['pass 255 256 '+'1'*64,'pass 256 1 '+'2'*64]
        first=stamps(lines,257)
        second=stamps([lines[0],'pass 256 1 '+'0'*64],257)
        self.assertEqual(compare(first,second)['first_end'],256)
        for bad in (lines[::-1],lines[:1],lines*2,lines+['pass 9 0 '],[]):
            self.assertRaises(ValueError,stamps,bad,257)


class DevelopmentTests(unittest.TestCase):
    def test_reset_counts_even_if_text_is_unchanged(self):
        from development import compare_set
        row=dict(n=8,budget=4,loss_sum=0.0,hits=0,ids=[5,8,11],last='b',prompt='p')
        for a,b in [([row],[]),([],[]),([row],[row,row])]:
            self.assertRaises(ValueError,compare_set,a,b)
        self.assertEqual(compare_set([row,row],[row,row]),{})
        self.assertEqual(set(compare_set([row,dict(row,last='d')],[row,row])),{'1'})


class ReviewTests(unittest.TestCase):
    def test_repeat_cannot_replace_interruption(self):
        from review_live import DEVICES,CHECKS,verdict
        all_ok={k:dict(checks={c:True for c in CHECKS}) for k in DEVICES}
        dev=dict(exact=True)
        for bad in ({},{'qualified':True},{'qualified':False,'mismatches':{}}):
            self.assertRaises(ValueError,verdict,all_ok,bad,dev)
        az=dict(qualified=False,mismatches={'base2':1})
        self.assertEqual(verdict(all_ok,az,dev)['unresolved_replays'],{'4060-arizona':['base2']})
        all_ok['5060']['checks']['decode']=False
        self.assertEqual(verdict(all_ok,az,dev)['failed'],{'decode':['5060']})
        del all_ok['5070']['checks']['exact']
        self.assertRaises(ValueError,verdict,all_ok,az,dev)
