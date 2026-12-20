"""The copy-grid screen uses six different host binaries and the joint CUDA modules."""
import unittest
from unittest.mock import patch

import run


class CopyPlacementTests(unittest.TestCase):
    def setUp(self):
        live = run.HERE / 'receipts/live'
        def files(name):
            return {k:v for v,k in (line.split() for line in (live / name).read_text().splitlines())}
        self.pins = files('cpconfirm.manifest')
        joint = files('joint.manifest')
        self.assertEqual(self.pins['cp12'], joint['tier'])
        self.assertEqual(self.pins['cp4'], files('copies.manifest')['cp4'])
        self.base = dict(binary=joint['base'], ptx=joint['ptx8/df_fwd.ptx'],
                         ptx80=joint['ptx8/df_fwd80.ptx'], kv=8, backend='cuda',
                         model=run.TARGETS['weights'], table=run.TARGETS['table'], batch=128)
        self.trial = dict(self.base, ptx=joint['ptx/df_fwd.ptx'], ptx80=joint['ptx/df_fwd80.ptx'])

    def test_distinct_hosts(self):
        for i in range(1, 7):
            key = f'cp{i}'
            self.assertIn(key, run.PLACEMENTS)
            trial = dict(self.trial, binary=self.pins[key])
            run.check_placement(self.base, trial, key)
            for other in ('base','cp1','cp2','cp3','cp4','cp5','cp6','cp12'):
                if other != key:
                    with self.subTest(placement=key, substituted=other):
                        wrong = dict(trial, binary=self.pins[other])
                        self.assertRaises(ValueError, run.check_placement, self.base, wrong, key)
            self.assertRaises(ValueError, run.check_placement, self.base, trial, 'joint')
        for key in ('cp0','cp7','cp12','cp01','cp'):
            self.assertRaises(ValueError, run.check_placement, self.base, self.trial, key)

    def test_control_and_trial(self):
        trial = dict(self.trial, binary=self.pins['cp2'])
        for side in (0,1):
            rows = [self.base,trial]
            for k in ('model','table','binary','ptx','ptx80','backend','kv','batch'):
                changed = [r.copy() for r in rows]
                del changed[side][k]
                self.assertRaises(ValueError, run.check_placement, *changed, 'cp2')
            for k,v in [('binary',rows[1-side]['binary']),('ptx',rows[1-side]['ptx']),
                        ('ptx80',rows[1-side]['ptx80']),('backend','cpu'),('kv',8.0),
                        ('batch',128.0),('batch',64),('model','0'*64),('table','0'*64),
                        ('placement','cp3')]:
                with self.subTest(side=side, field=k, value=v):
                    changed = [r.copy() for r in rows]
                    changed[side][k] = v
                    self.assertRaises(ValueError, run.check_placement, *changed, 'cp2')

    def test_manifest_identity(self):
        path = run.HERE / 'receipts/live/cpconfirm.manifest'
        changed = path.read_bytes().replace(self.pins['cp2'].encode(), self.pins['cp1'].encode())
        wrong = dict(self.trial, binary=self.pins['cp1'])
        with patch.object(run.Path, 'read_bytes', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'manifest'):
                run.check_placement(self.base, wrong, 'cp2')
