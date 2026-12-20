"""The issue adapter must keep failed attempts, quarantine tests and refuse ambiguous edits."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from swe_context import eligible, rank
from swe_review import patch, apply_check, attempt
from compare_isolate import check_order, ARMS, KERNELS


class PatchChecks(unittest.TestCase):
    def setUp(self):
        self.files={'lib/x.py':'def fn():\n    return 1\n'}
        self.edit='FILE lib/x.py\n<<<<<<< SEARCH\n    return 1\n=======\n    return 2\n>>>>>>> REPLACE\n'

    def test_sources(self):
        for name in ('../foo.py','/root/foo.py','test.py','lib/x_test.py','docs/x.py',
                     'tests/util.py','bench/sample.py','foo\\a.py','bad\nname.py'):
            self.assertFalse(eligible(name))
        self.assertTrue(eligible('x/func.py'))
        result=rank({'x.py':'def abcdef(): pass\n','y.py':'def func(): pass\n'},'fix abcdef()')
        self.assertEqual(result[0][0],'x.py')

    def test_complete_unique_edit(self):
        diff,changed=patch(self.files,self.edit,self.files)
        self.assertEqual(changed['lib/x.py'],'def fn():\n    return 2\n')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            subprocess.run(['git','init','-q'],cwd=root,check=True)
            (root/'lib').mkdir()
            (root/'lib/x.py').write_text(self.files['lib/x.py'])
            subprocess.run(['git','add','lib/x.py'],cwd=root,check=True)
            tree=subprocess.check_output(['git','write-tree'],cwd=root,text=True).strip()
            self.assertTrue(apply_check(root/'.git',tree,diff))
            self.assertFalse(apply_check(root/'.git',tree,diff.replace('return 1','return 9')))
            self.assertEqual((root/'lib/x.py').read_text(),self.files['lib/x.py'])

    def test_refuse_inexact_and_hidden_targets(self):
        for invalid in (self.edit.replace('    return 1','return 1'),
                        self.edit.replace('lib/x.py','../x.py'),self.edit[:-12],
                        self.edit+self.edit,'extra\n'+self.edit,
                        self.edit.replace('return 2','return 1'),self.edit+'extra\n'):
            self.assertRaises(ValueError,patch,self.files,invalid,self.files)
        self.assertRaises(ValueError,patch,self.files,self.edit,set())
        multiple={'lib/x.py':'    return 1\n    return 1\n'}
        self.assertRaises(ValueError,patch,multiple,self.edit,self.files)

    def test_invalid_reply_still_has_one_prediction(self):
        row,diag=attempt(dict(instance_id='test',base_commit='a'),dict(ids=[0]),[b'bad'],
                         self.files,None,self.files)
        self.assertEqual(row['model_patch'],'')
        self.assertFalse(diag['applicable'])


class TimingOrder(unittest.TestCase):
    def test_no_selected_or_missing_arms(self):
        stamp='2026-12-20T10:33:00Z '
        lines=[stamp+'audit audit ptx 16384 128 sanity.ids']
        for k,order in [('A',ARMS),('B',ARMS[::-1])]:
            lines += [stamp+f'{a}{k} {a} {KERNELS[a]} 4096 64 generation.ids' for a in order]
        lines+=['panel finished 0','finished 0']
        check_order(lines)
        for bad in (lines[:1]+lines[2:],lines[:-1],lines[:7]+lines[6:],lines[:8]+lines[8:-2][::-1]+lines[-2:]):
            self.assertRaises(ValueError,check_order,bad)


class GlobalReferences(unittest.TestCase):
    def test_imports_closures_locals_and_builtins(self):
        from swe_review import missing
        source=('import math as m\ndef f(n):\n'
                '    x = abs(n)\n    def inner():\n        return m.sqrt(x) + offset\n'
                '    return inner()\n')
        self.assertEqual(missing(source),{'offset'})
        self.assertEqual(missing(source+'offset=2\n'),set())
        self.assertEqual(missing("def name(obj):\n    cls=type(obj)\n    return getattr(cls,'key',obj)\n"),set())


class EvidenceTests(unittest.TestCase):
    def test_pending_is_not_a_score(self):
        from swe import compare
        import json
        with tempfile.TemporaryDirectory() as tmp:
            spec=dict(agent='agent',judge='pending',max_turns=1,token_limit=1024,
                      time_limit_s=240,kv=8,table='table')
            p=Path(tmp)
            (p/'settings.json').write_text(json.dumps(spec))
            self.assertRaisesRegex(ValueError,'pending judge',compare,{},p,p)

    def test_posthoc_checks_are_separate(self):
        import json
        from hardware import LIVE
        from live_panel import verify_files
        path=LIVE/'swe'
        verify_files(path/'results')
        report=json.loads((path/'report.json').read_bytes())
        checks=json.loads((path/'smoke.json').read_bytes())['checks']
        self.assertEqual(report['judge'],'pending')
        self.assertEqual(report['original']['attempts'],report['resolved']['attempts'])
        self.assertEqual(len(checks),5)
        self.assertTrue(all(not row['unpatched']['passed'] and row['original']==row['resolved']
                            for row in checks.values()))
        self.assertEqual(sum(row['original']['passed'] for row in checks.values()),3)
        for row in checks.values():
            for case in row.values():
                if 'status' in case:
                    self.assertEqual(case['status'],'ok')

    def test_followup_timing_controls(self):
        from compare_follow import checked,decode_order,paired
        _,order,names=decode_order('fused')
        checked('fused','fused.sh',order)
        self.assertRaisesRegex(ValueError,'incomplete measurements',checked,'fused','fused.sh',order[:-1])
        self.assertRaisesRegex(ValueError,'different benchmark',checked,'fused','direct_panel.sh',order)
        self.assertRaises(ValueError,paired,{'resolve':[1,2],'tier':[2]})
        self.assertRaises(ValueError,paired,{'resolve':[],'tier':[]})
        self.assertRaises(ValueError,paired,{'resolve':[1],'tier':[0]})
        self.assertRaises(ValueError,paired,{'resolve':[1],'tier':[float('nan')]})
        self.assertEqual(paired({'resolve':[1,3],'tier':[2,3]})['tier']['median_ratio'],1.5)
        for panel in ('fused','direct','hit','combo'):
            _,_,names=decode_order(panel)
            arms=[a for _,a in names]
            self.assertEqual(arms,arms[::-1])

    def test_timing_archive(self):
        from compare_follow import SCRIPTS,checked,decode_order
        from hardware import LIVE
        from live_panel import check_pairs
        import json
        for key,script in SCRIPTS.items():
            audit,order,names=decode_order(key)
            d,_=checked(key,script,order)
            def load(path):
                return [json.loads(x) for x in path.read_text().splitlines()]
            expected=load(LIVE/'isolate/results/baseA.jsonl')
            for name,_ in names:check_pairs(load(d/(name+'.jsonl')),expected)
            check_pairs(load(d/(audit+'.jsonl')),load(LIVE/'4060-trace/results/base.jsonl'))
            self.assertEqual(json.loads((d.parent/'report.json').read_bytes())['steps'],len(names)*2048)

    def test_packed_groups(self):
        from hardware import LIVE
        from live_panel import check_pairs,verify_files
        import json
        d=LIVE/'groups/results'
        verify_files(d)
        def load(key):
            return [json.loads(x) for x in (d/(key+'.jsonl')).read_text().splitlines()]
        truth=load('baseA')
        self.assertEqual(truth[-1]['n'],65281)
        for key in ('baseB','resolveA','tierA','resolveB','tierB'):
            check_pairs(truth,load(key))
        self.assertEqual((LIVE/'edges.log').read_text().splitlines()[-1],
          'route_cases=768 choices=6144 prefill_cases=48 groups=8391 late=5879 rows=102624')
