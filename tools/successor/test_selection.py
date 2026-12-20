"""Check the timing design, control identity and partial-panel behavior."""
import json
from pathlib import Path
import tempfile
import unittest

from launch_review import order,report
from selection import DATA,evaluate,timing


class GridTests(unittest.TestCase):
    def test_archived(self):
        self.assertEqual(evaluate(),json.loads((DATA/'report.json').read_bytes()))

    def test_reject_incomplete_corrupt_or_reordered(self):
        header,*lines=(DATA/'dot.csv').read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'changed.csv'
            for wrong in [lines[:-1],lines+lines[:1],lines[::-1],
                          [lines[0].rsplit(',',1)[0]+',nan']+lines[1:]]:
                f.write_text('\n'.join([header]+wrong))
                self.assertRaises(ValueError,timing,f,2,True)

    def test_order(self):
        sample='''2026-12-20T10:00:00Z base0 base ctx 65536 batch 64 w65536.ids
base0 exit 0
2026-12-20T10:02:00Z tier0 tier ctx 65536 batch 64 w65536.ids
tier0 exit 0
match base0 tier0
panel finished 0'''
        order(sample,1,64)
        for wrong in [sample[:-2],sample.replace('10:02','10:00'),sample.replace('exit 0','exit 1'),
                      sample.replace('batch 64','batch 128')]:
            self.assertRaises(ValueError,order,wrong,1,64)

    def test_warmup_is_not_a_win(self):
        pair=[dict(prefill=1000,decode=100,last='h',picks='p',peak_mib=15800),
              dict(prefill=1100,decode=104,last='h',picks='p',peak_mib=13600)]
        self.assertIsNone(report('5060',[pair])['checks'])
        for n in (1,2,3,5):self.assertRaises(ValueError,report,'4060',[pair]*n)
        losses=[pair[0],dict(pair[1],prefill=999)]
        result=report('4060',[pair,losses,pair,losses])
        self.assertEqual(result['checks'],dict(memory=True,prefill=False,decode=True))

    def test_no_splicing_the_best_scores(self):
        from compact_report import MACHINES,CHECKS,verdict
        main={d:{k:True for k in CHECKS} for d in MACHINES}
        follow={d:dict(memory=True,prefill=True,decode=True) for d in MACHINES}
        self.assertRaises(ValueError,verdict,main,follow)
        follow['5060']=None
        main['4060']['prefill']=False
        result=verdict(main,follow)
        self.assertEqual(result['compact_failures'],{'prefill':['4060']})
        self.assertFalse(result['thin_capacity_checked'])
        self.assertEqual(result['thin_unmeasured'],['5060'])
        self.assertFalse(result['confirmation_included'])
        self.assertFalse(result['independent_backend_included'])
        main['4060']['prefill']=1
        self.assertRaises(ValueError,verdict,main,follow)

    def test_failed_control_is_not_a_pair(self):
        from no_fit import allocation,interruption,LIVE
        root=LIVE/'5070-nebraska'
        log=(root/'run.log').read_text()
        interruption(log)
        self.assertRaises(ValueError,interruption,log.replace('base0 exit 3','base0 exit 0'))
        failed=(root/'results/base0.log').read_text()
        self.assertEqual(allocation(failed)['short'],56885248)
        for bad in [failed.replace('388104192','444989440'),failed.replace('cuMemAlloc','upload'),
                    failed.replace('388104192','-1')]:
            self.assertRaises(ValueError,allocation,bad)

    def test_allocator_bounds(self):
        from placement_audit import ledger,LAYOUT,held,reconcile,compare
        data=LAYOUT.read_bytes()
        expected=ledger(data)
        self.assertEqual(expected['net'],2221536128)
        self.assertRaises(ValueError,ledger,data[:-1])
        result=reconcile('narrow')
        self.assertEqual(result,json.loads((DATA/'narrow-memory.json').read_bytes()))
        self.assertTrue(all(v['above_target'] for v in result['devices'].values()))
        trial=DATA.parent/'4060-iowa-narrow/results'
        text=(trial/'tier0.log').read_text()
        self.assertRaises(ValueError,held,text+text,expected)
        self.assertRaises(ValueError,held,text.replace('metadata=330880','metadata=0'),expected)
        self.assertRaises(ValueError,held,text,None)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for arm in ('tier','base'):
                for ext in ('log','csv'):
                    file=arm+'0.'+ext
                    (folder/file).write_bytes((trial/file).read_bytes())
            self.assertTrue(compare(folder,expected,1)['above_target'])
            (folder/'tier0.log').write_text(text.replace('13.07 GiB held','13.03 GiB held'))
            self.assertRaises(ValueError,compare,folder,expected,1)
            (folder/'tier0.log').write_text(text)
            (folder/'tier0.csv').write_text('3, 15555\n'*100)
            self.assertRaises(ValueError,compare,folder,expected,1)

    def test_empty_group_experiment(self):
        from trim_audit import ROOT,summarize
        trials=summarize()
        self.assertEqual(trials,json.loads((ROOT/'report.json').read_bytes()))
        self.assertTrue(all(t['down2']['ratio']<1 for t in trials))

    def test_joint(self):
        from selection import evaluate_joint
        root=DATA.parent/'joint'
        self.assertEqual(evaluate_joint(),json.loads((root/'report.json').read_bytes()))
        self.assertRaises(ValueError,timing,root/'first.csv',2,True)
        self.assertRaises(ValueError,timing,DATA/'dot.csv',2,True,joint=True)

    def test_joint_schedule(self):
        from joint_review import pins,plan,order
        pins()
        events=[('2026-12-20T10:%02d:00Z '%i if ' ctx ' in row else '')+row
                for i,row in enumerate(plan())]
        text='\n'.join(events)
        order(text)
        for bad in [text.replace('match live control','match live live'),text[:-2],
                    text.replace('batch 64','batch 128'),text.replace('10:03:00','10:00:00')]:
            self.assertRaises(ValueError,order,bad)

    def test_cpu_coverage_boundary(self):
        from coverage_live import reaches
        for n,ids,expected in [(2051,[],False),(2052,[],True),(2051,[9],False),(2051,[9,1],True)]:
            self.assertEqual(reaches(dict(n=n,ids=ids)),expected)

    def test_retained_physical_runs(self):
        from hardware import LIVE,source,MACHINES
        from joint_review import order
        from placement_audit import reconcile
        root=LIVE/'5070-joint'
        source(root,'5070','joint')
        order((root/'run.log').read_text())
        summary=json.loads((LIVE/'compact.json').read_bytes())
        for name in ('compact','thin'):
            self.assertEqual(reconcile(name),summary['memory'][name])
        self.assertEqual(set(summary['devices']),set(MACHINES))
        self.assertFalse(summary['status']['confirmation_included'])
        self.assertTrue(summary['unresolved_arizona'])
        self.assertTrue(json.loads((root/'report.json').read_bytes())['screen_only'])

    def test_boundary(self):
        from boundary import ARMS,N,STEPS,parity
        row=dict(n=N,ids=[2]*(STEPS+1),budget=-1-STEPS,prompt='a'*64,last='b'*64,hits=0,loss_sum=0)
        traces={k:[(0,i,'c'*64) for i in range(1,1+STEPS)] for k in ARMS[2:]}
        answers={k:[row] for k in ARMS}
        data=parity(answers,traces)
        self.assertEqual((data['first_pool_count'],data['last_pool_count']),(513,521))
        self.assertFalse(data['quality_score'])
        self.assertRaises(ValueError,parity,dict(answers,tier=[dict(row,last='f'*64)]),traces)
        self.assertRaises(ValueError,parity,answers,{'trace-tier':traces['trace-tier']})
        partial=traces['trace-cpu'][:-1]
        self.assertRaises(ValueError,parity,answers,{k:partial for k in traces})
        traces['trace-cpu'][-1]=(0,STEPS,'e'*64)
        self.assertRaises(ValueError,parity,answers,traces)

    def test_combined_verdict(self):
        from hardware import MACHINES
        from joint_batch import verdict
        from review_live import CHECKS
        data={d:dict(schedule='joint',edit=dict(rotation=i),paired_batch=64 if i else 128,
                     stats=dict(saved_mib=2106),checks=dict.fromkeys(CHECKS,True))
              for i,d in enumerate(MACHINES)}
        memory=dict(schedule='joint',devices={
            d:dict(pairs=4,above_target=True,sampled_saved_mib=2106) for d in MACHINES})
        self.assertTrue(verdict(data,memory)['physical_checks_passed'])
        data['4060']['checks']['prefill']=False
        memory['devices']['5070']['above_target']=False
        self.assertEqual(verdict(data,memory)['failed'],dict(prefill=['4060'],allocator=['5070']))
        self.assertRaises(ValueError,verdict,data,dict(memory,schedule='compact'))
        data['4060']['checks']['prefill']=1
        self.assertRaises(ValueError,verdict,data,memory)
        data['4060']['checks']['prefill']=True
        data['5060']['paired_batch']=128
        self.assertRaises(ValueError,verdict,data,memory)
        del data['5060']
        self.assertRaises(ValueError,verdict,data,memory)
