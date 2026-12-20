import copy
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from compare import pairs, report, performance, likelihood, official
from grade import check, read_rows
from speed import assess
from run import TARGETS, paired, sha, PINS, INPUTS
from audit import cases, path_size, TASKS
from suite import job, splice, short_cases


class TestQualification(unittest.TestCase):
    def test_arithmetic(self):
        for group, _, key in short_cases(random.Random(211), 0):
            q = dict(group=group, expected=key)
            response = str(key)
            if group == 'code':
                response = f"-(-n*{key['a']}//{key['b']})"
            self.assertTrue(check(q,response)['correct'])
            self.assertFalse(check(q,'unknown')['correct'])

    def test_constrained_patch(self):
        parts, k = job(random.Random(18), 1)
        q = dict(group='edit-96K', expected=k)
        correct = f"(n*{k['scale']} + {k['offset']}) % {k['mod']}"
        for build, expr, flags in ((k['build'], correct, (True, True, True)),
                                   (k['build']+1, correct, (False, False, True)),
                                   (k['build'], 'n', (False, True, False))):
            r = check(q,json.dumps(dict(build=build, expr=expr)))
            self.assertEqual((r['correct'],r['recall'],r['patch']),flags)
        for expr in ('open("demo")', '2**300', 'n//0', 'n.__class__','lambda: n', 'True'):
            self.assertFalse(check(q,json.dumps(dict(build=k['build'],expr=expr)))['patch'])
        self.assertFalse(check(q,'{"expr":"n","expr":"n","build":0}')['correct'])

    def test_positions(self):
        self.assertEqual(len(splice([1]*9000,[[2],[3],[4],[5],[6]], 8000)),8000)
        self.assertRaises(ValueError, splice, [], [[1]]*5, 1000)

    def test_scores(self):
        self.assertRaises(ValueError, pairs, {'k':True},{'other':True})
        self.assertRaises(ValueError, pairs, {'k':1},{'k':0})
        self.assertEqual(pairs({'a':True,'b':False},{'a':False,'b':True})['losses'],['a'])
        with TemporaryDirectory() as d:
            p = Path(d)/'score.json'
            p.write_text(json.dumps(dict(he=dict(tasks=1,plus=0,per_task={'a':['fail','pass']}))))
            self.assertEqual(official(p,'he'),{'a':False})

    def test_truncation(self):
        row = dict(row=0,prompt='p',last='a'*64,n=4,budget=3,ids=[4,5],loss_sum=0,hits=0,
                   prefill_s=1., decode_s=.1)
        self.assertRaises(ValueError, read_rows, json.dumps(row), [row])
        row['ids'].append(248046)
        read_rows(json.dumps(row),[row])
        self.assertRaises(ValueError, read_rows, json.dumps(row), [row,row])
        self.assertRaises(ValueError, read_rows, json.dumps(dict(row,loss_sum=float('nan'))),[row])
        row.update(budget=0,ids=[],loss_sum=2,hits=2,group='prose')
        r = likelihood(dict(tasks=[row]),json.dumps(row),json.dumps(dict(row,loss_sum=3)))
        self.assertAlmostEqual(r['prose']['relative_pct'],50)
        self.assertEqual(r['overall']['predictions'],3)

    def test_speed(self):
        run = dict(host=1,device='4060 Ti',batch=128,ctx=65536,cache=8,prompt='p',
                   prompt_tokens=65281,steps=255,total_mib=16380,driver='d',
                   trials=[dict(prefill=2,decode=1,picks='x',peak_mib=15876) for _ in range(4)])
        test = copy.deepcopy(run)
        test['trials'][0]['decode']=0.2
        self.assertTrue(performance(run,test)['no_slowdown'])
        test['trials'][2]['decode']=test['trials'][3]['decode']=0.97
        self.assertFalse(performance(run,test)['no_slowdown'])
        self.assertRaises(ValueError,performance,run,dict(test,ctx=131072))

    def test_10bit(self):
        import numpy as np
        from pack10 import pack, unpack, vector_pack, vector_unpack
        q = np.arange(1024).reshape(-1,64)
        rng = np.random.default_rng(27)
        for x in [q,rng.permutation(q.ravel()).reshape(q.shape)]:
            blob = pack(x)
            self.assertEqual(blob.nbytes, 16*80)
            self.assertTrue(np.array_equal(unpack(blob), x))
        for x in (q+1,q-1,q.astype(float),q[:,:63]):
            self.assertRaises(ValueError, pack, x)

        for bits in (8,9,10):
            n=1<<bits
            ids=rng.permutation(n).reshape(-1,64)
            raw=vector_pack(ids,bits)
            self.assertEqual(raw.shape[1],8*bits)
            self.assertTrue(np.array_equal(vector_unpack(raw,bits),ids))
            self.assertRaises(ValueError,vector_pack,ids+1,bits)

    def test_swe(self):
        from swe import graded,by_id
        task=dict(instance_id="a",base_commit="b")
        tasks=by_id([task])
        row=dict(task,model_patch="patch")
        results=by_id([dict(instance_id="a",model_name_or_path="run",resolved=True)])
        self.assertEqual(graded(tasks,by_id([row]),results,"run"),{"a":True})
        self.assertRaises(ValueError,by_id,[row,row])
        self.assertRaises(ValueError,graded,tasks,by_id([row]),{},"run")
        self.assertRaises(ValueError,graded,tasks,by_id([row]),results,"wrong")
        for bad in (dict(row,model_patch=''),dict(row,base_commit='x')):
            self.assertRaises(ValueError,graded,tasks,by_id([bad]),results,"run")

    def test_strict(self):
        score=check(dict(group='math',expected=7),'**7**')
        self.assertEqual(score,dict(content=True,correct=False))
        self.assertFalse(check(dict(group='instructions',expected=[1]),'[true]')['correct'])
        for i,expr in enumerate(('(n*{a}+{b}-1)//{b}','(60*n+{b})//{a}','(-n*{a})%{b}',
                                 '({b}+n*{c})%{a}','((n+{c}+{a}-1)//{a})*{a}',
                                 'n//{a}*{b}+n%{a}*{c}')):
            _,_,key=list(short_cases(random.Random(i),i))[-1]
            q=dict(group='code',expected=key)
            self.assertTrue(check(q,expr.format(**key))['correct'])
            self.assertFalse(check(q,'n')['correct'])

    def test_contest(self):
        self.assertEqual(path_size([[0]]),1)
        self.assertEqual(path_size([[3,2],[2,4]]),3)
        self.assertEqual(path_size([[1,2],[2,4]]),-1)
        for name in TASKS:
            self.assertGreater(len(list(cases(name))),5)
        self.assertEqual(dict(cases('abc487_b'))['50 100'],'-1')
        self.assertEqual(dict(cases('abc488_c'))['5\n10001'],'1')

    def test_paired_weights(self):
        with TemporaryDirectory() as d:
            paths=[]
            for backend,binary,model in [('cuda','g',TARGETS['weights']),('cuda','g','new'),('cpu','c','new')]:
                p=Path(d)/str(len(paths))
                p.mkdir()
                paths.append(p)
                batches={}
                for split in ('dev','g0'):
                    raw=p/(split+'.jsonl')
                    raw.write_text('raw')
                    batches[split]=dict(output=sha(raw),questions=PINS[INPUTS[split]],
                                        ctx=2048 if split=='g0' else 131072)
                (p/'run.json').write_text(json.dumps(dict(backend=backend,binary=binary,model=model,
                    table=TARGETS['table'],kv=8,batches=batches)))
            paired(*paths,'dev')
            self.assertRaises(ValueError,paired,paths[0],paths[0],None,'dev')
            self.assertRaises(ValueError,paired,paths[0],paths[1],paths[1],'dev')
            (paths[2]/'g0.jsonl').write_text('changed')
            self.assertRaises(ValueError,paired,*paths,'dev')

    def test_capacity(self):
        def rec(w,baseline=False):
            peak=15900 if baseline else 13800
            t=dict(prefill=351,decode=65,picks='x',last='l',peak_mib=peak,
                   prompt=w-255,steps=255,free_mib=16384-peak)
            return dict(host=1,device='RTX 4060 Ti',driver='d',total_mib=16384,batch=64,cache=8,
                prompt=str(w),prompt_tokens=w-255,ctx=w,steps=255,binary='g',ptx='p',table=TARGETS['table'],
                model=TARGETS['weights'] if baseline else 'new',trials=[t.copy() for _ in range(4)])
        data=dict(reference=rec(65536,True),candidate=rec(65536))
        data.update({str(k):rec(k) for k in (98304,131072)})
        self.assertTrue(all(assess(data)['checks'].values()))
        data['98304']['trials'][0]['free_mib']=500
        self.assertFalse(assess(data)['checks']['headroom'])
        data['131072']['trials'][0]['prompt']-=1
        self.assertRaises(ValueError,assess,data)

    def test_split_guard(self):
        r = dict(split='dev',version=1,pilot=True,questions='q',keys='k',rows=[])
        self.assertRaises(ValueError,report,r,dict(r,split='confirm'))


if __name__ == '__main__':
    unittest.main()
