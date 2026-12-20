"""Fail closed on mixed inputs, replay drift, partial pairs and bad memory samples."""
import copy
import tempfile
import unittest
from pathlib import Path

from live_panel import check_pairs, repeated, meters, verify_files
from run import sha


class LiveTests(unittest.TestCase):
    def test_replay(self):
        a=dict(prompt='A',last='B',hits=0,loss_sum=1.0,ids=[20],n=1,budget=4)
        check_pairs([a],[dict(a,row=2)])
        for key in a:
            self.assertRaises(ValueError,check_pairs,[a],[dict(a,**{key:None})])
        self.assertRaises(ValueError,check_pairs,[a],[])

    def test_ordered_pairs(self):
        a=dict(peak_mib=15000,prefill=1000.,decode=70.,picks='ids',last='last')
        b=dict(a,peak_mib=12800,prefill=800.,decode=72.)
        runs=[[a,dict(b,prefill=2000.)]]+[[a,b] for _ in range(3)]
        result=repeated(runs)
        self.assertEqual(result['ratios']['prefill'],.8)
        self.assertEqual(result['saved_mib'],2200)
        self.assertRaises(ValueError,repeated,runs[:-1])
        bad=copy.deepcopy(runs)
        bad[1][1]['last']='different'
        self.assertRaises(ValueError,repeated,bad)

    def test_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'a.log').write_text('queued 0\n3 of 3 steps ran as one recorded graph\nup to 128 in a pass\n')
            (d/'a.csv').write_text('13270,3030\n'*10+'13722,2578\n')
            rows=[dict(ids=[3,2,1,0])]
            r=meters(d,'a',False,128,rows)
            self.assertEqual((r['peak_mib'],r['free_mib']),(13722,2578))
            self.assertRaises(ValueError,meters,d,'a',True,128,rows)
            self.assertRaises(ValueError,meters,d,'a',False,64,rows)
            self.assertRaises(ValueError,meters,d,'a',False,128,rows*2)
            (d/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in d.glob('a.*')))
            verify_files(d)
            (d/'a.csv').write_text('0,0\n')
            self.assertRaises(ValueError,verify_files,d)
            self.assertRaises(ValueError,meters,d,'a',False,128,rows)


class PhysicalEvidence(unittest.TestCase):
    def test_different_schedules(self):
        from hardware import LIVE,source
        from live_panel import schedule
        for name,key in [('4060','serial'),('4060-pipe','overlap'),('5070-retry','overlap')]:
            d=source(LIVE/name,name[:4],key)
            self.assertEqual(schedule(d),key)
            self.assertRaises(ValueError,source,LIVE/name,name[:4],'other')

    def test_matching_ids_do_not_override_logit_failure(self):
        import json
        from hardware import LIVE
        from live_panel import check_pairs
        def rows(card,key):
            data=(LIVE/card/'results'/(key+'.jsonl')).read_text().splitlines()
            return list(map(json.loads,data))
        trial=rows('5070-first','live')
        failed=rows('5070-first','control')
        self.assertEqual(len(failed),14)
        self.assertTrue(all(a['ids']==b['ids'] and a['last']!=b['last'] for a,b in zip(trial,failed)))
        self.assertRaisesRegex(ValueError,'last',check_pairs,trial,failed)
        check_pairs(trial,rows('5070-retry','control'))
        check_pairs(trial,rows('5070-retry','small'))

    def test_same_questions_when_batch_changes(self):
        import json
        from hardware import LIVE
        for a,b in [('4060/results/base0','4060-room/results/batch768'),
                    ('5070-retry/results/big96','5070-slim/results/slim')]:
            pair=[[json.loads((LIVE/(k+'.jsonl')).read_text())] for k in (a,b)]
            check_pairs(*pair)


class IdentityTests(unittest.TestCase):
    def test_immutable_profile(self):
        from run import check_placement,TARGETS,PLACEMENTS
        from hardware import LIVE
        from swe import label
        for profile,path in PLACEMENTS.items():
            files={k:v for v,k in (s.split() for s in (LIVE/path).read_text().splitlines())}
            def arm(binary,prefix,key):
                return dict(binary=files[binary],ptx=files[prefix+'/df_fwd.ptx'],
                            ptx80=files[prefix+'/df_fwd80.ptx'],kv=8,model=TARGETS['weights'],
                            table=TARGETS['table'],backend='cuda',batch=128,placement=key)
            base=arm('base','ptx8','control')
            new=arm(profile if profile in files else 'tier','ptx',profile)
            check_placement(base,new,profile)
            self.assertNotEqual(label(base),label(new))
            self.assertRaises(ValueError,check_placement,base,base,profile)
            for field in ('binary','ptx','ptx80','kv','batch','backend','table','model'):
                self.assertRaises(ValueError,check_placement,base,dict(new,**{field:None}),profile)

    def test_step_log(self):
        from replay_live import trace
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            record='decode 0 1 '+'f'*64+'\n'
            for lines in ('',record+record,record.replace('0 1','0 3'),record[:16]):
                (path/'key.log').write_text(lines)
                self.assertRaises(ValueError,trace,path,'key',[dict(ids=[8,3])])
            (path/'key.log').write_text(record)
            self.assertEqual(trace(path,'key',[dict(ids=[8,3])]),[(0,1,'f'*64)])


class CodingChecks(unittest.TestCase):
    def test_no_swapped_prompts_or_failed_verification(self):
        from code_live import check_prompts
        from run import PINS
        rows=[PINS[k+'/questions.ids']+'  '+k+'.ids\n' for k in ('december','read')]
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            log=d/'questions.log'
            manifest=d/'questions.sha'
            log.write_text('december.ids: OK\nread.ids: OK\n')
            manifest.write_text(''.join(rows))
            check_prompts(d)
            for bad in (rows[::-1],rows[:1],rows+rows,rows+[rows[1]]):
                manifest.write_text(''.join(bad))
                self.assertRaises(ValueError,check_prompts,d)
            manifest.write_text(''.join(rows))
            log.write_text('december.ids: OK\nread.ids: FAILED\n')
            self.assertRaises(ValueError,check_prompts,d)

    def test_trace_record_on_disk(self):
        import json
        from hardware import LIVE
        from replay_live import trace
        d=LIVE/'4060-trace/results'
        verify_files(d)
        a,b=[trace(d,k,list(map(json.loads,(d/(k+'.jsonl')).read_bytes().splitlines())))
             for k in ('base','tier')]
        self.assertEqual(a,b)
        self.assertEqual(len(a),246)


class LatencyChecks(unittest.TestCase):
    def test_missing_inconsistent_and_duplicate_timing(self):
        from latency import read_step
        line=('step split, ms per step as host inputs / queueing the launches / '
              'waiting for the card: 0.030 / 0.220 / 14.750\n')
        row=dict(n=65281,ids=[2]*256,decode_s=3.825)
        self.assertEqual(read_step(line,row)['wait'],14750)
        for bad in ('',line+line,line.replace('14.750','13.750')):
            self.assertRaises(ValueError,read_step,bad,row)
        self.assertRaises(ValueError,read_step,line,dict(row,ids=row['ids'][:-1]))

    def test_both_timing_summaries(self):
        import json
        from latency import LIVE,inspect
        expected=json.loads((LIVE/'latency.json').read_bytes())
        for key,schedule,batch in [('4060','serial',128),('5060','overlap',64)]:
            self.assertEqual(inspect(LIVE/key,key,schedule,batch),expected[key])
