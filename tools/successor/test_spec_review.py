"""Synthetic joint captures. Never load weights or run a server."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rivals.physical import CLIENT, DEPTHS, THREADS, command
from spec_review import command as server_command, read_data, review


def write(path, value):
    path.write_text(json.dumps(value))


class SpecReview(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out, self.spec = self.root/'outputs', self.root/'spec'
        self.out.mkdir()
        self.spec.mkdir()
        (self.out/'device.csv').write_text('name,driver,memory,free\nRTX 4060 Ti,1,16384 MiB,16000 MiB\n')
        self.keys = dict(tasks={}, pins={})
        self.vocab = [b'{"build":7,"expr":"(n*2+1)%3"}', b' ', b'(n+2)//3', b'0']
        for depth in DEPTHS:
            for arm in CLIENT:
                name = f'{arm}-{depth}'
                count = 0 if arm == 'fit' else 38
                write(self.out/f'fit-{name}.json', dict(ctx=depth, cpu_moe=count, margin_mib=320))
                write(self.spec/(name+'.json'), dict(arm=arm, depth=depth,
                      args=server_command(arm, depth, 40 if count else 0)))
                (self.spec/(name+'.csv')).write_text('12000, 4000\n'*10+'12900, 3100\n')
                if depth == 4096:
                    self.capture(arm, depth, 'coding', count)
                for i in range(3):
                    self.capture(arm, depth, f'p{depth}-{i}', count)

    def capture(self, arm, depth, label, count):
        tasks = [dict(n=2048, budget=-17, group='warmup', prompt='warm')]
        if label == 'coding':
            tasks.extend(dict(n=70, budget=4, group='code', expected=dict(pack=3),
                              prompt=str(i)) for i in range(12))
        else:
            tasks.append(dict(n=depth-255, budget=-256, group='edit-test', prompt=label,
                              expected=dict(build=7, scale=2, offset=1, mod=3)))
        self.keys['tasks'][label+'.ids'] = tasks
        self.keys['pins'][label+'.ids'] = label
        base = self.out/(arm+'-'+label)
        write(base.with_suffix('.json'), dict(arm=arm, depth=depth, label=label, card='4060',
              inputs=label, threads=THREADS, start='2026-01-01T00:00:00', status=0,
              host_kib={'VmHWM':4096}, cpu_moe=str(count), command=command(arm, depth, '4060')))
        base.with_suffix('.log').write_text('')
        base.with_suffix('.csv').write_text('11500, 4500\n'*10)
        rows, ordinary = [], []
        for i, t in enumerate(tasks):
            length = abs(t['budget'])
            ids = [2 if t['budget'] > 0 else 0]+[1]*(length-1)
            raw = dict(n=t['n'], budget=t['budget'], prompt=t['prompt'], ids=ids)
            timing = dict(cache_n=0, prompt_n=t['n'], predicted_n=length, prompt_ms=800,
                          predicted_ms=1000, draft_n=5 if i else 8, draft_n_accepted=2)
            rows.append(dict(raw, ttft_s=.9 if i else 50, timings=timing))
            ordinary.append(dict(raw, row=i, last='0'*64, loss_sum=0, prefill_s=1,
                                 decode_s=2, ttft_s=1, decode_tokens=length-1, cpu_moe=count,
                                 device='CUDA0', vocab=len(self.vocab), ctx=depth, kv='q8_0',
                                 batch=2048, ubatch=512, threads=THREADS, ple_cpu='q8_0'))
        base.with_suffix('.jsonl').write_text('\n'.join(map(json.dumps, ordinary)))
        write(self.spec/(arm+'-'+label+'.result'), dict(rows=rows, host=dict(VmHWM=5120, VmRSS=3072)))

    def grade(self):
        data = review(self.root, '4060', self.keys, self.vocab)
        json.dumps(data, allow_nan=False)
        return data

    def test_natural_stops(self):
        from natural_review import grade
        dest = self.root/'natural'
        folder = dest/'spec'
        folder.mkdir(parents=True)
        (dest/'outputs').symlink_to(self.out, target_is_directory=True)
        for depth in DEPTHS:
            for arm in CLIENT:
                meta = f'{arm}-{depth}.json'
                write(folder/meta, read_data(self.spec/meta))
                for i in range(3):
                    key = f'p{depth}-{i}.result'
                    data = read_data(self.spec/f'{arm}-{key}')
                    data['rows'][1].update(ttft_s=None, budget=256)
                    write(folder/f'{arm}-natural-{key}', data)
        def inspect():
            return grade(self.root, '4060', self.keys, self.vocab)
        result = inspect()
        self.assertFalse(result['errors'])
        self.assertEqual(result['groups']['fit-4096']['totals']['correct'], 3)
        for i, change in enumerate([dict(budget=-256), dict(ttft_s=.1), dict(ids=[0])]):
            path = folder/f'fit-natural-p4096-{i}.result'
            raw = read_data(path)
            raw['rows'][1].update(change)
            write(path, raw)
        result = inspect()
        self.assertEqual(len(result['errors']),3)
        self.assertNotIn('totals',result['groups']['fit-4096'])
        self.assertEqual(result['groups']['stock-131072']['totals']['correct'], 3)

    def test_extra_capacity_is_not_extra_work(self):
        for depth in DEPTHS:
            args = server_command('fit', depth, 0)
            self.assertEqual(int(args[args.index('-c')+1]),depth+256)
        data = read_data(self.spec/'stock-p4096-0.result')
        data['rows'][1]['n'] += 256
        write(self.spec/'stock-p4096-0.result',data)
        self.assertFalse(self.grade()['groups']['stock-4096']['fixed_panel_valid'])

    def test_full_panel(self):
        report = self.grade()
        self.assertEqual((report['errors'], report['warnings']), ({}, {}))
        self.assertEqual(len(report['groups']), 6)
        g = report['groups']['stock-131072']
        self.assertTrue(g['fixed_panel_valid'])
        self.assertFalse(g['settings']['same_offload'])
        self.assertEqual(g['settings']['cpu_moe'], 40)
        self.assertEqual(g['vram']['peak_mib'], 12900)
        self.assertEqual(g['summary']['draft_n'], 15)
        self.assertEqual(g['summary']['acceptance'], .4)
        self.assertEqual(g['summary']['recall'], 3)
        self.assertEqual(g['summary']['medians']['ttft_s'], .9)
        self.assertEqual(g['spec']['p131072-1']['filled_depth'], 131072)
        self.assertEqual(g['spec']['p131072-1']['rss_mib'], 5)
        self.assertEqual(g['comparison']['paired_ratio'], dict(prefill=1.25, decode=2))
        self.assertEqual(g['comparison']['identical_choices'], 3)
        short = report['groups']['fit-4096']
        self.assertTrue(short['settings']['same_offload'])
        self.assertEqual(short['spec_code']['code'], [True]*12)
        self.assertEqual(short['code_losses'], [])

    def test_invalid_counts_and_cached_warmup(self):
        cases = [(0, dict(cache_n=1)), (1, dict(draft_n=0, draft_n_accepted=0)),
                 (1, dict(draft_n_accepted=6)), (1, dict(prompt_n=1)),
                 (1, dict(predicted_n=1)), (1, dict(draft_n=True)),
                 (1, dict(prompt_ms=float('nan'))), (1, dict(predicted_ms=0)),
                 (1, dict(draft_n=300, draft_n_accepted=256))]
        for i, (idx, changes) in enumerate(cases):
            file = self.spec/f'fit-p{DEPTHS[i//3]}-{i%3}.result'
            obj = read_data(file)
            obj['rows'][idx]['timings'].update(changes)
            write(file, obj)
        data = self.grade()
        self.assertEqual(len(data['errors']), len(cases))
        for depth in DEPTHS:
            self.assertFalse(data['groups'][f'fit-{depth}']['fixed_panel_valid'])
            self.assertIsNone(data['groups'][f'fit-{depth}']['summary'])
            self.assertIsNone(data['groups'][f'fit-{depth}']['comparison'])

    def test_failed_runs_preserve_survivors(self):
        (self.spec/'fit-p4096-0.result').unlink()
        (self.root/'run.log').write_text('draft failed fit 4096 server exited\n')
        base = self.out/'stock-p65536-2.json'
        write(base, dict(read_data(base), status=124))
        path = self.spec/'stock-4096.json'
        args = read_data(path)
        args['args'].remove('draft-dflash2')
        write(path, args)
        report = self.grade()
        self.assertEqual(len(report['errors']), 3)
        self.assertIn('server exited', report['groups']['fit-4096']['diagnostic'])
        self.assertEqual(report['groups']['stock-4096']['spec'], {})
        self.assertEqual(report['groups']['stock-65536']['summary']['correct'], 3)
        self.assertIsNone(report['groups']['stock-65536']['comparison'])

    def test_quality_and_memory(self):
        (self.spec/'stock-65536.csv').unlink()
        path = self.spec/'stock-p65536-1.result'
        obj = read_data(path)
        obj.pop('host')
        obj['rows'][1]['ids'][0] = 3
        obj['rows'][1]['timings']['draft_n'] = 10
        write(path, obj)
        code = self.spec/'fit-coding.result'
        obj = read_data(code)
        obj['rows'][3]['ids'][0] = 3
        for counter in ['draft_n', 'draft_n_accepted']:
            del obj['rows'][3]['timings'][counter]
        write(code, obj)
        report = self.grade()
        self.assertEqual(report['errors'], {})
        self.assertEqual(len(report['warnings']), 3)
        g = report['groups']['stock-65536']
        self.assertEqual(g['comparison']['losses']['recall'], [1])
        self.assertEqual(g['summary']['acceptance'], .3)
        self.assertEqual(g['comparison']['identical_choices'], 2)
        self.assertEqual(report['groups']['fit-4096']['code_losses'], [2])
        self.assertEqual(report['groups']['fit-4096']['spec_code']['no_draft_rows'], [2])

    def test_misalignment_and_wrong_card(self):
        for i, change in enumerate([dict(prompt='other'), dict(ids=[0]*255), dict(ids=[4]*256)]):
            path = self.spec/f'stock-p4096-{i}.result'
            obj = read_data(path)
            obj['rows'][1].update(change)
            write(path, obj)
        self.assertEqual(len(self.grade()['errors']), 3)
        with self.assertRaisesRegex(ValueError, 'GPU'):
            review(self.root, '5070', self.keys, self.vocab)


if __name__ == '__main__':
    unittest.main()
