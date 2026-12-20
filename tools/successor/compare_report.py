"""Summarize pinned private ordinary and DFlash-2 measurements, never combine medians."""
import argparse
from pathlib import Path
from statistics import median

from natural_review import grade as natural
from rivals.physical import CLIENT, DEPTHS
from rivals_review import grade, metadata, read_data
from run import HERE, sha
from spec_review import review

NAMES = dict(datum="Datum candidate", gt1="GT1 reference", fit="Surgical 16GB-Fit", stock="UD-IQ4_XS")
CARDS = ('4060', '5060', '5070')


def require(test, what):
    if not test:
        raise ValueError(what)


def inspect(root, card, keys, vocab, complete):
    base = root/'fetch'/(card+'x')
    draft = root/'grading'/(card+'x')
    require((base/'MANIFEST').read_bytes() == (HERE/'rivals/ordinary.sha').read_bytes(), "runtime pins")
    require((base/'usable.log').read_text().endswith('setup finished 0\n'), "setup failed")
    for name in ['base.dpf', 'table.dpf', 'q8.gguf_file','ud.gguf','fit.gguf','draft.gguf']:
        require(name+': OK' in (base/'usable.log').read_text().splitlines(),name)
    require((base/'run.log').read_text().endswith('finished 0\n'), "unfinished")
    ordinary = grade(base, card, keys, vocab)
    require(all(ordinary['summary'][d][a] for d in DEPTHS for a in ('datum',*CLIENT)), "incomplete panel")
    for k in ordinary['missing']:
        a, label = k.split('-', 1)
        require('skipping failed setup '+a+' '+label in (base/'run.log').read_text().splitlines(), 'skip')
    for k in ordinary['failures']:
        require('cuMemAlloc' in (base/'outputs'/(k+'.log')).read_text(), 'unexpected failure')
    cpu = [read_data(base/'native'/(f+'.jsonl')) for f in ('run-datum','run')]
    require((base/'native/status').read_text().splitlines()==['run-datum 0','run 0'], 'native smoke')
    require(cpu[1]['gt_validate'] and cpu[1]['pin']=='18e1bd7' and cpu[1]['gpu_layers']==0, 'gt loader')
    require(cpu[0]['prompt']==cpu[1]['prompt'] and all(x['n']==5 and x['ids']==[11751,13] for x in cpu),
            'native answers')
    host = next(x.split(':',1)[1].strip() for x in (base/'outputs/cpu.log').read_text().splitlines()
                if x.startswith('Model name:'))
    result = dict(ordinary=ordinary, cpu=cpu, host=host, card=card)
    if complete:
        require(sha(draft/'draft2.py')==sha(HERE/'rivals/speculative.py'), 'spec collector')
        require(sha(draft/'natural/natural.py')==sha(HERE/'rivals/natural.py'), 'stop collector')
        for n in ('outputs','natural/outputs'):
            require((draft/n).resolve()==(base/'outputs').resolve(), 'mixed runs')
        result['draft'] = review(draft,card,keys,vocab)
        result['quality'] = natural(draft,card,keys,vocab)
        require(not result['draft']['errors'] and not result['quality']['errors'], 'incomplete speculative panel')
    return result


def exact(panels):
    for d in DEPTHS:
        for i in range(3):
            require(len({(a['ordinary']['trials'][d]['datum'][i]['last'],
                          a['ordinary']['trials'][d]['datum'][i]['choices']) for a in panels})==1,
                    f'cross-card disagreement at {d} row {i}')
    for arm in (0,1):
        require(len({a['cpu'][arm]['last'] for a in panels})==1, 'CPU prompt score mismatch')


def paper(panels):
    exact(panels)
    lines = ['# How long does it take to read the prompt and answer?', '',
             'Private 16 GB comparison. Each card ran the same prompts with a separate warmup and an empty cache. '
             'At 4K, 64K and 128K we fed 3,841, 65,281 and 130,817 tokens respectively. '
             'The first generated token comes from prefill. The next 255 steps fill the window. '
             'Load time is excluded. Three prompts rotate the active facts through a code sample. '
             'Each row gives median throughput and latency, and the highest observed memory use. '
             'TTFT means time to the first token. RSS is process resident memory, including mapped files. '
             'The CPU column counts expert layers on the CPU in llama.cpp. '
             'Datum uses INT8 KV, a host n-gram table and GPU products. The candidate also pins 4.13 GiB of host memory for expert copies. '
             'Both llama.cpp runs use FlashAttention and Q8_0 KV, with the n-gram table on CPU. '
             'Prompt batch sizes are 256 for the candidate, 128 or 64 for the reference and 2,048 with 512-token microbatches for llama.cpp. '
             'This comparison uses deployment settings. The matched-batch study answers the separate speed regression question.', '']
    for panel in panels:
        card = panel['card']
        o = panel['ordinary']
        lines.extend([f"## RTX {card} Ti", "", f"Host {panel['host']}. Driver {o['gpu'][1]}. "
                      "The short score counts 12 small expression tasks. Long scores count three build lookups and three complete edits at each depth. "
                      "Each complete edit requires a correct build and working arithmetic.", '',
                      '### Ordinary decoding', '',
                      '| Filled | Runtime | Read tok/s | TTFT s | Decode tok/s | VRAM MiB | RSS MiB | CPU | Short /12 | Lookup /3 | Edit /3 |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for depth in DEPTHS:
            for k, name in NAMES.items():
                x = o['summary'][depth][k]
                key = f"{depth//1024}K | {name}"
                if not x:
                    lines.append(f"| {key} | Allocation failed | — | — | — | — | — | — | — | — |")
                    continue
                m = x['medians']
                short = sum(o['code'][k]) if depth==4096 else '—'
                lines.append(f"| {key} | {m['prefill']:,.1f} | {m['ttft_s']:.2f} | {m['decode']:.1f} | "
                             f"{x['peak_mib']:,} | {x['rss_mib']:,.0f} | {x['cpu_moe'] or 0} | "
                             f"{short} | {sum(x['recall'])} | {sum(x['correct'])} |")
        lines.extend(['', 'Each failed allocation had one attempt. Later rows at that setting were skipped. '
                      'Short tests ran once per arm at 4K. All three main arms rotated through each order position.', ''])
        if 'draft' not in panel:
            continue
        lines.extend(['### DFlash-2', '', 'Server TTFT includes streaming. The draft server reserves 256 extra positions. '
                      'The input lengths and measured choices are unchanged. '
                      'Acceptance is accepted drafts divided by proposed drafts. '
                      'Scores use separate normal-stop requests because forced generation suppresses the stop token. '
                      'The initial attempt with no allocation margin produced no usable three-run speed comparison.', '',
                      '| Filled | Weights | Read tok/s | TTFT s | Decode tok/s | VRAM MiB | RSS MiB | CPU | Accepted | Short /12 | Lookup /3 | Edit /3 |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for depth in DEPTHS:
            for k in CLIENT:
                group = f'{k}-{depth}'
                g = panel['draft']['groups'][group]
                q = panel['quality']['groups'][group]['totals']
                m, a = g['summary']['medians'], g['summary']['acceptance']
                short = sum(g['spec_code']['code']) if depth==4096 else '—'
                rss = max(x['rss_mib'] for x in g['spec'].values())
                lines.append(f"| {depth//1024}K | {NAMES[k]} | {m['prefill']:,.1f} | {m['ttft_s']:.2f} | "
                             f"{m['decode']:.1f} | {g['vram']['peak_mib']:,} | {rss:,.0f} | "
                             f"{g['settings']['cpu_moe']} | {a:.1%} | {short} | {q['recall']} | {q['correct']} |")
        lines.append('')
    lines.extend(['## What matched?', '',
                  'The Datum candidate matched across the listed devices on the digest of the full final prompt scores and 256 generated IDs per long request. '
                  'This is a CUDA comparison. It does not test Apple hardware. The same three long tasks recur at different lengths. '
                  'The small coding panel cannot establish overall quality equivalence.', '',
                  'A separate CPU loader in the private llama.cpp port produced the same first two IDs as Datum on five input tokens. '
                  'Its final prompt score digest differed. No port throughput is mixed into the stock results.', ''])
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('cards', nargs='+', choices=CARDS)
    p.add_argument('--ordinary',action='store_true')
    args=p.parse_args()
    require(len(args.cards)==len(set(args.cards)), 'repeated card')
    inputs=metadata(args.root/'frozen/local-keys.json',args.root/'vocab')
    print(paper([inspect(args.root,card,*inputs,not args.ordinary) for card in args.cards]))
