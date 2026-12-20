"""Prepare previously unscored texts. Neither calibration nor G0 sources are eligible."""
import json
from pathlib import Path
import sys
import urllib.request

from suite import ROOT, digest, encode, prompt_hash

sys.path.insert(0, str(ROOT/'tools'))
from gt_corpus import po_text


def prepare(tok, model, cache, dest):
    excluded = set()
    for name in ('gt_corpus.json', 'g0_heldout.json'):
        for r in json.loads((ROOT/'tools'/name).read_text()):
            for f in r['files']:
                excluded.update(((r['repo'],f['path']), f['sha256']))
    docs = json.loads(Path(__file__).with_name('texts.json').read_text())
    texts = []
    cache.mkdir(exist_ok=True, parents=True)
    for d in docs:
        sha, loc = d['sha256'], (d['repo'],d['path'])
        if sha in excluded or loc in excluded:
            raise ValueError("overlapping document")
        excluded.update((sha,loc))
        p = cache/sha
        if not p.exists():
            url = "https://raw.githubusercontent.com/{repo}/{commit}/{path}".format(**d)
            p.write_bytes(urllib.request.urlopen(url, timeout=30).read())
        b = p.read_bytes()
        if digest(b) != sha:
            raise ValueError(f"incorrect source hash for {loc}")
        if d['path'].endswith('.po'):
            b = po_text(b)
        texts.append(b.decode())
    tasks, lines = [], []
    for doc, ids in zip(docs, encode(tok, model, texts)):
        # One independent passage per document. Cap long files and skip the license header.
        ids = ids[128:2176]
        if len(ids) < 512:
            raise ValueError("insufficient text")
        tasks.append(dict(doc, n=len(ids), budget=0, prompt=prompt_hash(ids)))
        lines.append(' '.join(map(str,[len(ids),0]+ids))+'\n')
    data = ''.join(lines).encode()
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'loss.ids').write_bytes(data)
    (dest/'keys.json').write_text(json.dumps(dict(tasks=tasks, inputs=digest(data)), indent=2)+'\n')
    print(len(tasks), sum(d['n']-1 for d in tasks), digest(data))


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit("texts.py TOK MODEL CACHE OUT")
    prepare(*map(Path, sys.argv[1:]))
