"""Build a controlled pilot or an exact capacity row from an immutable dev pack."""
import argparse
import json
from pathlib import Path
from suite import digest, prompt_hash, ROOT


def readpack(p):
    meta = json.loads((p/'keys.json').read_text())
    data = (p/'questions.ids').read_bytes()
    lines = data.splitlines(keepends=True)
    if digest(data)!=meta['questions'] or len(lines)!=len(meta['tasks']):
        raise ValueError("incorrect prompt pack")
    if meta['split'] not in ('dev','repoqa-dev'):
        raise ValueError("pilots use development data only")
    return zip(meta['tasks'],lines)


def capacity(p, window):
    t, line = next((t,l) for t,l in readpack(p) if t.get('window')==window and t['rotation']==0)
    ids = line.decode().split()[2:]
    # Capacity only. Force 255 decode steps after the first prefill pick, even across EOS.
    length = window-255
    lead = (ROOT/'fixtures/p1.ids').read_text().split()[:length-len(ids)]
    ids = list(map(int,lead+ids))
    if len(ids)!=length:
        raise ValueError("wrong window")
    return (' '.join(map(str,[length,-256]+ids))+'\n').encode(), dict(
        n=length, budget=-256, prompt=prompt_hash(ids))


def pilot(p):
    return b''.join(l for t,l in readpack(p) if not t.get('rotation',0))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pack',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--window',type=int)
    ap.add_argument('--repo',type=Path)
    a=ap.parse_args()
    raw = capacity(a.pack,a.window)[0] if a.window else pilot(a.pack)
    if a.repo:
        raw = pilot(a.repo)+raw
    a.out.write_bytes(raw)
    print(digest(raw))
