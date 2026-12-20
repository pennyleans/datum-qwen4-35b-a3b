"""RepoQA-derived diagnostic. Exact function names, not the official code-match score."""
import gzip
import json
import sys
from pathlib import Path
from suite import HEAD, TAIL, digest, encode, prompt_hash

URL = 'https://github.com/evalplus/repoqa_release/releases/download/2024-06-23/repoqa-2024-06-23.json.gz'
PIN = 'c050a2ad90a7df89d9dc1f1c3b3b20683edd20a56293b35fcaae43dec115d681'


def build(tok, model, archive, out):
    if digest(archive.read_bytes()) != PIN:
        raise ValueError("RepoQA archive hash")
    data = json.load(gzip.open(archive))
    head, tail = encode(tok,model,[HEAD,TAIL],True)
    tasks, rows = [], []
    for language, repos in data.items():
        repo = repos[0]
        choice = next(x for x in repo['needles'] if x['name'].lower() not in x['description'].lower()
                      and len(x['name']) >= 4)
        text = repo['content'][choice['path']].encode()
        lo, hi = choice['start_byte'],choice['end_byte']
        if choice['name'].encode() not in text[lo:hi]:
            raise ValueError("target not present at indicated byte offset")
        # Keep the whole target and as much of its neighbors as fits. Mark no boundaries.
        before = ''.join(f"\n// {k}\n{v}" for k,v in repo['content'].items() if k != choice['path'])
        prefix = before[-100000:] + '\n// '+choice['path']+'\n'+text[:lo].decode()[-90000:]
        suffix = text[hi:].decode()[:90000] + '\n\n'
        question = ("Which function in the code above fits this description?\n"+choice['description']+
                    "\nReply with only the function name, without the module, class, parentheses or formatting.")
        a,b,c,q = encode(tok,model,[prefix,text[lo:hi].decode(),suffix,question])
        space = 16384-64-len(head)-len(tail)-len(b)-len(q)
        take = min(len(c),space//2)
        if space <= take:
            raise ValueError("function too large")
        ids = head + a[-(space-take):] + b + c[:take] + q + tail
        tasks.append(dict(task=language+'/'+repo['repo'],group='function',prompt=prompt_hash(ids),
                          n=len(ids),budget=64,expected=choice['name'],revision=repo['commit_sha']))
        rows.append([len(ids),64]+ids)
    rows.append(rows[0])
    tasks.append(dict(tasks[0], task='reset', group='reset'))
    out.mkdir(parents=True,exist_ok=False)
    raw = ''.join(' '.join(map(str,r))+'\n' for r in rows).encode()
    (out/'questions.ids').write_bytes(raw)
    (out/'keys.json').write_text(json.dumps(dict(version=1,split="repoqa-dev",tasks=tasks,
                                                source=URL,questions=digest(raw)),indent=2)+'\n')
    print(len(rows),sum(r[0] for r in rows),digest(raw))


if __name__ == '__main__':
    build(*map(Path,sys.argv[1:]))
