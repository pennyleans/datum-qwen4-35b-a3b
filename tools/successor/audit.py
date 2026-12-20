"""Spot checks only. We grade contest programs in disposable, offline containers.
SWE tasks go to an agent in clean base checkouts and the upstream judge separately.
"""
import argparse
from collections import deque
import json
import random
import re
import subprocess
from pathlib import Path
import urllib.request
from suite import HEAD, TAIL, encode, digest, prompt_hash
from grade import read_rows, STOPS

# Adapted from AtCoder ABC487 (Dec 5, 2026) and ABC488 (Dec 12, 2026).
# Local problem statements and tests, no official submissions.
TASKS = {
    'abc487_a': "Read integers A B, 1..100 and 1..300. A is in inches, B in centimetres. "
                "Print the letter of the larger length. One inch equals exactly 2.54 cm. No ties.",
    'abc487_b': "Read A B (both integers 1..100). An infinite sequence starts at A. Each term "
                "is exactly half the preceding term. Print the least positive prefix length whose "
                "sum reaches or exceeds B, or -1 if none exists.",
    'abc487_c': "Read N (1..500) then N rows of N integers (1..1000000). From the top left reach "
                "the bottom right on distinct cells. Move one step orthogonally each time. The first "
                "move must strictly decrease the value, the second strictly increase it, alternating "
                "thereafter. Print the minimum number of visited cells, counting both ends, or -1.",
    'abc488_a': "Read three lines each containing two uppercase ASCII letters. Can the third line be "
                "formed by taking one letter from the first and then one from the second? Print Yes or No.",
    'abc488_b': "Read one lowercase ASCII string of length 1 to 100. Output each different letter "
                "in it exactly once, concatenated in any order.",
    'abc488_c': "Read N (2..500000) then on the next line a binary string of length N containing "
                "at least one 1. Print the fewest swaps of any two positions needed to make all "
                "ones contiguous."
}
SWE = 'SWE-bench-Live/SWE-bench-Live'
REV = 'dab87cb04e8200db52ed385e6cb91af853a29595'
SWES = {1870,1872,1873,1880,1882,1886}


def contest(tok,model,out):
    head,tail=encode(tok,model,[HEAD,TAIL],True)
    prompts=["Solve this problem in Python 3. Read stdin, write stdout. Output only one fenced Python program.\n"+x
             for x in TASKS.values()]
    tasks, lines=[],[]
    for name,tokens in zip(TASKS,encode(tok,model,prompts)):
        ids=head+tokens+tail
        tasks.append(dict(name=name, n=len(ids), budget=1536, prompt=prompt_hash(ids),
                          source=f"https://atcoder.jp/contests/{name[:6]}/tasks/{name}"))
        lines.append(' '.join(map(str,[len(ids),1536]+ids))+'\n')
    out.mkdir(exist_ok=False)
    data=''.join(lines).encode()
    (out/'questions.ids').write_bytes(data)
    (out/'manifest.json').write_text(json.dumps(dict(tasks=tasks,questions=digest(data)),indent=2)+'\n')
    print(digest(data))


def path_size(grid):
    n=len(grid)
    # The checkerboard fixes move parity, so removing a loop preserves its inequality.
    queue=deque([(0,0,1)])
    visited={(0,0)}
    while queue:
        i,j,d=queue.popleft()
        if i==j==n-1:
            return d
        for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=a<n and 0<=b<n and (a,b) not in visited:
                if (grid[i][j]-grid[a][b])*(1 if d%2 else -1)>0:
                    visited.add((a,b))
                    queue.append((a,b,d+1))
    return -1


def cases(name):
    rng=random.Random('datum/'+name)
    if name=='abc487_a':
        for a,b in [(50,126),(50,128),(99,251),(99,252),(1,3),(1,2),(100,300),(100,1)]:
            yield f'{a} {b}', 'A' if 254*a>100*b else 'B'
    elif name=='abc487_b':
        for a,b in [(1,1),(1,2),(2,3),(5,9),(9,5),(50,99),(50,100),(37,72),(3,100),(90,95)]:
            yield f'{a} {b}',str(next((k for k in range(1,16) if (2*a-b)*(1<<k)>=2*a),-1))
    elif name=='abc487_c':
        for n in (1,2,2,3,3,5,7,11,19,53,128):
            g=[[rng.randint(1,6) for _ in range(n)] for _ in range(n)]
            if n in (7,53,128):
                g=[[1+(i+j+1)%2 for i in range(n)] for j in range(n)]
            yield str(n)+'\n'+'\n'.join(' '.join(map(str,r)) for r in g),str(path_size(g))
    elif name=='abc488_a':
        for s in ('AB CD AC','AB CD DB','AA BB AB','XY YX XX','AB BA BB','AA XY AA','AB YZ BY','AB YZ AY'):
            a,b,c=s.split()
            yield '\n'.join([a,b,c]),'Yes' if c[0] in a and c[1] in b else 'No'
    elif name=='abc488_b':
        for s in ('a','a'*100,'baaaabbab','abcde','abcdefghijklmnopqrstuvwxyz','zkbkzd','aabbccddeeff'):
            yield s,''.join(sorted(set(s)))
    elif name=='abc488_c':
        for s in ['01','11','101','10001','10101','1110000111','1000010001001',
                  '010110100001110001111','10'*5000]:
            n=s.count('1')
            ones=best=s[:n].count('1')
            for i in range(n,len(s)):
                ones+=int(s[i])-int(s[i-n])
                best=max(best,ones)
            yield str(len(s))+'\n'+s,str(n-best)
    else:
        raise ValueError(name)


def swe(out):
    url=f'https://datasets-server.huggingface.co/rows?dataset={SWE}&config=default&split=full&offset=1870&length=18'
    with urllib.request.urlopen(url,timeout=30) as response:
        if response.headers.get('x-revision')!=REV:
            raise ValueError("unexpected revision, use frozen tasks")
        items=json.load(response)['rows']
    public=[]
    for item in items:
        if item['row_idx'] not in SWES:
            continue
        if set(item['truncated_cells']) & {'problem_statement','base_commit','repo','instance_id'}:
            raise ValueError("truncated task")
        # Deliberately exclude solution, tests, hints and difficulty metadata.
        public.append({k:item['row'][k] for k in ('repo','base_commit','instance_id','problem_statement')})
    if len({t['instance_id'] for t in public})!=len(SWES):
        raise ValueError("missing task")
    data=''.join(json.dumps(r,sort_keys=True)+'\n' for r in public).encode()
    with out.open('xb') as f:
        f.write(data)
    print(digest(data))


def grade_contest(tok,model,manifest,raw,image):
    # Only a locally available digest-pinned Python image. No host mounts, network or tools.
    if not re.fullmatch(r'[a-z0-9./_-]+@sha256:[a-f0-9]{64}',image):
        raise ValueError("pin the judge image")
    pieces=[bytes.fromhex(s) for s in subprocess.check_output([tok,model,'pieces','1']).decode().splitlines()]
    tasks=json.loads(manifest.read_text())['tasks']
    if [t['name'] for t in tasks]!=list(TASKS):
        raise ValueError("wrong panel")
    result={}
    for t,row in zip(tasks,read_rows(raw.read_bytes(),tasks)):
        text=b''.join(pieces[i] for i in row['ids'] if i not in STOPS).decode(errors='replace')
        blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)\n```',text,re.S)
        name=t['name']
        result[name]=False
        if len(blocks)!=1:
            continue
        for prompt,answer in cases(name):
            # timeout runs inside the container. Only the model code and one stdin case enter.
            cmd=['docker','run','--rm','--pull=never','--network=none','--cap-drop=ALL','--read-only',
                 '--security-opt=no-new-privileges','--pids-limit=16','--memory=256m','--cpus=1',
                 '--user=65534:65534','--ulimit','nofile=64:64','--log-driver=none','-i',
                 '--entrypoint=timeout',image,'-s','KILL','3','python3','-ISc',blocks[0]]
            p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
            p.stdin.write((prompt+'\n').encode())
            p.stdin.close()
            got=p.stdout.read(1025)
            if len(got)>1024:
                p.stdout.close()
            rc=p.wait(timeout=20)
            if rc in (125,126,127):
                raise RuntimeError("judge unavailable")
            output=got.decode(errors='replace').strip()
            if name=='abc488_b':
                output=''.join(sorted(output))
            if rc or len(got)>1024 or output!=answer:
                break
        else:
            result[name]=True
    print(json.dumps(dict(image=image,raw=digest(raw.read_bytes()),passed=result),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action',required=True)
    sub.add_parser('swe').add_argument('file',type=Path)
    for action,args in [('contest',['tok','model','out']),('judge',['tok','model','manifest','raw','image'])]:
        p=sub.add_parser(action)
        for arg in args:
            p.add_argument(arg,type=str if arg=='image' else Path)
    a=vars(ap.parse_args())
    action=a.pop('action')
    {'swe':swe,'contest':contest,'judge':grade_contest}[action](*a.values())
