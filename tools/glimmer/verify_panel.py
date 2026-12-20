"""Verify the fixed archive probes from two GPU runs, CPU and A100. No model code is executed."""
import argparse
import ast
import hashlib
import json
import operator
from pathlib import Path
import re
import struct
from ask import encode_prompt, final

PANEL = '9f36df8b350dc69f61e03327073bd1f8b17e8621bb88e21e2fb6db821ab82ba9'
LENGTHS = (177, 3841, 16129, 130817)
HERE = Path(__file__).parent


def require(condition, error):
    if not condition:
        raise ValueError(error)


def digest(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}I', *ids)).hexdigest()


def linear(node):
    """Prove a restricted expression equals a*n+b for every nonnegative integer n."""
    if isinstance(node, ast.Name) and node.id == 'n':
        return 1, 0
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return 0, node.value
    require(isinstance(node, ast.BinOp), 'unsupported expression')
    a, b = linear(node.left)
    c, d = linear(node.right)
    if isinstance(node.op, (ast.Add, ast.Sub)):
        op = operator.add if isinstance(node.op, ast.Add) else operator.sub
        return op(a,c), op(b,d)
    if isinstance(node.op, ast.Mult) and not a*c:
        return a*d + b*c, b*d
    if isinstance(node.op, ast.FloorDiv) and c == 0 and d > 0 and a % d == 0:
        return a//d, b//d
    raise ValueError('outside proof subset')


def prove(answer, name, coefficient):
    tree = ast.parse(answer)
    require(len(tree.body) == 1, 'expected one function')
    fn = tree.body[0]
    require(isinstance(fn, ast.FunctionDef) and fn.name == name and not fn.decorator_list
            and fn.returns is None and not getattr(fn, 'type_params', []), 'function signature')
    args = fn.args
    require(not (args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults)
            and len(args.args) == 1 and args.args[0].arg == 'n' and args.args[0].annotation is None,
            'expected (n)')
    require(len(fn.body) == 1 and isinstance(fn.body[0], ast.Return), 'expected one return')
    return linear(fn.body[0].value) == (coefficient, 0)


def rows(base, label, prompts, expected, device):
    ids = [list(map(int, x.split())) for x in base.with_suffix('.ids').read_text().splitlines()]
    lines = base.with_suffix('.log').read_text().splitlines()
    require(device in lines[0] and 'layers=52 ' in lines[0] and 'math=a8' in lines[0], label+' runtime')
    require(any(x.startswith('weights verified') for x in lines), label+' weights')
    logs = [dict(x.split('=', 1) for x in line.split()) for line in lines if line.startswith('input=')]
    require(len(ids) == len(logs) == len(prompts), label+' incomplete rows')
    for i,(p,q,r) in enumerate(zip(prompts,ids,logs)):
        require(len(q) == expected and all(0<=x<202048 for x in q), label+' output count or range')
        require(int(r['input']) == len(p) and int(r['generated']) == len(q), label+' counts')
        require(digest(p) == r['prompt_sha'] and digest(q) == r['output_sha'], label+' row digest')
        require(re.fullmatch('[a-f0-9]{64}',r['logits_sha']),label+' logits')
    return ids,logs


def verify(root, model, count):
    data = (root/'fixed.ids').read_bytes()
    require(hashlib.sha256(data).hexdigest()==PANEL, 'wrong prompt panel')
    inputs = [list(map(int,x.split())) for x in data.splitlines()]
    require(tuple(map(len,inputs)) == LENGTHS, 'unexpected context lengths')
    tok,prompt,stops = encode_prompt(model,(HERE/'fixtures/bus.txt').read_text().rstrip('\n'),'low',None)
    require(prompt==inputs[0], 'template changed')
    expected = json.loads((HERE/'fixtures/bus.json').read_text())
    tests = {c:rows(root/c/'panel', c, inputs[:count], 256, 'RTX '+c+' Ti') for c in ('5060','3090')}
    other = {k:rows(root/k,k,inputs[:1],154,n) for k,n in [('smoke','A100'),('cpu-bus','CPU')]}
    result = {'panel_sha256':PANEL,'completed':count,'planned':4,'rows':[]}
    for i,source in enumerate(inputs[:count]):
        ids,log = tests['5060'][0][i],tests['5060'][1][i]
        second = tests['3090'][0][i]
        stop = next((j+1 for j,t in enumerate(ids) if t in stops),None)
        rec = dict(prompt=len(source),positions=len(source)+255,first_stop=stop,
                   token_sha256=log['output_sha'],last_prompt_logits_sha256=log['logits_sha'],
                   first_gpu_id_difference=next((j for j,(x,y) in enumerate(zip(ids,second)) if x!=y),None),
                   gpu_logits_equal=log['logits_sha']==tests['3090'][1][i]['logits_sha'],
                   speed={k:{f:float(logs[i][f]) for f in ('prompt_tps','decode_tps')} for k,(_,logs) in tests.items()})
        if i==0:
            rec['bus_four_way_match']=(stop==154 and digest(ids[:stop])==expected['generated_sha256']
                and second[:stop]==ids[:stop] and rec['gpu_logits_equal']
                and all(q[0]==ids[:stop] and r[0]['logits_sha']==log['logits_sha'] for q,r in other.values()))
        else:
            raw = tok.decode(source,skip_special_tokens=False)
            record='MT-7042: 51 people per group, 17 seats per vehicle.'
            require(raw.count(record)==1 and raw.count('MT-7042:')==1,'target record changed')
            rec['records']=raw.count(' seats per vehicle.\n')
            rec['target_index']=len(tok.encode(raw.split(record)[0], add_special_tokens=False).ids)
        rec['proved']=False
        try:
            require(stop, 'missing terminal')
            answer=final(ids[:stop],tok)
            rec['answer']=answer
            rec['proved']=prove(answer,'capacity' if i else 'buses',3 if i else 5)
        except (ValueError,SyntaxError,RecursionError) as exc:
            rec['reason']=str(exc)
        result['rows'].append(rec)
    result['all_matched'] = result['rows'][0]['bus_four_way_match'] and all(
        x['first_gpu_id_difference'] is None and x['gpu_logits_equal'] for x in result['rows'])
    result['proved_count']=sum(x['proved'] for x in result['rows'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--rows',type=int,choices=range(1,5),default=4)
    a=p.parse_args()
    result=verify(a.root,a.model or a.root/'weights',a.rows)
    print(json.dumps(result,indent=2))
    if not result['all_matched'] or result['proved_count']!=a.rows:
        raise SystemExit(1)
