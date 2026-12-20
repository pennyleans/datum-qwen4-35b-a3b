"""Package one patch per pinned issue. Compare complete isolated judge results."""
import argparse
import hashlib
import json
from pathlib import Path
from compare import pairs
from grade import unique
from run import sha, PINS, TARGETS, check_placement


def lines(p):
    return [json.loads(line,object_pairs_hook=unique) for line in p.read_bytes().splitlines()]


def by_id(rows):
    data={r['instance_id']:r for r in rows}
    if len(data)!=len(rows) or not data:
        raise ValueError("empty or duplicate issues")
    return data


def questions(p):
    if sha(p)!=PINS['swe.jsonl']:
        raise ValueError("changed issue set")
    rows=by_id(lines(p))
    if any(set(r)!={'repo','instance_id','problem_statement','base_commit'} for r in rows.values()):
        raise ValueError("unexpected metadata")
    return rows


def package(issues,attempts,label):
    if attempts.keys()!=issues.keys():
        raise ValueError("need one attempt per task, including empty patches")
    result=[]
    for key,t in issues.items():
        r=attempts[key]
        if r['base_commit']!=t['base_commit'] or type(r['model_patch']) is not str:
            raise ValueError("wrong checkout or patch type")
        result.append(dict(instance_id=key,model_patch=r['model_patch'],model_name_or_path=label))
    return result


def graded(issues,attempts,verdicts,label):
    # Verdicts are normalized by the independent judge, never supplied by the agent.
    predictions=package(issues,attempts,label)
    if verdicts.keys()!=issues.keys():
        raise ValueError("incomplete judge results")
    result={}
    for p in predictions:
        k=p['instance_id']
        r=verdicts[k]
        if r['model_name_or_path']!=label or type(r['resolved']) is not bool:
            raise ValueError("wrong run or unresolved infrastructure failure")
        if r['resolved'] and not p['model_patch'].strip():
            raise ValueError("empty patch credited")
        result[k]=r['resolved']
    return result


def label(settings):
    if 'placement' not in settings:
        return settings['model']
    files=[settings[k] for k in ('model','table','binary','ptx','ptx80')]
    return 'gt1-'+settings['placement']+'-'+hashlib.sha256(json.dumps(files).encode()).hexdigest()


def compare(issues,base,test):
    srcs=[json.loads((path/'settings.json').read_text(),object_pairs_hook=unique) for path in (base,test)]
    a,b=srcs
    for key in ('agent','judge','max_turns','token_limit','time_limit_s','kv','table'):
        if a[key]!=b[key] or (key!='kv' and not a[key]):
            raise ValueError(f"unmatched {key}")
    if not isinstance(a['judge'],str) or a['judge'].strip().lower() in ('','pending'):
        raise ValueError("pending judge cannot produce a score")
    if any(type(a[k]) is not int or a[k]<=0 for k in ('max_turns','token_limit','time_limit_s')):
        raise ValueError("invalid budget")
    if 'placement' in a or 'placement' in b:
        if a.get('placement')!='control':
            raise ValueError('expected GT1 placement control')
        check_placement(a,b,b.get('placement'))
    elif (a['model']!=TARGETS['weights'] or a['table']!=TARGETS['table'] or a['model']==b['model']
            or a['kv'] not in (0,8)):
        raise ValueError("incorrect controls")
    return pairs(*(graded(issues,by_id(lines(p/'attempts.jsonl')),by_id(lines(p/'verdicts.jsonl')),
                          label(spec)) for spec,p in zip(srcs,(base,test))))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('issues',type=Path)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--compare',type=Path)
    a=ap.parse_args()
    tasks=questions(a.issues)
    if a.compare:
        print(json.dumps(compare(tasks,a.folder,a.compare),indent=2))
    else:
        model=label(json.loads((a.folder/'settings.json').read_text()))
        for row in package(tasks,by_id(lines(a.folder/'attempts.jsonl')),model):
            print(json.dumps(row))
