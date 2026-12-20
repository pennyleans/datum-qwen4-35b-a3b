"""Build a patch from each single attempt. Check applicability without executing it."""
import argparse
import ast
import builtins
import symtable
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from grade import read_rows, STOPS
from hardware import LIVE
from live_panel import check_pairs, meters, verify_files, tokenizer
from run import check_placement, sha, TARGETS, HERE
from suite import digest, prompt_hash
from swe import questions, package, label, by_id
from swe_checkout import directory
from swe_context import sources, eligible, ANSWER

MARKERS=('<<<<<<< SEARCH','=======','>>>>>>> REPLACE')


def patch(files,reply,allowed):
    """Apply only complete, unambiguous edits, in response order."""
    text=reply.strip('\n')
    lines=text.split('\n')
    changed={}
    while lines:
        name=lines.pop(0)
        if not name.startswith('FILE '):
            raise ValueError('format')
        path=name[5:]
        if not eligible(path) or path not in allowed or path not in files:
            raise ValueError('unknown file')
        if not lines or lines.pop(0)!=MARKERS[0]:
            raise ValueError('format')
        spans=[]
        for marker in MARKERS[1:]:
            span=[]
            while lines and lines[0]!=marker:
                line=lines.pop(0)
                if line in MARKERS:
                    raise ValueError('format')
                span.append(line+'\n')
            if not lines:raise ValueError('truncated')
            lines.pop(0)
            spans.append(''.join(span))
        before,after=spans
        current=changed.get(path,files[path])
        where=('\n'+current).find('\n'+before)
        if not before or where<0 or ('\n'+current).find('\n'+before,where+1)>=0:
            raise ValueError('ambiguous or missing span')
        changed[path]=current[:where]+after+current[where+len(before):]
        while lines and not lines[0].strip():lines.pop(0)
    changes=[]
    for path,updated in sorted(changed.items()):
        if updated==files[path]:continue
        changes.extend(difflib.unified_diff(files[path].splitlines(True),updated.splitlines(True),
                                           'a/'+path,'b/'+path))
    if not changes:
        raise ValueError('no change')
    return ''.join(changes),changed


def apply_check(base,key,token):
    # Check the patch against Git's pinned index only. No working tree or scripts.
    with tempfile.TemporaryDirectory() as tmp:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/'index'))
        cmd=['git','--git-dir',str(base)]
        subprocess.run(cmd+['read-tree',key],env=env,timeout=30,check=True)
        return subprocess.run(cmd+['apply','--cached','--check','--whitespace=nowarn','-'],
                       input=token.encode(),env=env,timeout=30,capture_output=True).returncode==0


def missing(text):
    """Static signal only. Python modules can add globals at runtime."""
    module=symtable.symtable(text,'<review>','exec')
    known=set(dir(builtins)) | {'__file__','__annotations__','__cached__','__path__','__builtins__'}
    known.update(s.get_name() for s in module.get_symbols() if s.is_assigned() or s.is_imported())
    names=set()
    pending=[module]
    while pending:
        table=pending.pop()
        pending.extend(table.get_children())
        names.update(s.get_name() for s in table.get_symbols() if s.is_referenced() and s.is_global())
    return names-known


def attempt(task,row,parts,files,repo,choices):
    reply=b''.join(parts[i] for i in row['ids'] if i not in STOPS).decode(errors='replace')
    out=dict(instance_id=task['instance_id'],base_commit=task['base_commit'],model_patch='')
    result=dict(reply_sha=digest(reply.encode()),applicable=False,parseable=False)
    try:
        diff,changed=patch(files,reply,choices)
    except ValueError as ex:
        result['reason']=str(ex)
    else:
        out['model_patch']=diff
        result['paths']=sorted(changed)
        result['applicable']=apply_check(directory(repo,task),task['base_commit'],diff)
        try:
            for path,data in changed.items():ast.parse(data,filename=path)
            result['parseable']=True
            result['new_unbound_globals']={path:sorted(missing(data)-missing(files[path]))
                                           for path,data in changed.items()}
        except (SyntaxError,ValueError,RecursionError):
            result['reason']='local Python parser rejected file'
    return out,result


def inputs(work,repo,manifest):
    bank=repo/'panel'
    if sha(bank/'issues.ids')!=manifest['issues.ids'] or sha(bank/'issues.json')!=(LIVE/'swe-context.sha').read_text().strip():
        raise ValueError('incorrect source panel')
    docs=json.loads((bank/'issues.json').read_bytes())
    tasks=questions(work/'swe.jsonl')
    lines=(bank/'issues.ids').read_text().splitlines()
    if len(lines)!=len(tasks) or len(docs['tasks'])!=len(tasks) or docs['questions']!=manifest['issues.ids']:
        raise ValueError('incomplete panel')
    for key,meta,line in zip(tasks,docs['tasks'],lines):
        n,budget,*ids=map(int,line.split())
        if ((key,tasks[key]['base_commit'])!=(meta['instance_id'],meta['base_commit']) or
            budget!=ANSWER or n!=len(ids) or n!=meta['n'] or budget!=meta['budget'] or prompt_hash(ids)!=meta['prompt']):
            raise ValueError('changed task')
    return tasks,docs['tasks']


def check(work,model,repo,dest):
    d=LIVE/'swe/results'
    verify_files(d)
    if (d/'pins.sha').read_bytes()!=(LIVE/'swe.manifest').read_bytes():
        raise ValueError('unexpected panel')
    pins={key:h for h,key in (x.split() for x in (d/'pins.sha').read_text().splitlines())}
    if (d/'manifest.log').read_text().splitlines()!=[key+': OK' for key in pins]:
        raise ValueError('missing runtime check')
    if (d/'pins.log').read_text().splitlines()!=['base.dpf: OK','table.dpf: OK']:
        raise ValueError('incorrect weights')
    commands=(LIVE/'swe/run.log').read_text().splitlines()
    order=[' '.join(line.split()[1:]) for line in commands if line[:1].isdigit()]
    if (order!=['original base ptx8 16384 768 issues.ids','resolved tier ptx 16384 768 issues.ids']
        or commands[-2:]!=['match original resolved','panel finished 0']):
        raise ValueError('unexpected issue run order')
    if (pins['run.sh']!=sha(HERE/'swe_panel.sh') or
        pins['functions.sh']!=digest((HERE/'isolate.sh').read_bytes().split(b'./live_test ')[0])):
        raise ValueError('different runner')
    tasks,meta=inputs(work,repo,pins)
    pieces=tokenizer(work/'tok',model)
    judged={}
    setups=[]
    rows=[]
    for name,exe,ptx,kind in [('original','base','ptx8','control'),('resolved','tier','ptx','resolve')]:
        data=read_rows((d/(name+'.jsonl')).read_bytes(),meta)
        rows.append(data)
        arm=dest/name
        arm.mkdir(parents=True,exist_ok=True)
        settings=dict(placement=kind,model=TARGETS['weights'],table=TARGETS['table'],binary=pins[exe],
                      ptx=pins[ptx+'/df_fwd.ptx'],ptx80=pins[ptx+'/df_fwd80.ptx'],backend='cuda',kv=8,
                      batch=768,agent=sha(HERE/'swe_context.py'),judge='pending',max_turns=1,
                      time_limit_s=240,token_limit=ANSWER)
        setups.append(settings)
        records=[]
        statuses={}
        for m,r in zip(meta,data):
            key=m['instance_id']
            task=tasks[key]
            files=sources(repo,task)
            for path,start,h in m['excerpts']:
                if digest(''.join(files[path].splitlines(True)[start:start+100]).encode())!=h:
                    raise ValueError('changed base snapshot')
            entry,info=attempt(task,r,pieces,files,repo,{s[0] for s in m['excerpts']})
            records.append(entry)
            statuses[key]=info
        (arm/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
        for file,values in [('attempts',records),('predictions',package(tasks,by_id(records),label(settings)))]:
            (arm/(file+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in values))
        judged[name]=dict(rows=statuses,**meters(d,name,exe=='tier',768,data),
                          applicable=sum(x['applicable'] for x in statuses.values()),
                          applicable_and_parsed=sum(x['applicable'] and x['parseable'] for x in statuses.values()),
                          predictions=sha(arm/'predictions.jsonl'),attempts=sha(arm/'attempts.jsonl'))
    check_placement(*setups,'resolve')
    check_pairs(*rows)
    if judged['original']['attempts']!=judged['resolved']['attempts']:
        raise ValueError('different edits')
    return dict(judge='pending',paired=len(meta),**judged)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('work','model','repo','dest'):p.add_argument(key,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.work,a.model,a.repo,a.dest),indent=2))
