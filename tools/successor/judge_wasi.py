"""Grade the six December programming exercises inside isolated CPython WASI instances."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import tempfile
import zipfile
import wasmtime as wasm
from audit import TASKS, cases
from grade import read_rows, STOPS
from qualify import decode_pieces
from run import PINS, sha

# https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.14.11
ARCHIVE='b14b2a33a64ab8b48cc21ab0fcc87d6164de8b60edb174d75a031ccea5112a81'
FUEL=2_000_000_000
MEMORY=128<<20
ENGINE='51.0.0'


class Judge:
    def __init__(self,archive,path):
        if sha(archive)!=ARCHIVE or importlib.metadata.version('wasmtime')!=ENGINE:
            raise ValueError("wrong interpreter or engine")
        self.path=path
        with zipfile.ZipFile(archive) as f:
            f.extractall(path)
        c=wasm.Config()
        c.consume_fuel=True
        c.cranelift_opt_level='none'
        self.engine=wasm.Engine(c)
        self.mod=wasm.Module.from_file(self.engine,str(path/'python.wasm'))
        self.link=wasm.Linker(self.engine)
        self.link.define_wasi()
        if self.run('import collections;print(input()[::-1])','321')!=('ok','123'):
            raise RuntimeError("failed interpreter control")

    def run(self,code,prompt):
        stdin=self.path/'input.txt'
        stdin.write_bytes((prompt+'\n').encode())
        data=bytearray()
        def capture(chunk):
            data.extend(chunk[:max(0,1025-len(data))])
            return len(chunk)
        if not code or '\x00' in code:
            return 'invalid',''
        with wasm.Store(self.engine) as store:
            store.set_fuel(FUEL)
            store.set_limits(memory_size=MEMORY,instances=1,memories=1)
            conf=wasm.WasiConfig()
            conf.argv=['python','-B','-S','-c',code]
            conf.env=[('PYTHONHOME','/usr/local'),('PYTHONHASHSEED','0')]
            conf.stdin_file=str(stdin)
            conf.stdout_custom=capture
            # Mount only the archived standard library, read-only. No inherited host resources.
            conf.preopen_dir(str(self.path/'lib'),'/usr/local/lib',False)
            store.set_wasi(conf)
            instance=self.link.instantiate(store,self.mod)
            try:
                instance.exports(store)['_start'](store)
            except wasm.ExitTrap as e:
                if e.code:
                    return 'error',''
            except wasm.Trap:
                return ('fuel' if store.get_fuel()==0 else 'trap'),''
        if len(data)>1024:
            return 'excess output',''
        return 'ok',data.decode(errors='replace').strip()


def score(judge,tasks,rows,pieces):
    scores={}
    for task,row in zip(tasks,rows):
        name=task['name']
        reply=b''.join(pieces[i] for i in row['ids'] if i not in STOPS).decode(errors='replace')
        blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)\n```',reply,re.S)
        tests=list(cases(name))
        record=dict(total=len(tests),passed=0,status='format',failures={})
        if len(blocks)==1:
            for i,(stdin,expected) in enumerate(tests,1):
                status,value=judge.run(blocks[0],stdin)
                if name=='abc488_b':
                    value=''.join(sorted(value))
                if status!='ok' or value!=expected:
                    record['failures'][i]='wrong' if status=='ok' else status
                else:
                    record['passed']+=1
            record['status']=next(iter(record['failures'].values()),'pass')
        scores[name]=record
    return scores


def main(a):
    if sha(a.manifest)!=PINS['december/manifest.json']:
        raise ValueError("wrong panel")
    tasks=json.loads(a.manifest.read_text())['tasks']
    if [t['name'] for t in tasks]!=list(TASKS):
        raise ValueError("unexpected exercises")
    rows=read_rows(a.raw.read_bytes(),tasks)
    vocab=decode_pieces(a.tok,a.model)
    with tempfile.TemporaryDirectory() as d:
        judge=Judge(a.archive,Path(d))
        scores=score(judge,tasks,rows,vocab)
    print(json.dumps(dict(wasmtime=ENGINE,cpython=ARCHIVE,fuel=FUEL,memory=MEMORY,
                          raw=sha(a.raw),tasks=scores),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('tok','model','manifest','raw','archive'):
        ap.add_argument(k,type=Path)
    main(ap.parse_args())
