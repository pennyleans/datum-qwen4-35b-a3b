"""Retrospective checks of individual code paths. These do not grade an entire repository."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import tempfile

from judge_wasi import Judge, ENGINE, ARCHIVE, FUEL, MEMORY
from hardware import LIVE
from run import sha
from suite import digest
from swe import questions, lines, by_id
from swe_context import sources
from swe_checkout import directory


def function(source,name):
    f,=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name]
    return ''.join(source.splitlines(keepends=True)[f.lineno-1:f.end_lineno])+'\n'


def method(source,cls,name):
    node,=[n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name==cls]
    fun,=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name]
    return ''.join(source.splitlines(keepends=True)[fun.lineno-1:fun.end_lineno])+'\n'


def archs(options):
    # Keep the actual getter, cascade and assignment. No CLI override, string defaults only.
    assign,=[n for n in ast.walk(ast.parse(options)) if isinstance(n,ast.Assign) and
             any(isinstance(t,ast.Name) and t.id=='archs_config_str' for t in n.targets)]
    return ("""
from types import SimpleNamespace
class InheritRule:
    NONE = 0
def ListFormat(sep): return None
"""+''.join(function(options,f) for f in ('_resolve_cascade','_apply_inherit_rule','_stringify_setting'))+
    """class Reader:
    default_options = {'archs':'auto'}
    default_platform_options = {}
    config_options = {}
    config_platform_options = {}
    active_config_overrides = ()
    platform='linux'
"""+method(options,'OptionsReader','get')+"""
args=SimpleNamespace(archs=None)
self=SimpleNamespace(reader=Reader())
for value in [None,'','arm64']:
    self.reader.env = {} if value is None else {'CIBW_ARCHS': value}
    """+ast.unparse(assign)+"""
    print(repr(archs_config_str))
""")


def cache(cached):
    cls,=[n for n in ast.parse(cached).body if isinstance(n,ast.ClassDef) and n.name=='WholeFileCacheFileSystem']
    protocol,=[n for n in cls.body if isinstance(n,ast.Assign) and
               any(isinstance(t,ast.Name) and t.id=='protocol' for t in n.targets)]
    return ("""import inspect
class S3:
    protocol=('s3','s3a')
class Cache:
    """+ast.unparse(protocol)+'\n'+method(cached,'CachingFileSystem','__getattribute__')+"""
fs=Cache()
fs.fs=S3()
print(fs.protocol)
""")


def lines3d(source,issue):
    # Compare the two array operations on the reported points. No submitted code executes here.
    import numpy as np
    expr,=[ast.unparse(c.args[0]) for c in ast.walk(ast.parse(source))
           if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='auto_scale_xyz'
           and c.args and isinstance(c.args[0],ast.Starred) and '_segments3d' in ast.unparse(c.args[0])]
    points=ast.literal_eval(issue.split('edges =',1)[1].split('l=art3d.',1)[0].strip())
    reference=np.array([pt for segment in points for pt in segment]).transpose()
    if reference.shape!=(3,23):raise ValueError('different geometry')
    output='unrecognized operation'
    passed=False
    try:
        if expr=='*np.array(col._segments3d).transpose()':
            axes=np.array(points).transpose()
        elif expr=='*np.concatenate(col._segments3d, axis=0).transpose()':
            axes=np.concatenate(points,axis=0).transpose()
        else:
            raise ValueError('unknown array expression')
    except ValueError as exc:
        if str(exc)=='unknown array expression':raise
        output='ValueError'
    else:
        output=str(axes.shape)
        passed=bool(np.array_equal(axes,reference))
    return dict(expression=expr,numpy=np.__version__,output=output,passed=passed)


EXPECTED={'python-pillow__Pillow-9048':'FileNotFoundError FileNotFoundError\nFileNotFoundError FileNotFoundError',
          'HypothesisWorks__hypothesis-4532':'True True\nTrue',
          'pypa__cibuildwheel-2541':"'auto'\n'auto'\n'arm64'",
          'fsspec__filesystem_spec-1897':'filecache'}
PLOT='matplotlib__matplotlib-30423'


def fixture(key,files):
    start='from __future__ import annotations\n'
    if key.startswith('pypa__'):return start+archs(files['cibuildwheel/options.py'])
    if key.startswith('fsspec__'):return start+cache(files['fsspec/implementations/cached.py'])
    if key=='python-pillow__Pillow-9048':
        return (start+'import builtins, io, os\nfrom typing import cast, IO\nID=[]\n'+
                function(files['src/PIL/_util.py'],'is_path')+
                function(files['src/PIL/Image.py'],'open')+"""
def failure(call,arg):
    try: call(arg)
    except Exception as e: return type(e).__name__
    return 'unexpected success'
for arg in ['',b'']:
    expected=failure(builtins.open,arg)
    actual=failure(open,arg)
    print(expected,actual)
""")
    if key=='HypothesisWorks__hypothesis-4532':
        return (start+'import hashlib\n'+
                function(files['hypothesis-python/src/hypothesis/internal/lambda_sources.py'],'_function_key')+"""
def f(x='a'*80): return x
long=_function_key(f,bounded_size=True)
raw=_function_key(f,bounded_size=False)
print(long[0]==raw[0],long[1]==hashlib.sha384(raw[1].encode()).digest())
def g(x=0): return x
print(_function_key(g,bounded_size=True)==_function_key(g,bounded_size=False))
""")
    raise ValueError('unexpected case')


def judge_pair(work,root,archive):
    record=json.loads((LIVE/'swe/report.json').read_bytes())
    issues=questions(work/'swe.jsonl')
    out={}
    with tempfile.TemporaryDirectory() as tmp:
        judge=Judge(archive,Path(tmp))
        for arm in ('original','resolved'):
            path=root/'submissions'/arm/'attempts.jsonl'
            if sha(path)!=record[arm]['attempts']:
                raise ValueError('attempt drift')
            edits=by_id(lines(path))
            for key in (*EXPECTED,PLOT):
                issue=issues[key]
                files=sources(root,issue)
                data=out.setdefault(key,{})
                def run():
                    if key==PLOT:
                        return lines3d(files['lib/mpl_toolkits/mplot3d/axes3d.py'],issue['problem_statement'])
                    code=fixture(key,files)
                    status,result=judge.run(code,'')
                    expected=EXPECTED[key]
                    return dict(fixture=digest(code.encode()),status=status,output=result,
                                passed=status=='ok' and result==expected)
                if arm=='original':
                    data['unpatched']=run()
                with tempfile.TemporaryDirectory() as t:
                    env=dict(os.environ,GIT_INDEX_FILE=str(Path(t)/'index'))
                    cmd=['git','--git-dir',str(directory(root,issue))]
                    subprocess.run(cmd+['read-tree',issue['base_commit']],env=env,check=True)
                    subprocess.run(cmd+['apply','--cached','-'],input=edits[key]['model_patch'].encode(),
                                   env=env,check=True)
                    for f in record[arm]['rows'][key]['paths']:
                        files[f]=subprocess.check_output(cmd+['show',':'+f],env=env).decode()
                data[arm]=run()
                if data[arm]!=data['original']:
                    raise ValueError('different function result')
    return dict(engine=ENGINE,archive=ARCHIVE,fuel=FUEL,memory=MEMORY,checks=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','root','archive'):p.add_argument(k,type=Path)
    opt=p.parse_args()
    print(json.dumps(judge_pair(opt.work,opt.root,opt.archive),indent=2))
