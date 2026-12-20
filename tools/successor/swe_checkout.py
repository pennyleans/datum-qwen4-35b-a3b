"""Fetch only pinned public base revisions into a local read-only object store."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import re
import subprocess

from swe import questions

def git(base,*args):
    return subprocess.check_output(['git','--git-dir',str(base),*args],
          env=dict(os.environ,GIT_TERMINAL_PROMPT='0'),timeout=240)

def directory(root,task):
    repo=task['repo']
    commit=task['base_commit']
    if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+',repo) or not re.fullmatch('[0-9a-f]{40}',commit):
        raise ValueError('wrong public source')
    return root/commit

def fetch(root,task):
    base=directory(root,task)
    commit=task['base_commit']
    if not base.exists():
        subprocess.run(['git','init','-q','--bare','--object-format=sha1',str(base)],check=True)
    url='https://github.com/'+task['repo']+'.git'
    if not (base/'FETCH_HEAD').exists():
        git(base,'fetch','--no-tags','-q','--depth=1',url,commit)
    if git(base,'rev-parse','FETCH_HEAD^{commit}').decode().strip()!=commit:
        raise ValueError('wrong checkout')
    print(task['repo'],commit[:10],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tasks',type=Path)
    p.add_argument('destination',type=Path)
    opt=p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(2) as jobs:
        list(jobs.map(lambda t:fetch(opt.destination,t),questions(opt.tasks).values()))
