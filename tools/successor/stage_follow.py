"""Build a small CUDA comparison in a fresh folder. No model or scoring files are copied."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from compare_follow import SCRIPTS
from hardware import LIVE, generation
from live_panel import questions
from run import HERE, TARGETS, sha

OPTIONS={'groups':{'GROUP':1},'fused':{'ROUTE':1},'direct':{'DIRECT':128},
         'hit':{'HIT':1},'combo':{'HIT':1,'DIRECT':64}}
ROOT=HERE.parents[1]


def stage(panel,work,parent,out,compile_main=True):
    # Parent contains the same base, PTX8 and resolve modules as the isolation panel.
    opts=OPTIONS[panel]
    out=out.resolve()
    if compile_main:
        env={k:v for k,v in os.environ.items() if not k.startswith('DF_TIER_')}
        env.update({'DF_TIER_'+k:str(v) for k,v in opts.items()})
        out.mkdir(parents=True)
        subprocess.run(['sh',HERE/'build_live.sh',out],env=env,cwd=ROOT,check=True)
    script=SCRIPTS.get(panel,'prefill_panel.sh')
    pins=LIVE/(panel+'.manifest')
    ref=(LIVE/'4060-trace/results/base.log').read_bytes().splitlines(keepends=True)
    prompts=questions(work)
    short=prompts['sanity.ids'].splitlines(keepends=True)
    data={'trace.ref':b''.join(x for x in ref if x.startswith(b'decode ')),
          'functions.sh':(HERE/'isolate.sh').read_bytes().split(b'./live_test ')[0],
          'run.sh':(HERE/script).read_bytes(),'sanity.ids':prompts['sanity.ids'],
          'pack.ids':b''.join(short[i] for i in (10,10,11,12))+prompts['w65536.ids'],
          'generation.ids':generation(work),'base.sha':(TARGETS['weights']+'  base.dpf\n').encode(),
          'table.sha':(TARGETS['table']+'  table.dpf\n').encode()}
    for line in pins.read_text().splitlines():
        h,key=line.split()
        dest=out/key
        dest.parent.mkdir(exist_ok=True)
        if key in data:
            dest.write_bytes(data[key])
        elif key in ('audit','small','large'):
            flags=['-DDF_CUDA','-DDF_EXPERT_TIER','-DDF_TIER_PIPE','-DDF_TIER_STEP','-DDF_TIER_RESOLVE']
            extra=dict(opts)
            if key=='audit':flags.append('-DDF_LIVE_TRACE')
            else:extra['DIRECT']=64 if key=='small' else 256
            flags+=['-DDF_TIER_'+k+'='+str(v) for k,v in extra.items()]
            subprocess.run(['gcc','-std=c17','-O3','-ffp-contract=off','-Isrc','-I'+str(out),
                            *flags,'-fopenmp','tools/successor/probe.c','src/df_model.c',
                            'src/df_gguf.c','src/df_math.c','src/df_trig.c','src/df_common.c',
                            'src/df_ref.c','src/sha256.c','src/df_card.c','-ldl','-lm','-o',dest],
                           check=True,cwd=ROOT)
        elif key!='tier' and not key.startswith('ptx/'):
            src='tier' if key=='resolve' else key.replace('resolvedptx/','ptx/')
            shutil.copyfile(parent/src,dest)
            if key in ('base','resolve','live_test'):dest.chmod(0o755)
        if sha(dest)!=h:raise ValueError('different artifact: '+key)
    shutil.copyfile(pins,out/'manifest')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=OPTIONS)
    for k in ('work','parent','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    stage(a.panel,a.work,a.parent,a.out)
