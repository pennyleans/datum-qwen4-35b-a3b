"""Make benchmark-only CUDA host variants. Never modify the release driver."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
GPU_FLAGS=['-DDF_EXPERT_TIER','-DDF_TIER_PIPE','-DDF_TIER_STEP','-DDF_TIER_RESOLVE']


def sub(s,a,b):
    if s.count(a)!=1:
        raise ValueError('diagnostic source anchor changed: '+a)
    return s.replace(a,b)


def render(mode):
    card=(ROOT/'src/df_card.c').read_text()
    host=(ROOT/'src/df_tier_host.h').read_text()
    if mode in ('mapped','idle'):
        # The same arenas and indexing with all 256 experts at their logical index.
        host=sub(host,'const int cut=df_tier_layout[10240+i],back=df_tier_layout[10280+i];',
                 'const int cut=0,back=0;')
        host=sub(host,'if (!cut || back<=cut || !y->gate_exps','if (!y->gate_exps')
        host=sub(host,'int e=df_tier_layout[256*i+j];','int e=j;')
        host=sub(host,'uint8_t *cpu=pin_alloc(n);','uint8_t *cpu=pin_alloc(16);')
        if mode=='mapped':
            card=sub(card,'if (L-c->L<40) {\n        cu_ptr meta=', 'if (0) {\n        cu_ptr meta=')
    elif mode=='local':
        # Same real picks, victims and payloads. Refill from HBM instead of the host.
        host=sub(host,'c->tier_data[i]=put(c,s,sizeof *s);',
                 's->host=put(c,cpu,n);\n        c->tier_data[i]=put(c,s,sizeof *s);')
    elif mode!='audit':
        raise ValueError('unexpected diagnostic')
    return card,host


def build(path):
    path=path.resolve()
    if not (path/'tier_layout.h').is_file():
        raise ValueError('build the resolved runtime first')
    common=['gcc','-std=c17','-O3','-ffp-contract=off','-Wall','-Wextra','-Isrc','-I'+str(path),
            '-DDF_CUDA','-fopenmp','tools/successor/probe.c','src/df_model.c','src/df_gguf.c',
            'src/df_math.c','src/df_trig.c','src/df_common.c','src/df_ref.c','src/sha256.c']
    for key in ('mapped','idle','local','audit'):
        card,host=render(key)
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'df_card.c'
            src.write_text(card)
            (Path(tmp)/'df_tier_host.h').write_text(host)
            opts=GPU_FLAGS+['-DDF_LIVE_TRACE'] if key=='audit' else GPU_FLAGS[:1]
            subprocess.run(common+opts+[str(src),'-ldl','-lm','-o',str(path/key)],check=True,cwd=ROOT)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    build(p.parse_args().out)
