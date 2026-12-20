#!/bin/bash
# Build two untimed prefill probes from private source copies.
# Start and end are zero-based positions. End is exclusive.
set -euo pipefail
mkdir -p "$1"
out=$(cd "$1" && pwd)
build=$(cd "$2" && pwd)
cd "$(dirname "$0")/../.."
python3 - "$out/card-rows.c" "$3" "$4" <<'PY'
from pathlib import Path
import sys
lo,hi=map(int,sys.argv[2:])
if not 0<=lo<hi<=131072 or hi-lo>1024:
    raise ValueError("choose one to 1024 positions within 128K")
source=Path('src/df_card.c').read_text()
needle="        ffn(c, L);\n"
if source.count(needle)!=1:
    raise ValueError("trunk boundary changed")
probe=r'''
        if (c->nb && il<m->n_layer && c->pos<STOP_POS && c->pos+c->nb>START_POS) {
            const size_t bytes=(size_t)hcd*sizeof(float);
            void *tmp=malloc(bytes);
            if(!tmp) abort();
            wait_all();
            for(int b=0;b<c->nb;++b) {
                int pos=c->pos+b;
                if(pos<START_POS || pos>=STOP_POS) continue;
                unsigned char hash[32];
                char hex[65];
                dtoh(tmp,c->g.res+c->so+(cu_ptr)b*c->slab,bytes);
                df_sha256(tmp,bytes,hash);
                df_hex(hash,32,hex);
                fprintf(stderr,"spot %d %d %s\n",pos,il,hex);
            }
            free(tmp);
        }
'''
Path(sys.argv[1]).write_text(source.replace(needle,needle+probe.replace('START_POS',str(lo)).replace('STOP_POS',str(hi))))
PY
common=(-std=c17 -O3 -ffp-contract=off -Isrc -I"$build" -fopenmp -DDF_CUDA
    tools/successor/probe.c src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c
    src/df_common.c src/df_ref.c src/sha256.c "$out/card-rows.c" -ldl -lm)
gcc "${common[@]}" -o "$out/rows-base"
gcc -DDF_EXPERT_TIER -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_DIRECT=64 \
    -DDF_TIER_HIT "${common[@]}" -o "$out/rows-tier"
