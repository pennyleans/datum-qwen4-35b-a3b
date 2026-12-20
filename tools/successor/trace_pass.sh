#!/bin/bash
# Rebuild only the diagnostic binary. The CUDA kernels and normal host code stay pinned.
set -euo pipefail
mkdir -p "$1"
out=$(cd "$1" && pwd)
build=$2
cd "$(dirname "$0")/../.."
python3 - "$out/card.c" <<'PY'
from pathlib import Path
import sys
source=Path('src/df_card.c').read_text()
where='        wait_all();\n        mark(c, P_HEAD);\n        int strict = 1;'
if source.count(where)!=1:
    raise ValueError("unrecognized prefill loop")
probe=r'''        wait_all();
        {
            const size_t bytes=(size_t)hcd*sizeof(float);
            const int last=c->pos+n-1;
            void *tmp=malloc(bytes);
            if(!tmp)abort();
            unsigned char hash[32];
            char hex[65];
            dtoh(tmp,g->res+(cu_ptr)(n-1)*c->slab,bytes);
            df_sha256(tmp,bytes,hash);df_hex(hash,32,hex);
            fprintf(stderr,"pass %d %d %s\n",last,n,hex);
            free(tmp);
        }
        mark(c, P_HEAD);
        int strict = 1;'''
Path(sys.argv[1]).write_text(source.replace(where,probe))
PY
gcc -std=c17 -O3 -ffp-contract=off -Isrc -I"$build" -fopenmp -DDF_CUDA -DDF_EXPERT_TIER \
    -DDF_TIER_PIPE -DDF_TIER_STEP -DDF_TIER_RESOLVE -DDF_TIER_DIRECT=64 -DDF_TIER_HIT \
    tools/successor/probe.c src/df_model.c src/df_gguf.c src/df_math.c src/df_trig.c \
    src/df_common.c src/df_ref.c src/sha256.c "$out/card.c" -ldl -lm -o "$out/prefix"
