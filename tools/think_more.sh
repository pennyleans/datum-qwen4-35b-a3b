#!/bin/sh
# A larger thinking budget for the answers that ran out of it: every answer of the listed benches in OUT that did
# not stop goes on from where it ended, with MORE answer ids, all on one model load (generate --seeds), into NEW.
# The sampler keys each draw on the seed and the position (LAW L-7), and the prompt plus the answer so far
# prefills to the same logits as the steps that drew it, so a continued answer is the one a single run with the
# larger budget draws. NEW then holds each whole bench (stopped answers copied, the others continued) for
# tools/think.py judge and grade.
# usage: sh tools/think_more.sh OUT NEW MODEL.gguf [TABLE.gguf_file]
# Environment: BENCHES (default: every BENCH.answers in OUT but the judges), MORE (answer ids added, default
#   8192), SEED (the seed the first runs used, default 0), PY, and think.sh's TEMPERATURE, TOP_K, TOP_P, STOPS,
#   CPU (the first runs' values). A stopped run resumes.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 3 ] || [ $# -eq 4 ] || { echo "usage: sh tools/think_more.sh OUT NEW MODEL.gguf [TABLE.gguf_file]" >&2; exit 2; }
o=$1; new=$2; shift 2
PY=${PY:-python3}
. "$here/tools/cc.sh"
mkdir -p "$new/more"
# more/c.ids: each unstopped answer's prompt and answer so far; more/c.seeds: the seed it drew with; more/c.index
[ -s "$new/more/c.index" ] || $PY - "$o" "$new" "$here" "$1" "$cc" "${BENCHES:-}" "${SEED:-0}" <<'EOF'
import os, shutil, subprocess, sys
o, new, here, model, cc, benches, seed0 = sys.argv[1:]
if os.environ.get("STOPS"): stops = {int(x) for x in os.environ["STOPS"].split()}
else:
    tok = os.path.join(new, "more", "build", "tok")
    os.makedirs(os.path.dirname(tok), exist_ok=True)
    if not os.path.exists(tok):
        subprocess.run([cc, "-std=c17", "-O2", "-I" + os.path.join(here, "src"), os.path.join(here, "src/df_tok.c"),
                        os.path.join(here, "src/df_gguf.c"), os.path.join(here, "src/tok.c"), "-o", tok], check=True)
    stops = {int(subprocess.run([tok, model, "encode", "--special"], input=s.encode(), capture_output=True, check=True).stdout)
             for s in ("<|im_end|>", "<|endoftext|>")}
bs = benches.split() or sorted(f[:-8] for f in os.listdir(o) if f.endswith(".answers") and not f[:-8].endswith("-judge"))
ids, sds, idx = [], [], []
for b in bs:
    P = [l.split() for l in open(os.path.join(o, b + ".ids")) if l.strip()]
    A = [l.split() for l in open(os.path.join(o, b + ".answers")) if l.strip()]
    if len(P) != len(A): sys.exit(f"refused: {b}: {len(A)} answers for {len(P)} prompts")
    for f in (".ids", ".tasks"): shutil.copy(os.path.join(o, b + f), os.path.join(new, b + f))
    for k, (p, a) in enumerate(zip(P, A), 1):
        if a and int(a[-1]) in stops: continue
        ids.append(" ".join(p + a)); sds.append(str(int(seed0) + k - 1)); idx.append(f"{b} {k}")
if not ids: sys.exit("nothing to continue: every answer stopped")
for name, rows in (("c.ids", ids), ("c.seeds", sds), ("c.index", idx)):
    with open(os.path.join(new, "more", name), "w") as f: f.write("\n".join(rows) + "\n")
print(f"{len(ids)} answers to continue: " + ", ".join(idx))
EOF
SEEDS=$new/more/c.seeds MAX=${MORE:-8192} sh "$here/tools/think.sh" "$new/more" c "$@"
$PY - "$o" "$new" <<'EOF'
import collections, os, sys
o, new = sys.argv[1:]
idx = [l.split() for l in open(os.path.join(new, "more", "c.index")) if l.strip()]
C = [l.split() for l in open(os.path.join(new, "more", "c.answers")) if l.strip()]
if len(C) != len(idx): sys.exit(f"refused: {len(C)} of {len(idx)} continuations so far (run again to resume)")
more = collections.defaultdict(dict)
for (b, k), c in zip(idx, C): more[b][int(k)] = c
for b in sorted({b for b, _ in idx}):
    A = [l.split() for l in open(os.path.join(o, b + ".answers")) if l.strip()]
    with open(os.path.join(new, b + ".answers"), "w") as f:
        for k, a in enumerate(A, 1): f.write(" ".join(a + more[b].get(k, [])) + "\n")
    print(f"{b}: {len(more[b])} of {len(A)} answers continued, in {new}")
EOF
