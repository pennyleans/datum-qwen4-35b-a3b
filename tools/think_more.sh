#!/bin/sh
# A larger thinking budget for the answers that ran out of it: every answer of the listed benches in OUT that did
# not stop goes on from where it ended, with MORE answer ids, all on one model load (generate --seeds), into NEW.
# The sampler keys each draw on the seed and the position (LAW L-7), and the prompt plus the answer so far
# prefills to the same logits as the steps that drew it, so a continued answer is the one a single run with the
# larger budget draws. NEW then holds each whole bench (stopped answers copied, the others continued) for
# tools/think.py judge and grade.
# CUT=B instead closes thinking at a budget: every answer that thought longer than B ids is cut after its first B
# think ids, "\n</think>\n\n" is put in, and the model answers from there (at most ANSWER ids), so NEW holds the
# bench as a think budget of B would have left it.
# usage: sh tools/think_more.sh OUT NEW MODEL.gguf [TABLE.gguf_file]
# Environment: BENCHES (default: every BENCH.answers in OUT but the judges), MORE (answer ids added, default
#   8192), CUT and ANSWER (default 1024), SEED (the seed the first runs used, default 0), PY, and think.sh's
#   TEMPERATURE, TOP_K, TOP_P, STOPS, CPU (the first runs' values); CLOSE (the close's ids, </think> second;
#   needed when STOPS is given). A stopped run resumes.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 3 ] || [ $# -eq 4 ] || { echo "usage: sh tools/think_more.sh OUT NEW MODEL.gguf [TABLE.gguf_file]" >&2; exit 2; }
o=$1; new=$2; shift 2
PY=${PY:-python3}
. "$here/tools/cc.sh"
mkdir -p "$new/more"
# more/c.ids: each unstopped answer's prompt and answer so far; more/c.seeds: the seed it drew with; more/c.index
[ -s "$new/more/c.index" ] || $PY - "$o" "$new" "$here" "$1" "$cc" "${BENCHES:-}" "${SEED:-0}" "${CUT:-0}" <<'EOF'
import os, shutil, subprocess, sys
o, new, here, model, cc, benches, seed0, cut = sys.argv[1:]
cut = int(cut)
if os.environ.get("STOPS"):
    stops = {int(x) for x in os.environ["STOPS"].split()}; close = os.environ.get("CLOSE", "").split()
    think_end = int(close[1]) if len(close) > 1 else -1
else:
    tok = os.path.join(new, "more", "build", "tok")
    os.makedirs(os.path.dirname(tok), exist_ok=True)
    if not os.path.exists(tok):
        subprocess.run([cc, "-std=c17", "-O2", "-I" + os.path.join(here, "src"), os.path.join(here, "src/df_tok.c"),
                        os.path.join(here, "src/df_gguf.c"), os.path.join(here, "src/tok.c"), "-o", tok], check=True)
    enc = lambda t: subprocess.run([tok, model, "encode", "--special"], input=t.encode(), capture_output=True, check=True).stdout.decode().split()
    stops = {int(enc(t)[0]) for t in ("<|im_end|>", "<|endoftext|>")}
    close = enc("\n</think>\n\n"); think_end = int(enc("</think>")[0])
if cut and (len(close) < 2 or str(think_end) not in close):
    sys.exit("refused: the close does not hold </think> as one id (set CLOSE with STOPS)")
bs = benches.split() or sorted(f[:-8] for f in os.listdir(o) if f.endswith(".answers") and not f[:-8].endswith("-judge"))
ids, sds, idx = [], [], []
for b in bs:
    P = [l.split() for l in open(os.path.join(o, b + ".ids")) if l.strip()]
    A = [l.split() for l in open(os.path.join(o, b + ".answers")) if l.strip()]
    if len(P) != len(A): sys.exit(f"refused: {b}: {len(A)} answers for {len(P)} prompts")
    for f in (".ids", ".tasks"): shutil.copy(os.path.join(o, b + f), os.path.join(new, b + f))
    for k, (p, a) in enumerate(zip(P, A), 1):
        if cut:                                     # thought longer than CUT ids: think ids up to </think>, else all
            t = [int(x) for x in a]; n = t.index(think_end) if think_end in t else len(t) - (bool(t) and t[-1] in stops)
            if n <= cut: continue
            a = a[:cut] + close
        elif a and int(a[-1]) in stops: continue
        ids.append(" ".join(p + a)); sds.append(str(int(seed0) + k - 1)); idx.append(f"{b} {k}")
if not ids: sys.exit("nothing to continue: every answer stopped")
if cut: open(os.path.join(new, "more", "c.close"), "w").write(" ".join(close) + "\n")
for name, rows in (("c.ids", ids), ("c.seeds", sds), ("c.index", idx)):
    with open(os.path.join(new, "more", name), "w") as f: f.write("\n".join(rows) + "\n")
print(f"{len(ids)} answers to continue: " + ", ".join(idx))
EOF
max=${MORE:-8192}; [ "${CUT:-0}" = 0 ] || max=${ANSWER:-1024}
SEEDS=$new/more/c.seeds MAX=$max sh "$here/tools/think.sh" "$new/more" c "$@"
$PY - "$o" "$new" "${CUT:-0}" <<'EOF'
import collections, os, sys
o, new, cut = sys.argv[1:]
cut = int(cut)
close = open(os.path.join(new, "more", "c.close")).read().split() if cut else []
idx = [l.split() for l in open(os.path.join(new, "more", "c.index")) if l.strip()]
C = [l.split() for l in open(os.path.join(new, "more", "c.answers")) if l.strip()]
if len(C) != len(idx): sys.exit(f"refused: {len(C)} of {len(idx)} continuations so far (run again to resume)")
more = collections.defaultdict(dict)
for (b, k), c in zip(idx, C): more[b][int(k)] = c
for b in sorted({b for b, _ in idx}):
    A = [l.split() for l in open(os.path.join(o, b + ".answers")) if l.strip()]
    with open(os.path.join(new, b + ".answers"), "w") as f:
        for k, a in enumerate(A, 1):
            if k not in more[b]: f.write(" ".join(a) + "\n")
            else: f.write(" ".join((a[:cut] + close if cut else a) + more[b][k]) + "\n")
    print(f"{b}: {len(more[b])} of {len(A)} answers continued, in {new}")
EOF
