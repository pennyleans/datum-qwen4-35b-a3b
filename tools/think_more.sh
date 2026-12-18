#!/bin/sh
# A larger thinking budget for the answers that ran out of it: each answer of OUT/BENCH that did not stop goes on
# from where it ended, with MORE answer ids, into NEW. The sampler keys each draw on the seed and the position
# (LAW L-7), and the prompt plus the answer so far prefills to the same logits as the steps that drew it, so a
# continued answer is the one a single run with the larger budget draws. NEW then holds the whole bench (stopped
# answers copied, the others continued) for tools/think.py grade, or judge and grade.
# usage: sh tools/think_more.sh OUT BENCH NEW MODEL.gguf [TABLE.gguf_file]
# Environment: MORE (answer ids added, default 8192), SEED (the seed the first run used, default 0), PY, and
#   think.sh's TEMPERATURE, TOP_K, TOP_P, STOPS, CPU (the first run's values). Each continued answer resumes when stopped.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 4 ] || [ $# -eq 5 ] || { echo "usage: sh tools/think_more.sh OUT BENCH NEW MODEL.gguf [TABLE.gguf_file]" >&2; exit 2; }
o=$1; b=$2; new=$3; shift 3
PY=${PY:-python3}
. "$here/tools/cc.sh"
mkdir -p "$new/more"
# the answers that did not end with a stop id (<|im_end|> or <|endoftext|>), each with its prompt and answer so far
ks=$($PY - "$o" "$b" "$new" "$here" "$1" "$cc" <<'EOF'
import os, shutil, subprocess, sys
o, b, new, here, model, cc = sys.argv[1:]
if os.environ.get("STOPS"): stops = {int(x) for x in os.environ["STOPS"].split()}
else:
    tok = os.path.join(new, "more", "build", "tok")
    os.makedirs(os.path.dirname(tok), exist_ok=True)
    if not os.path.exists(tok):
        subprocess.run([cc, "-std=c17", "-O2", "-I" + os.path.join(here, "src"), os.path.join(here, "src/df_tok.c"),
                        os.path.join(here, "src/df_gguf.c"), os.path.join(here, "src/tok.c"), "-o", tok], check=True)
    stops = {int(subprocess.run([tok, model, "encode", "--special"], input=s.encode(), capture_output=True, check=True).stdout)
             for s in ("<|im_end|>", "<|endoftext|>")}
P = [l.split() for l in open(os.path.join(o, b + ".ids")) if l.strip()]
A = [l.split() for l in open(os.path.join(o, b + ".answers")) if l.strip()]
if len(P) != len(A): sys.exit(f"refused: {len(A)} answers for {len(P)} prompts")
for f in (".ids", ".tasks"): shutil.copy(os.path.join(o, b + f), os.path.join(new, b + f))
ks = []
for k, (p, a) in enumerate(zip(P, A), 1):
    if a and int(a[-1]) in stops: continue
    d = os.path.join(new, "more", str(k)); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "c.ids"), "w") as f: f.write(" ".join(p + a) + "\n")
    ks.append(str(k))
print(" ".join(ks))
EOF
)
echo "$(date -u +%H:%M:%SZ) $b: $(echo $ks | wc -w) answers to continue: $ks"
for k in $ks; do
    SEED=$(( ${SEED:-0} + k - 1 )) MAX=${MORE:-8192} sh "$here/tools/think.sh" "$new/more/$k" c "$@"
done
$PY - "$o" "$b" "$new" <<'EOF'
import os, sys
o, b, new = sys.argv[1:]
A = [l.split() for l in open(os.path.join(o, b + ".answers")) if l.strip()]
for k in range(1, len(A) + 1):
    p = os.path.join(new, "more", str(k), "c.answers")
    if os.path.isdir(os.path.dirname(p)):
        c = [l.split() for l in open(p) if l.strip()]
        if len(c) != 1: sys.exit(f"refused: answer {k} has no continuation yet ({p})")
        A[k - 1] = A[k - 1] + c[0]
with open(os.path.join(new, b + ".answers"), "w") as f:
    for a in A: f.write(" ".join(a) + "\n")
print(f"{b}: {len(A)} answers in {new}")
EOF
