#!/usr/bin/env python3
"""Texts for src/route_probe.c: one text a line, A (the index of the first scored id), then the ids.

  route_texts.py code DATA TOK MODEL OUT
      OUT/code.txt and OUT/code.tasks: each HumanEval+ and MBPP+ task (DATA as tools/g3.py fetch) as G3's
      prompt (tools/g3.py prompts, reasoning effort off) followed by the task's canonical solution as the
      answer: "```python", the code, "```", then <|im_end|>. A is the first answer id, so only the
      answer is scored. HumanEval+ code is the prompt and its canonical body; MBPP+ code is the solution.
  route_texts.py heldout IDS OUT.txt
      a file of one sequence a line (G0's held-out text) with A = 1: every position scored, as tools/nll.py.
  route_texts.py answers G3OUT OUT
      OUT/answers.txt and OUT/answers.tasks: each G3 prompt of G3OUT/{he,mbpp,lcb}.ids followed by its answer
      line of G3OUT/BENCH.answers, A at the answer's first id.
TOK is the tokenizer driver (src/tok.c). Python standard library only."""
import gzip, json, os, struct, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3


def encode_many(tool, model, texts):
    with tempfile.NamedTemporaryFile(delete=False) as f:     # tok cases: length-prefixed texts, control tokens off
        for t in texts: b = t.encode(); f.write(struct.pack("<I", len(b)) + b)
    lines = g3.tok(tool, model, "cases", f.name, "0", "0").decode().splitlines()
    os.unlink(f.name)
    if len(lines) != len(texts): raise SystemExit(f"refused: tok gave {len(lines)} lines for {len(texts)} texts")
    return [l.split() for l in lines]


def code(data, tool, model, out):
    os.makedirs(out, exist_ok=True)
    head = g3.tok(tool, model, "encode", "--special", text=g3.HEAD.encode()).decode().split()
    tail = g3.tok(tool, model, "encode", "--special", text=g3.TAIL.encode()).decode().split()
    end = g3.tok(tool, model, "encode", "--special", text=b"<|im_end|>").decode().split()
    if len(end) != 1: raise SystemExit("refused: <|im_end|> is not one id")
    rows, qs, answers = [], [], []
    for bench, src in (("he", g3.HE), ("mbpp", g3.MBPP)):
        with gzip.open(os.path.join(data, os.path.basename(src[1])), "rt") as f:
            rs = [json.loads(l) for l in f if l.strip()]
        for r, (tid, q) in zip(rs, g3.tasks(data, bench)):
            body = (r["prompt"] + r["canonical_solution"]) if bench == "he" else r["canonical_solution"]
            rows.append(tid); qs.append(q); answers.append("```python\n" + body.strip("\n") + "\n```")
    qi, ai = encode_many(tool, model, qs), encode_many(tool, model, answers)
    with open(os.path.join(out, "code.txt"), "w") as f, open(os.path.join(out, "code.tasks"), "w") as g:
        for tid, q, a in zip(rows, qi, ai):
            p = head + q + tail
            f.write(" ".join([str(len(p))] + p + a + end) + "\n"); g.write(tid + "\n")
    n = [len(head) + len(tail) + len(q) + len(a) + 1 for q, a in zip(qi, ai)]
    print(f"code: {len(rows)} texts, {sum(n)} ids, {sum(len(a) + 1 for a in ai)} scored")


def heldout(ids, out):
    with open(ids) as f, open(out, "w") as g:
        n = 0
        for l in f:
            if l.split(): g.write("1 " + l.strip() + "\n"); n += 1
    print(f"heldout: {n} texts")


def answers(g3out, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "answers.txt"), "w") as f, open(os.path.join(out, "answers.tasks"), "w") as g:
        for bench in ("he", "mbpp", "lcb"):
            ps = [l.split() for l in open(os.path.join(g3out, bench + ".ids")) if l.strip()]
            an = [l.split() for l in open(os.path.join(g3out, bench + ".answers")) if l.strip()]
            ts = [l.strip() for l in open(os.path.join(g3out, bench + ".tasks")) if l.strip()]
            if not (len(ps) == len(an) == len(ts)): raise SystemExit(f"refused: {bench}: {len(ps)} prompts, {len(an)} answers, {len(ts)} tasks")
            for p, a, t in zip(ps, an, ts):
                f.write(" ".join([str(len(p))] + p + a) + "\n"); g.write(f"{bench} {t}\n")
    print("answers: written")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["code"] and len(a) == 5: code(*a[1:])
    elif a[:1] == ["heldout"] and len(a) == 3: heldout(*a[1:])
    elif a[:1] == ["answers"] and len(a) == 3: answers(*a[1:])
    else: raise SystemExit(__doc__)
