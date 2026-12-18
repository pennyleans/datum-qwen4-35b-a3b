#!/usr/bin/env python3
"""Thinking-on baselines (the Mods, LAW L-9): prompts for AA-Omniscience-Public and GPQA-Diamond with reasoning on,
and grades of the answers tools/think.sh draws with the L-7 sampler. Python standard library only.

  think.py fetch DATA
      AA-Omniscience-Public (600 questions, Apache-2.0) and its README (the answer and grader prompts), and
      GPQA-Diamond (198, gated: HF_TOKEN must be allowed to read Idavidrein/gpqa) into DATA; prints each SHA-256.
  think.py prompts DATA TOK MODEL OUT [EFFORT]
      OUT/BENCH.ids, one prompt a line, in ask.sh's chat layout with reasoning effort EFFORT (default high) and the
      answer opened with <think>; OUT/BENCH.tasks, the task of each line (GPQA: id and the right letter).
  think.py judge DATA TOK MODEL OUT
      From OUT/omni.answers: OUT/omni-judge.ids, AA's grader prompt for each answer, reasoning off, for a greedy run:
      TEMP=0 MAX=8 sh tools/think.sh OUT omni-judge MODEL [TABLE].
  think.py grade DATA TOK MODEL OUT
      OUT/BENCH.grade.json for each BENCH with answers: per task the think ids (up to </think>), whether the thinking
      closed, the grade; and the totals (GPQA accuracy; Omniscience accuracy, hallucination rate, index; think ids).
TOK is the tokenizer driver (src/tok.c). Never train or tune on these questions (the Mods' scrub list holds them).
"""
import csv, hashlib, io, json, os, random, re, statistics, struct, subprocess, sys, tempfile, urllib.request

HF = "https://huggingface.co/datasets"
OMNI = f"{HF}/ArtificialAnalysis/AA-Omniscience-Public/resolve/main"
FILES = [("omni.csv", f"{OMNI}/AA-Omniscience_dataset_public.csv", False), ("omni-README.md", f"{OMNI}/README.md", False),
         ("gpqa_diamond.csv", f"{HF}/Idavidrein/gpqa/resolve/main/gpqa_diamond.csv", True)]
# simple-evals' multiple-choice prompt (openai/simple-evals, gpqa_eval.py)
GPQA = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
        "'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
        "{q}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def fetch(data):
    os.makedirs(data, exist_ok=True)
    for name, url, gated in FILES:
        out = os.path.join(data, name)
        if not os.path.exists(out):
            req = urllib.request.Request(url)
            if gated and os.environ.get("HF_TOKEN"): req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
            try:
                with urllib.request.urlopen(req) as r, open(out + ".part", "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""): f.write(b)
            except OSError as e:
                if not gated: raise
                print(f"skipped {name}: {e} (gated: accept its terms on the Hub and set HF_TOKEN)"); continue
            os.replace(out + ".part", out)
        print(sha(out), name)


def readme_block(data, name):
    """the text of NAME = \"\"\" ... \"\"\" in the Omniscience README (the prompts AA publishes)"""
    text = open(os.path.join(data, "omni-README.md"), encoding="utf-8").read()
    m = re.search(name + r' = """\n(.*?)"""', text, re.S)
    if not m: raise SystemExit(f"refused: no {name} in omni-README.md")
    return m.group(1)


def tasks(data, bench):
    if bench == "omni":
        ask = readme_block(data, "OMNISCIENCE_ANSWER_PROMPT").strip()
        with open(os.path.join(data, "omni.csv"), newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
        return [(r["question_id"], ask.format(domain=r["domain"], subtopic=r["subtopic"]) + "\n\n" + r["question"]) for r in rows]
    path = os.path.join(data, "gpqa_diamond.csv")
    if not os.path.exists(path): return []
    with open(path, newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        ch = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(hashlib.sha256(r["Record ID"].encode()).digest()).shuffle(order)    # one order per question, anywhere
        c = [ch[i].strip() for i in order]
        out.append((f"{r['Record ID']}\t{'ABCD'[order.index(0)]}", GPQA.format(q=r["Question"].strip(), a=c[0], b=c[1], c=c[2], d=c[3])))
    return out


def tok(tool, model, *args, text=None):
    return subprocess.run([tool, model] + list(args), input=text, capture_output=True, check=True).stdout


def write_prompts(tool, model, out, bench, ts, head, tail):
    with tempfile.NamedTemporaryFile(delete=False) as f:      # tok cases: length-prefixed texts, control tokens off
        for _, q in ts: b = q.encode(); f.write(struct.pack("<I", len(b)) + b)
    lines = tok(tool, model, "cases", f.name, "0", "0").decode().splitlines()
    os.unlink(f.name)
    if len(lines) != len(ts): raise SystemExit(f"refused: tok gave {len(lines)} lines for {len(ts)} {bench} prompts")
    with open(os.path.join(out, bench + ".ids"), "w") as f:
        for l in lines: f.write(" ".join(head + l.split() + tail) + "\n")
    with open(os.path.join(out, bench + ".tasks"), "w") as f:
        for t, _ in ts: f.write(t + "\n")
    n = [len(l.split()) + len(head) + len(tail) for l in lines]
    print(f"{bench}: {len(ts)} prompts, {min(n)} to {max(n)} ids")


def layout(tool, model, effort):
    think = "<think></think>" if effort == "off" else "<think>"
    head = tok(tool, model, "encode", "--special", text=f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n".encode())
    tail = tok(tool, model, "encode", "--special", text=f"<|im_end|>\n<|im_start|>assistant\n{think}".encode())
    return head.decode().split(), tail.decode().split()


def prompts(data, tool, model, out, effort="high"):
    if effort not in ("xhigh", "high", "low"): raise SystemExit("refused: EFFORT is xhigh, high or low (thinking on)")
    os.makedirs(out, exist_ok=True)
    head, tail = layout(tool, model, effort)
    for bench in ("omni", "gpqa"):
        ts = tasks(data, bench)
        if ts: write_prompts(tool, model, out, bench, ts, head, tail)
        else: print(f"{bench}: no data (fetch it first)")


class Answers:
    def __init__(self, tool, model):
        self.pieces = [bytes.fromhex(l) for l in tok(tool, model, "pieces", "1").decode().splitlines()]
        one = lambda s: int(tok(tool, model, "encode", "--special", text=s.encode()).decode())
        self.stops = {one("<|im_end|>"), one("<|endoftext|>")}
        self.close = one("</think>")

    def read(self, out, bench, n):
        with open(os.path.join(out, bench + ".answers")) as f: lines = [l for l in f.read().split("\n") if l.strip()]
        if len(lines) != n: raise SystemExit(f"refused: {bench}: {len(lines)} answers for {n} prompts")
        rows = []
        for l in lines:
            a = [int(x) for x in l.split()]
            stopped = bool(a) and a[-1] in self.stops
            if stopped: a = a[:-1]
            closed = self.close in a
            k = a.index(self.close) if closed else len(a)
            text = b"".join(self.pieces[i] for i in a[k + 1:]).decode("utf-8", "replace").strip() if closed else ""
            rows.append(dict(think_ids=k, closed=closed, stopped=stopped, answer=text))
        return rows


def judge(data, tool, model, out):
    grader = readme_block(data, "OMNISCIENCE_GRADER_TEMPLATE").strip()
    with open(os.path.join(data, "omni.csv"), newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    ans = Answers(tool, model).read(out, "omni", len(rows))
    ts = [(r["question_id"], grader.format(question=r["question"], target=r["answer"], predicted_answer=a["answer"]))
          for r, a in zip(rows, ans)]
    head, tail = layout(tool, model, "off")
    write_prompts(tool, model, out, "omni-judge", ts, head, tail)


def grade(data, tool, model, out):
    A = Answers(tool, model)
    for bench in ("omni", "gpqa"):
        tpath = os.path.join(out, bench + ".tasks")
        if not os.path.exists(os.path.join(out, bench + ".answers")) or not os.path.exists(tpath): continue
        with open(tpath) as f: ts = [l.rstrip("\n") for l in f if l.strip()]
        rows = A.read(out, bench, len(ts))
        if bench == "gpqa":
            for t, r in zip(ts, rows):
                m = re.findall(r"Answer\s*:\s*\$?\(?([ABCD])\b", r["answer"])
                r.update(task=t.split("\t")[0], grade="correct" if m and m[-1] == t.split("\t")[1] else "incorrect")
            tot = dict(accuracy=sum(r["grade"] == "correct" for r in rows) / len(rows))
        else:
            jp = os.path.join(out, "omni-judge.answers")
            if not os.path.exists(jp): print("omni: no omni-judge.answers (run think.py judge, then the judge run)"); continue
            with open(jp) as f: jl = [l.split() for l in f.read().split("\n") if l.strip()]
            if len(jl) != len(rows): raise SystemExit(f"refused: {len(jl)} judge answers for {len(rows)} prompts")
            names = {"A": "correct", "B": "incorrect", "C": "partial", "D": "not_attempted"}
            for t, r, j in zip(ts, rows, jl):
                letter = b"".join(A.pieces[int(i)] for i in j if int(i) not in A.stops).decode("utf-8", "replace").strip()[:1]
                r.update(task=t, grade=names.get(letter, "unjudged") if r["closed"] else "not_attempted")
            c = {g: sum(r["grade"] == g for r in rows) for g in ("correct", "incorrect", "partial", "not_attempted", "unjudged")}
            n = len(rows)
            tot = dict(counts=c, accuracy=c["correct"] / n, hallucination=c["incorrect"] / max(1, n - c["correct"]),
                       index=(c["correct"] - c["incorrect"]) / n)
        th = [r["think_ids"] for r in rows]
        tot.update(n=len(rows), think_ids_median=statistics.median(th), think_ids_mean=sum(th) / len(th),
                   unclosed=sum(not r["closed"] for r in rows))
        for r in rows: r.pop("answer")
        with open(os.path.join(out, bench + ".grade.json"), "w") as f: json.dump(dict(totals=tot, tasks=rows), f, indent=1)
        print(bench, json.dumps(tot))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fetch"] and len(a) == 2: fetch(a[1])
    elif a[:1] == ["prompts"] and len(a) in (5, 6): prompts(*a[1:])
    elif a[:1] == ["judge"] and len(a) == 5: judge(*a[1:])
    elif a[:1] == ["grade"] and len(a) == 5: grade(*a[1:])
    else: raise SystemExit(__doc__)
