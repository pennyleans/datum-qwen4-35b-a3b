#!/usr/bin/env python3
"""Thinking-on dev slices for the Mods (LAW L-9): prompts with reasoning on, a judge pass with reasoning off, and
grades of the answers tools/think.sh draws with the L-7 sampler. Python standard library only.

  think.py fetch DATA
      AA-Omniscience-Public (600 questions, Apache-2.0) and its README (AA's answer and grader prompts), MATH-500, and
      GPQA-Diamond (gated: HF_TOKEN, or the hf command line's saved token, must be allowed to read Idavidrein/gpqa) into DATA; prints each SHA-256.
  think.py prompts DATA TOK MODEL OUT [--effort E] [--holdout]
      The dev slices, each OUT/BENCH.ids (one prompt a line, ask.sh's chat layout, reasoning effort E, default high,
      the answer opened with <think>) and OUT/BENCH.tasks: omni-dev (60 of 600, domain-stratified), math-dev (50 of
      500, subject-stratified), gpqa-dev (50 of 198, domain-stratified, when DATA has it). --holdout writes
      omni-holdout instead (the other 540), for a run after a Mod wins on the dev slices.
  think.py fetch-train DATA [MB]
      The first MB (default 48) megabytes of nvidia/OpenScience OS-Q3-235B-4.jsonl (synthetic four-choice
      science questions, CC-BY-4.0, decontaminated by its makers against GPQA, MMLU and MMLU-Pro), whole lines
      only, as DATA/osci.jsonl; prints its SHA-256. A public dataset: no token is sent. For training a Mod,
      never for grading one.
  think.py prompts DATA TOK MODEL OUT --train N|hardN
      OUT/osci-N.ids and .tasks: N questions of osci.jsonl in the order of SHA-256(SALT, line) (hardN: of the fifth
      with the longest reference solutions, as OUT/osci-hardN), in the GPQA
      prompt's layout, each with the letter its reference solution ends on; the options in one shuffled order a
      question (its own SHA-256), as GPQA's, unless an option names others (all of the above, A and C, ...). Scrub them (tools/mod_scrub.py)
      before a trainer sees them.
  think.py judge DATA TOK MODEL OUT
      For each BENCH with answers that needs a judge (omni-*, math-*): OUT/BENCH-judge.ids, one prompt an answer,
      reasoning off, for a greedy run: TEMPERATURE=0 MAX=8 sh tools/think.sh OUT BENCH-judge MODEL [TABLE].
  think.py grade DATA TOK MODEL OUT
      OUT/BENCH.grade.json for each BENCH with answers (and judge answers where it needs them): per task the think
      ids (up to </think>), whether the thinking closed, the grade; the totals (accuracy; Omniscience hallucination
      rate, index and its AA v5.0.2 points: 10 accuracy + 5 (1 - hallucination); think ids median and mean).
  think.py first-close TOK MODEL OUT BENCH...
      For letter benches (gpqa-*, osci-*), from the drawn answers alone: the grade and think ids had the
      thinking closed at its first, second or third paragraph break that follows a named letter and opens a
      doubt (train_think.py's close rule without the reference), the letter named last there taken as the
      answer; OUT/BENCH.first-close.json. An estimate of what a mod that learned the rule could gain.
  think.py diverge TOK MODEL BASE_OUT NEW_OUT BENCH...
      Two runs of the same prompts and seeds (e.g. the base and a mod): per answer the first id where they part
      (the L-7 key is the absolute position and prefill bytes are step bytes, so every id before it is the one a
      replay of the base answer under the new model draws, and a run that resumes there is byte-identical), the
      text around it, whether it falls on a paragraph break, inside the thinking, and on </think>; the shared ids
      against all of the new run's ids (the decode a divergence prefilter skips); grades side by side when both
      runs have BENCH.grade.json. NEW_OUT/BENCH.diverge.json.
A slice is fixed by the dataset's bytes alone: each stratum takes its share of the slice (largest remainder), and
within a stratum rows go round robin over its sub-strata, each in the order of SHA-256(SALT, id). TOK is the
tokenizer driver (src/tok.c). Never train or tune on these questions (the Mods' scrub list holds all of them).
"""
import csv, hashlib, json, os, random, re, statistics, struct, subprocess, sys, tempfile, urllib.request

HF = "https://huggingface.co/datasets"
OMNI = f"{HF}/ArtificialAnalysis/AA-Omniscience-Public/resolve/main"
FILES = [("omni.csv", f"{OMNI}/AA-Omniscience_dataset_public.csv", False), ("omni-README.md", f"{OMNI}/README.md", False),
         ("math500.jsonl", f"{HF}/HuggingFaceH4/MATH-500/resolve/main/test.jsonl", False),
         ("gpqa_diamond.csv", f"{HF}/Idavidrein/gpqa/resolve/main/gpqa_diamond.csv", True)]
OMNI_SHA = "1e04603dafa3bd0d16d8151f07a5eb74c43d90c3a85d2fca120da2359174d02f"   # the 600 questions the slices cut
SALT = "datum-mods-dev-1"
SLICE = {"omni": 60, "math": 50, "gpqa": 50}
# simple-evals' multiple-choice prompt (openai/simple-evals, gpqa_eval.py)
GPQA = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
        "'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
        "{q}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}")
MATH = ("Solve the following math problem step by step. The last line of your response should be of the form "
        "Answer: $ANSWER (without quotes) where $ANSWER is the answer to the problem.\n\n{q}\n\n"
        "Remember to put your answer on its own line after \"Answer:\", and you do not need to use a \\boxed command.")
MATH_JUDGE = ("Do these two answers to the same math problem name the same mathematical value or object? Allow only "
              "trivial rewriting (order of terms, equivalent fractions or decimals, spacing, units the problem implies).\n\n"
              "Answer 1: {a}\nAnswer 2: {b}\n\nReply with only Yes or No.")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def hf_token():
    """HF_TOKEN, else the token the hf command line saved (HF_HOME, else ~/.cache/huggingface)"""
    if os.environ.get("HF_TOKEN"): return os.environ["HF_TOKEN"]
    p = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "token")
    return open(p).read().strip() if os.path.exists(p) else ""


def fetch(data):
    os.makedirs(data, exist_ok=True)
    for name, url, gated in FILES:
        out = os.path.join(data, name)
        if not os.path.exists(out):
            req = urllib.request.Request(url)
            if gated and hf_token(): req.add_header("Authorization", "Bearer " + hf_token())
            try:
                with urllib.request.urlopen(req) as r, open(out + ".part", "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""): f.write(b)
            except OSError as e:
                if not gated: raise
                print(f"skipped {name}: {e} (gated: accept its terms on the Hub and set HF_TOKEN)"); continue
            os.replace(out + ".part", out)
        print(sha(out), name)


OSCI = "https://huggingface.co/datasets/nvidia/OpenScience/resolve/main/OS-Q3-235B-4.jsonl"


def fetch_train(data, mb=48):
    """a prefix of the OpenScience four-choice file by an HTTP range, cut at its last whole line"""
    os.makedirs(data, exist_ok=True)
    out = os.path.join(data, "osci.jsonl")
    if not os.path.exists(out):
        req = urllib.request.Request(OSCI, headers={"Range": f"bytes=0-{int(mb) * (1 << 20) - 1}"})
        with urllib.request.urlopen(req) as r: b = r.read()
        with open(out + ".part", "wb") as f: f.write(b[: b.rfind(b"\n") + 1])
        os.replace(out + ".part", out)
    print(sha(out), "osci.jsonl")


def osci_rows(data):
    """(id, question, [A, B, C, D], letter, length of the reference solution) of each parseable line of osci.jsonl;
    id = the line's SHA-256"""
    rows = []
    for l in open(os.path.join(data, "osci.jsonl"), encoding="utf-8"):
        if not l.strip(): continue
        r = json.loads(l)
        m = re.match(r"(.*?)\s*A:\s*(.*?)\s*B:\s*(.*?)\s*C:\s*(.*?)\s*D:\s*(.*?)\s*$", r.get("input", ""), re.S)
        a = re.findall(r"\\boxed\{\s*\(?([ABCD])\)?\s*\}|[Aa]nswer(?: is)?\s*:?\s*\**\(?([ABCD])\b", r.get("output", "").split("</think>")[-1])
        if not m or not a: continue
        rows.append((hashlib.sha256(l.strip().encode()).hexdigest()[:16], m.group(1).strip(), [m.group(i).strip() for i in range(2, 6)], "".join(a[-1]),
                     len(r.get("output", ""))))
    return rows


def readme_block(data, name):
    """the text of NAME = \"\"\" ... \"\"\" in the Omniscience README (the prompts AA publishes)"""
    text = open(os.path.join(data, "omni-README.md"), encoding="utf-8").read()
    m = re.search(name + r' = """\n(.*?)"""', text, re.S)
    if not m: raise SystemExit(f"refused: no {name} in omni-README.md")
    return m.group(1)


def key(i): return hashlib.sha256(f"{SALT}\0{i}".encode()).hexdigest()


def cut(rows, rid, stratum, sub, n):
    """(slice, rest): n rows, each stratum its share by largest remainder, round robin over sub-strata within it"""
    st = {}
    for r in rows: st.setdefault(stratum(r), []).append(r)
    total = len(rows)
    share = {s: n * len(v) / total for s, v in st.items()}
    take = {s: int(x) for s, x in share.items()}
    for s in sorted(st, key=lambda s: (-(share[s] - take[s]), key(s)))[: n - sum(take.values())]: take[s] += 1
    pick = set()
    for s, v in st.items():
        subs = {}
        for r in v: subs.setdefault(sub(r), []).append(r)
        queues = [sorted(q, key=lambda r: key(rid(r))) for _, q in sorted(subs.items(), key=lambda kv: key(kv[0]))]
        i = 0
        while sum(len(q) for q in queues) and len([1 for r in v if rid(r) in pick]) < take[s]:
            q = queues[i % len(queues)]
            if q: pick.add(rid(q.pop(0)))
            i += 1
    return [r for r in rows if rid(r) in pick], [r for r in rows if rid(r) not in pick]


def omni_rows(data):
    path = os.path.join(data, "omni.csv")
    if sha(path) != OMNI_SHA: raise SystemExit(f"refused: omni.csv is not the pinned file ({OMNI_SHA[:8]})")
    with open(path, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def tasks(data, bench):
    """[(task line, prompt text)] of a slice; [] when its data is absent"""
    name, part = bench.split("-")
    if name == "osci":
        rows = osci_rows(data)
        if part.startswith("hard"):         # the fifth with the longest reference solutions: the questions that make a model doubt
            cut5 = sorted(r[4] for r in rows)[len(rows) * 4 // 5]
            rows, part = [r for r in rows if r[4] >= cut5], part[4:]
        rows = sorted(rows, key=lambda r: key(r[0]))[: int(part)]
        out = []
        for i, q, o, c, _ in rows:      # its letters lean to C: one order per question, as GPQA's, unless an option names others
            order = list(range(4))
            if not any(re.search(r"\b(above|below|both|neither|all of|none of)\b|\b[ABCD]\s*(and|or|,)\s*[ABCD]\b", x, re.I) for x in o):
                random.Random(hashlib.sha256(i.encode()).digest()).shuffle(order)
            o2 = [o[k] for k in order]
            out.append((f"{i}\t{'ABCD'[order.index('ABCD'.index(c))]}", GPQA.format(q=q, a=o2[0], b=o2[1], c=o2[2], d=o2[3])))
        return out
    if name == "omni":
        rows = omni_rows(data)
        dev, rest = cut(rows, lambda r: r["question_id"], lambda r: r["domain"], lambda r: r["topic"], SLICE["omni"])
        ask = readme_block(data, "OMNISCIENCE_ANSWER_PROMPT").strip()
        return [(r["question_id"], ask.format(domain=r["domain"], subtopic=r["subtopic"]) + "\n\n" + r["question"])
                for r in (dev if part == "dev" else rest)]
    if name == "math":
        path = os.path.join(data, "math500.jsonl")
        if not os.path.exists(path): return []
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        dev, _ = cut(rows, lambda r: r["unique_id"], lambda r: r["subject"], lambda r: str(r["level"]), SLICE["math"])
        return [(r["unique_id"], MATH.format(q=r["problem"].strip())) for r in dev]
    path = os.path.join(data, "gpqa_diamond.csv")
    if not os.path.exists(path): return []
    with open(path, newline="", encoding="utf-8") as f: rows = list(csv.DictReader(f))
    dev, _ = cut(rows, lambda r: r["Record ID"], lambda r: r["High-level domain"], lambda r: r["Subdomain"], SLICE["gpqa"])
    out = []
    for r in dev:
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


def prompts(data, tool, model, out, effort="high", holdout=False, train=""):
    if effort not in ("xhigh", "high", "low"): raise SystemExit("refused: --effort is xhigh, high or low (thinking on)")
    os.makedirs(out, exist_ok=True)
    head, tail = layout(tool, model, effort)
    for bench in ([f"osci-{train}"] if train else ["omni-holdout"] if holdout else ["omni-dev", "math-dev", "gpqa-dev"]):
        ts = tasks(data, bench)
        if ts: write_prompts(tool, model, out, bench, ts, head, tail)
        else: print(f"{bench}: no data (fetch it first; GPQA is gated)")


class Answers:
    def __init__(self, tool, model):
        self.pieces = [bytes.fromhex(l) for l in tok(tool, model, "pieces", "1").decode().splitlines()]
        one = lambda s: int(tok(tool, model, "encode", "--special", text=s.encode()).decode())
        self.stops = {one("<|im_end|>"), one("<|endoftext|>")}
        self.close = one("</think>")

    def text(self, ids): return b"".join(self.pieces[i] for i in ids if i not in self.stops).decode("utf-8", "replace").strip()

    def read(self, out, bench, n):
        with open(os.path.join(out, bench + ".answers")) as f: lines = [l for l in f.read().split("\n") if l.strip()]
        if len(lines) != n: raise SystemExit(f"refused: {bench}: {len(lines)} answers for {n} prompts")
        rows = []
        for l in lines:
            a = [int(x) for x in l.split()]
            stopped = bool(a) and a[-1] in self.stops
            closed = self.close in a
            k = a.index(self.close) if closed else len(a) - stopped
            rows.append(dict(think_ids=k, closed=closed, stopped=stopped, answer=self.text(a[k + 1:]) if closed else ""))
        return rows


DOUBT = re.compile(r"\s*(Wait|But\b|Hmm|Actually|Alternatively|However|Hold on|Let me (double|re|check|verify|make sure|confirm|think again)|To be (sure|thorough|safe)|Double-check|Just to)")


NAMES = [re.compile(p, re.I) for p in (
    r"answer\s*(?:is|would be|should be|must be|:)\s*(?:option\s*)?\**\(?(?-i:([ABCD]))\)?\b",
    r"\b(?:option|choice)\s*\(?(?-i:([ABCD]))\)?\s*(?:is|seems|looks)\s*(?:the\s*)?(?:correct|right|best)",
    r"\bso\s*(?:it'?s\s*|the\s*answer\s*is\s*)?\(?(?-i:([ABCD]))\)\s*[.\n]")]


def last_named(text):
    """the letter the thinking named last as its answer, or None (letters in capitals only)"""
    best = (-1, None)
    for p in NAMES:
        for m in p.finditer(text): best = max(best, (m.end(), m.group(1)))
    return best[1]


def first_close(tool, model, out, names):
    """For letter benches: the grade and think ids if the thinking had closed at its Nth paragraph break that
    follows a named letter and opens a doubt (N = 1, 2, 3; the letter named last there taken as the answer),
    against the answers as drawn. An estimate from the drawn traces: no model runs."""
    A = Answers(tool, model)
    brk = {i for i, p in enumerate(A.pieces) if p.strip(b"\n") == b"" and p.count(b"\n") >= 2}
    for bench in names:
        if not bench.startswith(("gpqa", "osci")): raise SystemExit(f"refused: {bench}: first-close takes letter benches")
        T = [l.rstrip("\n").split("\t") for l in open(os.path.join(out, bench + ".tasks")) if l.strip()]
        R = A.read(out, bench, len(T))
        Aid = [[int(x) for x in l.split()] for l in open(os.path.join(out, bench + ".answers")) if l.strip()]
        rows, tot = [], {"drawn": [0, 0], 1: [0, 0], 2: [0, 0], 3: [0, 0]}
        for (task, gold), r, ans in zip(T, R, Aid):
            k = r["think_ids"]
            m = re.findall(r"Answer\s*:\s*\$?\(?([ABCD])\b", r["answer"])
            fin = m[-1] if r["closed"] and m else None
            stops = []
            for j in range(k):
                if ans[j] not in brk: continue
                L = last_named(A.text(ans[:j + 1]))
                if L and DOUBT.match(A.text(ans[j + 1:j + 24])): stops.append((j, L))
            row = dict(task=task, gold=gold, drawn=fin, think_ids=k, stops=[[j, L] for j, L in stops])
            tot["drawn"][0] += fin == gold; tot["drawn"][1] += k
            for n in (1, 2, 3):
                j, L = stops[n - 1] if len(stops) >= n else (k, fin)
                tot[n][0] += L == gold; tot[n][1] += j
            rows.append(row)
        N = len(rows)
        summary = {str(key): dict(correct=c, accuracy=c / N, think_ids_mean=t / N) for key, (c, t) in tot.items()}
        with open(os.path.join(out, bench + ".first-close.json"), "w") as f: json.dump(dict(totals=summary, tasks=rows), f, indent=1)
        for key, v in summary.items():
            print(f"{bench} {'as drawn' if key == 'drawn' else 'close at stop ' + key}: {v['correct']}/{N}, think ids mean {v['think_ids_mean']:.0f}")


def lookup(src, y, j, D, g=3):
    """Replay of y from id j with drafts looked up in src (the prompt and the base answer) and in y's own past: at
    each turn the D ids after the latest earlier place where y's last g ids appear, checked in one pass. Exact for a
    run that draws y, since a checked id is kept only when it is the id drawn there (the L-7 key is the position).
    Returns the passes with drafts, the plain steps, and the ids the drafted passes kept."""
    seen = {}
    def add(seq, a, b):
        for t in range(max(a, g), b): seen[tuple(seq[t - g:t])] = (seq, t)
    add(src, 0, len(src)); add(y, 0, j)
    i, passes, steps, kept = j, 0, 0, 0
    while i < len(y):
        hit = seen.get(tuple(y[i - g:i])) if i >= g else None
        if hit:
            seq, t = hit
            d = seq[t:min(t + D, i if seq is y else len(seq))]; a = 0     # only ids drawn by now
            while a < len(d) and i + a < len(y) and d[a] == y[i + a]: a += 1
            passes += 1; kept += a; step = a + 1
        else:
            steps += 1; step = 1
        add(y, i, min(len(y), i + step)); i += step
    return dict(drafted_passes=passes, plain_steps=steps, drafted_kept=kept)

def diverge(tool, model, base, new, names):
    """first divergence of two runs over the same prompts and seeds; no model runs"""
    A = Answers(tool, model)
    brk = {i for i, p in enumerate(A.pieces) if p.strip(b"\n") == b"" and p.count(b"\n") >= 2}
    ids = lambda out, b: [[int(x) for x in l.split()] for l in open(os.path.join(out, b + ".answers")) if l.strip()]
    def grades(out, b):
        p = os.path.join(out, b + ".grade.json")
        return [t.get("grade") for t in json.load(open(p))["tasks"]] if os.path.exists(p) else None
    for bench in names:
        X, Y = ids(base, bench), ids(new, bench)
        pp = os.path.join(base, bench + ".ids")
        P = [[int(v) for v in l.split()] for l in open(pp) if l.strip()] if os.path.exists(pp) else [[] for _ in X]
        if len(X) != len(Y): raise SystemExit(f"refused: {bench}: {len(X)} base answers, {len(Y)} new")
        gx, gy = grades(base, bench), grades(new, bench)
        rows = []
        for n, (x, y) in enumerate(zip(X, Y)):
            j = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            same = x == y
            k = x.index(A.close) if A.close in x else len(x)
            row = dict(line=n + 1, first=None if same else j, base_ids=len(x), new_ids=len(y), shared=j,
                       in_think=j < k, at_break=j > 0 and x[j - 1] in brk, base_tok=A.text(x[j:j + 1]) if j < len(x) else "(end)",
                       new_tok=A.text(y[j:j + 1]) if j < len(y) else "(end)", new_closes=j < len(y) and y[j] == A.close,
                       before=A.text(x[max(0, j - 24):j])[-80:], base_after=A.text(x[j:j + 16])[:60], new_after=A.text(y[j:j + 16])[:60])
            if gx and gy: row.update(base_grade=gx[n], new_grade=gy[n])
            row["lookup"] = {str(D): lookup(P[n] + x, y, j, D) for D in (4, 8, 16)}
            rows.append(row)
        d = sorted(r["shared"] for r in rows if r["first"] is not None)
        tot = dict(answers=len(rows), identical=sum(r["first"] is None for r in rows), shared_ids=sum(r["shared"] for r in rows),
                   new_ids=sum(r["new_ids"] for r in rows), base_ids=sum(r["base_ids"] for r in rows),
                   first_min=d[0] if d else None, first_median=statistics.median(d) if d else None,
                   first_mean=sum(d) / len(d) if d else None, first_max=d[-1] if d else None,
                   first_under_64=sum(v < 64 for v in d), in_think=sum(r["in_think"] for r in rows if r["first"] is not None),
                   at_break=sum(r["at_break"] for r in rows if r["first"] is not None),
                   new_closes_there=sum(r["new_closes"] for r in rows if r["first"] is not None))
        tot["skippable_fraction"] = tot["shared_ids"] / max(1, tot["new_ids"])
        for D in ("4", "8", "16"):
            L = [r["lookup"][D] for r in rows]
            tot[f"lookup_{D}"] = {k: sum(v[k] for v in L) for k in L[0]}
        if gx and gy:
            tot["grade_changes"] = sum(r["base_grade"] != r["new_grade"] for r in rows)
        with open(os.path.join(new, bench + ".diverge.json"), "w") as f: json.dump(dict(totals=tot, answers=rows), f, indent=1)
        print(bench, json.dumps(tot))

def benches(out, suffix=".answers"):
    return sorted(f[: -len(suffix)] for f in os.listdir(out) if f.endswith(suffix) and not f[: -len(suffix)].endswith("-judge")
                  and f[: -len(suffix)].split("-")[0] in ("omni", "math", "gpqa", "osci"))


def final(text):
    """the answer of an 'Answer: X' last line (math), or ''"""
    m = re.findall(r"Answer\s*:\s*(.+)", text)
    return m[-1].strip().strip("$").strip() if m else ""


def norm(s):
    s = re.sub(r"\\(left|right|!|,|;|displaystyle)", "", s).replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    return re.sub(r"\s+", "", s).rstrip(".").lower()


def gold(data, bench):
    if bench.startswith("omni"):
        return {r["question_id"]: r for r in omni_rows(data)}
    return {r["unique_id"]: r for r in (json.loads(l) for l in open(os.path.join(data, "math500.jsonl"), encoding="utf-8") if l.strip())}


def judge(data, tool, model, out):
    A = Answers(tool, model)
    head, tail = layout(tool, model, "off")
    for bench in benches(out):
        if bench.startswith(("gpqa", "osci")): continue
        with open(os.path.join(out, bench + ".tasks")) as f: ts = [l.rstrip("\n") for l in f if l.strip()]
        rows, g = A.read(out, bench, len(ts)), gold(data, bench)
        if bench.startswith("omni"):
            grader = readme_block(data, "OMNISCIENCE_GRADER_TEMPLATE").strip()
            jp = [(t, grader.format(question=g[t]["question"], target=g[t]["answer"], predicted_answer=r["answer"])) for t, r in zip(ts, rows)]
        else:
            jp = [(t, MATH_JUDGE.format(a=g[t]["answer"], b=final(r["answer"]) or "(none)")) for t, r in zip(ts, rows)]
        write_prompts(tool, model, out, bench + "-judge", jp, head, tail)


def grade(data, tool, model, out):
    A = Answers(tool, model)
    for bench in benches(out):
        with open(os.path.join(out, bench + ".tasks")) as f: ts = [l.rstrip("\n") for l in f if l.strip()]
        rows = A.read(out, bench, len(ts))
        tot = {}
        if bench.startswith(("gpqa", "osci")):
            for t, r in zip(ts, rows):
                m = re.findall(r"Answer\s*:\s*\$?\(?([ABCD])\b", r["answer"])
                r.update(task=t.split("\t")[0], grade="correct" if m and m[-1] == t.split("\t")[1] else "incorrect")
        else:
            jp = os.path.join(out, bench + "-judge.answers")
            if not os.path.exists(jp): print(f"{bench}: no {bench}-judge.answers (think.py judge, then the judge run)"); continue
            with open(jp) as f: jl = [[int(x) for x in l.split()] for l in f.read().split("\n") if l.strip()]
            if len(jl) != len(rows): raise SystemExit(f"refused: {len(jl)} judge answers for {len(rows)} prompts")
            g = gold(data, bench)
            for t, r, j in zip(ts, rows, jl):
                said = A.text(j)
                if bench.startswith("omni"):
                    names = {"A": "correct", "B": "incorrect", "C": "partial", "D": "not_attempted"}
                    r.update(task=t, grade=names.get(said[:1], "unjudged") if r["closed"] else "not_attempted", domain=g[t]["domain"])
                else:
                    f_ = final(r["answer"])
                    ok = bool(f_) and (norm(f_) == norm(g[t]["answer"]) or said.lower().startswith("yes"))
                    r.update(task=t, grade="correct" if ok else "incorrect", subject=g[t]["subject"])
        n = len(rows)
        c = {k: sum(r["grade"] == k for r in rows) for k in ("correct", "incorrect", "partial", "not_attempted", "unjudged")}
        tot.update(counts={k: v for k, v in c.items() if v}, accuracy=c["correct"] / n)
        if bench.startswith("omni"):
            h = c["incorrect"] / max(1, n - c["correct"])
            tot.update(hallucination=h, index=(c["correct"] - c["incorrect"]) / n, aa_points=10 * c["correct"] / n + 5 * (1 - h),
                       by_domain={d: sum(r["grade"] == "correct" for r in rows if r["domain"] == d) / sum(r["domain"] == d for r in rows)
                                  for d in sorted({r["domain"] for r in rows})})
        th = [r["think_ids"] for r in rows]
        tot.update(n=n, think_ids_median=statistics.median(th), think_ids_mean=sum(th) / n, unclosed=sum(not r["closed"] for r in rows),
                   omni_csv_sha256=OMNI_SHA, salt=SALT)
        for r in rows: r.pop("answer")
        with open(os.path.join(out, bench + ".grade.json"), "w") as f: json.dump(dict(totals=tot, tasks=rows), f, indent=1)
        print(bench, json.dumps(tot))


if __name__ == "__main__":
    a = sys.argv[1:]
    flags = {x for x in a if x == "--holdout"}
    eff = a[a.index("--effort") + 1] if "--effort" in a else "high"
    train = a[a.index("--train") + 1] if "--train" in a else ""
    if train and not re.fullmatch(r"(hard)?[1-9][0-9]*", train): raise SystemExit("refused: --train N or hardN")
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--effort", "--train"))]
    if pos[:1] == ["fetch"] and len(pos) == 2: fetch(pos[1])
    elif pos[:1] == ["fetch-train"] and len(pos) in (2, 3): fetch_train(*pos[1:])
    elif pos[:1] == ["prompts"] and len(pos) == 5: prompts(*pos[1:], effort=eff, holdout="--holdout" in flags, train=train)
    elif pos[:1] == ["judge"] and len(pos) == 5: judge(*pos[1:])
    elif pos[:1] == ["grade"] and len(pos) == 5: grade(*pos[1:])
    elif pos[:1] == ["first-close"] and len(pos) >= 5: first_close(pos[1], pos[2], pos[3], pos[4:])
    elif pos[:1] == ["diverge"] and len(pos) >= 6: diverge(pos[1], pos[2], pos[3], pos[4], pos[5:])
    else: raise SystemExit(__doc__)
