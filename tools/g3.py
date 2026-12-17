#!/usr/bin/env python3
"""G3 coding retention (spec 9): prompts for HumanEval+, MBPP+ and LiveCodeBench, and samples from the
answers that ask writes with PROMPT_COUNT 0. Python standard library only; scoring runs elsewhere
(tools/g3_modal.py: evalplus and LiveCodeBench's own test runner).

  g3.py fetch DATA
      HumanEval+ v0.1.10 and MBPP+ v0.2.0 (evalplus releases on GitHub) and LiveCodeBench code_generation_lite
      test5.jsonl and test6.jsonl (the problems added in releases v5 and v6) into DATA; prints each file's SHA-256.
  g3.py prompts DATA TOK MODEL OUT
      OUT/{he,mbpp,lcb}.ids: one prompt a line, the model file's chat layout with reasoning effort off (as ask.sh -e off);
      OUT/{he,mbpp,lcb}.tasks: the task of each line.
  g3.py samples DATA TOK MODEL OUT
      From OUT/BENCH.answers (one line of answer ids a prompt): OUT/{he,mbpp}.jsonl (task_id, solution) for
      evalplus and OUT/lcb.json (question_id, code_list) for LiveCodeBench.
TOK is the tokenizer driver (src/tok.c). The answers are greedy (L-7), so a model gives the same samples anywhere.
"""
import gzip, hashlib, json, os, struct, subprocess, sys, tempfile, urllib.request

HE = ("he", "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz")
MBPP = ("mbpp", "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz")
LCB = [f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{f}" for f in ("test5.jsonl", "test6.jsonl")]

# evalplus 0.3.1 codegen's instruction; LiveCodeBench's generic chat prompt (lcb_runner/prompts/code_generation.py)
EP_INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_STARTER = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
LCB_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
             "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, "
             "it reads the inputs, runs the algorithm and writes output to STDOUT.")
HEAD = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think></think>"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def fetch(data):
    os.makedirs(data, exist_ok=True)
    for url in [HE[1], MBPP[1]] + LCB:
        out = os.path.join(data, url.rsplit("/", 1)[1])
        if not os.path.exists(out):
            with urllib.request.urlopen(url) as r, open(out + ".part", "wb") as f:
                for b in iter(lambda: r.read(1 << 20), b""): f.write(b)
            os.replace(out + ".part", out)
        print(sha(out), os.path.basename(out))


def tasks(data, bench):
    if bench in ("he", "mbpp"):
        name = os.path.basename((HE if bench == "he" else MBPP)[1])
        with gzip.open(os.path.join(data, name), "rt") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        return [(r["task_id"], f"{EP_INSTRUCTION}\n```\n{r['prompt'].strip()}\n```\n") for r in rows]
    out = []
    for url in LCB:
        with open(os.path.join(data, url.rsplit("/", 1)[1])) as f:
            for l in f:
                if not l.strip(): continue
                r = json.loads(l)
                q = f"{LCB_SYSTEM}\n\n### Question:\n{r['question_content']}\n\n"
                if r.get("starter_code"): q += f"### Format: {LCB_STARTER}\n```python\n{r['starter_code']}\n```\n\n"
                else: q += f"### Format: {LCB_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
                out.append((r["question_id"], q + "### Answer: (use the provided format with backticks)\n\n"))
    return out


def tok(tool, model, *args, text=None):
    r = subprocess.run([tool, model] + list(args), input=text, capture_output=True, check=True)
    return r.stdout


def prompts(data, tool, model, out):
    os.makedirs(out, exist_ok=True)
    head = tok(tool, model, "encode", "--special", text=HEAD.encode()).decode().split()
    tail = tok(tool, model, "encode", "--special", text=TAIL.encode()).decode().split()
    for bench in ("he", "mbpp", "lcb"):
        ts = tasks(data, bench)
        with tempfile.NamedTemporaryFile(delete=False) as f:     # tok cases: length-prefixed texts, control tokens off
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


def last_block(text):
    """LiveCodeBench's extract_code: the lines between the last two lines that hold ```"""
    lines = text.split("\n")
    at = [i for i, l in enumerate(lines) if "```" in l]
    return "\n".join(lines[at[-2] + 1:at[-1]]) if len(at) >= 2 else ""


def samples(data, tool, model, out):
    pieces = [bytes.fromhex(l) for l in tok(tool, model, "pieces", "1").decode().splitlines()]
    stops = {int(tok(tool, model, "encode", "--special", text=s.encode()).decode()) for s in ("<|im_end|>", "<|endoftext|>")}
    for bench in ("he", "mbpp", "lcb"):
        path = os.path.join(out, bench + ".answers")
        if not os.path.exists(path): print(f"{bench}: no answers"); continue
        with open(os.path.join(out, bench + ".tasks")) as f: ids = [l.strip() for l in f if l.strip()]
        with open(path) as f: ans = [l for l in f.read().split("\n") if l.strip()]
        if len(ans) != len(ids): raise SystemExit(f"refused: {bench}: {len(ans)} answers for {len(ids)} prompts")
        texts = []
        for l in ans:
            a = [int(x) for x in l.split()]
            if a and a[-1] in stops: a = a[:-1]
            texts.append(b"".join(pieces[i] for i in a).decode("utf-8", "replace"))
        if bench == "lcb":
            with open(os.path.join(out, "lcb.json"), "w") as f:
                json.dump([dict(question_id=t, code_list=[last_block(x)], output_list=[x]) for t, x in zip(ids, texts)], f)
        else:
            with open(os.path.join(out, bench + ".jsonl"), "w") as f:
                for t, x in zip(ids, texts): f.write(json.dumps(dict(task_id=t, solution=x)) + "\n")
        print(f"{bench}: {len(ids)} samples")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fetch"] and len(a) == 2: fetch(a[1])
    elif a[:1] == ["prompts"] and len(a) == 5: prompts(*a[1:])
    elif a[:1] == ["samples"] and len(a) == 5: samples(*a[1:])
    else: raise SystemExit(__doc__)
