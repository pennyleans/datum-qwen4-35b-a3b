"""Ember E0: counterfactual decision branches from exact Glimmer state.

One command. Loads Glimmer once behind the memory guard, runs a greedy trunk
per task, and at fixed steps restores the exact state (token prefix plus file
tree) to (a) replay the step cold, (b) re-enter the trunk's own decision and
(c) fork on Glimmer's own next-best tokens at the action header. Each branch
then runs to a short horizon. One JSON line per branch goes to receipts.jsonl,
and summary.json judges the E0 gates. The model unloads when the run ends.

Display is separate from the engine. Every run appends JSON-line events to
events.jsonl in its run folder (and to stdout with --events -), schema below,
so a TUI or an agent can follow a run without parsing text.

Events, one object per line, always with "event", "t" (seconds since start)
and "run_id":
  run_start   tasks, points, forks, horizon, limit, effort, out
  busy        reason                      (nothing ran; exit 3)
  task_start  task_id, index, of
  trunk_step  task_id, step, action, tokens_out, gpu_s, end
  point       task_id, step, fork_position, margin, top (5 ids)
  branch      task_id, step, kind, rank, action, replay_identical,
              visible, heldback, reached_step, gpu_s
  task_done   task_id, index, of
  error       message                     (exit 2)
  run_end     summary (the summary.json object), exit

Exit codes: 0 gates pass, 1 a gate failed, 2 harness error, 3 card busy.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
VERSION = 1
START, CALL, MORE, END, STOP = 200022, 200023, 200007, 200008, 200001
# Task modules whose unit tests run on CPU in an isolated copy.
MODULES = {"compare_prefill.py": ("test_compare_prefill.py", []),
           "verify_draft.py": ("test_verify_draft.py", ["compare_prefill.py"]),
           "verify_resume.py": ("test_verify_resume.py", ["compare_prefill.py"]),
           "guard_report.py": ("test_guard_report.py", [])}
SYSTEM = ("You fix bugs in a small Python workspace. Use the tools. Read before editing. "
          "Edit with replace. Never edit test files. Run run_tests after each edit. "
          "Call submit when the tests pass.")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ids_sha(ids):
    return sha(struct.pack(f"<{len(ids)}i", *ids))


def fn(name, text, props=(), required=None):
    return dict(type="function", function=dict(name=name, description=text, parameters=dict(
        type="object", properties={p: dict(type="string") for p in props},
        required=list(props if required is None else required), additionalProperties=False)))


TOOLS = [fn("list_files", "List workspace files."),
         fn("read_file", "Read one workspace file.", ["path"]),
         fn("search", "Find a literal string in workspace files.", ["text"]),
         fn("replace", "Replace exactly one occurrence of old with new in a file.", ["path", "old", "new"]),
         fn("run_tests", "Run the workspace unit tests."),
         fn("submit", "Finish with a short summary of the cause and fix.", ["summary"])]


# ---------------------------------------------------------------- tasks

def mutants(src, count, seed):
    """Seeded single-operator mutants that a module's own test kills."""
    rng = random.Random(seed)
    swaps = {ast.Eq: "!=", ast.NotEq: "==", ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">",
             ast.Add: "-", ast.Sub: "+", ast.And: "or", ast.Or: "and"}
    pool = []
    for mod in sorted(MODULES):
        text = (src / mod).read_text()
        lines = text.splitlines(keepends=True)
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in swaps:
                a, b, op = node.left, node.comparators[0], node.ops[0]
            elif isinstance(node, ast.BinOp) and type(node.op) in swaps:
                a, b, op = node.left, node.right, node.op
            elif isinstance(node, ast.BoolOp) and len(node.values) == 2:
                a, b, op = node.values[0], node.values[1], node.op
            else:
                continue
            if a.end_lineno != b.lineno:
                continue
            row = lines[a.end_lineno - 1]
            gap = row[a.end_col_offset:b.col_offset]
            word = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
                    ast.Add: "+", ast.Sub: "-", ast.And: "and", ast.Or: "or"}[type(op)]
            if gap.strip() != word:
                continue
            new = row[:a.end_col_offset] + gap.replace(word, swaps[type(op)], 1) + row[b.col_offset:]
            pool.append((mod, a.end_lineno, "".join(lines[:a.end_lineno - 1]) + new + "".join(lines[a.end_lineno:])))
    rng.shuffle(pool)
    tasks, per = [], defaultdict(int)
    cap = -(-count // len(MODULES))
    for mod, line, text in pool:
        if len(tasks) == count:
            break
        if per[mod] >= cap:
            continue
        test, deps = MODULES[mod]
        files = {f: (src / f).read_text() for f in [test, *deps]}
        files[mod] = text
        with tempfile.TemporaryDirectory() as d:
            for f, t in files.items():
                Path(d, f).write_text(t)
            if run_tests(Path(d), test, [])[1] == 0:
                continue  # the test does not see this mutant
        per[mod] += 1
        prompt = (f"The unit test {test} fails. Find and fix the bug in {mod}. Change source only, "
                  f"keep every interface, and run run_tests before you submit.")
        tasks.append(dict(id=f"mut-{mod[:-3]}-{line}", module=mod, line=line, test=test,
                          files=files, pristine=(src / test).read_text(), prompt=prompt))
    return tasks


# ---------------------------------------------------------------- tools

def tree(w):
    h = hashlib.sha256()
    for p in sorted(w.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(w)).encode() + b"\0" + sha(p.read_bytes()).encode())
    return h.hexdigest()


def run_tests(w, test, sandbox):
    env = dict(PATH=os.environ.get("PATH", "/usr/bin:/bin"), HOME=str(w), PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([*sandbox, sys.executable, "-B", "-m", "unittest", "-q", test[:-3]], cwd=w, env=env,
                           capture_output=True, text=True, timeout=60)
        # Same tree, same text: drop the timing and the workspace path, which vary by copy.
        out = re.sub(r"(Ran \d+ tests?) in [\d.]+s", r"\1", (r.stdout + r.stderr).replace(str(w.resolve()), "."))
        return out[-3000:], r.returncode
    except subprocess.TimeoutExpired:
        return "timed out after 60 s", 124


def inside(w, path):
    p = (w / path).resolve()
    if not p.is_relative_to(w.resolve()) or not p.is_file():
        raise ValueError(f"no such file: {path}")
    return p


def execute(w, task, call, sandbox):
    """Run one tool call. Returns (text, code). Code 0 ok, 1 refused, else the tests' exit."""
    name, args = call["name"], json.loads(call["arguments"])
    try:
        if name == "list_files":
            return "\n".join(sorted(str(p.relative_to(w)) for p in w.rglob("*.py"))), 0
        if name == "read_file":
            return inside(w, args["path"]).read_text()[:12000], 0
        if name == "search":
            hits = [f"{p.relative_to(w)}:{i}: {s.strip()}" for p in sorted(w.rglob("*.py"))
                    for i, s in enumerate(p.read_text().splitlines(), 1) if args["text"] in s]
            return "\n".join(hits[:50]) or "no match", 0
        if name == "replace":
            p = inside(w, args["path"])
            if p.name.startswith("test_"):
                raise ValueError("test files are read-only")
            t = p.read_text()
            if t.count(args["old"]) != 1:
                raise ValueError(f"old text found {t.count(args['old'])} times, expected once")
            p.write_text(t.replace(args["old"], args["new"], 1))
            return "replaced", 0
        if name == "run_tests":
            return run_tests(w, task["test"], sandbox)
        if name == "submit":
            return "submitted", 0
        raise ValueError(f"unknown tool {name}")
    except (ValueError, KeyError, OSError) as e:
        return f"error: {e}", 1


def heldback(w, task, sandbox):
    """The pristine test, kept outside the workspace, against the workspace source."""
    with tempfile.TemporaryDirectory() as d:
        for p in w.glob("*.py"):
            if not p.name.startswith("test_"):
                shutil.copy(p, d)
        Path(d, task["test"]).write_text(task["pristine"])
        return run_tests(Path(d), task["test"], sandbox)[1] == 0


# ---------------------------------------------------------------- model

class Worker:
    """The resident CUDA worker, launched behind the memory guard, with top-k on."""
    def __init__(self, a, log_dir):
        cmd = [str(a.worker), str(a.model), str(a.assistant), str(a.ctx)]
        if a.guard:
            cmd = [sys.executable, "-B", str(a.guard), str(log_dir), *cmd]
        env = dict(os.environ, DATUM_BRANCH_TOPK=str(a.topk))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        if self.p.stdout.readline().strip() != "ready":
            raise RuntimeError("worker did not start; check the guard and model paths")
        self.build = sha(Path(a.worker).read_bytes())

    def run(self, ids, limit, cold=False):
        if self.p.poll() is not None:
            raise RuntimeError("worker stopped")
        self.p.stdin.write(f"{limit} 0 {int(cold)} " + " ".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        gen, top, lse = [], None, None
        while True:
            row = self.p.stdout.readline().split()
            if not row:
                raise RuntimeError("worker exited (memory guard?)")
            if row[0] == "progress":
                continue
            if row[0] == "top":
                lse = float(row[1])
                top = [(int(i), float(v)) for i, v in (x.split(":") for x in row[2:])]
            elif row[0] == "ids":
                gen.extend(map(int, row[1:]))
            elif row[0] == "done":
                _, used, pp, dec, *_, logits, output = row
                if output != ids_sha(gen):
                    raise RuntimeError("worker output mismatch")
                return dict(gen=gen, top=top, lse=lse, used=int(used), prefill_s=float(pp),
                            decode_s=float(dec), logits_sha=logits, output_sha=output)
            else:
                raise RuntimeError(f"bad worker line {row[0]}")

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            self.p.wait(timeout=10)


class Codec:
    """Meta's pinned template in, Glimmer channels out (openchat.py)."""
    def __init__(self, model, effort):
        sys.path.insert(0, str(ROOT))
        from openchat import Template, Answer
        self.t, self.Answer, self.effort = Template(model), Answer, effort
        self.schemas = self.prompt([dict(role="user", content="x")])[1]

    def prompt(self, messages):
        return self.t.prompt(dict(messages=messages, tools=TOOLS), self.effort)

    def parse(self, gen):
        a = self.Answer(self.t.tok, self.schemas)
        try:
            for x in gen:
                a.push(x)
        except ValueError as e:
            return dict(state="malformed", calls=[], text="", error=str(e))
        return dict(state="done" if a.finished else "length", calls=a.calls, text="".join(a.text), error=None)

    def headers(self, gen):
        """Positions of the recipient header of the first message that is not reasoning."""
        at = 0
        for i, x in enumerate(gen):
            if x == CALL:
                name = self.t.tok.decode(gen[at:i], skip_special_tokens=False)
                if not name.rstrip().endswith("to=self"):
                    return [j for j in range(at, i) if gen[j] != START]
            elif x in (MORE, END, STOP):
                at = i + 1
        return []


# ---------------------------------------------------------------- branches

def action(parsed):
    if parsed["state"] != "done" and not parsed["calls"]:
        return parsed["state"]
    return parsed["calls"][0]["name"] if parsed["calls"] else "user"


def step(env, msgs, w, limit, prefix=(), cold=False):
    """One assistant turn from messages (optionally forcing a generated prefix), tools applied to w."""
    ids = env.codec.prompt(msgs)
    room = env.a.ctx - len(ids) - len(prefix)
    r = env.worker.run(ids + list(prefix), max(1, min(limit - len(prefix), room)), cold)
    gen = list(prefix) + r["gen"]
    parsed = env.codec.parse(gen)
    outs = []
    calls = [dict(id=f"call_{len(msgs)}_{i}", type="function", function=c) for i, c in enumerate(parsed["calls"])]
    for c in calls:
        outs.append(execute(w, env.task, c["function"], env.sandbox))
    after = list(msgs) + [dict(role="assistant", content=parsed["text"] or None, **({"tool_calls": calls} if calls else {}))]
    after += [dict(role="tool", tool_call_id=c["id"], name=c["function"]["name"], content=o[0])
              for c, o in zip(calls, outs)]
    end = parsed["state"] != "done" or not calls or any(c["function"]["name"] == "submit" for c in calls)
    return dict(ids=ids, gen=gen, run=r, parsed=parsed, outs=outs, msgs=after, end=end)


def emit(env, event, **kw):
    row = dict(event=event, t=round(time.monotonic() - env.t0, 3), run_id=env.run_id, **kw)
    line = json.dumps(row)
    for f in env.sinks:
        f.write(line + "\n")
        f.flush()


def receipt(env, **kw):
    base = dict(receipt_version=VERSION, run_id=env.run_id, task_id=env.task["id"], task_set=env.a.tasks_kind,
                split="dev", sealed=False, model_id="glimmer-1.5", weights_pin=env.pins, worker_sha=env.build,
                host=os.uname().nodename, started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    base.update(kw)
    env.out.write(json.dumps(base) + "\n")
    env.out.flush()


def turn_fields(s, w, before):
    r = s["run"]
    return dict(context_tokens=len(s["ids"]), gen_token_ids=s["gen"], gen_sha=ids_sha(s["gen"]),
                logits_sha=r["logits_sha"], first_token_top=r["top"], first_token_lse=r["lse"],
                action_class=action(s["parsed"]), parse_state=s["parsed"]["state"],
                tool_calls=[c["name"] for c in s["parsed"]["calls"]],
                tool_codes=[o[1] for o in s["outs"]], tool_out_sha=[sha(o[0].encode()) for o in s["outs"]],
                fs_state_sha_before=before, fs_state_sha_after=tree(w),
                tokens_in=len(s["ids"]) - r["used"], tokens_reused=r["used"], tokens_out=len(r["gen"]),
                prefill_ms=round(1000 * r["prefill_s"], 3), decode_ms=round(1000 * r["decode_s"], 3))


def run_task(env, task):
    a = env.a
    env.task = task
    w0 = env.scratch / task["id"] / "trunk"
    w0.mkdir(parents=True)
    for f, t in task["files"].items():
        (w0 / f).write_text(t)
    msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=task["prompt"])]
    trunk = []
    for n in range(1, a.max_step + 1):
        snap = env.scratch / task["id"] / f"s{n}"
        shutil.copytree(w0, snap)
        before = tree(w0)
        s = step(env, msgs, w0, a.limit)
        trunk.append(dict(n=n, msgs=msgs, snap=snap, before=before, s=s))
        emit(env, "trunk_step", task_id=task["id"], step=n, action=action(s["parsed"]), tokens_out=len(s["run"]["gen"]),
             gpu_s=round(s["run"]["prefill_s"] + s["run"]["decode_s"], 3), end=s["end"])
        receipt(env, branch_id=f"{task['id']}/trunk/{n}", parent_branch_id=None, branch_kind="trunk", step_index=n,
                point_selection_rule=None, **turn_fields(s, w0, before))
        msgs = s["msgs"]
        if s["end"]:
            break
    for t in trunk:
        if t["n"] in a.points:
            branch_point(env, task, t, trunk)


def branch_point(env, task, t, trunk):
    a, s0, n = env.a, t["s"], t["n"]
    pid = f"{task['id']}/s{n}"
    # Control: the same step, cold, with the trunk's tool calls replayed on the restored tree.
    w = env.scratch / task["id"] / f"c{n}"
    shutil.copytree(t["snap"], w)
    c = step(env, t["msgs"], w, a.limit, cold=True)
    same = c["gen"] == s0["gen"] and c["run"]["logits_sha"] == s0["run"]["logits_sha"]
    tools_same = [o[0] for o in c["outs"]] == [o[0] for o in s0["outs"]] and tree(w) == trunk_after(env, task, t)
    receipt(env, branch_id=f"{pid}/control", parent_branch_id=pid, branch_kind="control", step_index=n,
            point_selection_rule="fixed-steps", replay_identical=same, tools_identical=tools_same,
            **turn_fields(c, w, t["before"]))
    emit(env, "branch", task_id=task["id"], step=n, kind="control", rank=None, action=action(c["parsed"]),
         replay_identical=same and tools_same, visible=None, heldback=None, reached_step=n,
         gpu_s=round(c["run"]["prefill_s"] + c["run"]["decode_s"], 3))
    # Decision position: the least certain header token of the first non-reasoning message.
    probes = []
    for q in env.codec.headers(s0["gen"]):
        r = env.worker.run(t["s"]["ids"] + s0["gen"][:q], 1)
        probes.append(dict(pos=q, top=r["top"], lse=r["lse"], argmax_ok=r["gen"][0] == s0["gen"][q],
                           margin=r["top"][0][1] - r["top"][1][1]))
    if not probes:
        r = env.worker.run(t["s"]["ids"], 1)
        probes.append(dict(pos=0, top=r["top"], lse=r["lse"], argmax_ok=r["gen"][0] == s0["gen"][0],
                           margin=r["top"][0][1] - r["top"][1][1]))
    pick = min(probes, key=lambda p: (p["margin"], p["pos"]))
    q = pick["pos"]
    emit(env, "point", task_id=task["id"], step=n, fork_position=q, margin=round(pick["margin"], 4),
         top=[x[0] for x in pick["top"][:5]])
    for rank, (tok, val) in enumerate(pick["top"][:a.forks + 1], 1):
        w = env.scratch / task["id"] / f"f{n}r{rank}"
        shutil.copytree(t["snap"], w)
        b = step(env, t["msgs"], w, a.limit, prefix=s0["gen"][:q] + [tok])
        first = turn_fields(b, w, t["before"])
        reached, msgs, steps = n, b["msgs"], [b]
        while not steps[-1]["end"] and reached < n + a.horizon - 1 and reached < a.stop_step:
            steps.append(step(env, msgs, w, a.limit))
            msgs, reached = steps[-1]["msgs"], reached + 1
        out, code = run_tests(w, task["test"], env.sandbox)
        visible, held = code == 0, heldback(w, task, env.sandbox)
        gpu = round(sum(x["run"]["prefill_s"] + x["run"]["decode_s"] for x in steps), 6)
        emit(env, "branch", task_id=task["id"], step=n, kind="greedy" if rank == 1 else "fork", rank=rank,
             action=first["action_class"], replay_identical=(b["gen"] == s0["gen"]) if rank == 1 else None,
             visible=visible, heldback=held, reached_step=reached, gpu_s=round(gpu, 3))
        receipt(env, branch_id=f"{pid}/fork{rank}", parent_branch_id=pid,
                branch_kind="greedy" if rank == 1 else "fork", step_index=n, point_selection_rule="fixed-steps",
                fork_position=q, fork_rank=rank, fork_token=tok, fork_logprob=val - pick["lse"],
                fork_probes=probes, replay_identical=(b["gen"] == s0["gen"]) if rank == 1 else None,
                horizon_steps=a.horizon, reached_step=reached, stalled=False,
                horizon_actions=[action(x["parsed"]) for x in steps], horizon_gen_sha=[ids_sha(x["gen"]) for x in steps],
                horizon_tokens_out=sum(len(x["run"]["gen"]) for x in steps),
                horizon_gpu_s=gpu, visible_tests_passed=visible, heldback_tests_passed=held,
                submitted=any("submit" in [c["name"] for c in x["parsed"]["calls"]] for x in steps),
                fs_state_sha_end=tree(w), **first)
        shutil.rmtree(w)


def trunk_after(env, task, t):
    """The trunk's tree after step n: the next snapshot, or the live trunk if n was last."""
    nxt = env.scratch / task["id"] / f"s{t['n'] + 1}"
    return tree(nxt if nxt.exists() else env.scratch / task["id"] / "trunk")


# ---------------------------------------------------------------- gates

def summarize(rows, a):
    ctl = [r for r in rows if r["branch_kind"] == "control"]
    grd = [r for r in rows if r["branch_kind"] == "greedy"]
    forks = [r for r in rows if r["branch_kind"] in ("greedy", "fork")]
    points = defaultdict(list)
    for r in forks:
        points[r["parent_branch_id"]].append(r)
    probes = [p for r in grd for p in r["fork_probes"]]
    exact = dict(control_tokens=sum(r["replay_identical"] for r in ctl), control_tools=sum(r["tools_identical"] for r in ctl),
                 controls=len(ctl), greedy_reentry=sum(r["replay_identical"] for r in grd), greedy=len(grd),
                 probe_argmax=sum(p["argmax_ok"] for p in probes), probes=len(probes))
    f1 = (exact["controls"] > 0 and exact["control_tokens"] == exact["control_tools"] == exact["controls"]
          and exact["greedy_reentry"] == exact["greedy"] and exact["probe_argmax"] == exact["probes"])
    diverse = [len({r["action_class"] for r in v}) >= 2 for v in points.values()]
    f2 = sum(diverse) / len(diverse) if diverse else 0.0
    # Where does the variance of the held-back outcome sit: task, point or sibling?
    vals = [float(r["heldback_tests_passed"]) for r in forks]
    total = statistics.pvariance(vals) if len(vals) > 1 else 0.0
    sib = statistics.fmean(statistics.pvariance([float(r["heldback_tests_passed"]) for r in v]) for v in points.values()) if points else 0.0
    by_task = defaultdict(list)
    for r in forks:
        by_task[r["task_id"]].append(float(r["heldback_tests_passed"]))
    task_var = statistics.pvariance([statistics.fmean(v) for v in by_task.values()]) if len(by_task) > 1 else 0.0
    reached = max((r["reached_step"] for r in forks), default=0)
    gpu_s = sum(r["prefill_ms"] + r["decode_ms"] for r in rows) / 1000
    out = dict(receipt_version=VERSION, branches=len(rows) - sum(r["branch_kind"] == "trunk" for r in rows),
               points=len(points), tasks=len({r["task_id"] for r in rows}), exact=exact,
               F1_exact=f1, F2_points_with_two_action_classes=round(f2, 3), F2_pass=f2 >= 0.5,
               F14_max_reached_step=reached, F14_pass=reached <= a.stop_step,
               variance=dict(total=round(total, 4), sibling_share=round(sib / total, 3) if total else None,
                             task_share=round(task_var / total, 3) if total else None),
               heldback_pass_rate=round(statistics.fmean(vals), 3) if vals else None,
               action_classes=sorted({r["action_class"] for r in forks}),
               model_gpu_s=round(gpu_s, 1), priced_usd=round(gpu_s * a.hourly / 3600, 4), hourly_usd=a.hourly)
    out["pass"] = f1 and out["F2_pass"] and out["F14_pass"]
    return out


# ---------------------------------------------------------------- run

def busy(a):
    hold = Path.home() / ".gpu" / "hold"
    if hold.exists():
        return f"{hold} exists: {hold.read_text().strip()[:200]}"
    try:
        import urllib.request
        urllib.request.urlopen(f"http://127.0.0.1:{a.serve_port}/v1/models", timeout=2)
        return f"a Glimmer server answers on port {a.serve_port}"
    except Exception:
        pass
    try:
        used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception as e:
        return f"cannot read nvidia-smi: {e}"
    return f"GPU already holds {used} MiB" if used > a.max_used_mib else None


class Env:
    pass


def main(argv=None):
    g = "/mnt/f/cint-build/astra-glimmer"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=Path(g) / "weights")
    p.add_argument("--assistant", type=Path, default=Path(g) / "dflash")
    p.add_argument("--guard", type=Path, default=Path(g) / "guard.py")
    p.add_argument("--worker", type=Path, default=ROOT / "build/worker")
    p.add_argument("--out", type=Path, default=Path.home() / ".local/share/glimmer-branch")
    p.add_argument("--tasks", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--points", default="2,4,6", help="trunk steps to branch at")
    p.add_argument("--forks", type=int, default=4, help="next-best tokens per point, besides the greedy re-entry")
    p.add_argument("--horizon", type=int, default=2, help="assistant turns per branch, the forked one included")
    p.add_argument("--max-step", type=int, default=7, help="last trunk step")
    p.add_argument("--stop-step", type=int, default=8, help="no branch runs past this step (stall guard)")
    p.add_argument("--limit", type=int, default=1536, help="generated tokens per turn")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="low")
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--hourly", type=float, default=0.2354, help="USD per GPU hour, for the priced column only")
    p.add_argument("--serve-port", type=int, default=11436)
    p.add_argument("--max-used-mib", type=int, default=4096)
    p.add_argument("--keep", action="store_true", help="keep snapshots (deleted by default)")
    p.add_argument("--summary", type=Path, help="only re-judge an existing receipts.jsonl")
    p.add_argument("--events", choices=["-"], help="also write events to stdout (human lines go to stderr)")
    a = p.parse_args(argv)
    a.points = [int(x) for x in a.points.split(",") if x]
    a.tasks_kind = "mutants-glimmer-tools"
    if a.summary:
        rows = [json.loads(s) for s in a.summary.read_text().splitlines()]
        out = summarize(rows, a)
        print(json.dumps(out, indent=1))
        return 0 if out["pass"] else 1
    env = Env()
    env.a, env.t0 = a, time.monotonic()
    env.run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:4]
    env.sinks = [sys.stdout] if a.events else []
    # A display that closes its pipe or a terminal that hangs up still releases the hold.
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE):
        signal.signal(sig, lambda *_: sys.exit(130))
    why = busy(a)
    if why:
        emit(env, "busy", reason=why)
        print(f"busy: {why}. Nothing ran.", file=sys.stderr)
        return 3
    env.sandbox = ["unshare", "-rn"]
    if subprocess.run([*env.sandbox, "true"], capture_output=True).returncode:
        emit(env, "error", message="unshare -rn unavailable")
        print("unshare -rn is unavailable; refusing to run model-written edits without it", file=sys.stderr)
        return 2
    run = a.out / env.run_id
    run.mkdir(parents=True)
    env.sinks.append(open(run / "events.jsonl", "a"))
    env.scratch = run / "snap"
    tasks = mutants(ROOT, a.tasks, a.seed)
    (run / "tasks.json").write_text(json.dumps([{k: v for k, v in t.items() if k not in ("files", "pristine")} for t in tasks], indent=1))
    hold = Path.home() / ".gpu" / "hold"
    hold.parent.mkdir(exist_ok=True)
    hold.write_text(f"branch_pilot {os.getpid()} {env.run_id}\n")
    print(f"run {env.run_id}: {len(tasks)} tasks, receipts in {run}", file=sys.stderr, flush=True)
    emit(env, "run_start", tasks=len(tasks), points=a.points, forks=a.forks, horizon=a.horizon, limit=a.limit,
         effort=a.effort, out=str(run))
    t0 = env.t0
    try:
        env.pins = json.loads((ROOT / "pins.json").read_bytes()).get("rev")
        env.codec = Codec(a.model, a.effort)
        env.worker = Worker(a, run)
        env.build = env.worker.build
        with open(run / "receipts.jsonl", "a", buffering=1) as env.out:
            for i, task in enumerate(tasks, 1):
                emit(env, "task_start", task_id=task["id"], index=i, of=len(tasks))
                run_task(env, task)
                emit(env, "task_done", task_id=task["id"], index=i, of=len(tasks))
                print(f"task {i}/{len(tasks)} {task['id']} done at {time.monotonic() - t0:.0f} s", file=sys.stderr, flush=True)
    except Exception as e:
        emit(env, "error", message=f"{type(e).__name__}: {e}")
        print(f"harness error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    finally:
        if getattr(env, "worker", None):
            env.worker.close()
        if hold.exists() and hold.read_text().startswith(f"branch_pilot {os.getpid()} "):
            hold.unlink()
        if not a.keep:
            shutil.rmtree(env.scratch, ignore_errors=True)
    rows = [json.loads(s) for s in (run / "receipts.jsonl").read_text().splitlines()]
    out = summarize(rows, a)
    out.update(run_id=env.run_id, wall_s=round(time.monotonic() - t0, 1), command=" ".join(sys.argv))
    (run / "summary.json").write_text(json.dumps(out, indent=1))
    emit(env, "run_end", summary=out, exit=0 if out["pass"] else 1)
    print(json.dumps(out, indent=1), file=sys.stderr)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
