"""CPU checks for branch_pilot.py with a stand-in model. No GPU, weights or tokenizer."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest

import branch_pilot as bp

NAMES = {10: "list_files", 11: "run_tests", 12: "submit", 13: "user"}


def h(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], "little")


class FakeCodec:
    """Turns are [recipient, CALL, body, END]. The prompt ends with marker 99."""
    def prompt(self, msgs):
        return [len(msgs)] + [b for b in hashlib.sha256(json.dumps(msgs).encode()).digest()[:6]] + [99]

    def parse(self, gen):
        if len(gen) < 4 or gen[1] != bp.CALL or gen[3] != bp.END or gen[0] not in NAMES:
            return dict(state="malformed" if len(gen) >= 4 else "length", calls=[], text="", error="fake")
        name = NAMES[gen[0]]
        if name == "user":
            return dict(state="done", calls=[], text="done", error=None)
        args = {"summary": "fix"} if name == "submit" else {}
        return dict(state="done", calls=[dict(name=name, arguments=json.dumps(args))], text="", error=None)

    def headers(self, gen):
        return [0]


class FakeWorker:
    """Autoregressive and deterministic: the next token depends only on the context."""
    build = "fake"

    def __init__(self):
        self.calls = 0

    def next(self, ctx):
        cut = len(ctx) - ctx[::-1].index(99)
        p, o = ctx[:cut], ctx[cut:]
        if not o:
            first = 10 + h(p) % 2 if p[0] < 6 else 12
            order = [first] + [r for r in NAMES if r != first]
            return [(t, 5.0 - i) for i, t in enumerate(order)]
        if len(o) == 1:
            return [(bp.CALL, 9.0), (bp.END, 1.0)]
        if len(o) == 2:
            return [(h(p, o[0]) % 50, 7.0), (bp.END, 2.0)]
        return [(bp.END, 8.0), (0, 1.0)]

    def run(self, ids, limit, cold=False):
        self.calls += 1
        ctx, gen = list(ids), []
        first = self.next(ctx)
        while len(gen) < limit:
            t = self.next(ctx)[0][0]
            gen.append(t)
            ctx.append(t)
            if t == bp.END:
                break
        return dict(gen=gen, top=first, lse=6.0, used=0 if cold else len(ids) // 2, prefill_s=0.01, decode_s=0.02,
                    logits_sha=bp.ids_sha(ids), output_sha=bp.ids_sha(gen))


class PilotTest(unittest.TestCase):
    def test_mutants_are_killed_and_spread(self):
        tasks = bp.mutants(bp.ROOT, 4, 7)
        self.assertEqual(len(tasks), 4)
        self.assertEqual(len({t["module"] for t in tasks}), 4)
        self.assertEqual([t["id"] for t in tasks], [t["id"] for t in bp.mutants(bp.ROOT, 4, 7)])
        for t in tasks:
            self.assertNotEqual(t["files"][t["module"]], (bp.ROOT / t["module"]).read_text())
            self.assertIn(t["test"], t["files"])

    def test_branches_receipts_and_gates(self):
        task = bp.mutants(bp.ROOT, 1, 3)[0]
        with tempfile.TemporaryDirectory() as d:
            a = types.SimpleNamespace(points=[1, 2, 3], forks=3, horizon=2, max_step=5, stop_step=6, limit=64,
                                      ctx=4096, hourly=0.2354, tasks_kind="test")
            env = types.SimpleNamespace(a=a, codec=FakeCodec(), worker=FakeWorker(), sandbox=[], scratch=Path(d) / "snap",
                                        out=io.StringIO(), run_id="t", t0=0.0, sinks=[io.StringIO()],
                                        pins="p", build="fake")
            env.t0 = bp.time.monotonic()
            bp.run_task(env, task)
            rows = [json.loads(s) for s in env.out.getvalue().splitlines()]
            events = [json.loads(s) for s in env.sinks[0].getvalue().splitlines()]
        trunk = [r for r in rows if r["branch_kind"] == "trunk"]
        points = [n for n in a.points if n <= len(trunk)]
        self.assertTrue(points)
        self.assertEqual(sum(r["branch_kind"] == "control" for r in rows), len(points))
        self.assertEqual(sum(r["branch_kind"] in ("greedy", "fork") for r in rows), len(points) * (a.forks + 1))
        s = bp.summarize(rows, a)
        self.assertTrue(s["F1_exact"], s["exact"])
        self.assertTrue(s["F14_pass"])
        self.assertGreater(s["F2_points_with_two_action_classes"], 0)
        fork = next(r for r in rows if r["branch_kind"] == "fork")
        self.assertLess(fork["fork_logprob"], 0)
        for k in ("task_id", "branch_id", "gen_token_ids", "fs_state_sha_before", "heldback_tests_passed", "priced_usd"):
            self.assertIn(k, fork if k != "priced_usd" else s)
        self.assertEqual({e["event"] for e in events}, {"trunk_step", "point", "branch"})
        self.assertTrue(all(e["run_id"] == "t" and "t" in e for e in events))

    def test_control_mismatch_fails_f1(self):
        rows = [dict(branch_kind="control", replay_identical=False, tools_identical=True, task_id="x",
                     prefill_ms=1, decode_ms=1)]
        a = types.SimpleNamespace(stop_step=8, hourly=0.0)
        self.assertFalse(bp.summarize(rows, a)["pass"])


if __name__ == "__main__":
    unittest.main()
