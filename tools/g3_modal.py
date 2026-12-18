"""G3 coding scores on Modal: evalplus 0.3.1 for HumanEval+ and MBPP+, and LiveCodeBench's own test runner
(pinned commit) for its problems, on the samples tools/g3.py writes. The model's code runs only in the container.
usage: modal run tools/g3_modal.py --dir OUT     (OUT holds he.jsonl, mbpp.jsonl and lcb.json, or any of them)
writes OUT/score.json (counts and every task's result) and prints the counts. One CPU container, 8 cores,
16 GiB, about half an hour (modal.com/pricing: CPU and memory by the second). Only this file runs here.
"""
import modal

LCB = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"     # LiveCodeBench main, 2025-07-15
LCB_DATA = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/"
app = modal.App("datum-g3")
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git", "curl", "ca-certificates")
         .pip_install("evalplus==0.3.1", "numpy", "tqdm")
         .run_commands(f"git clone -q https://github.com/LiveCodeBench/LiveCodeBench /lcb && git -C /lcb checkout -q {LCB}",
                       f"cd /lcb && curl -sfLO {LCB_DATA}test5.jsonl && curl -sfLO {LCB_DATA}test6.jsonl"))


@app.function(image=image, cpu=8.0, memory=16384, timeout=3 * 3600)
def score(he: bytes = b"", mbpp: bytes = b"", lcb: bytes = b"") -> dict:
    import base64, glob, json, os, pickle, subprocess, sys, zlib
    os.chdir("/tmp")
    out = {}
    for name, data, ds in (("he", he, "humaneval"), ("mbpp", mbpp, "mbpp")):
        if not data: continue
        open(f"{name}.jsonl", "wb").write(data)
        subprocess.run(["evalplus.sanitize", "--samples", f"{name}.jsonl"], check=True)
        subprocess.run(["evalplus.evaluate", "--dataset", ds, "--samples", f"{name}-sanitized.jsonl", "--parallel", "8",
                        "--i-just-wanna-run"], check=True)
        res = json.load(open(glob.glob(f"{name}-sanitized*eval_results.json")[0]))["eval"]
        per = {t: (r[0]["base_status"], r[0]["plus_status"]) for t, r in res.items()}
        out[name] = dict(tasks=len(per), base=sum(b == "pass" for b, _ in per.values()),
                         plus=sum(b == "pass" and p == "pass" for b, p in per.values()), per_task=per)
    if not lcb: return out
    sys.path.insert(0, "/lcb")
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    gens = {r["question_id"]: r["code_list"] for r in json.loads(lcb)}
    probs = []
    for f in ("test5.jsonl", "test6.jsonl"):
        for l in open(f"/lcb/{f}"):
            if not l.strip(): continue
            r = json.loads(l)
            if r["question_id"] not in gens: continue
            try: priv = json.loads(r["private_test_cases"])
            except Exception: priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
            tests = json.loads(r["public_test_cases"]) + priv
            probs.append((r["question_id"], dict(input_output=json.dumps(dict(
                inputs=[t["input"] for t in tests], outputs=[t["output"] for t in tests],
                fn_name=json.loads(r["metadata"]).get("func_name")))), r["contest_date"]))
    if len(probs) != len(gens): raise SystemExit(f"refused: {len(gens)} samples, {len(probs)} problems found")
    metrics, results, _ = codegen_metrics([p[1] for p in probs], [gens[p[0]] for p in probs], k_list=[1],
                                          num_process_evaluate=8, timeout=6)
    per = {p[0]: bool(all(x > 0 for x in results[i][0])) for i, p in enumerate(probs)}     # LCB: every test > 0
    out["lcb"] = dict(tasks=len(per), plus=sum(per.values()), pass_at_1=metrics["pass@1"], per_task=per)
    return json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))   # plain types: the caller has no numpy


@app.local_entrypoint()
def main(dir: str):
    import json, os
    got = {b: open(os.path.join(dir, f), "rb").read() for b, f in (("he", "he.jsonl"), ("mbpp", "mbpp.jsonl"), ("lcb", "lcb.json"))
           if os.path.exists(os.path.join(dir, f))}
    if not got: raise SystemExit(f"refused: no he.jsonl, mbpp.jsonl or lcb.json in {dir}")
    r = score.remote(**got)
    json.dump(r, open(os.path.join(dir, "score.json"), "w"), indent=1, sort_keys=True)
    for b in r:
        print(f"{b}: {r[b]['plus']}/{r[b]['tasks']}" + (f" (base {r[b]['base']})" if "base" in r[b] else ""))
