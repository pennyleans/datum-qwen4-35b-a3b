#!/bin/sh
# DP-3 gates in one run, under 5 minutes on 4 cores: gate 1 (pod_scrub.py selftest: planted benchmark items),
# gate 2 (both curricula made again from their seeds and compared byte for byte with WORK/cur, their counts, the
# family split, and a scrub scan of all five sets), gate 3 (pod_ratchet.py selftest: planted pods).
# usage: sh tools/pod_check3.sh WORK
#   WORK/bench            the benchmark files (python3 tools/pod_scrub.py fetch WORK/bench)
#   WORK/scrub-index.npz  python3 tools/pod_scrub.py index WORK/bench WORK/scrub-index.npz
#   WORK/cur              the first run of python3 tools/pod_pyfuzz.py gen WORK/cur --index WORK/scrub-index.npz
#                         and of python3 tools/pod_cintgen.py gen WORK/cur --build CINT_BUILD --index WORK/scrub-index.npz
# Environment: CINT_BUILD (default WORK/cint-build, from tools/pod_cintgen.py build CINT_TREE DIR), PY (python3).
# Prints one PASS or FAIL line for each part and writes WORK/check3/check3.json (sealed: commands, wall times,
# counts, the digest of every set and receipt). When receipts/dp3-check3.json exists, the sets must also match
# the digests pinned there. Exit 1 when any line is FAIL.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 1 ] || { echo "usage: sh tools/pod_check3.sh WORK" >&2; exit 2; }
work=$(cd "$1" && pwd)
PY=${PY:-python3}; CINT_BUILD=${CINT_BUILD:-$work/cint-build}
export PYTHONDONTWRITEBYTECODE=1
out=$work/check3
rm -rf "$out"; mkdir -p "$out/cur"
: > "$out/steps.tsv"
step() {        # step NAME CMD...: runs CMD, logs its wall time and exit code
    name=$1; shift
    t0=$(date +%s%N)
    "$@" > "$out/$name.log" 2>&1
    rc=$?
    ms=$(( ($(date +%s%N) - t0) / 1000000 ))
    printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$ms" "$*" >> "$out/steps.tsv"
    echo "  $name: exit $rc, $(( ms / 1000 )).$(( ms % 1000 / 100 )) s" >&2
}
ix=$work/scrub-index.npz
step gate1-scrub-selftest $PY "$here/tools/pod_scrub.py" selftest "$ix" "$work/bench" --json "$out/scrub-selftest.json"
step gate2-pyfuzz-gen $PY "$here/tools/pod_pyfuzz.py" gen "$out/cur" --index "$ix"
step gate2-cintgen-gen $PY "$here/tools/pod_cintgen.py" gen "$out/cur" --build "$CINT_BUILD" --index "$ix"
c=$out/cur
step gate2-scrub-scan $PY "$here/tools/pod_scrub.py" scan "$ix" "$c/py-train.jsonl" "$c/dev-ratchet-256.jsonl" "$c/guard-128.jsonl" \
    "$c/cint-train.jsonl" "$c/cint-bench-64.jsonl" --receipt "$out/scrub-curricula.json" --allow-missing lcb
step gate3-ratchet-selftest $PY "$here/tools/pod_ratchet.py" selftest --dev "$c/dev-ratchet-256.jsonl" --guard "$c/guard-128.jsonl" \
    --json "$out/ratchet-selftest.json"
$PY -I - "$here" "$work" "$out" "$CINT_BUILD" <<'EOF'
import hashlib, json, os, platform, subprocess, sys
here, work, out, cint_build = sys.argv[1:5]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(here, "tools"))
import pod_scrub
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rows = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
steps = {}
for l in open(os.path.join(out, "steps.tsv")):
    n, rc, ms, cmd = l.rstrip("\n").split("\t")
    steps[n] = dict(exit=int(rc), wall_s=round(int(ms) / 1000, 1), command=cmd.replace(work, "WORK").replace(here + "/", ""))
lines = []
def line(ok, text): lines.append(("PASS " if ok else "FAIL ") + text)
def load(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return None

# gate 1
st = load(os.path.join(out, "scrub-selftest.json")) or {}
runs = {s: {k: v for k, v in m.items() if isinstance(v, dict)} for s, m in st.get("planted", {}).items()}
gated = {s: [(k, v) for k, v in m.items() if v["gated"]] for s, m in runs.items()}
heme = all(gated.get(s) and all(v["caught"] == v["planted"] for _, v in gated[s]) for s in ("humaneval", "humaneval_plus", "mbpp", "mbpp_plus"))
planted = sum(v["planted"] for s in gated.values() for _, v in s)
caught = sum(v["caught"] for s in gated.values() for _, v in s)
stress = {s: f"{m['all/prompt']['caught']}/{m['all/prompt']['planted']}" for s, m in runs.items() if "all/prompt" in m}
fp = st.get("clean", {}).get("repo tools/*.py functions", {})
line(heme and pod_scrub.check_seal(st), f"gate 1 HumanEval, HumanEval+, MBPP, MBPP+: {caught}/{planted} gated planted items caught "
     f"(stress, all mutations on the prompt alone: {', '.join(f'{k} {v}' for k, v in stress.items())}; "
     f"false positives on repo functions {fp.get('flagged')}/{fp.get('items')})")
lcb = bool(gated.get("lcb")) and all(v["caught"] == v["planted"] for _, v in gated["lcb"])
line(lcb, "gate 1 LiveCodeBench: " + ("all gated planted items caught" if lcb else
     f"{st.get('planted', {}).get('lcb', {}).get('status', 'not run')}; the screen fails closed for it"))

# gate 2
cur, new = os.path.join(work, "cur"), os.path.join(out, "cur")
sets = ["py-train.jsonl", "dev-ratchet-256.jsonl", "guard-128.jsonl", "cint-train.jsonl", "cint-bench-64.jsonl"]
reports = ["py-gen.json", "cint-gen.json"]
digests = {f: sha(os.path.join(new, f)) for f in sets + reports if os.path.exists(os.path.join(new, f))}
same = all(os.path.exists(os.path.join(cur, f)) and sha(os.path.join(cur, f)) == digests.get(f) for f in sets + reports)
line(same and len(digests) == 7 and steps["gate2-pyfuzz-gen"]["exit"] == 0 and steps["gate2-cintgen-gen"]["exit"] == 0,
     "gate 2 determinism: a second run from the seeds gives the same bytes for the five sets and both reports")
pin = load(os.path.join(here, "receipts", "dp3-check3.json"))
if pin:
    want = pin.get("sets", {})
    line(all(want.get(f, {}).get("sha256") == digests.get(f) for f in sets), "gate 2 pinned: the sets match receipts/dp3-check3.json")
n = {f: len(rows(os.path.join(new, f))) if f in digests else 0 for f in sets}
fam = lambda f: {r["family"] for r in rows(os.path.join(new, f))} if f in digests else set()
ct, cb, pt, pd = fam("cint-train.jsonl"), fam("cint-bench-64.jsonl"), fam("py-train.jsonl"), fam("dev-ratchet-256.jsonl")
cg, pg = load(os.path.join(new, "cint-gen.json")) or {}, load(os.path.join(new, "py-gen.json")) or {}
line(n["cint-train.jsonl"] >= 1000 and n["cint-bench-64.jsonl"] == 64 and not ct & cb and not cg.get("references_failing", 1),
     f"gate 2 cint: {n['cint-train.jsonl']} execution-verified trajectories (1,000 needed), cint-bench-64 {n['cint-bench-64.jsonl']} tasks "
     f"from {len(cb)} families none of the {len(ct)} train families share")
line(n["py-train.jsonl"] >= 2000 and n["dev-ratchet-256.jsonl"] == 256 and n["guard-128.jsonl"] == 128 and not pt & pd
     and not pg.get("references_failing_oracle", 1),
     f"gate 2 python: {n['py-train.jsonl']} fuzz-verified trajectories (2,000 needed), Dev-Ratchet-256 {n['dev-ratchet-256.jsonl']} tasks "
     f"from {len(pd)} families none of the {len(pt)} train families share, Guard-128 {n['guard-128.jsonl']} prompts")
sc = load(os.path.join(out, "scrub-curricula.json")) or {}
cov = sc.get("coverage", {})
line(sc.get("hit_items") == 0 and pod_scrub.check_seal(sc) and all(d["sha256"] == digests.get(d["name"]) for d in sc.get("datasets", [])),
     f"gate 2 scrub: 0 hits in the five sets against {', '.join(cov.get('covered', []))} (receipt {sc.get('seal', {}).get('body_sha256', '?')[:16]})")
line(not cov.get("missing"), "gate 2 scrub LiveCodeBench: " + ("covered" if not cov.get("missing") else "not covered, so no receipt is 0-hit against it"))

# gate 3
rt = load(os.path.join(out, "ratchet-selftest.json")) or {}
cases = {c["case"]: c["ok"] for c in rt.get("cases", [])}
line(rt.get("gate3") == "PASS" and pod_scrub.check_seal(rt),
     f"gate 3 ratchet: {sum(cases.values())}/{len(cases)} checks (improving pod promoted: {cases.get('improve-a: promote')}, "
     f"one guard failure rejected: {cases.get('regress-guard: reject')})")

for l in lines: print(l)
tools = {t: sha(os.path.join(here, "tools", t)) for t in ("pod_scrub.py", "pod_scrub_background.json", "pod_pyfuzz.py", "pod_cintgen.py",
                                                         "pod_ratchet.py", "pod_check3.sh")}
head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
body = dict(schema="datum-pod-check3-1", source_commit=head, tools=tools, python=platform.python_version(), cpus=os.cpu_count(),
            cint_build=load(os.path.join(cint_build, "build.json")), index_sha256=st.get("index"), steps=steps, lines=lines,
            sets={f: dict(items=n[f], sha256=digests.get(f)) for f in sets}, reports={f: digests.get(f) for f in reports},
            receipts={k: (load(os.path.join(out, k + ".json")) or {}).get("seal", {}).get("body_sha256")
                      for k in ("scrub-selftest", "scrub-curricula", "ratchet-selftest")},
            first_party_screen=dict(py=pg.get("refused_by_screen"), py_generated=pg.get("generated"),
                                    cint=cg.get("refused_by_screen"), cint_generated=cg.get("generated")))
with open(os.path.join(out, "check3.json"), "w") as f:
    json.dump(pod_scrub.seal(body, "datum-pod-check3"), f, indent=1, sort_keys=True); f.write("\n")
sys.exit(0 if all(l.startswith("PASS") for l in lines) else 1)
EOF
