---
runbook: branch-pilot
repo: pennyleans/datum-qwen4-35b-a3b
base: 89963dec5619a802dadd011f351c311cbfcd1b7907b34d2c0e3b84149f87a96e
host: hyde
env: HOME
paths: tools/glimmer/branch_pilot.py tools/glimmer/test_branch_pilot.py tools/glimmer/worker.cu tools/glimmer/build.sh
guard: test ! -e "$HOME/.gpu/hold" && ! curl -fsS --max-time 2 http://127.0.0.1:11436/v1/models >/dev/null
gpu: none
timeout: 10800
results: tools/glimmer/runbooks/RESULTS-branch-pilot.md
---

Ember E0 on hyde: are restores exact once tools and files are involved, and do Glimmer's own next-best actions diverge? 10 seeded mutant tasks, points at steps 2, 4 and 6, one cold control, one greedy re-entry and 4 forks per point, horizon 2. About 2 GPU hours, no spend. The pilot takes the GPU hold itself and refuses to start (exit 3) if the card is busy, a Glimmer server answers, or ~/.gpu/hold exists. Plan and kill lines: Datum Notion page, Ember section, "Counterfactual decision branching".

## build: Build the worker with the opt-in top-k line
```sh
set -eu
cd tools/glimmer
ARCH=86 ./build.sh worker
test -x build/worker
```
expect: exit 0

## tests: CPU tests with a stand-in model
```sh
set -eu
cd tools/glimmer
"$HOME/.local/share/datum-glimmer-p1/bin/python" -B -m unittest -q test_branch_pilot 2>&1
```
expect: /OK/

## dry: Dry run, one task, one point, one fork
```sh
cd tools/glimmer
rc=0
"$HOME/.local/share/datum-glimmer-p1/bin/python" -B branch_pilot.py --tasks 1 --points 2 --forks 1 --max-step 3 --out "$HOME/.local/share/glimmer-branch/dry" || rc=$?
echo "exit=$rc"
cat "$(ls -td "$HOME"/.local/share/glimmer-branch/dry/*/ | head -1)summary.json"
test "$rc" -le 1
```
expect: /"F1_exact": true/

## pilot: Pilot, 10 tasks
```sh
cd tools/glimmer
rc=0
"$HOME/.local/share/datum-glimmer-p1/bin/python" -B branch_pilot.py || rc=$?
echo "exit=$rc"
cat "$(ls -td "$HOME"/.local/share/glimmer-branch/2*/ | head -1)summary.json"
test "$rc" -le 1
```
record: f2 = /"F2_points_with_two_action_classes": ([0-9.]+)/
record: sibling = /"sibling_share": ([0-9.]+|null)/
record: gpu_s = /"model_gpu_s": ([0-9.]+)/
expect: /"F1_exact": true/
expect: /"F14_pass": true/

## verdict
- f2 >= 0.5 -> E0 passes: restore is exact and siblings diverge; E1 (value structure) can be planned
- else -> restore is exact but forks stay in one action class: add a seeded integer sampler before E1

## report
```md
# branch-pilot (Ember E0)

Status: {{status}} {{why}}
Verdict: {{verdict}}

{{steps}}

{{values}}
```
