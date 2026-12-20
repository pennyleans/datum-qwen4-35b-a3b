"""Audit copied receipts and report means of the three measured speed runs."""
import argparse
import csv
import hashlib
import json
import re
import statistics as stats
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
p.add_argument("hosts", nargs="+")
args = p.parse_args()
ids = "c1c6343782bc3b13724d508ffb2380af9b5c1048626e1820d6eebcf4b980a24a"
logits = "439cbeac0a3b110079d28bcc643948a52ed5857fc59bf97d1b8a0ebb7af63a44"


def require(cond, message):
    if not cond:
        raise ValueError(message)


def audit(host):
    root = args.folder / host
    logs = root / "results"
    manifest = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        require(re.fullmatch(r"results/[\w.-]+", path), path)
        require(hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path)
        manifest[path] = digest
    require(set(manifest) == {"results/" + f.name for f in logs.iterdir()}, "missing receipt")
    require(f"logits digest {logits}" in (logs / "reference.log").read_text().splitlines(), "logits")
    require((logs / "files.log").read_text().count(": OK") == 2, "weights")
    name, driver, total, idle = (logs / "device.csv").read_text().strip().split(", ")
    runs = []
    for index in range(4):
        raw = (logs / f"p1-{index}.log").read_text()
        require(f"ids digest {ids} (256 picks)" in raw.splitlines(), "picks")
        batch, prefill = re.search(r"prefill 4566 tokens layer by layer, up to (\d+) in a pass: .*?, ([0-9.]+) tok/s", raw).groups()
        decode = re.search(r"card time .*?, 255 steps, ([0-9.]+) tok/s", raw).group(1)
        memory = re.search(r"card memory: ([0-9.]+) GiB", raw).group(1)
        with (logs / f"p1-{index}.csv").open() as f:
            peak = max(int(r[1]) for r in csv.reader(f) if len(r) == 4 and r[1].strip().isdigit())
        runs.append(dict(warmup=index == 0, batch=int(batch), prefill=float(prefill), decode=float(decode),
                         runtime_gib=float(memory), peak_used_mib=peak))
    require(len({r["batch"] for r in runs}) == 1, "mixed batch sizes")
    server = (logs / "serve.log").read_text().splitlines()
    require(server[-1] == "PASS datum serve: every check passed", "server")
    result = dict(host=host, name=name, driver=driver, total_mib=int(total), idle_mib=int(idle), runs=runs,
                  server_checks=sum(s.startswith("PASS ") for s in server[:-1]), batch=runs[0]["batch"],
                  peak_used_mib=max(r["peak_used_mib"] for r in runs[1:]))
    for key in ("prefill", "decode"):
        result[key] = round(stats.mean(r[key] for r in runs[1:]), 2)
    return result


rows = [audit(host) for host in args.hosts]
with (args.folder / "speeds.csv").open("w", newline="") as f:
    fields = [k for k in rows[0] if k != "runs"]
    w = csv.DictWriter(f, fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
(args.folder / "speeds.json").write_text(json.dumps(dict(rows=rows, reference=logits, picks=ids), indent=2) + "\n")
for r in rows:
    print(r["host"], r["batch"], r["prefill"], r["decode"], r["peak_used_mib"], r["server_checks"])
