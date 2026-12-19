#!/usr/bin/env python3
"""Where a datum serve load spends its time, from outside the process (no change to datum).

usage: python3 tools/load_profile.py OUT.tsv -- sh datum.sh serve --port P [FLAGS] MODEL [TABLE]

Samples every 0.25 s until /health answers: bytes read from disk and through read() (/proc/PID/io),
CPU seconds (/proc/PID/stat), resident host memory, and card memory (nvidia-smi). The rows show the
phases: disk reads with no card growth are a check pass, card growth is the upload, a flat tail is
module load and graph capture. Prints a phase summary and stops the server it started.
"""
import os
import signal
import subprocess
import sys
import time
import urllib.request

DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def proc_tree(root):
    kids, seen = [root], []
    while kids:
        p = kids.pop()
        seen.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    kids += [int(x) for x in f.read().split()]
        except OSError:
            pass
    return seen


def sample(pids):
    rd = rc = cpu = rss = 0
    tick = os.sysconf("SC_CLK_TCK")
    for p in pids:
        try:
            with open(f"/proc/{p}/io") as f:
                io = dict(line.split(": ") for line in f.read().split("\n") if line)
            rd += int(io["read_bytes"])
            rc += int(io["rchar"])
            with open(f"/proc/{p}/stat") as f:
                st = f.read().rsplit(")", 1)[1].split()
            cpu += (int(st[11]) + int(st[12])) / tick
            rss += int(st[21]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, KeyError, IndexError):
            pass
    return rd, rc, cpu, rss


def card_mb():
    for exe in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5, check=False)
            if out.returncode == 0:
                return int(out.stdout.split()[0])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
            pass
    return -1


def main():
    out_path, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
    port = cmd[cmd.index("--port") + 1]
    log = open(out_path + ".stderr", "w")
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rows = []
    ready = None
    try:
        while time.monotonic() - t0 < 600 and p.poll() is None:
            t = time.monotonic() - t0
            rd, rc, cpu, rss = sample(proc_tree(p.pid))
            rows.append((t, rd, rc, cpu, rss, card_mb()))
            try:
                with DIRECT.open(f"http://127.0.0.1:{port}/health", timeout=0.2) as r:
                    if r.status == 200:
                        ready = time.monotonic() - t0
                        break
            except OSError:
                pass
            time.sleep(0.25)
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(p.pid, signal.SIGKILL)
    with open(out_path, "w") as f:
        f.write("t_s\tdisk_GB\tread_GB\tcpu_s\trss_GB\tcard_MB\n")
        for t, rd, rc, cpu, rss, mb in rows:
            f.write(f"{t:.2f}\t{rd / 1e9:.2f}\t{rc / 1e9:.2f}\t{cpu:.1f}\t{rss / 1e9:.2f}\t{mb}\n")
    print(f"ready {ready:.2f} s" if ready else "never ready")
    # phases: card memory first rising, card memory at its top
    base = rows[0][5]
    up0 = next((r[0] for r in rows if r[5] > base + 512), None)
    top = max(r[5] for r in rows)
    up1 = next((r[0] for r in rows if r[5] >= top - 256), None)
    pre = next((r for r in rows if r[0] >= (up0 or 0)), rows[-1])
    print(f"before the upload: {up0} s, disk {pre[1] / 1e9:.2f} GB, read() {pre[2] / 1e9:.2f} GB, cpu {pre[3]:.1f} s")
    print(f"upload: {up0} -> {up1} s, card {base} -> {top} MB")
    last = rows[-1]
    print(f"total: disk {last[1] / 1e9:.2f} GB, read() {last[2] / 1e9:.2f} GB, cpu {last[3]:.1f} s, peak rss {max(r[4] for r in rows) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
