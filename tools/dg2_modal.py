"""DG-2 shards on Modal: one GPU container per shard runs tools/dg2_box.sh from a pinned commit of this
repository, and leaves the shard's layers, box receipt, logs and checksums in a Modal volume.
usage: modal run --detach tools/dg2_modal.py --commit C --rev R --shards "0,1 2,3"
         C  a commit of this repository (every shard runs the same one); R  the upstream commit (dg2_box.sh)
then:  modal volume get datum-dg2 shard-L DEST   (one folder per shard, named by its first layer;
       check each with: sha256sum -c sha256)
Each container: one L40S (48 GB; an A100 40 GB if none is free), 16 cores and THREADS=16 (a sandbox may show
the host's CPUs), 32 to 96 GiB of memory, and the two stock files fetched from the Hub to its own disk (about
42 GB). A shard of two layers takes about an hour of each (modal.com/pricing). Only this file runs here.
"""
import modal

REPO = "https://github.com/pennyleans/datum-qwen4-35b-a3b"
app = modal.App("datum-dg2")
vol = modal.Volume.from_name("datum-dg2", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.13").apt_install("gcc", "libc6-dev", "curl", "git", "ca-certificates")


@app.function(image=image, gpu=["L40S", "A100-40GB"], cpu=16.0, memory=(32768, 98304), timeout=3 * 3600,
              volumes={"/out": vol})
def shard(layers: str, commit: str, rev: str):
    import os, subprocess, sys
    out, work, src = f"/out/shard-{layers.split(',')[0]}", "/work", "/src"
    os.makedirs(out, exist_ok=True)
    rc = 1
    with open(f"{out}/run.log", "w") as log:
        def run(cmd, **k):
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k)
            for line in p.stdout: log.write(line); log.flush(); sys.stdout.write(f"[{layers}] {line}")
            return p.wait()
        try:
            if run(["git", "clone", "-q", REPO, src]) or run(["git", "-C", src, "checkout", "-q", commit]): return layers, "clone failed"
            head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            if not head.startswith(commit): return layers, f"refused: HEAD {head} is not {commit}"
            run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
            rc = run(["sh", f"{src}/tools/dg2_box.sh", layers, work],
                     env=dict(os.environ, REV=rev, THREADS="16", OPENBLAS_NUM_THREADS="16", OMP_WAIT_POLICY="passive"))
        finally:
            d = f"{work}/dg2"
            run(["sh", "-c", f"cp -p {d}/box.json {d}/box.steps {work}/verify.log {out}/ 2>/dev/null; "
                             f"cp -p {work}/verify/receipt.json {out}/verify.json 2>/dev/null; "
                             f"for l in $(echo {layers} | tr , ' '); do cp -p {d}/layers/blk.$l.* {out}/ 2>/dev/null; done; "
                             f"cd {out} && ls blk.* >/dev/null 2>&1 && sha256sum blk.* > sha256; true"])
            vol.commit()
    return layers, "done" if rc == 0 else f"FAIL rc {rc} (run.log)"


@app.local_entrypoint()
def main(commit: str, rev: str, shards: str):
    calls = [shard.spawn(s, commit, rev) for s in shards.split()]
    for c in calls:
        layers, what = c.get()
        print(f"shard {layers}: {what}")
