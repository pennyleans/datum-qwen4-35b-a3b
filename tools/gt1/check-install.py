"""Exercise an installed launcher without network access or a model download."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


windows = os.name == "nt"
src = Path(sys.argv[1]).resolve(strict=True)
with tempfile.TemporaryDirectory(prefix="Datum CLI ") as work:
    root = Path(work)
    cache = root / "model files"
    env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
               DATUM_HF_CLI="1", DATUM_MODELS=str(cache), HF_HUB_OFFLINE="0")
    repo = "i64systems/Qwen4-35B-A3B-GT1"
    names = ["Qwen4-35B-A3B-GT1" + ext for ext in (".dpf", "-engram.dpf")]
    exe = root / ("datum.cmd" if windows else "datum")
    shutil.copy2(src / exe.name, exe)
    if windows:
        shutil.copy2(src / "launch.ps1", root)
    # Only this temporary copy uses fixture pins. Published pins stay unchanged.
    keys = ("gt_model_file", "gt_table_file")
    (root / "DIGESTS").write_text("".join(
        key + " " + hashlib.sha256(name.encode()).hexdigest() + "\n"
        for key, name in zip(keys, names)))
    (root / "fake.py").write_text(
        "import os,sys,pathlib\n"
        "cache=pathlib.Path(os.environ['DATUM_MODELS'])\n"
        f"names={names!r}\n"
        f"assert sys.argv[1:]==['download',{repo!r},*names,'--local-dir',str(cache)]\n"
        "for name in names: (cache/name).write_bytes(name.encode())\n")
    hf = root / ("hf.cmd" if windows else "hf")
    hf.write_text((f'@echo off\n"{sys.executable}" "%~dp0fake.py" %*\n' if windows else
                   f'#!/bin/sh\nexec "{sys.executable}" "{root}/fake.py" "$@"\n'))
    hf.chmod(0o755)

    def check(*opts, ok=True):
        r = subprocess.run([str(exe), *opts], cwd=root, env=env, capture_output=True, text=True)
        if (r.returncode == 0) != ok:
            raise RuntimeError(r.stdout + r.stderr)

    check("pull", "-hf", "invalid", ok=False)
    check("pull", "-hf", repo)
    hf.unlink()
    check("pull", "--hf-repo", repo)
    (cache / names[0]).write_bytes(b"tampered")
    check("verify", ok=False)
    (cache / names[1]).unlink()
    env["HF_HUB_OFFLINE"] = "1"
    check("pull", ok=False)
    print("PASS installed CLI, Hub arguments, cache reuse, corrupt file, offline miss")
