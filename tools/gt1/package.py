"""Produce the three archives and the two checksum-pinned bootstrap scripts."""
import argparse
import hashlib
import tarfile
import zipfile
from pathlib import Path

tools = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
for option in ("linux", "mac", "windows", "out"):
    p.add_argument("--" + option, type=Path, required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
pins = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(root, platform, cpu, gpu):
    win = platform == "windows-x64"
    members = ["LICENSE", "NOTICE", "THIRD-PARTY.md", "DIGESTS"]
    members += ["datum.cmd", "launch.ps1"] if win else ["datum"]
    if win:
        members += ["licenses/" + name for name in ("mingw-w64.txt", "gcc.txt", "GPL-3.txt", "GCC-Exception.txt")]
    runtime = ["datum-" + cpu, "datum-" + gpu, "m2", "m3"]
    files = [exe + (".exe" if win else "") for exe in runtime] + ["p1.ids", "model.ids"]
    if gpu == "cuda":
        files += ["df_fwd.ptx", "df_fwd80.ptx", "df_vis.ptx", "df_cache.ptx", "df_cache80.ptx"]
    else:
        files += ["df_metal.metal"]
    members += ["libexec/" + f for f in files]
    for f in members:
        if (root / f).is_symlink() or not (root / f).is_file():
            raise ValueError(f"missing regular file {root / f}")
    for shared in ["DIGESTS", "libexec/p1.ids", "libexec/model.ids"]:
        if digest(root / shared) != digest(args.linux / shared):
            raise ValueError(f"mismatched {shared}")
    archive = args.out / ("datum-gt1-rc1-" + platform + (".zip" if win else ".tar.gz"))
    if win:
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for f in members:
                z.writestr(zipfile.ZipInfo(f, (2026, 12, 20, 0, 0, 0)), (root / f).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    else:
        import gzip
        with archive.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            with tarfile.open(fileobj=stream, mode="w") as z:
                for f in members:
                    info = tarfile.TarInfo(f)
                    info.size = (root / f).stat().st_size
                    info.mode = 0o755 if f == "datum" or Path(f).name in runtime else 0o644
                    with (root / f).open("rb") as src:
                        z.addfile(info, src)
    pins[platform.split("-")[0]] = digest(archive)
    return archive


files = [
    bundle(args.linux, "linux-x64", "avx2", "cuda"),
    bundle(args.mac, "macos-arm64", "neon", "metal"),
    bundle(args.windows, "windows-x64", "avx2", "cuda"),
]
for name in ("install.sh", "install.ps1"):
    text = (tools / (name + ".in")).read_text()
    for var, platform in (("MAC", "macos"), ("LINUX", "linux"), ("WINDOWS", "windows")):
        text = text.replace("@" + var + "@", pins[platform])
    path = args.out / name
    path.write_text(text, encoding="ascii", newline="\n")
    if name.endswith(".sh"):
        path.chmod(0o755)
    files.append(path)
(args.out / "SHA256SUMS").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files))
