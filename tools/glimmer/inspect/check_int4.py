#!/usr/bin/env python3
"""Regression for Meta Glimmer 1.5 native INT4 vs. its official Q4_K GGUF."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from urllib.request import Request, urlopen

BASE = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-"
INT4 = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
GGUF = "916bf4e6737f6e99751310a7d4c569f21da516aa"
URL = (
    f"{BASE}INT4/resolve/{INT4}/model-00001-of-00004.safetensors",
    f"{BASE}GGUF/resolve/{GGUF}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
)
SIZE = (5365367904, 15686273440)
HF_NAME = "model.language_model.layers.0.mlp.down_proj.weight_"
GG_NAME = "blk.0.ffn_down.weight"
# File index, absolute byte offset, length, SHA-256 of just the range.
SAMPLES = (
    (0, 42937440, 512, "4980e0a93ca76b76667eef1af497192b240dabcecb73797f6eeb0e4522e33633"),
    (0, 43975776, 512, "fc6228cc0b9e8fc04de354464820234dc2672e4fddebfae0fb939038b06d206c"),
    (0, 1508508768, 32768, "18fe1f0d47af4a15b86f303354879b4d35942d60a8a34e395a3ab38b6a0027a7"),
    (1, 1723529632, 36864, "068f9615634d4cad0e6591294db8edc7b04e74702da87eb918025f3cd1e7184c"),
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(file, start, length):
    end = start + length - 1
    req = Request(URL[file], headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=30) as r:
        expected = f"bytes {start}-{end}/{SIZE[file]}"
        check(r.status == 206 and r.headers.get("Content-Range") == expected,
              f"Expected HTTP 206 {expected}. Refusing full or unexpected response.")
        return r.read(length + 1)


def reader(paths):
    def read(file, start, length):
        if paths:
            check(paths[file].stat().st_size == SIZE[file], f"Unexpected size for {paths[file]}")
            with paths[file].open("rb") as f:
                f.seek(start)
                data = f.read(length)
        else:
            data = fetch(file, start, length)
        check(len(data) == length, f"Unexpected length at {start}")
        return data
    return read


def verify_layout(read):
    header = read(0, 0, 59488)
    check(struct.unpack_from("<Q", header)[0] == len(header) - 8, "Unexpected shard header size")
    hf = json.loads(header[8:])
    for (suffix, dtype, width), (_, start, _, _) in zip(
            (("offset", "F16", 78), ("scale", "F16", 78), ("packed", "U8", 9984)), SAMPLES):
        t = hf[HF_NAME + suffix]
        check(t["shape"] == [6656, width] and t["dtype"] == dtype
              and len(header) + t["data_offsets"][0] == start, f"Unexpected {suffix} metadata")

    check(struct.unpack("<4sIQQ", read(1, 0, 24)) == (b"GGUF", 3, 731, 39), "Unexpected GGUF header")
    # Skip tokenizer metadata. The pinned tensor directory starts at this byte.
    start, data_start = 13080329, 13124000
    directory = read(1, start, data_start - start)
    cursor = 0
    counts = Counter()
    entries = {}
    for _ in range(731):
        length, = struct.unpack_from("<Q", directory, cursor)
        cursor += 8
        name = directory[cursor:cursor + length].decode()
        cursor += length
        rank, = struct.unpack_from("<I", directory, cursor)
        check(rank in (1, 2), "Unexpected GGUF rank")
        *dims, kind, offset = struct.unpack_from("<" + "Q" * rank + "IQ", directory, cursor + 4)
        cursor += 16 + 8 * rank
        counts[kind] += 1
        entries[name] = (dims, kind, data_start + offset)
    check(len(entries) == 731 and counts == {12: 418, 0: 313}, "Unexpected GGUF tensor types")
    check((start + cursor + 31) // 32 * 32 == data_start, "Unexpected GGUF data alignment")
    check(entries[GG_NAME] == ([19968, 6656], 12, SAMPLES[3][1]), "Unexpected Q4_K layout")


def bf16(value):
    # Round to FP32 first, then BF16, ties to even. The sampled weights are finite.
    bits, = struct.unpack("<I", struct.pack("<f", value))
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def scalar():
    # Index 770. Bytes are little-endian, as read from the files.
    off, scale = struct.unpack("<ee", bytes.fromhex("28c7 051a"))
    code = 0x88 & 15
    d, dmin = struct.unpack("<ee", bytes.fromhex("051a 2e1f"))
    gg_code = 0x48 & 15
    native = (code + off) * scale
    converted = d * 1 * gg_code - dmin * 3
    check(code == gg_code == 8 and (bf16(native), bf16(converted)) == (0x3b23, 0x3b22),
          "Scalar counterexample changed")
    print(f"index 770, code 8: native {native} -> 0x{bf16(native):04x}, "
          f"GGUF {converted} -> 0x{bf16(converted):04x}")


def compare(read):
    verify_layout(read)
    data = []
    for file, start, length, digest in SAMPLES:
        chunk = read(file, start, length)
        check(sha256(chunk).hexdigest() == digest, f"Range SHA-256 mismatch at {start}")
        data.append(chunk)
    offsets, scales, codes, gg = data
    different_codes = different_values = 0
    first = None
    for group in range(256):
        off, = struct.unpack_from("<e", offsets, 2 * group)
        scale, = struct.unpack_from("<e", scales, 2 * group)
        base = 144 * group
        d, dmin = struct.unpack_from("<ee", gg, base)
        a = gg[base + 4:base + 16]
        for j in range(8):
            if j < 4:
                s, m = a[j] & 63, a[j + 4] & 63
            else:
                s = (a[j + 4] & 15) | ((a[j - 4] >> 6) << 4)
                m = (a[j + 4] >> 4) | ((a[j] >> 6) << 4)
            for k in range(32):
                i = 256 * group + 32 * j + k
                q = (codes[i // 2] >> (4 * (i % 2))) & 15
                qk = (gg[base + 16 + 32 * (j // 2) + k] >> (4 * (j % 2))) & 15
                different_codes += q != qk
                native = bf16((q + off) * scale)
                converted = bf16(d * s * qk - dmin * m)
                if native != converted:
                    different_values += 1
                    if first is None:
                        first = i, q, qk, off, scale, d, dmin, s, m, native, converted
    print(f"{GG_NAME}: {different_codes}/65536 codes differ, "
          f"{different_values}/65536 BF16 weights differ")
    check((different_codes, different_values) == (0, 2112), "Sample counts changed")
    check(first == (770, 8, 8, -7.15625, 0.0029392242431640625, 0.0029392242431640625,
                    0.00701141357421875, 1, 3, 0x3b23, 0x3b22), f"First discrepancy changed: {first}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--range", action="store_true", help="Check pinned remote byte ranges")
    mode.add_argument("--local", type=Path, nargs=2, metavar=("SHARD1", "GGUF"), help="Check local files")
    args = p.parse_args()
    scalar()
    if args.range or args.local:
        print(f"INT4 {INT4} / GGUF {GGUF}")
        compare(reader(args.local))
        print("PASS: pinned sample reproduces the first discrepancy")
    else:
        print("PASS: offline scalar counterexample only")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, struct.error) as exc:
        sys.exit(f"FAIL: {exc}")
