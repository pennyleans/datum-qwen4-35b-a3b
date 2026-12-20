"""Generate Glimmer 1.5 text layout rows, or verify all text shards and those rows."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
# SHA-256 of the first 192 KiB, including the length, JSON and start of tensor data.
HEAD_SIZE = 192 * 1024
HEAD_HASHES = (
    "f710837bd8867900a877bbb65ec4a57ed0cdb977f12b2e4348370500e285b883",
    "fb1c9f7914e9c893870814758b1c093be99bbbfa05d4304c4ffe8637e397041c",
    "13d75626a58c892b0ff3be74e9a995b07bb8ec50f8d580c08280ea89163556d9",
)


def expected_tensors():
    language = "model.language_model."
    expected = {language + "norm.weight": ("BF16", [6656])}

    def matrix(name, n, k):
        expected[name + ".weight_packed"] = ("U8", [n, k // 2])
        for suffix in ("scale", "offset"):
            expected[name + ".weight_" + suffix] = ("F16", [n, k // 256])

    matrix("lm_head", 202048, 6656)
    matrix(language + "embed_tokens", 202048, 6656)
    for layer in range(52):
        prefix = language + f"layers.{layer}."
        for norm in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            expected[prefix + norm + "_layernorm.weight"] = ("BF16", [6656])
        for name, n in (("q", 4096), ("k", 256), ("v", 256), ("gate", 4096)):
            matrix(prefix + f"self_attn.{name}_proj", n, 6656)
        matrix(prefix + "self_attn.o_proj", 6656, 4096)
        matrix(prefix + "mlp.gate_proj", 19968, 6656)
        matrix(prefix + "mlp.up_proj", 19968, 6656)
        matrix(prefix + "mlp.down_proj", 6656, 19968)
    return expected


def unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key {name}")
        result[name] = value
    return result


def decode_header(prefix):
    start = 8 + int.from_bytes(prefix[:8], "little")
    if not 8 < start <= len(prefix) or start % 8:
        raise ValueError("invalid safetensors header length")
    header = json.loads(prefix[8:start].decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(header, dict) or header.pop("__metadata__", None) != {"format": "pt"}:
        raise ValueError("unexpected safetensors metadata")
    return start, header


def add_shard(rows, expected, shard, size, start, header):
    spans = []
    for name, tensor in header.items():
        if name in rows or name not in expected:
            raise ValueError(f"duplicate or unknown tensor {name}")
        if not isinstance(tensor, dict) or set(tensor) != {"shape", "dtype", "data_offsets"}:
            raise ValueError(f"invalid fields for {name}")
        dtype, shape = expected[name]
        if (tensor["dtype"] != dtype or tensor["shape"] != shape
                or any(type(d) is not int for d in tensor["shape"])):
            raise ValueError(f"invalid dtype or shape for {name}")
        offsets = tensor["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(d) is not int for d in offsets)):
            raise ValueError(f"invalid offsets for {name}")
        lo, hi = offsets
        nbytes = prod(shape) * (1 if dtype == "U8" else 2)
        if lo < 0 or hi - lo != nbytes or start + hi > size:
            raise ValueError(f"invalid byte span for {name}")
        spans.append((lo, hi, name))
        rows[name] = (shard, start + lo, nbytes, shape[0], shape[1] if len(shape) == 2 else 1)

    cursor = 0
    for lo, hi, name in sorted(spans):
        if cursor != lo:
            raise ValueError(f"gap or overlap at {name}")
        cursor = hi
    if start + cursor != size:
        raise ValueError(f"unindexed bytes in shard {shard}")


def read_shard(src, head_hash, full_hash):
    prefix = src.read(HEAD_SIZE)
    if len(prefix) != HEAD_SIZE or sha256(prefix).hexdigest() != head_hash:
        raise ValueError("192 KiB prefix SHA-256 mismatch")
    if full_hash is not None:
        digest = sha256(prefix)
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != full_hash:
            raise ValueError("full shard SHA-256 mismatch")
    return decode_header(prefix)


def generate(directory, full=False):
    pins = json.loads((HERE / "pins.json").read_bytes(), object_pairs_hook=unique)
    if pins["rev"] != REVISION or pins["repo"] != "meta-models/Muse-Glimmer-1.5-30B-INT4":
        raise ValueError("pins.json does not match the pinned Glimmer release")
    expected = expected_tensors()
    rows = {}
    for shard, head_hash in enumerate(HEAD_HASHES, 1):
        name = f"model-{shard:05d}-of-00004.safetensors"
        item = pins["files"][name]
        if not isinstance(item["digest"], str) or len(item["digest"]) != 64:
            raise ValueError(f"expected a full SHA-256 pin for {name}")
        path = directory / (name if full else name + ".head")
        if path.stat().st_size != (item["bytes"] if full else HEAD_SIZE):
            raise ValueError(f"wrong size for {path}")
        try:
            with path.open("rb") as src:
                start, header = read_shard(src, head_hash, item["digest"] if full else None)
            add_shard(rows, expected, shard, item["bytes"], start, header)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc

    missing = expected.keys() - rows.keys()
    if missing:
        raise ValueError(f"missing tensor {min(missing)}")
    return "".join(f'{{"{name}", {shard}, {offset}ULL, {size}, {n}, {k}}},\n'
                   for name, (shard, offset, size, n, k) in sorted(rows.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--headers", type=Path, help="directory of pinned .head files for generation")
    source.add_argument("--model", type=Path, help="directory of full text shards for verification")
    parser.add_argument("--verify", action="store_true", help="compare with layout.inc next to this script")
    args = parser.parse_args()
    if args.model and not args.verify:
        parser.error("--model requires --verify")
    output = generate(args.model or args.headers, full=args.model is not None).encode("ascii")
    if args.verify:
        if output != (HERE / "layout.inc").read_bytes():
            raise ValueError("layout.inc differs from pinned tensor rows")
        scope = "3 full text shards" if args.model else "3 prefixes only"
        print(f"Verified {scope}, {len(output.splitlines())} tensors, layout SHA-256 {sha256(output).hexdigest()}")
    else:
        sys.stdout.buffer.write(output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"Layout check failed: {exc}")
