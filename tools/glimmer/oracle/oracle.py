"""Independent, short-prompt Muse Glimmer 1.5 INT4 text oracle.

Meta INT4 a40eef960bfbb0afd41ced4ba1fc168f46d968bf, packed_quant_config.json
and qat_quantization_spec.json. Graph checked against Transformers 810061e9e7,
models/muse_glimmer/modeling_muse_glimmer.py. We round decoded weights and local
KV to BF16. Other intermediates use NumPy float32, including dequantized A8
and global KV. Reduction order is NumPy's. This is a numerical cross-check.

python3 oracle.py --model DIR --ids 200000,42 --layers 4 --out four.npz
python3 oracle.py --model DIR --ids 200000,42 --layers 52 --out full.npz

The NPZ holds token-major float32 arrays (except int32 ids). L0 through L3
expose the stages of each layer. q, k and v are the actual attention inputs
after any rotation and cache rounding. norm/logits require all 52 layers
or --head to probe an explicitly truncated graph. --text tokenizes raw text
without a chat template or added special tokens. Use --ids for exact replay.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np


E, F, D, H, G, V = 6656, 19968, 128, 32, 2, 202048
BASE = "model.language_model."
TYPES = {"U8": "u1", "BF16": "<u2", "F16": "<f2"}


def check_model(root):
    cfg = json.loads((root / "config.json").read_text())
    t = cfg["text_config"]
    expected = dict(hidden_size=E, intermediate_size=F, head_dim=D,
                    num_attention_heads=H, num_key_value_heads=G, vocab_size=V,
                    attention_bias=False, rope_parameters=dict(rope_theta=500000, rope_type="default"),
                    num_hidden_layers=52, sliding_window=2048, hidden_activation="silu",
                    rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87,
                    tie_word_embeddings=False, final_logit_softcapping=20.0,
                    output_multiplier=0.19611613513818404,
                    layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 13,
                    layer_rope_theta=[500000, 500000, 500000, 0] * 13)
    for k, v in expected.items():
        if t.get(k) != v:
            raise ValueError(f"unsupported text_config.{k}")
    spec = json.loads((root / "qat_quantization_spec.json").read_text())
    packed = json.loads((root / "packed_quant_config.json").read_text())["language_model"]
    if (cfg["model_type"] != "muse_glimmer" or
            spec["schema_version"] != "muse_glimmer_1_5_qat_spec_v1" or
            packed["packing_order"] != "low_nibble_even_col" or packed["group_size"] != 256 or
            spec["activations"]["format"] != "int8" or
            spec["activations"]["granularity"] != "dynamic_per_token" or
            spec["activations"]["scale_dtype"] != "float16" or
            spec["activations"]["rounding"] != "rtne" or
            spec["kv_cache"]["format"] != "fractional_q4" or
            spec["kv_cache"]["group_size"] != 32 or
            spec["kv_cache"]["layer_indices"] != list(range(3, 52, 4))):
        raise ValueError("unsupported quantization recipe")
    return cfg


class Archive:
    """Read only requested tensors. The three arrays for one matrix may span shards."""
    def __init__(self, root, chunk):
        self.root, self.chunk = root, chunk
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def tensor(self, key, dtype, shape):
        fname = self.index[key]
        if fname not in self.files:
            if Path(fname).name != fname:
                raise ValueError(f"invalid shard name {fname}")
            buf = np.memmap(self.root / fname, dtype=np.uint8, mode="r")
            off = 8 + int.from_bytes(buf[:8], "little")
            if not 8 < off <= min(len(buf), 100_000_008):
                raise ValueError(f"bad header length in {fname}")
            self.files[fname] = buf, off, json.loads(buf[8:off].tobytes())
        buf, off, header = self.files[fname]
        entry = header[key]
        lo, hi = entry["data_offsets"]
        fmt = np.dtype(TYPES[dtype])
        if (entry["dtype"] != dtype or tuple(entry["shape"]) != shape or
                not 0 <= lo < hi <= len(buf) - off or hi - lo != np.prod(shape) * fmt.itemsize):
            raise ValueError(f"{key}: expected {dtype} {shape}, got {entry}")
        return np.ndarray(shape, fmt, buf, off + lo)

    def matrix(self, name, n, k):
        if k % 256:
            raise ValueError("incomplete Q4 group")
        prefix = name + ".weight_"
        return (self.tensor(prefix + "packed", "U8", (n, k // 2)),
                self.tensor(prefix + "scale", "F16", (n, k // 256)),
                self.tensor(prefix + "offset", "F16", (n, k // 256)))

    def norm(self, name, x, eps, centered=True):
        raw = self.tensor(name + ".weight", "BF16", (E,))
        w = (raw.astype(np.uint32) << 16).view(np.float32)
        return rms(x, eps) * (1 + w if centered else w)

    def linear(self, name, x8, n):
        rows = self.matrix(name, n, x8.shape[1])
        result = np.empty((len(x8), n), np.float32)
        for start in range(0, n, self.chunk):
            span = slice(start, start + self.chunk)
            w = unpack(*(t[span] for t in rows))
            result[:, span] = np.einsum("ti,oi->to", x8, w)
        return result


def bf16(x):
    """Round finite binary32 to bfloat16, ties to even, and widen."""
    bits = x.view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def unpack(packed, scale, offset):
    codes = np.empty((*packed.shape, 2), dtype=np.float32)
    codes[..., 0], codes[..., 1] = packed & 15, packed >> 4
    grouped = codes.reshape(*scale.shape, 256)
    grouped += offset[..., None].astype(np.float32)
    grouped *= scale[..., None].astype(np.float32)
    return bf16(codes.reshape(len(codes), -1))


def scale16(x):
    return np.maximum(x, np.float32(2 ** -24)).astype(np.float16).astype(np.float32)


def a8(x):
    scale = scale16(np.max(np.abs(x), axis=-1, keepdims=True) / 127)
    return np.clip(np.rint(x / scale), -127, 127) * scale


def kv4(x):
    groups = x.reshape(-1, 32)
    low = groups.min(axis=-1, keepdims=True)
    high = groups.max(axis=-1, keepdims=True)
    span = np.where(high == low, np.abs(high), high - low)
    scale = scale16(span / 15)
    offset = (low / scale).astype(np.float16).astype(np.float32)
    codes = np.clip(np.rint(groups / scale - offset), 0, 15)
    return ((codes + offset) * scale).reshape(x.shape)


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def rotate(x):
    half = x.shape[-1] // 2
    freq = 1 / np.power(np.float32(500000), np.arange(half, dtype=np.float32) / half)
    angles = np.arange(len(x), dtype=np.float32)[:, None, None] * freq
    c, s = np.cos(angles), np.sin(angles)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * c - b * s, b * c + a * s), axis=-1)


def attention(q, k, v, local):
    # Each position can see itself and the preceding 2047 positions on local layers.
    out = np.empty_like(q)
    heads, width = k.shape[1:]
    for t in range(len(q)):
        visible = slice(max(0, t + 1 - 2048) if local else 0, t + 1)
        query = q[t].reshape(heads, -1, width)
        scores = np.einsum("ghd,sgd->ghs", query, k[visible]) * np.float32(width ** -0.5)
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        out[t] = np.einsum("ghs,sgd->ghd", prob, v[visible]).reshape(q[t].shape)
    return out.reshape(len(q), -1)


def layer(weights, x, i, trace, trace_all=False):
    base = f"{BASE}layers.{i}."
    att = base + "self_attn."
    mlp = base + "mlp."
    local = i % 4 != 3

    def tap(name, value):
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"L{i}.{name}: expected finite binary32")
        if trace_all or i < 4:
            trace[f"L{i}.{name}"] = value.reshape(len(x), -1)
        return value

    n = tap("input_norm", weights.norm(base + "input_layernorm", x, 1e-5))
    a = tap("input_a8", a8(n))
    q = tap("q_proj", weights.linear(att + "q_proj", a, H * D))
    k = tap("k_proj", weights.linear(att + "k_proj", a, G * D))
    v = tap("v_proj", weights.linear(att + "v_proj", a, G * D))
    gate = tap("gate_proj", weights.linear(att + "gate_proj", a, H * D))

    q = rms(q.reshape(-1, H, D), 1e-5) * np.float32(3.87)
    k = rms(k.reshape(-1, G, D), 1e-5)
    v = v.reshape(-1, G, D)
    if local:
        q, k, v = rotate(q), bf16(rotate(k)), bf16(v)
    else:
        k, v = kv4(k), kv4(v)
    y = tap("attn", attention(tap("q", q), tap("k", k), tap("v", v), local))
    y = tap("gated", y * sigmoid(gate))
    y = tap("o", weights.linear(att + "o_proj", tap("o_a8", a8(y)), E))
    y = tap("post_attn_norm", weights.norm(base + "post_attention_layernorm", y, 1e-8))
    x = tap("post_attn", x + y)

    n = tap("ffn_norm", weights.norm(base + "pre_feedforward_layernorm", x, 1e-5))
    a = tap("ffn_a8", a8(n))
    gate = tap("ffn_gate", weights.linear(mlp + "gate_proj", a, F))
    up = tap("ffn_up", weights.linear(mlp + "up_proj", a, F))
    z = tap("swiglu", gate * sigmoid(gate) * up)
    z = tap("down", weights.linear(mlp + "down_proj", tap("down_a8", a8(z)), E))
    z = tap("post_ffn_norm", weights.norm(base + "post_feedforward_layernorm", z, 1e-8))
    return tap("out", x + z)


def embedding(weights, ids):
    rows = weights.matrix(BASE + "embed_tokens", V, E)
    raw = unpack(*(a[ids] for a in rows))
    # HF MuseGlimmerTextNormedEmbedding applies a weightless norm before the residual.
    return raw, rms(raw, 1e-5)


def run(root, ids, layers, head, chunk, trace_all=False):
    cfg = check_model(root)
    if np.isin(ids, [cfg["image_token_id"], cfg["video_token_id"]]).any():
        raise ValueError("media placeholders require the perception encoder")
    weights = Archive(root, chunk)
    raw_embedding, x = embedding(weights, ids)
    trace = {"ids": ids, "raw_embedding": raw_embedding, "embedding": x}
    for i in range(layers):
        started = time.monotonic()
        x = layer(weights, x, i, trace, trace_all)
        print(json.dumps(dict(layer=i, seconds=round(time.monotonic() - started, 3),
                              rms=float(np.sqrt(np.mean(x * x))))), flush=True)
    if head or layers == 52:
        trace["norm"] = weights.norm(BASE + "norm", x, 1e-5, centered=False)
        trace["head_a8"] = a8(trace["norm"])
        raw = weights.linear("lm_head", trace["head_a8"], V)
        trace["raw_logits"] = raw
        logits = 20 * np.tanh(raw * np.float32(0.19611613513818404) / 20)
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        trace["logits"] = logits
        print(json.dumps(dict(head_after_layers=layers, argmax=logits.argmax(axis=-1).tolist())))
    return trace


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", help="comma-separated token IDs")
    group.add_argument("--text", help="raw text, requires the optional tokenizers package")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--head", action="store_true", help="also apply the head to a truncated model")
    p.add_argument("--trace-all", action="store_true", help="save intermediate vectors for every layer")
    p.add_argument("--chunk-rows", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.layers <= 52 or args.chunk_rows < 1:
        p.error("expected 1..52 layers and positive --chunk-rows")
    if args.ids is not None:
        try:
            ids = [int(s) for s in args.ids.split(",")]
        except ValueError:
            p.error("expected comma-separated integer ids")
    else:
        try:
            from tokenizers import Tokenizer
        except ImportError:
            p.error("--text requires tokenizers, or provide --ids")
        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        ids = tokenizer.encode(args.text, add_special_tokens=False).ids
    if not ids or min(ids) < 0 or max(ids) >= V:
        p.error(f"expected one or more ids in [0,{V})")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        trace = run(args.model, np.asarray(ids, np.int32), args.layers, args.head, args.chunk_rows, args.trace_all)
    with args.out.open("wb") as f:
        np.savez(f, **trace)


if __name__ == "__main__":
    main()
