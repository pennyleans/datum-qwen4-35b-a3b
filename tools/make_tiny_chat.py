#!/usr/bin/env python3
"""Writes the small synthetic model with a chat vocabulary, for checking datum chat and serve on any machine:
the 256 byte tokens, the 7 control tokens of the Qwen4 chat protocol and BPE merges learned from a text,
in place of the model's own <N> tokens. Every other key, the tensor table and the tensor bytes stay as they are.
Python 3 only (no numpy, no gguf).
--vision adds <|vision_start|>, <|vision_end|> and <|image_pad|> after them (a separate file: the merges move).
usage: make_tiny_chat.py TINY.gguf TEXT OUT.gguf [--vision]"""
import collections, re, struct, sys

src, corpus, dst = sys.argv[1:4]
vision = sys.argv[4:5] == ["--vision"]
d = open(src, "rb").read()
o = 0
def rd(fmt):
    global o
    v = struct.unpack_from("<" + fmt, d, o)[0]; o += struct.calcsize("<" + fmt); return v
def rstr():
    global o
    n = rd("Q"); s = d[o:o + n]; o += n; return s
SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def skip(t):
    global o
    if t == 8: rstr()
    elif t == 9:
        et = rd("I")
        for _ in range(rd("Q")): skip(et)
    else: o += struct.calcsize("<" + SZ[t])
assert d[:4] == b"GGUF"; o = 4
ver, nt, nkv = rd("I"), rd("Q"), rd("Q")
kvs, align, V = [], 32, 0
for _ in range(nkv):
    a = o; k = rstr(); t = rd("I"); at = o; skip(t)
    if k == b"general.alignment": align = struct.unpack_from("<I", d, at)[0]
    if k == b"tokenizer.ggml.tokens": V = struct.unpack_from("<Q", d, at + 4)[0]
    kvs.append((k, d[a:o]))
ti = o
for _ in range(nt):
    rstr(); nd = rd("I"); o += 8 * nd; rd("I"); rd("Q")
tinfo, data0 = d[ti:o], (o + align - 1) // align * align

# byte-level BPE vocabulary: bytes, control tokens, merges by frequency in the text
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n = bs[:], 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
B = {b: chr(c) for b, c in zip(bs, cs)}
toks, types = [B[b] for b in range(256)], [1] * 256
for t, ty in (("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<think>", 4), ("</think>", 4), ("<tool_call>", 4), ("</tool_call>", 4)):
    toks.append(t); types.append(ty)
if vision:
    for t in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>"): toks.append(t); types.append(3)
words = collections.Counter("".join(B[b] for b in w.encode()) for w in re.findall(r" ?\w+| ?[^\w\s]+|\s+", open(corpus, encoding="utf-8").read()))
words = {tuple(w): c for w, c in words.items()}
merges = []
while len(toks) < V:
    pairs = collections.Counter()
    for w, c in words.items():
        for a, b in zip(w, w[1:]): pairs[(a, b)] += c
    if not pairs: break
    (a, b), _ = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
    merges.append(a + " " + b); toks.append(a + b); types.append(1)
    nw = {}
    for w, c in words.items():
        r, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == a and w[i + 1] == b: r.append(a + b); i += 2
            else: r.append(w[i]); i += 1
        nw[tuple(r)] = nw.get(tuple(r), 0) + c
    words = nw
while len(toks) < V: toks.append("<unused%d>" % len(toks)); types.append(5)

def s(x): x = x.encode(); return struct.pack("<Q", len(x)) + x
def kv(k, t, payload): return s(k) + struct.pack("<I", t) + payload
new = [kv("tokenizer.ggml.model", 8, s("gpt2")), kv("tokenizer.ggml.pre", 8, s("qwen4")),
       kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(toks)) + b"".join(s(x) for x in toks)),
       kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + b"".join(struct.pack("<i", x) for x in types)),
       kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(s(x) for x in merges)),
       kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 258)), kv("tokenizer.ggml.padding_token_id", 4, struct.pack("<I", 256)),
       kv("tokenizer.ggml.add_bos_token", 7, b"\0"), kv("tokenizer.ggml.add_eos_token", 7, b"\0")]
keep = [b for k, b in kvs if not k.startswith(b"tokenizer.")]
head = b"GGUF" + struct.pack("<IQQ", ver, nt, len(keep) + len(new)) + b"".join(keep) + b"".join(new) + tinfo
head += b"\0" * ((-len(head)) % align)
open(dst, "wb").write(head + d[data0:])
