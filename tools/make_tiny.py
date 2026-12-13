#!/usr/bin/env python3
"""Write a small random model of the qwen4exp architecture, for checking the forward pass against
stock llama.cpp on any machine. Every storage type of the real file appears at least once.
Stock llama.cpp on a CPU rounds the activations to 8 bits in a product with quantized weights, so
only an F32 file compares to it at binary32 accuracy. Two modes write one:
  f32    every matrix drawn as F32
  deq    the same weights as the default file, decoded by gguf-py and stored as F32
  split  the n-gram table goes into a second file, OUT.ple, as it does for the real model
  wide   the widths of the real model (2048 wide, 16 heads of 256 on 2 key heads, 128 state) on 4 layers and 16 experts
  top8   with wide: attention keeps 8 cells, so a short prompt reaches the selected-cells path
  top64  keep 64 cells to test two full rounds of 32 stripes and the next partial pool
  downqk with wide: the experts' down matrices as Q4_K and Q5_K by turns, as the real file has them
usage: PYTHONPATH=<llama.cpp>/gguf-py make_tiny.py OUT.gguf [SEED] [f32|deq] [split] [wide] [top8|top64] [downqk]"""
import sys
import numpy as np
from gguf import GGUFWriter, GGUFValueType as VT, GGMLQuantizationType as T
from gguf.quants import dequantize

out = sys.argv[1]
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
MODE = sys.argv[3:]
ALL_F32, DEQ, SPLIT = "f32" in MODE, "deq" in MODE, "split" in MODE
A = "qwen4exp"
E, HC, LR = 256, 4, 256
NH, NKV, HD = 4, 2, 64
IH, ID, TOPK, KP = 2, 64, 8, 4
NE, NU, FF, FS = 8, 2, 64, 64
S, NK, NV, DC = 32, 2, 4, 4
NG, PG, PD, PK = 3, 4, 32, 4
NL, V = 8, 512
if "wide" in MODE:
    E, NH, HD, IH, ID, TOPK = 2048, 16, 256, 4, 128, 2048
    NE, NU, FF, FS = 16, 8, 512, 512
    S, NK, NV, PG, PD, NL = 128, 16, 32, 8, 128, 4
    if "top8" in MODE: TOPK = 8
if "top64" in MODE: TOPK = 64
HCD = HC * E
recr = [(i + 1) % 4 != 0 for i in range(NL)]
vocabs = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179][:(NG - 1) * PG]
offs = [int(x) for x in np.cumsum([0] + vocabs[:-1])]

w = GGUFWriter(out, A)
def arr(key, vals, vt): w.add_key_value(key, [int(x) for x in vals], VT.ARRAY, sub_type=vt)
w.add_name("tiny-qwen4exp")
w.add_uint32(f"{A}.block_count", NL)
w.add_uint32(f"{A}.context_length", 4096)
w.add_uint32(f"{A}.embedding_length", E)
w.add_uint32(f"{A}.embedding_length_per_layer_input", PD)
w.add_uint32(f"{A}.attention.head_count", NH)
w.add_uint32(f"{A}.attention.head_count_kv", NKV)
w.add_uint32(f"{A}.attention.key_length", HD)
w.add_uint32(f"{A}.attention.value_length", HD)
w.add_float32(f"{A}.attention.layer_norm_rms_epsilon", 1e-6)
w.add_uint32(f"{A}.attention.indexer.head_count", IH)
w.add_uint32(f"{A}.attention.indexer.key_length", ID)
w.add_uint32(f"{A}.attention.indexer.top_k", TOPK)
arr(f"{A}.attention.compress_ratios", [0 if r else KP for r in recr], VT.UINT32)
w.add_array(f"{A}.attention.recurrent_layers", recr)
w.add_uint32(f"{A}.full_attention_interval", 4)
w.add_uint32(f"{A}.expert_count", NE)
w.add_uint32(f"{A}.expert_used_count", NU)
w.add_uint32(f"{A}.expert_feed_forward_length", FF)
w.add_uint32(f"{A}.expert_shared_feed_forward_length", FS)
w.add_uint32(f"{A}.hyper_connection.count", HC)
w.add_uint32(f"{A}.hyper_connection.low_rank", LR)
w.add_uint32(f"{A}.nextn_predict_layers", 0)
w.add_uint32(f"{A}.ple.conv_kernel", PK)
w.add_uint32(f"{A}.ple.eos_token_id", V - 2)
w.add_uint32(f"{A}.ple.image_token_id", V - 1)
arr(f"{A}.ple.head_offsets", offs, VT.UINT64)
arr(f"{A}.ple.head_vocab_sizes", vocabs, VT.UINT64)
w.add_uint32(f"{A}.ple.heads_per_ngram", PG)
arr(f"{A}.ple.layer_multipliers", (23703573157769, 20109073645365, 8052911324071), VT.UINT64)
arr(f"{A}.ple.layers", [1], VT.UINT32)
w.add_uint32(f"{A}.ple.ngram_size", NG)
w.add_uint32(f"{A}.rope.dimension_count", 64)
arr(f"{A}.rope.dimension_sections", [11, 11, 10, 0], VT.UINT32)
w.add_float32(f"{A}.rope.freq_base", 10000000.0)
w.add_uint32(f"{A}.ssm.conv_kernel", DC)
w.add_uint32(f"{A}.ssm.group_count", NK)
w.add_uint32(f"{A}.ssm.inner_size", S * NV)
w.add_uint32(f"{A}.ssm.state_size", S)
w.add_uint32(f"{A}.ssm.time_step_rank", NV)
w.add_string("tokenizer.ggml.model", "gpt2")
w.add_string("tokenizer.ggml.pre", "qwen4")
toks = ["<%d>" % i for i in range(V)]
w.add_array("tokenizer.ggml.tokens", toks)
w.add_array("tokenizer.ggml.token_type", [3] * V)
w.add_array("tokenizer.ggml.merges", ["< 0"])
w.add_uint32("tokenizer.ggml.eos_token_id", V - 2)
w.add_uint32("tokenizer.ggml.padding_token_id", V - 2)
w.add_bool("tokenizer.ggml.add_bos_token", False)
w.add_bool("tokenizer.ggml.add_eos_token", False)

def half(x): return np.asarray(x, dtype=np.float16).view(np.uint8).reshape(-1, 2)

def raw(name, n_in, rows, qt, shape, sd=None):
    """rows of n_in elements as storage bytes, weights near N(0, sd^2), sd = 1/sqrt(n_in) unless given."""
    sd = sd or 1.0 / np.sqrt(n_in)
    if ALL_F32: qt = T.F32
    if qt == T.F32:
        d = (rng.standard_normal((rows, n_in)) * sd).astype(np.float32)
        w.add_tensor(name, d.reshape(shape[::-1])); return
    if qt in (T.F16, T.BF16):
        x = (rng.standard_normal((rows, n_in)) * sd).astype(np.float32)
        if qt == T.F16: b = x.astype(np.float16).view(np.uint8)
        else: b = (x.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
    elif qt == T.Q8_0:
        nb = rows * n_in // 32; b = np.zeros((nb, 34), np.uint8)
        b[:, 0:2] = half(rng.uniform(0.5, 1.5, nb) * sd / 60.0)
        b[:, 2:] = rng.integers(-127, 128, (nb, 32), dtype=np.int8).view(np.uint8)
    else:
        nb = rows * n_in // 256
        size = {T.Q4_K: 144, T.Q5_K: 176, T.Q6_K: 210, T.IQ4_XS: 136}[qt]
        b = rng.integers(0, 256, (nb, size), dtype=np.uint8)
        u = rng.uniform(0.5, 1.5, nb)
        if qt == T.Q4_K: b[:, 0:2] = half(u * sd / 143.0); b[:, 2:4] = half(u * sd / 143.0 * 7.5)
        if qt == T.Q5_K: b[:, 0:2] = half(u * sd / 280.0); b[:, 2:4] = half(u * sd / 280.0 * 15.5)
        if qt == T.Q6_K: b[:, 208:210] = half(u * sd / 1300.0)
        if qt == T.IQ4_XS: b[:, 0:2] = half(u * sd / 1200.0)
    # gguf-py takes a quantized tensor as bytes shaped like the elements, last axis in bytes
    lead = list(shape[::-1])[:-1]
    b = np.ascontiguousarray(b).reshape(lead + [-1])
    if DEQ: w.add_tensor(name, dequantize(b, qt).astype(np.float32).reshape(shape[::-1]))
    else: w.add_tensor(name, b, raw_dtype=qt)

def f32(name, x): w.add_tensor(name, np.asarray(x, dtype=np.float32))
def gamma(n): return 1.0 + 0.2 * rng.standard_normal(n)

raw("token_embd.weight", E, V, T.Q5_K, (E, V))
raw("output.weight", E, V, T.Q6_K, (E, V))
f32("output_hc_norm.weight", gamma(HCD))
raw("output_hc_down.weight", HCD, LR, T.Q8_0, (HCD, LR))
raw("output_hc_up.weight", LR, HCD, T.Q8_0, (LR, HCD))
rows = offs[-1] + vocabs[-1]
if SPLIT:
    main, w = w, GGUFWriter(out + ".ple", A)
raw("per_layer_token_embd.weight", PD, rows, T.Q8_0, (PD, rows), 0.5)
if SPLIT:
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    w = main
for il in range(NL):
    p = "blk.%d." % il
    for b in ("attn", "ffn"):
        f32(p + "hc_%s_norm.weight" % b, gamma(HCD))
        raw(p + "hc_%s_down_inject.weight" % b, HCD, LR + HC, T.Q8_0, (HCD, LR + HC))
        raw(p + "hc_%s_up.weight" % b, LR, HCD, T.Q6_K, (LR, HCD))
    if recr[il]:
        kd, vd = S * NK, S * NV; cd = 2 * kd + vd
        raw(p + "attn_qkv_gate.weight", E, cd + vd, T.Q5_K, (E, cd + vd))
        raw(p + "ssm_beta_alpha.weight", E, 2 * NV, T.Q8_0, (E, 2 * NV))
        f32(p + "ssm_conv1d.weight", rng.standard_normal((cd, DC)) * 0.5)
        f32(p + "ssm_dt.bias", rng.standard_normal(NV) * 0.5)
        f32(p + "ssm_a", -np.exp(rng.standard_normal(NV) * 0.5))
        f32(p + "ssm_norm.weight", gamma(S))
        raw(p + "ssm_out.weight", vd, E, T.Q8_0, (vd, E))
    else:
        raw(p + "attn_q.weight", E, 2 * HD * NH, T.Q4_K, (E, 2 * HD * NH))
        raw(p + "attn_k.weight", E, HD * NKV, T.Q8_0, (E, HD * NKV))
        raw(p + "attn_v.weight", E, HD * NKV, T.Q8_0, (E, HD * NKV))
        raw(p + "attn_output.weight", HD * NH, E, T.Q8_0, (HD * NH, E))
        f32(p + "attn_q_norm.weight", gamma(HD))
        f32(p + "attn_k_norm.weight", gamma(HD))
        raw(p + "indexer.q_proj.weight", E, IH * ID, T.BF16, (E, IH * ID))
        raw(p + "indexer.k_proj.weight", E, ID, T.BF16, (E, ID))
        f32(p + "indexer.q_norm.weight", gamma(ID))
        f32(p + "indexer.k_norm.weight", gamma(ID))
    if il == 1:
        raw(p + "ple_key.weight", E, HCD, T.BF16, (E, HCD))
        raw(p + "ple_value.weight", E, E, T.BF16, (E, E))
        for n in ("key", "query", "conv"): f32(p + "ple_norm_%s.weight" % n, gamma(HCD))
        w.add_tensor(p + "ple_conv1d.weight", (rng.standard_normal((HCD, PK)) * 0.5).astype(np.float16))
    f32(p + "ffn_gate_inp.weight", rng.standard_normal((NE, E)) * 0.3)
    f32(p + "ffn_gate_inp_shexp.weight", rng.standard_normal(E) * 0.1)
    raw(p + "ffn_gate_exps.weight", E, FF * NE, T.IQ4_XS, (E, FF, NE))
    raw(p + "ffn_up_exps.weight", E, FF * NE, T.IQ4_XS, (E, FF, NE))
    raw(p + "ffn_down_exps.weight", FF, E * NE, (T.Q5_K if il % 2 else T.Q4_K) if "downqk" in MODE else T.Q8_0, (FF, E, NE))
    raw(p + "ffn_gate_shexp.weight", E, FS, T.Q8_0, (E, FS))
    raw(p + "ffn_up_shexp.weight", E, FS, T.Q8_0, (E, FS))
    raw(p + "ffn_down_shexp.weight", FS, E, T.Q8_0, (FS, E))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
