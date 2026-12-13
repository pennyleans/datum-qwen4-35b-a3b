#!/usr/bin/env python3
"""Cut a qwen4exp GGUF down to its first LAYERS layers, keeping the embedding and the head.
With "deq" every quantized, BF16 and F16 matrix is decoded by gguf-py and stored as F32, so stock
llama.cpp keeps binary32 activations on it and the two files compare at binary32 accuracy:
the forward pass on OUT (stored types as they are) against stock on OUT-deq.
The n-gram table is not copied: pass its file as the second path to both runs.
Tensors are written one at a time, so peak memory is about twice the largest F32 tensor.
usage: PYTHONPATH=<llama.cpp>/gguf-py cut_model.py IN.gguf OUT.gguf LAYERS [deq]"""
import re, sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType as VT, GGMLQuantizationType as T, GGML_QUANT_SIZES
from gguf.quants import dequantize

src, out, n_layer = sys.argv[1], sys.argv[2], int(sys.argv[3])
deq = len(sys.argv) > 4 and sys.argv[4] == "deq"
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = GGUFWriter(out, arch)
per_layer = (f"{arch}.attention.recurrent_layers", f"{arch}.attention.compress_ratios")
for name, f in r.fields.items():
    if name.startswith("GGUF.") or name.startswith("split.") or name == "general.architecture":
        continue
    val, vt = f.contents(), f.types[0]
    if name == f"{arch}.block_count": val = n_layer
    if name == f"{arch}.nextn_predict_layers": val = 0
    if name in per_layer: val = val[:n_layer]
    w.add_key_value(name, val, vt, sub_type=f.types[-1] if vt == VT.ARRAY else None)

def keep(name):
    m = re.match(r"blk\.(\d+)\.", name)
    if m: return int(m.group(1)) < n_layer
    return not name.startswith("nextn.") and name != "per_layer_token_embd.weight"

def plain(t):
    """element shape in numpy order"""
    return [int(x) for x in reversed(t.shape.tolist())]

todo = []
for t in r.tensors:
    if not keep(t.name): continue
    qt = T(t.tensor_type)
    to_f32 = deq and qt not in (T.F32,) and t.name.count("conv1d") == 0
    if to_f32 or qt == T.F32:
        w.add_tensor_info(t.name, plain(t), np.dtype(np.float32), int(np.prod(plain(t))) * 4)
    elif qt == T.F16:
        w.add_tensor_info(t.name, plain(t), np.dtype(np.float16), int(np.prod(plain(t))) * 2)
    else:
        w.add_tensor_info(t.name, list(t.data.shape), np.dtype(np.uint8), int(t.n_bytes), raw_dtype=qt)
    todo.append((t, qt, to_f32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()

for t, qt, to_f32 in todo:
    if not to_f32:
        w.write_tensor_data(np.ascontiguousarray(t.data)); continue
    n = int(np.prod(plain(t)))
    x = np.empty(n, np.float32)
    if qt in (T.F16, T.BF16):
        raw, per_blk, blk_bytes = t.data.reshape(-1).view(np.uint8), 1, 2
    else:
        per_blk, blk_bytes = GGML_QUANT_SIZES[qt]
        raw = t.data.reshape(-1)
    step = 1 << 16                                  # blocks per chunk
    nb = n // per_blk
    for b0 in range(0, nb, step):
        b1 = min(nb, b0 + step)
        chunk = np.ascontiguousarray(raw[b0 * blk_bytes:b1 * blk_bytes]).reshape(-1, blk_bytes)
        x[b0 * per_blk:b1 * per_blk] = dequantize(chunk, qt).astype(np.float32).reshape(-1)
    w.write_tensor_data(x.reshape(plain(t)))
w.close()
print(f"wrote {out}: {len(todo)} tensors, {n_layer} layers" + (", matrices as F32" if deq else ""))
