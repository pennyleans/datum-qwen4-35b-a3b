#!/usr/bin/env python3
"""The stock harness without a compiler: loads a built llama library (llama.dll, libllama.so,
libllama.dylib) of the pinned commit and prints what tools/stock_tok.cpp prints.
A model in several files whose names do not follow the stock split pattern: give the paths in
order, separated by commas, in place of VOCAB.gguf (llama_model_load_from_splits).
usage: stock_tok.py LIB VOCAB.gguf CASES add_special parse_special   one line of ids per case
       stock_tok.py LIB VOCAB.gguf --pieces special                  one line per token: hex bytes
       stock_tok.py LIB VOCAB.gguf --keys                            tokenizer keys and chat template
The structure below is llama_model_params of commit 60caf033b; another commit may lay it out differently."""
import ctypes as C
import os
import struct
import sys


class Params(C.Structure):
    _fields_ = [("devices", C.c_void_p), ("tensor_buft_overrides", C.c_void_p), ("n_gpu_layers", C.c_int32),
                ("split_mode", C.c_int), ("load_mode", C.c_int), ("lazy_mode", C.c_int), ("main_gpu", C.c_int32),
                ("tensor_split", C.c_void_p), ("progress_callback", C.c_void_p), ("progress_callback_user_data", C.c_void_p),
                ("kv_overrides", C.c_void_p), ("vocab_only", C.c_bool), ("check_tensors", C.c_bool),
                ("use_extra_bufts", C.c_bool), ("no_host", C.c_bool), ("no_alloc", C.c_bool), ("load_mtp", C.c_bool)]


def main():
    lib_path, model = sys.argv[1], sys.argv[2]
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.dirname(os.path.abspath(lib_path)))
    L = C.CDLL(lib_path)
    L.llama_model_default_params.restype = Params
    L.llama_model_load_from_file.restype = C.c_void_p
    L.llama_model_load_from_file.argtypes = [C.c_char_p, Params]
    L.llama_model_get_vocab.restype = C.c_void_p
    L.llama_model_get_vocab.argtypes = [C.c_void_p]
    L.llama_vocab_n_tokens.argtypes = [C.c_void_p]
    L.llama_tokenize.argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.POINTER(C.c_int32), C.c_int32, C.c_bool, C.c_bool]
    L.llama_token_to_piece.argtypes = [C.c_void_p, C.c_int32, C.c_char_p, C.c_int32, C.c_int32, C.c_bool]
    L.llama_model_meta_val_str.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t]
    L.llama_model_chat_template.restype = C.c_char_p
    L.llama_model_chat_template.argtypes = [C.c_void_p, C.c_char_p]
    L.llama_backend_init()
    p = L.llama_model_default_params()
    p.vocab_only = True
    paths = [x.encode() for x in model.split(",")]
    if len(paths) > 1:
        L.llama_model_load_from_splits.restype = C.c_void_p
        L.llama_model_load_from_splits.argtypes = [C.POINTER(C.c_char_p), C.c_size_t, Params]
        m = L.llama_model_load_from_splits((C.c_char_p * len(paths))(*paths), len(paths), p)
    else:
        m = L.llama_model_load_from_file(paths[0], p)
    if not m:
        sys.exit("cannot load " + model)
    v = L.llama_model_get_vocab(m)
    out = sys.stdout
    if sys.argv[3] == "--keys":
        buf = C.create_string_buffer(1 << 16)
        for k in ("general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.bos_token_id",
                  "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
                  "tokenizer.ggml.add_eos_token", "tokenizer.ggml.add_space_prefix"):
            n = L.llama_model_meta_val_str(m, k.encode(), buf, len(buf))
            out.write("%s = %s\n" % (k, buf.value.decode("utf-8", "replace") if n >= 0 else "(absent)"))
        out.write("tokens = %d\n" % L.llama_vocab_n_tokens(v))
        t = L.llama_model_chat_template(m, None)
        out.write("chat template (%s):\n" % ("absent" if t is None else "%d bytes" % len(t)))
        if t is not None:
            sys.stdout.flush()
            sys.stdout.buffer.write(t + b"\n")
        return
    if sys.argv[3] == "--pieces":
        special = sys.argv[4] != "0"
        buf = C.create_string_buffer(1 << 16)
        for i in range(L.llama_vocab_n_tokens(v)):
            k = L.llama_token_to_piece(v, i, buf, len(buf), 0, special)
            if k < 0:
                sys.exit("piece %d too long" % i)
            out.write(buf.raw[:k].hex() + "\n")
        return
    add, parse = sys.argv[4] != "0", sys.argv[5] != "0"
    d = open(sys.argv[3], "rb").read()
    o = 0
    while o < len(d):
        n = struct.unpack_from("<I", d, o)[0]
        s = d[o + 4:o + 4 + n]
        o += 4 + n
        ids = (C.c_int32 * (n + 16))()
        k = L.llama_tokenize(v, s, n, ids, len(ids), add, parse)
        if k < 0:
            ids = (C.c_int32 * -k)()
            k = L.llama_tokenize(v, s, n, ids, len(ids), add, parse)
        out.write(" ".join(str(ids[i]) for i in range(k)) + "\n")


main()
