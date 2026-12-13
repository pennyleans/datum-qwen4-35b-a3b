#!/usr/bin/env python3
"""Writes a vocabulary-only GGUF for the tokenizer check from a stock vocabulary file.
usage: make_tok_variant.py LLAMA_DIR SRC.gguf OUT.gguf qwen4|qwen35 plain|hard
plain keeps the vocabulary and sets the pre-tokenizer name. hard also drops every third merge
(so words stop short of whole tokens and the whole-word rule of "qwen4" matters), turns common
tokens into user-defined, unknown and unused ones, turns one control token into a normal one,
and asks for begin and end tokens."""
import sys

sys.path.insert(0, sys.argv[1] + "/gguf-py")
from gguf import GGUFReader, GGUFWriter  # noqa: E402

src, dst, pre, mode = sys.argv[2:6]
r = GGUFReader(src)
toks = r.fields["tokenizer.ggml.tokens"].contents()
types = list(r.fields["tokenizer.ggml.token_type"].contents())
merges = r.fields["tokenizer.ggml.merges"].contents()
if mode == "hard":
    merges = [m for i, m in enumerate(merges) if i % 3 != 0]
    idx = {t: i for i, t in enumerate(toks)}
    for names, ty in ((["Hello", "Ġworld", "ing", "'s", "ĊĊ", "ĠĠ", "...", "http", "://", "Ġthe"], 4),
                      (["zz", "Ġfoo"], 2), (["qu", "Ġbar", "e", "Ġ"], 5), (["<|im_start|>"], 1)):
        for t in names:
            types[idx[t]] = ty
w = GGUFWriter(dst, "qwen4exp")
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre(pre)
w.add_token_list(toks)
w.add_token_types(types)
w.add_token_merges(merges)
w.add_bos_token_id(151643)
w.add_eos_token_id(151645)
if mode == "hard":
    w.add_add_bos_token(True)
    w.add_add_eos_token(True)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
