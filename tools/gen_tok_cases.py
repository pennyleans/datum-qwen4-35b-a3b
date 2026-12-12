#!/usr/bin/env python3
"""Writes the tokenizer case file: records of a 32-bit little-endian length and that many bytes.
The cases are a fixed function of this file (own generator, no library randomness).
usage: gen_tok_cases.py OUT [EXTRA.inp ...]
An EXTRA file holds cases separated by the line __ggml_vocab_test__ (the stock test corpus form)."""
import struct
import sys

S = [0x9E3779B97F4A7C15]


def rnd(n):
    x = S[0]
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 7
    x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    S[0] = x
    return (x >> 11) % n


def pick(a):
    return a[rnd(len(a))]


SPECIAL = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|object_ref_start|>", "<|box_end|>", "<|vision_pad|>",
           "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
           "<|repo_name|>", "<|file_sep|>", "<think>", "</think>", "<|im_start", "im_end|>", "<|", "|>", "<", ">"]
WORDS = ["the", "The", "hello", "Hello", "world", "user", "assistant", "system", "int", "return", "def", "function",
         "don", "can", "I", "you", "we", "they", "it", "he", "DON", "internationalization", "antidisestablishmentarianism",
         "naïve", "café", "über", "straße", "Привет", "мир", "你好", "世界", "こんにちは", "カタカナ", "안녕하세요",
         "مرحبا", "שלום", "नमस्ते", "ไทย", "Ελληνικά", "ქართული", "𝓱𝓮𝓵𝓵𝓸", "ǅ", "ß", "İ", "ı", "ﬁ",
         "Ġworld", "Ġthe", "ĊĊ", "ĠĠ", "Ġ", "Ċ", "http", "://", "testing", "zz", "Ġfoo", "qu", "ing", "..."]
APOS = ["'s", "'S", "'t", "'T", "'re", "'RE", "'rE", "'ve", "'Ve", "'m", "'M", "'ll", "'LL", "'lL", "'d", "'D",
        "'", "''", "'x", "'r", "'l", "'v", "'e", "’s", "'ſ", "'K"]
SPACE = [" ", "  ", "   ", "\t", "\n", "\r", "\r\n", "\n\n", "\n \n", " \n", "\n ", " ", " ", " ",
         " ", "　", "\u0085", "\u000b", "\u000c", "​", "﻿", " ", "᠎", " ", " "]
DIGIT = list("0123456789") + ["²", "½", "①", "٣", "३", "Ⅷ", "〇", "𝟙", "㊿", "10", "2024", "3.14", "1e-9", "0x1F"]
PUNCT = list("!\"#$%&()*+,-./:;<=>?@[\\]^_`{|}~") + ["...", "--", "->", "==", "!=", "</", "/>", "«", "»", "—", "…",
                                                       "¿", "¡", "€", "£", "©", "™", "°", "→", "≤", "∑", "„", "“", "”"]
MARK = ["́", "̀", "̈", "⃝", "ः", "ा", "ั", "️", "‍", "҃", "᪰"]
EMOJI = ["😀", "🚀", "👍🏽", "👨‍👩‍👧‍👦", "🇺🇸", "❤️", "☺", "🀄", "\U0010ffff", "퟿", "", "�", "￿", "\x00",
         "\x01", "\x7f", "\x80", "\x9f", "\xad"]
BAD = [b"\x80", b"\xbf", b"\xc0", b"\xc1", b"\xc2", b"\xe0\x80", b"\xe2\x82", b"\xed\xa0\x80", b"\xf0\x9f", b"\xf0\x9f\x98",
       b"\xf4\x90\x80\x80", b"\xf5", b"\xf8\x88\x80\x80\x80", b"\xfe", b"\xff", b"\xc3\x28", b"\xe2\x28\xa1", b"\xf0\x28\x8c\xbc"]
POOLS = [WORDS, APOS, SPACE, DIGIT, PUNCT, MARK, EMOJI, SPECIAL]
RANGES = [(0x20, 0x7F), (0xA0, 0x250), (0x250, 0x530), (0x530, 0x800), (0x900, 0xE80), (0x1000, 0x1400), (0x1E00, 0x2100),
          (0x2100, 0x2C00), (0x2E80, 0x3100), (0x3400, 0x4DC0), (0x4E00, 0xA000), (0xAC00, 0xD7A4), (0xF900, 0xFB50),
          (0xFE00, 0xFFF0), (0x10000, 0x10400), (0x1D400, 0x1D800), (0x1F000, 0x1FB00), (0x20000, 0x20100),
          (0xE0000, 0xE0200), (0x0, 0x110000)]


def cp():
    a, b = pick(RANGES)
    c = a + rnd(b - a)
    if 0xD800 <= c < 0xE000:
        c = 0xFFFD
    return chr(c).encode("utf-8")


def piece(kind):
    if kind == 0:
        return pick(pick(POOLS)).encode("utf-8", "surrogatepass")
    if kind == 1:
        return cp()
    if kind == 2:
        return pick(BAD)
    if kind == 3:
        return bytes([rnd(256)])
    return pick(pick([WORDS, SPACE, PUNCT, APOS, DIGIT])).encode("utf-8")


def cases():
    out = [b"", b" ", b"  ", b"\n", b"\t", b"a", b"'", b"<", b"<|im_start|>", b"<|im_start|><|im_end|>",
           b"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
           b" <|im_start|> ", b"x<|endoftext|>y", b"<|im_start|im_end|>", b"<|<|im_end|>|>", b"<tool_call>\n{\"name\": 1}\n</tool_call>"]
    for pool in POOLS:
        for a in pool:
            b = a.encode("utf-8", "surrogatepass")
            out += [b, b" " + b, b + b" ", b"a" + b + b"b", b"1" + b + b"\n"]
    for b in BAD:
        out += [b, b"a" + b, b + b"a", b" " + b + b" "]
    for a in WORDS:
        for q in APOS:
            out.append((a + q + " x").encode("utf-8"))
    for a in SPACE:
        for b in SPACE:
            out.append(("x" + a + b + "y" + a).encode("utf-8"))
            out.append((a + b).encode("utf-8"))
    for c in range(0x250):
        out.append(chr(c).encode("utf-8"))
        out.append(("a" + chr(c) + "1 " + chr(c)).encode("utf-8"))
    for b in range(256):
        out.append(bytes([b]))
        out.append(b"ab" + bytes([b]) + b"cd")
    for mix in ([0], [4], [0, 4], [1], [1, 4], [0, 1, 4], [0, 1, 2, 4], [3], [0, 1, 2, 3, 4], [2, 3]):
        for _ in range(1500):
            n = 1 + rnd(1 + rnd(40))
            out.append(b"".join(piece(pick(mix)) for _ in range(n)))
    for _ in range(40):
        out.append(b"".join(piece(pick([0, 4, 4, 4, 1])) for _ in range(2000)))
    return out


def main():
    out = cases()
    for p in sys.argv[2:]:
        with open(p, "rb") as f:
            out += [c for c in f.read().split(b"\n__ggml_vocab_test__\n")]
    with open(sys.argv[1], "wb") as f:
        for c in out:
            f.write(struct.pack("<I", len(c)) + c)
    sys.stderr.write("%d cases\n" % len(out))


main()
