#!/bin/sh
# Tokenizer against the stock runtime, token for token.
# usage: sh tools/check_tok.sh LLAMA_DIR LLAMA_LIB_DIR [VOCAB.gguf ...]
# LLAMA_DIR      a llama.cpp checkout at the pinned commit (THIRD-PARTY.md)
# LLAMA_LIB_DIR  the directory of its built libllama
# With no VOCAB, five are made from LLAMA_DIR/models/ggml-vocab-qwen2.gguf (needs python3 with numpy).
# Each vocabulary: every case of fixtures/tok.cases and of the stock test texts, in the four modes
# (begin and end tokens off or on, control tokens in the text off or on), and the bytes of every token.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
L=$1; B=$2; shift 2
out=${OUT:-${TMPDIR:-/tmp}/detfloat-tok}
mkdir -p "$out"
${CC:-cc} -std=c17 -O2 -Wall -Wextra -I"$here/src" "$here/src/df_tok.c" "$here/src/df_gguf.c" "$here/src/tok.c" -o "$out/tok" || exit 1
${CXX:-c++} -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" "$here/tools/stock_tok.cpp" -L"$B" -lllama -Wl,-rpath,"$B" -o "$out/stock_tok" || exit 1
python3 "$here/tools/gen_tok_cases.py" "$out/own.cases" 2>/dev/null || exit 1
cmp -s "$out/own.cases" "$here/fixtures/tok.cases" || { echo "FAIL  fixtures/tok.cases is not what tools/gen_tok_cases.py writes"; exit 1; }
python3 "$here/tools/gen_tok_cases.py" "$out/all.cases" "$L/models/ggml-vocab-qwen2.gguf.inp" "$L/models/ggml-vocab-qwen35.gguf.inp" "$L/models/ggml-vocab-gpt-2.gguf.inp" || exit 1
if [ $# -eq 0 ]; then
  s=$L/models/ggml-vocab-qwen2.gguf
  for v in "qwen4 plain" "qwen35 plain" "qwen4 hard" "qwen35 hard"; do
    set -- $v
    python3 "$here/tools/make_tok_variant.py" "$L" "$s" "$out/$1-$2.gguf" "$1" "$2" || exit 1
  done
  set -- "$out/qwen4-plain.gguf" "$out/qwen35-plain.gguf" "$out/qwen4-hard.gguf" "$out/qwen35-hard.gguf" "$L/models/ggml-vocab-qwen35.gguf"
fi
bad=0
for v in "$@"; do
  for m in "0 0" "0 1" "1 0" "1 1"; do
    "$out/tok" "$v" cases "$out/all.cases" $m > "$out/a.txt" && "$out/stock_tok" "$v" "$out/all.cases" $m > "$out/b.txt" && cmp -s "$out/a.txt" "$out/b.txt" \
      && echo "PASS  $(basename "$v") [$m] $(wc -l < "$out/a.txt" | tr -d ' ') cases, $(wc -w < "$out/a.txt" | tr -d ' ') ids" \
      || { echo "FAIL  $(basename "$v") [$m]"; bad=1; }
  done
  for s in 0 1; do
    "$out/tok" "$v" pieces $s > "$out/a.txt" && "$out/stock_tok" "$v" --pieces $s > "$out/b.txt" && cmp -s "$out/a.txt" "$out/b.txt" \
      && echo "PASS  $(basename "$v") bytes of $(wc -l < "$out/a.txt" | tr -d ' ') tokens, control tokens $s" \
      || { echo "FAIL  $(basename "$v") token bytes, control tokens $s"; bad=1; }
  done
done
[ $bad -eq 0 ] && echo PASS || echo FAIL
exit $bad
