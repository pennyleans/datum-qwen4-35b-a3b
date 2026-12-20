#!/bin/sh
# Datum's chat and local server: the model loaded once, on the card when this machine has one
# (NVIDIA through CUDA, Apple through Metal; Windows through WSL) and on the CPU otherwise.
# usage: sh datum.sh chat  [FLAGS] MODEL [TABLE]     a conversation in this terminal
#        sh datum.sh serve [FLAGS] MODEL [TABLE]     OpenAI and Ollama APIs on 127.0.0.1:11434
#        sh datum.sh replay RECEIPT.json MODEL [TABLE]   an answer again, from its receipt
#        sh datum.sh ids   [FLAGS] MODEL < question or request.json
# MODEL and TABLE: the model file and its n-gram table (Qwen4-35B-A3B-GT1.dpf and -engram.dpf, or the stock pair).
# FLAGS (all optional):
#   --ctx N        positions the context holds (default 16384)
#   --effort E     reasoning effort: xhigh, high (default), low, off
#   --think-max N  reasoning ends after N tokens (</think> is the Nth), then the answer (default 3000; 0: no limit)
#   --temp T --top-k K --top-p P --seed S   sampling (default temperature 0: the same answer every time)
#   --max N        most tokens an answer takes (default: the room left in the context)
#   --hide-think   chat: reasoning counted, not shown
#   --port P --host H   serve: where to listen (default 127.0.0.1:11434, the Ollama port)
#   --api-key KEY  serve: every request must carry it (Authorization: Bearer KEY); or DATUM_API_KEY=KEY
#   --receipts DIR serve: one receipt file per answer
#   --think-inline serve: reasoning inside the text as <think>...</think> for clients without reasoning_content
#   --cors-all     serve: let any web page call the server (default: this machine's own pages)
#   --keep-alive S serve: seconds with no request before the model leaves memory (default 300; 0: never).
#                  A worker process holds the model and exits, so card and host memory go back; the next
#                  request starts a new one and waits for the load. Each connection carries one request.
#   --stash-mb N   serve: host memory for conversations set aside, for switching between them
#                  (default 2048; 512 on a Mac, whose GPU shares that memory)
#   --store DIR    serve: conversation starts kept on disk across restarts, each checked by its digest on the way back
#   --store-mb N   serve: the store's bound on disk (default 4096); the files used longest ago go
#   --name NAME    serve: the model's name in the API (default: the file name)
# Environment: CC, OUT (build directory), THREADS, CPU=1 (the CPU even when a card is present).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 2 ] || { awk 'NR > 1 && /^set -eu/ { exit } NR > 1' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
out=${OUT:-${TMPDIR:-/tmp}/datum-build}
mkdir -p "$out"
. "$here/tools/cc.sh"
pick_backend
build_datum || { echo "datum did not build" >&2; exit 1; }
cmd=$1; shift
exec "$bin" "$cmd" --target "$target" "$@"
