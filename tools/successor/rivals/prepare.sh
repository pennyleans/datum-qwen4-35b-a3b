#!/bin/bash
# Run inside the private staging directory with the verified inputs and narrow-lived download links.
set -euo pipefail
umask 077
ulimit -c 0
trap 'echo "setup finished $?"' EXIT
tar xzf pack.tgz
sha256sum --quiet -c MANIFEST
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
for bin in stock-probe llama-server tier base;do
    ldd "./$bin" > "$bin.ldd"
    if grep 'not found' "$bin.ldd";then exit 4;fi
done
./llama-server --version
python3 -V
download() {
   local k=$1 size=$2
   # Resume a short read at its last byte. Never start a second full transfer.
   for attempt in 1 2;do
      curl -fsS --location --max-redirs 4 --proto '=https' --max-time 2400 -C - -o "$k" -K "${k%.dpf}.cfg" 2>"$k.download" && break
      test -s "$k" && test "$(stat --format=%s "$k")" -lt "$size" || return 1
   done
   test "$(stat --format=%s "$k")" = "$size"
   grep "  $k$" WEIGHTS | sha256sum -c -
}
pids=()
while read -r name size; do
    download "$name" "$size" &
    pids+=("$!")
done < SIZES
status=0
for p in "${pids[@]}";do wait "$p" || status=1;done
test "$status" = 0
ln -s ud.gguf ud-00001-of-00002.gguf
# Check the raw vocabulary bytes once before comparing token IDs.
for k in fit ud;do
    files=(fit.gguf)
    if test "$k" = ud;then files=(ud-00001-of-00002.gguf q8.gguf_file);fi
    ./stock-probe pieces "${files[@]}" 2> "$k.pieces.log" | sha256sum | tee "$k.pieces" | grep -q '^ecc0ae626753c79b42ee83eea7731c48086864dac9e4d2085ce4ab466f817783 '
done
echo ready
