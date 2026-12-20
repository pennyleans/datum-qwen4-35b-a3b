#!/bin/bash
# Stage only the probes, shared libraries and public prompt tokens.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
app=$(realpath "$1")
joint=$(realpath "$2")
x=$(realpath "$3")
pack="$x/ordinary"
mkdir "$pack"
(cd "$x/frozen" && sha256sum -c "$here/inputs.sha" --quiet)
cp "$x"/{SIZES,WEIGHTS} "$x"/frozen/*.ids "$here/physical.py" "$pack/"
cp "$here/spec-initial.py" "$pack/speculative.py"
cp "$here/speculative.py" "$x/draft2.py"
cp "$here"/{retry.sh,natural.py,natural.sh} "$x/"
cp -r "$joint"/{base,tier,ptx,ptx8} "$pack/"
cp -L "$app"/{stock-probe,llama-server,lib*.so.1,libllama-server-impl.so} "$pack/"
cp -L /usr/lib/x86_64-linux-gnu/libgomp.so.1 "$pack/"
cp "$here/prepare.sh" "$x/init"
cd "$pack"
sha256sum --quiet -c <(awk '$2=="base"||$2=="tier"||$2~/^ptx/ {print}' "$here/../receipts/live/joint.manifest")
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES=''
for f in ./stock-probe ./llama-server;do
    if ldd "$f"|grep 'not found';then exit 2;fi
done
./llama-server --version
./stock-probe pieces "$x/surgical-preview.gguf" 2>../partial.log | sha256sum | grep '^ecc0ae626753c79b42ee83eea7731c48086864dac9e4d2085ce4ab466f817783 '
sha256sum *.ids physical.py speculative.py WEIGHTS SIZES tier base ptx*/*.ptx lib*.so.1 libllama-server-impl.so stock-probe llama-server > MANIFEST
cmp MANIFEST "$here/ordinary.sha"
tar czf ../pack.tgz -- *
ls -lh ../pack.tgz
