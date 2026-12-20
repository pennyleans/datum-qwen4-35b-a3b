#!/usr/bin/env bash
# Create a new local copy. The optional argument is the backbone GGUF for bounded sampling.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$HOME/datum-gt
source_dir=$root/gt-bridge/stock
pin=18e1bd7e513971330432b4d0f5b217cf5237dbc1
test "$(git -C "$source_dir" rev-parse HEAD)" = "$pin"
echo "281a885d7eed0734aeef5cde96bfd9518c9a8f7519ccec784e10266f8d83cdb3  $here/../datum-gt-all.patch" | sha256sum -c -
mkdir -p "$root"/gt-bridge/native-cuda
out=$(mktemp -d "$root"/gt-bridge/native-cuda/replay-XXXXXXXX)
echo "Isolated build $out"
git -C "$source_dir" archive "$pin" | tar -x -C "$out"
cd "$out"
git apply "$here"/../datum-gt-all.patch
git apply --whitespace=error "$here"/datum-gt-cuda.patch
bash "$here"/prepare.sh
bash "$here"/verify.sh "$root"/gt-successor "$@"
