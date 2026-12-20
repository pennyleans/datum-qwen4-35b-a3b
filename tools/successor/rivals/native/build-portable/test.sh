#!/usr/bin/env bash
# Run from the private llama.cpp root after the fixture and portable builds.
set -euo pipefail
ulimit -c 0
b=build-portable
stage=$b/stage
mkdir -p "$b/check"
(cd "$stage" && sha256sum --check SHA256SUMS)
for file in build-gt/tiny-{main,ple}.gguf; do
    test "$(stat -c %s "$file")" -lt 33554432
done
if grep -Eq -- '-mavx512|-march=native|-mavxvnni|-mamx' "$b/compile_commands.json"; then
    echo 'non-portable compiler flags detected' >&2
    exit 1
fi
grep -q -- '-mavx2' "$b/compile_commands.json"
export GT_CASE=tiny OMP_TARGET_OFFLOAD=DISABLED OMP_NUM_THREADS=3 GT_THREADS=3
for bin in gt-native gt-datum; do
    readelf -l -d "$stage/$bin" >"$b/check/$bin.elf"
    if grep -Eq 'NEEDED|INTERP' "$b/check/$bin.elf"; then
        echo 'unexpected shared library dependency' >&2
        exit 1
    fi
    if command -v strace >/dev/null; then
        args=(3)
        if [ "$bin" = gt-datum ]; then args+=(0 256 32 248046 248044 0); fi
        strace -f -qq -e trace=openat -o "$b/check/$bin.open" "$stage/$bin" "${args[@]}" \
            build-gt/tiny-{main,ple}.gguf <"$stage/tiny.ids" >"$b/check/$bin.traced.json" 2>"$b/check/$bin.stderr"
        if grep -Eq '\.so([.0-9]*")' "$b/check/$bin.open"; then
            echo 'unexpected shared library access' >&2
            exit 1
        fi
    fi
done
for repeat in 1 2; do
    for exe in run run-datum; do
        "$stage/$exe" build-gt/tiny-{main,ple}.gguf >"$b/check/$exe-$repeat.json" 2>"$b/check/$exe-$repeat.trace"
    done
done
python3 - <<'PY'
from pathlib import Path
import hashlib, json, re, struct

folder = Path('build-portable/check')
tokens = list(map(int, Path("build-portable/stage/tiny.ids").read_text().split()))
assert tokens[:2] == [8, -2]
expected = hashlib.sha256(struct.pack('<8i', *tokens[2:])).hexdigest()
receipts = {}
for exe in ['run', 'run-datum']:
    for repeat in [1, 2]:
        row = json.loads((folder / f'{exe}-{repeat}.json').read_text())
        trace = (folder / f'{exe}-{repeat}.trace').read_text()
        decode = re.search(r'^decode 0 1 ([a-f0-9]{64})$', trace, re.MULTILINE)[1]
        assert row['prompt'] == expected and row['n'] == 8 and row['budget'] == -2
        assert re.fullmatch('[a-f0-9]{64}', row['last']) and len(row['ids']) == 2
        if exe == 'run':
            assert row['decode_sha256'] == [decode] and row['load_s'] > 0
        receipt = {'ids': row['ids'], 'last': row['last'], 'decode': decode}
        assert receipts.setdefault(exe, receipt) == receipt
print(json.dumps({'prompt': expected, 'repeat_matches': True, 'results': receipts,
                  'same_across_runtimes': {k: v == receipts['run-datum'][k] for k, v in receipts['run'].items()}}, indent=2))
PY
