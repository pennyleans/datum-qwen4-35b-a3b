#!/bin/sh
# Build the M1 harness in every mode the local compilers offer and compare digests.
# usage: sh run.sh [OUT]   (OUT defaults to a temporary directory, never the repository)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-${TMPDIR:-/tmp}/datum-m1}
mkdir -p "$out"
src="$here/src/df_common.c $here/src/df_ref.c $here/src/sha256.c $here/src/m1.c"
base="-std=c17 -ffp-contract=off -Wall -Wextra"
n=0
: > "$out/digests.txt"
for cc in gcc clang cc; do
    command -v "$cc" >/dev/null 2>&1 || continue
    [ "$cc" = cc ] && { command -v gcc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1; } && continue
    for opt in -O0 -O2 -O3; do
        for isa in base fma avx2 neon; do
            case "$isa" in
                base) fl=""; be="ref"; extra="" ;;
                fma) fl="-mfma"; be="ref"; extra="" ;;
                avx2) fl="-mavx2 -mfma -DDF_AVX2"; be="avx2"; extra="$here/src/df_avx2.c" ;;
                neon) fl="-DDF_NEON"; be="neon"; extra="$here/src/df_neon.c" ;;
            esac
            case "$(uname -m):$isa" in x86_64:neon) continue ;; x86_64:*|*:base) ;; aarch64:neon|arm64:neon) ;; *) continue ;; esac
            bin="$out/m1-$cc$opt-$isa"
            $cc $base $opt $fl -I"$here/src" $src $extra -lm -o "$bin"
            "$bin" "$here/fixtures" $be > "$out/one.txt" || { cat "$out/one.txt"; echo "FAIL: $cc$opt-$isa exited with a failure"; exit 1; }
            [ "$(sed 1d "$out/one.txt" | grep -c '^[a-z0-9_]*  *[0-9a-f]\{64\}$')" -eq 11 ] || { cat "$out/one.txt"; echo "FAIL: $cc$opt-$isa did not print 11 kernel digests"; exit 1; }
            sed 1d "$out/one.txt" | sed "s|^|$cc$opt-$isa |" >> "$out/digests.txt"
            n=$((n + 1))
        done
    done
done
# one distinct digest per kernel across all builds
awk '{k[$2]; d[$2 " " $3]++} END {bad=0; for (x in k) {c=0; for (y in d) {split(y,p," "); if (p[1]==x) c++} if (c!=1) {print "MISMATCH " x; bad=1}} exit bad}' "$out/digests.txt"
awk '!seen[$2]++ {print $2, $3}' "$out/digests.txt"
[ "$n" -gt 0 ] || { echo "FAIL: no build ran"; exit 1; }
echo "PASS: $n builds, one digest per kernel"
