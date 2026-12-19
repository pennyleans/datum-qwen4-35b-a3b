# Sourced by check.sh, ask.sh and speed.sh after they set here and out.
cc=${CC:-}
[ -n "$cc" ] || for c in gcc clang cc; do
    if command -v "$c" >/dev/null 2>&1; then cc=$c; break; fi
done
[ -n "$cc" ] || { echo "FAIL: no C compiler (set CC)" >&2; exit 1; }

# The CUDA driver: libcuda.so.1 on Linux and WSL, nvcuda.dll on Windows (Git Bash and MinGW gcc), where the
# loader takes LoadLibrary instead of dlopen, so dl (the link flag for dlopen) is empty there.
cuda_lib=""
for l in /usr/lib/wsl/lib/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /c/Windows/System32/nvcuda.dll; do
    [ -e "$l" ] && cuda_lib=$l
done
case $(uname -s) in MINGW*|MSYS*|CYGWIN*) dl="" ;; *) dl=-ldl ;; esac

build_tok() {
    $cc -std=c17 -O2 -Wall -Wextra -I"$here/src" "$here/src/df_tok.c" "$here/src/df_gguf.c" "$here/src/tok.c" -o "$out/tok"
}

# Build only the forward pass and the requested backend.
build_ask() {
    $cc $base $omp -DDF_INFERENCE "$here/src/ask.c" "$here/src/df_model.c" "$here/src/df_mod.c" "$here/src/df_gguf.c" \
        "$here/src/df_math.c" "$here/src/df_trig.c" "$here/src/df_common.c" "$here/src/sha256.c" "$@" -lm -o "$out/generate"
}

# This machine's backend: be and fl (the CPU kernels), omp, threads, and card_be (cuda, metal or empty).
# CPU=1 leaves the card out.
pick_backend() {
    be=ref; fl="-DDF_SCALAR"; extra="$here/src/df_ref.c"
    case "$(uname -m)" in
        x86_64|amd64)
            if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo 2>/dev/null ||
               sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -qw AVX2; then
                be=avx2; fl="-mavx2 -mfma -DDF_AVX2"; extra="$here/src/df_avx2.c"
            fi ;;
        aarch64|arm64) be=neon; fl="-DDF_NEON"; extra="$here/src/df_neon.c" ;;
    esac
    omp=""; echo 'int main(void){return 0;}' > "$out/omp.c"
    $cc -fopenmp "$out/omp.c" -o "$out/omp" 2>/dev/null && omp="-fopenmp"
    threads=${THREADS:-$( (getconf _NPROCESSORS_ONLN || sysctl -n hw.ncpu || echo 1) 2>/dev/null | head -1)}
    [ -n "$omp" ] || threads=1
    card_be=""
    [ "${CPU:-0}" = 1 ] && return 0
    [ -n "$cuda_lib" ] && card_be=cuda
    if [ -z "$card_be" ] && [ "$(uname -s)" = Darwin ]; then
        printf '#import <Metal/Metal.h>\nint main(void){return MTLCreateSystemDefaultDevice()==nil;}\n' > "$out/mtl.m"
        if $cc -fobjc-arc "$out/mtl.m" -framework Foundation -framework Metal -o "$out/mtl" 2>/dev/null && "$out/mtl" 2>/dev/null; then
            card_be=metal
        fi
    fi
    return 0
}

# datum (chat and serve) for the backend pick_backend chose, into $out/datum-$tag; target is what it takes first.
build_datum() {
    s=$here/src
    common="$s/datum.c $s/datum_chat.c $s/datum_serve.c $s/df_grammar.c $s/df_run.c $s/df_gen.c $s/df_chat.c $s/df_json.c $s/df_tok.c
        $s/df_model.c $s/df_mod.c $s/df_gguf.c $s/df_math.c $s/df_trig.c $s/df_common.c $s/sha256.c
        $s/df_pics.c $s/df_vis.c $s/df_img.c $s/df_ref.c"
    base="-std=c17 -ffp-contract=off -O2 -I$s"
    vis_k=""; [ "$extra" != "$s/df_ref.c" ] && vis_k=$extra    # the tower's CPU kernels (df_ref.c is in common)
    case $card_be in
        cuda) tag=cuda; target=$here/ptx/df_fwd.ptx
              set -- -DDF_CUDA "$s/df_card.c" "$s/df_vis_card.c" $fl $vis_k $dl ;;
        metal) tag=metal; target=$here/src/df_metal.metal
               set -- -DDF_METAL "$s/df_metal.m" $fl $vis_k -fobjc-arc -framework Foundation -framework Metal ;;
        *) tag=$be; target=$threads
           set -- $fl $vis_k ;;
    esac
    bin=$out/datum-$tag
    if [ ! -x "$bin" ] || [ -n "$(find "$s" "$here/tools/cc.sh" -newer "$bin" -name '*.[chm]*' 2>/dev/null | head -1)" ]; then
        # shellcheck disable=SC2086
        $cc $base $omp -DDF_INFERENCE $common "$@" -lm -pthread -o "$bin"
    fi
}
