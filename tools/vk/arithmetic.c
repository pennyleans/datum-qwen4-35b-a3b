/* Exercise the same vectors and pins as m1gt. We change only the
 * projection callback, so activation quantization stays on the CPU. */
#include "probe.h"
#include "df.h"
#include <math.h>
#include <fenv.h>

static df_kernels test_kernels;
#define df_ref test_kernels
#define main fixture_main
#include "../../src/m1gt.c"
#undef main
#undef df_ref

static Probe card;
static size_t mismatches;
static int projections[2];
static uint32_t word(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void compare(const char *kind, int i, float ref, uint32_t got) {
    if (word(ref) != got && mismatches++ < 6)
        fprintf(stderr, "%s[%d] CPU=%08x GPU=%08x\n", kind, i, word(ref), got);
}

static void project(int type, const uint8_t *w, int n, int rows, const df_act32 *a, float *y) {
    if ((type != 1001 && type != 1002) || n != 2048 || rows != 64) fail("unexpected fixture");
    size_t bytes = df_row_bytes(type, n) * rows;
    if (bytes + n + (n/32)*4 > CAPACITY) fail("fixture size");
    uint32_t *q = card.input + bytes/4;
    uint32_t *d = q + n/4;
    memcpy(card.input, w, bytes);
    memcpy(q, a->q, n);
    memcpy(d, a->d, n/32*4);
    dispatch(&card, (Params){type,n,bytes,d-card.input}, rows, rows);
    float ref[64];
    df_ref.int_matvec(type, w, n, rows, a, ref);
    for (int i = 0; i < rows; i++) compare(type == 1001 ? "GT1" : "GT2", i, ref[i], card.output[i]);
    memcpy(y, card.output, 4*rows);
    projections[type-1001] += rows;
}

static void scalars(void) {
    static const uint32_t edges[] = {
        0, 0x80000000, 1, 2, 3, 0x80000001, 0x7fffff, 0x807fffff, 0x800000, 0x80800000,
        0x800001, 0x1000000, 0x33800000, 0xb3800000, 0x3f000000, 0x3f7fffff,
        0x3f800000, 0xbf800000, 0x3f800001, 0xbf800001, 0x3f800002, 0x40000000,
        0x7f7fffff, 0xff7fffff, 0x4b800000, 0x00802001, 0x00800003
    };
    enum { E = sizeof edges / sizeof *edges, N = 262144 };
    uint32_t *x = malloc(N*3*4);
    if (!x) fail("test vectors");
    for (int i = 0; i < N; i++) {
        for (int j = 0, t = i; j < 3; j++, t /= E) {
            uint32_t u;
            if (i < E*E*E) u = edges[t % E];
            else {
                do { u = draw(); } while ((u & 0x7f800000u) == 0x7f800000u);
                if (i % 4 == j) u &= 0x807fffffu;
            }
            x[i*3+j] = u;
        }
    }
    memcpy(card.input, x, N*3*4);
    dispatch(&card, (Params){0,N,0,0}, N/32, N*5);
    size_t before = mismatches;
    int different = 0, tiny = 0;
    for (int i = 0; i < N; i++) {
        float a = bits(x[i*3]), b = bits(x[i*3+1]), c = bits(x[i*3+2]);
        float fused = fmaf(a,b,c), product = a*b, separate = product+c;
        const uint32_t *y = card.output + 5*i;
        size_t prev = mismatches;
        compare("add", i, a+b, y[0]);
        compare("mul", i, product, y[1]);
        compare("fma", i, fused, y[2]);
        compare("split", i, separate, y[3]);
        compare("integer fma", i, fused, y[4]);
        if (prev != mismatches && prev < 6)
            fprintf(stderr, "inputs %08x %08x %08x\n", x[3*i], x[3*i+1], x[3*i+2]);
        different += word(fused) != word(separate);
        tiny += fpclassify(fused) == FP_SUBNORMAL;
    }
    if (!tiny || !different) fail("ineffective test inputs");
    printf("triples=%d differing-fused-split=%d subnormal-fma=%d scalar-mismatches=%zu\n",
           N, different, tiny, mismatches-before);
    free(x);
}

/* A tiny operand can force an integer repair even when a different
 * operand is a NaN or infinity. Only the NaN class matters on refusal. */
static void exceptional(void) {
    static const uint32_t values[] = {
        0, 0x80000000, 1, 0x807fffff, 0x3f800000, 0xbf800000,
        0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00123
    };
    enum { E = sizeof values / sizeof *values, N = E*E*E };
    for (int i = 0; i < N; i++) {
        card.input[i*3] = values[i % E];
        card.input[i*3+1] = values[i/E % E];
        card.input[i*3+2] = values[i/(E*E)];
    }
    dispatch(&card, (Params){0,N,0,0}, (N+31)/32, 5*N);
    size_t before = mismatches;
    for (int i = 0; i < N; i++) {
        float a = bits(card.input[3*i]), b = bits(card.input[3*i+1]), c = bits(card.input[3*i+2]);
        float product = a*b;
        float want[] = {a+b, product, fmaf(a,b,c), product+c, fmaf(a,b,c)};
        for (int j = 0; j < 5; j++) {
            uint32_t got = card.output[5*i+j];
            if (isnan(want[j]) && isnan(bits(got))) continue;
            compare("exceptional", 5*i+j, want[j], got);
        }
    }
    printf("exceptional triples=%d mismatches=%zu\n", N, mismatches-before);
}

static void reductions(void) {
    enum { ROWS = 127, MAX_N = 2049 };
    static const int widths[] = {1, 31, 32, 33, 63, 64, 65, 97, 511, 2048, MAX_N};
    float *v = malloc(4*MAX_N*(ROWS+1));
    if (!v) fail("dot vectors");
    int outputs = 0;
    size_t before = mismatches;
    for (size_t k = 0; k < sizeof widths / sizeof *widths; k++) {
        int n = widths[k];
        for (int i = 0; i < (ROWS+1)*n; i++) {
            uint32_t u = draw();
            v[i] = bits((u & 0x807fffffu) | (i % 5 == 0 ? 0u : (95u + draw()%64u) << 23));
        }
        memcpy(card.input, v, 4*(ROWS+1)*n);
        dispatch(&card, (Params){1,n,ROWS*n,0}, ROWS, ROWS);
        for (int i = 0; i < ROWS; i++)
            compare("stripe", outputs++, df_ref.dot(v+i*n, v+ROWS*n, n), card.output[i]);
    }
    printf("stripe-dots=%d mismatches=%zu\n", outputs, mismatches-before);
    free(v);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--mask-fma")))
        fail("usage: arithmetic shader.spv [--mask-fma]");
    volatile float least = bits(1);
    if (fegetround() != FE_TONEAREST || word(least + least) != 2) fail("CPU float controls");
    open_probe(&card, argv[1], argc == 3);
    uint64_t saved = rng;
    scalars();
    exceptional();
    reductions();
    rng = saved;
    test_kernels = df_ref;
    test_kernels.name = "CPU transforms and quantization, Vulkan projections";
    test_kernels.int_matvec = project;
    if (fixture_main(1, argv) || projections[0] != 4096 || projections[1] != 4096) fail("missing projections");
    close_probe(&card);
    printf("GT1=%d GT2=%d total-mismatches=%zu\n", projections[0], projections[1], mismatches);
    return mismatches ? 1 : 0;
}
