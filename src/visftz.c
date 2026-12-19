/* visftz: the arithmetic of src/df_vis.metal on an x86 CPU, step by step in the same order, for a GPU that
 * flushes subnormals. --ftz sets flush-to-zero and denormals-are-zero (MXCSR), the way Apple's GPU computes;
 * --plain drops the guards (every add, multiply and fma straight to the hardware). Measured: --ftz --plain
 * gives the bytes the M4 gave before the guards; --ftz alone gives the CPU's rows (the vis_rows pin), so the
 * guards keep every subnormal the tower makes.
 * usage: visftz [--ftz] [--plain] MMPROJ.gguf IMAGE (DF_VIS_TAP prints each layer's digests) */
#define _POSIX_C_SOURCE 200809L
#include "df_vis.h"
#include "df_img.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <xmmintrin.h>
/* the integer fma of src/df_vis.metal (xf_fma), the same steps */
typedef uint32_t u32;
typedef uint64_t u64;
static inline int clz64(u64 v) { return __builtin_clzll(v); }
/* bits of RNE(N * 2^K), N >= 0 */
static inline u32 xf_round(u64 N, int K) {
    if (!N) return 0u;
    int msb = 63 - clz64(N), E = msb + K;
    if (E >= 128) return 0x7F800000u;
    int sh = E >= -126 ? msb - 23 : -149 - K;
    u64 q;
    if (sh <= 0) q = N << -sh;
    else if (sh >= 64) q = (sh == 64 && N > (1ull << 63)) ? 1u : 0u;
    else {
        q = N >> sh;
        u64 rem = N & ((1ull << sh) - 1), hlf = 1ull << (sh - 1);
        if (rem > hlf || (rem == hlf && (q & 1))) q++;
    }
    if (E >= -126) {
        if (q >> 24) { q >>= 1; E++; }
        if (E >= 128) return 0x7F800000u;
        return ((u32)(E + 127) << 23) | ((u32)q & 0x7FFFFFu);
    }
    return (u32)q;
}
/* unpack a finite value: magnitude M * 2^e */
static inline void xf_unpack(u32 a, u64 *M, int *e) {
    u32 ex = (a >> 23) & 255u, m = a & 0x7FFFFFu;
    *M = ex ? (m | 0x800000u) : m;
    *e = ex ? (int)ex - 150 : -149;
}
/* bits of RNE(a * b + c) for finite a, b, c (callers send infinities and NaNs to the hardware) */
static inline u32 xf_fma(u32 A, u32 B, u32 C) {
    u64 ma, mb, mc; int ea, eb, ec;
    xf_unpack(A, &ma, &ea); xf_unpack(B, &mb, &eb); xf_unpack(C, &mc, &ec);
    const u32 sp = (A ^ B) & 0x80000000u, sc = C & 0x80000000u;
    u64 P = ma * mb; int ep = ea + eb;
    if (!P) return mc ? C : (sp & sc);              /* (+-0) + c */
    if (!mc) return sp | xf_round(P, ep);
    int tp = 63 - clz64(P) + ep, tc = 63 - clz64(mc) + ec;
    int K = (tp > tc ? tp : tc) - 61;
    u64 X, Y;
    int s = ep - K;
    if (s >= 0) X = P << s; else X = -s >= 64 ? 1u : (P >> -s) | ((P & ((1ull << -s) - 1)) != 0);
    s = ec - K;
    if (s >= 0) Y = mc << s; else Y = -s >= 64 ? 1u : (mc >> -s) | ((mc & ((1ull << -s) - 1)) != 0);
    if (sp == sc) return sp | xf_round(X + Y, K);
    if (X == Y) return 0u;
    return X > Y ? sp | xf_round(X - Y, K) : sc | xf_round(Y - X, K);
}
static inline float F(u32 u) { float x; memcpy(&x, &u, 4); return x; }
static inline u32 Bt(float x) { u32 u; memcpy(&u, &x, 4); return u; }
static int plain;
static inline int tidy(float v) { if (plain) return 1; u32 a = Bt(v) & 0x7FFFFFFFu; return a == 0 || a >= (24u << 23); }
static inline int big(float v) { if (plain) return 1; u32 a = Bt(v) & 0x7FFFFFFFu; return a == 0 || a >= (87u << 23); }
static inline float addx(float a, float b) { return tidy(a) && tidy(b) ? a + b : F(xf_fma(Bt(a), 0x3F800000u, Bt(b))); }
static inline float mulx(float a, float b) { return big(a) && big(b) ? a * b : F(xf_fma(Bt(a), Bt(b), 0x80000000u)); }
static inline int nosub(u32 b) { return (b & 0x7F800000u) != 0u || (b & 0x7FFFFFFFu) == 0u; }
static inline float xf_fmav(float a, float b, float c) {
    if (plain) return fmaf(a, b, c);
    const float r = fmaf(a, b, c);
    const u32 A = Bt(a), B = Bt(b), C = Bt(c), R = Bt(r);
    if (nosub(A) && nosub(B) && nosub(C) && ((R & 0x7F800000u) >= 0x01000000u || ((R & 0x7FFFFFFFu) == 0u && ((A & 0x7FFFFFFFu) == 0u || (B & 0x7FFFFFFFu) == 0u))))
        return r;
    return F(xf_fma(A, B, C));
}
static inline float xf_fma3(float a, float b, float c) { return big(a) && big(b) && tidy(c) ? fmaf(a, b, c) : F(xf_fma(Bt(a), Bt(b), Bt(c))); }
static float rne(float v) { float t = v + 12582912.0f; return t - 12582912.0f; }
static u32 ldexp_rne_bits(float p, int k) {
    u32 u = Bt(p); int e = (int)((u >> 23) & 255) + k;
    if (e >= 255) return 0x7F800000u;
    if (e > 0) return (u & 0x807FFFFFu) | ((u32)e << 23);
    int sh = 1 - e; if (sh > 25) return 0u;
    u32 m = (u & 0x7FFFFFu) | 0x800000u, q = sh < 32 ? (m >> sh) : 0u, rem = m - (q << sh), hw = 1u << (sh - 1);
    if (rem > hw || (rem == hw && (q & 1u))) q++;
    return q;
}
static u32 exp1_bits(float x) {
    if (!(x > -104.0f)) return x != x ? Bt(x) : 0u;
    if (x >= 89.0f) return 0x7F800000u;
    float kf = rne(x * 0x1.715476p+0f);
    float r = fmaf(kf, -0x1.63p-1f, x);
    r = fmaf(kf, 0x1.bd0106p-13f, r);
    float p = 0x1.a0d2cep-13f;
    p = fmaf(p, r, 0x1.6e879cp-10f); p = fmaf(p, r, 0x1.111210p-7f); p = fmaf(p, r, 0x1.555382p-5f);
    p = fmaf(p, r, 0x1.555554p-3f); p = fmaf(p, r, 0x1p-1f); p = fmaf(p, r * r, r); p = p + 1.0f;
    return ldexp_rne_bits(p, (int)kf);
}
static u32 div_exp_bits_rne(u32 eb, float sum) {
    if (eb == 0u) return 0u;
    u32 sb = Bt(sum), eu = (eb >> 23) & 255u, su = (sb >> 23) & 255u;
    if (eu == 255u || su == 0u || su == 255u || (sb & 0x80000000u)) return Bt(F(eb) / sum);
    u32 me = eu ? ((eb & 0x7FFFFFu) | 0x800000u) : (eb & 0x7FFFFFu), ms = (sb & 0x7FFFFFu) | 0x800000u;
    int ee = eu ? (int)eu - 150 : -149, es = (int)su - 150;
    if (ee - es < -126 || (ee - es == -126 && me < ms)) {
        int shift = ee - es + 149;
        if (shift < -1) return 0u;
        u64 num = shift >= 0 ? ((u64)me << (u32)shift) : (u64)me, den = shift >= 0 ? (u64)ms : ((u64)ms << 1);
        u64 q = num / den, rem = num % den;
        if (2 * rem > den || (2 * rem == den && (q & 1ull))) q++;
        return (u32)q;
    }
    if (eu == 0u) { float e_norm = (float)me * 0x1p-125f; return Bt((e_norm / sum) * 0x1p-24f); }
    return Bt(F(eb) / sum);
}
static float exp1_norm(float x) { u32 b = exp1_bits(x); return (b & 0x7F800000u) ? F(b) : 0.0f; }
static float treex(float *q) { for (int h = 16; h >= 1; h >>= 1) for (int j = 0; j < h; j++) q[j] = addx(q[j], q[j + h]); return q[0]; }
static float wt(const df_vis_w *w, size_t i) { return w->type == DF_BF16 ? F((u32)((const uint16_t *)w->p)[i] << 16) : ((const float *)w->p)[i]; }

/* Y[t * ldy + r] = dot(row r of W, X[t]) (+ b[r] | * scale) */
static void mm(const df_vis_w *W, int ldw, int rows, const float *X, int ldx, int nv, int n, float *Y, int ldy, const float *b, float scale, int op) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (long o = 0; o < (long)rows * nv; o++) {
        const int r = (int)(o % rows), t = (int)(o / rows);
        float p[32] = {0};
        for (int k = 0; k < n; k++) {     /* the shader's two paths: tidy partials and big operands, else the checked fma */
            const float w = wt(W, (size_t)r * ldw + k), x = X[(size_t)t * ldx + k];
            p[k & 31] = big(w) && big(x) && tidy(p[k & 31]) ? fmaf(w, x, p[k & 31]) : xf_fmav(w, x, p[k & 31]);
        }
        float y = treex(p);
        if (op == 1) y = addx(y, b[r]); else if (op == 2) y = mulx(y, scale);
        Y[(size_t)t * ldy + r] = y;
    }
}
static void ln(const float *X, const float *w, const float *b, float *Y, int n, int nv, float eps) {
    #pragma omp parallel for
    for (int v = 0; v < nv; v++) {
        const float *x = X + (size_t)v * n; float *y = Y + (size_t)v * n, p[32] = {0};
        for (int k = 0; k < n; k++) p[k & 31] = addx(p[k & 31], x[k]);
        const float mean = treex(p) / (float)n;
        memset(p, 0, sizeof p);
        for (int k = 0; k < n; k++) { float d = addx(x[k], -mean); y[k] = d; p[k & 31] = xf_fma3(d, d, p[k & 31]); }
        const float r = 1.0f / sqrtf(addx(treex(p) / (float)n, eps));
        for (int k = 0; k < n; k++) y[k] = addx(mulx(mulx(y[k], r), w[k]), b[k]);
    }
}
static void softmax(float *x, int n) {
    float m = x[0];
    for (int k = 0; k < n; k++) m = x[k] > m ? x[k] : m;
    float p[32] = {0};
    for (int k = 0; k < n; k++) { u32 e = exp1_bits(addx(x[k], -m)); memcpy(&x[k], &e, 4); p[k & 31] = addx(p[k & 31], F(e)); }
    const float t = treex(p);
    for (int k = 0; k < n; k++) { u32 e = Bt(x[k]); x[k] = F(div_exp_bits_rne(e, t)); }
}
static float gelu(float x) {
    const float u = (0x1.988454p+0f * x) * (1.0f + (0x1.6e4e26p-5f * x) * x);
    return mulx(x, F(div_exp_bits_rne(0x3F800000u, 1.0f + exp1_norm(-u))));
}

static int encode(const df_vis *v, const uint8_t *rgb, int W, int H, float *out) {
    const int E = v->n_embd, Fd = v->n_ff, NH = v->n_head, D = v->d_head, PS = v->patch, P = 3 * PS * PS;
    const int pw = W / PS, ph = H / PS, n = pw * ph, pmax = pw > ph ? pw : ph, nt = n / 4, E4 = 4 * E;
    const size_t ne = (size_t)n * E, big_ = (size_t)n * (Fd > 3 * E ? Fd : 3 * E);
    int *py = malloc(n * 4), *px = malloc(n * 4);
    float *cs = malloc((size_t)pmax * 36 * 4), *grid = malloc(ne * 4), *pos = malloc(ne * 4), *pv = malloc((size_t)n * P * 4);
    float *x = malloc(ne * 4), *t = malloc(ne * 4), *a = malloc(ne * 4), *vt = malloc(ne * 4), *u = malloc(big_ * 4), *S = malloc((size_t)n * n * 4);
    df_vis_layout(pw, ph, py, px, cs);
    df_vis_positions(v, pw, ph, grid);
    for (int i = 0; i < n; i++) memcpy(pos + (size_t)i * E, grid + (size_t)(py[i] * pw + px[i]) * E, (size_t)E * 4);
    df_vis_patches(v, rgb, W, py, px, n, pv);
    const df_vis_w k0 = {DF_F32, v->pk0}, k1 = {DF_F32, v->pk1};
    mm(&k0, P, E, pv, P, n, P, t, E, NULL, 1.0f, 0);
    mm(&k1, P, E, pv, P, n, P, a, E, NULL, 1.0f, 0);
    for (size_t g = 0; g < ne; g++) x[g] = addx(addx(addx(t[g], a[g]), v->pb[g % E]), pos[g]);
    df_vis_tap("emu", -1, "embed", x, ne);
    const float scale = 1.0f / sqrtf((float)D);
    for (int l = 0; l < v->n_layer; l++) {
        const struct df_vis_blk *B = &v->blk[l];
        ln(x, B->ln1w, B->ln1b, t, E, n, v->eps);
        mm(&B->qkv, E, 3 * E, t, E, n, E, u, 3 * E, B->qkv_b, 1.0f, 1);
        for (int g = 0; g < n * NH; g++) {
            const int i = g / NH, h = g % NH;
            float *r = u + (size_t)i * 3 * E;
            const float *cy = cs + py[i] * 36, *cx = cs + px[i] * 36;
            for (int part = 0; part < 2; part++) {
                float *q = r + part * E + h * D;
                for (int k = 0; k < 36; k++) {
                    const float *tt = k < 18 ? cy + 2 * k : cx + 2 * (k - 18);
                    float x0 = q[k], x1 = q[k + 36];
                    q[k] = addx(mulx(x0, tt[0]), -mulx(x1, tt[1]));
                    q[k + 36] = addx(mulx(x0, tt[1]), mulx(x1, tt[0]));
                }
            }
            for (int d = 0; d < D; d++) vt[((size_t)h * D + d) * n + i] = r[2 * E + h * D + d];
        }
        df_vis_tap("emu", l, "qkv", u, 3 * ne);
        for (int h = 0; h < NH; h++) {
            const df_vis_w kw = {DF_F32, u + E + h * D}, vw = {DF_F32, vt + (size_t)h * D * n};
            mm(&kw, 3 * E, n, u + h * D, 3 * E, n, D, S, n, NULL, scale, 2);
            #pragma omp parallel for
            for (int i = 0; i < n; i++) softmax(S + (size_t)i * n, n);
            mm(&vw, n, D, S, n, n, n, a + h * D, E, NULL, 1.0f, 0);
        }
        df_vis_tap("emu", l, "attn", a, ne);
        mm(&B->o, E, E, a, E, n, E, t, E, B->o_b, 1.0f, 1);
        for (size_t g = 0; g < ne; g++) x[g] = addx(x[g], t[g]);
        ln(x, B->ln2w, B->ln2b, t, E, n, v->eps);
        mm(&B->up, E, Fd, t, E, n, E, u, Fd, B->up_b, 1.0f, 1);
        for (size_t g = 0; g < (size_t)n * Fd; g++) u[g] = gelu(u[g]);
        df_vis_tap("emu", l, "gelu", u, (size_t)n * Fd);
        mm(&B->down, Fd, E, u, Fd, n, Fd, t, E, B->down_b, 1.0f, 1);
        for (size_t g = 0; g < ne; g++) x[g] = addx(x[g], t[g]);
        df_vis_tap("emu", l, "res2", x, ne);
    }
    ln(x, v->post_w, v->post_b, t, E, n, v->eps);
    mm(&v->mm0, E4, E4, t, E4, nt, E4, u, E4, v->mm0_b, 1.0f, 1);
    for (size_t g = 0; g < (size_t)nt * E4; g++) u[g] = gelu(u[g]);
    mm(&v->mm2, E4, v->n_out, u, E4, nt, E4, out, v->n_out, v->mm2_b, 1.0f, 1);
    return 0;
}
static uint8_t *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n);
    if (b && fread(b, 1, *n, f) != *n) { free(b); b = NULL; }
    fclose(f);
    return b;
}
int main(int argc, char **argv) {
    int ftz = 0, np = 0; const char *pos[2] = {0, 0};
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ftz")) ftz = 1;
        else if (!strcmp(argv[i], "--plain")) plain = 1;
        else if (np < 2) pos[np++] = argv[i];
    }
    if (np != 2) { fprintf(stderr, "usage: visftz [--ftz] [--plain] MMPROJ.gguf IMAGE\n"); return 2; }
    if (ftz) _mm_setcsr(_mm_getcsr() | 0x8040);
    char err[256]; df_vis v; size_t fn; int w, h, W, H; uint8_t *rgb;
    if (df_vis_open(&v, pos[0], err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    uint8_t *file = slurp(pos[1], &fn);
    if (!file || df_img_decode(file, fn, &rgb, &w, &h, err, sizeof err)) { fprintf(stderr, "visftz: cannot read %s\n", pos[1]); return 1; }
    df_vis_size(w, h, 8, 1024, &W, &H);
    uint8_t *img = malloc((size_t)W * H * 3); df_vis_resize(rgb, w, h, img, W, H);
    int n = (W / 32) * (H / 32);
    float *out = malloc((size_t)n * v.n_out * 4);
    encode(&v, img, W, H, out);
    uint8_t sh[32]; char hx[65]; df_sha256(out, (size_t)n * v.n_out * 4, sh); df_hex(sh, 32, hx);
    printf("rows %d of %d, %s digest %s\n", n, v.n_out, plain ? "plain" : "guarded", hx);
    return 0;
}
