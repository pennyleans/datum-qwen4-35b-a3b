/* The vision tower on the CPU (VISION.md). Every product is the L-4 dot of the kernel table; the order of
 * the patches and the threads change no value. */
#include "df_vis.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__) && !defined(_OPENMP)
#include <dispatch/dispatch.h>
#endif

/* VIS_FOR(i, n, threads, body): body for i < n, on all cores when threads > 1: libdispatch on Apple
 * builds without OpenMP (Apple clang), else OpenMP. Iterations write disjoint outputs, so the bytes do
 * not depend on the schedule. A failure sets *badp. */
#if defined(__APPLE__) && !defined(_OPENMP)
#define VIS_FOR(i, n, threads, ...) do { \
    if ((threads) > 1) dispatch_apply((size_t)(n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i##_) { const long i = (long)i##_; __VA_ARGS__ }); \
    else for (long i = 0; i < (long)(n); i++) { __VA_ARGS__ } } while (0)
#elif defined(_OPENMP)
#define VIS_FOR(i, n, threads, ...) do { \
    _Pragma("omp parallel for schedule(dynamic, 1) num_threads(threads) if (threads > 1)") \
    for (long i = 0; i < (long)(n); i++) { __VA_ARGS__ } } while (0)
#else
#define VIS_FOR(i, n, threads, ...) do { (void)(threads); for (long i = 0; i < (long)(n); i++) { __VA_ARGS__ } } while (0)
#endif

/* ---- L-6 drafts ---- */

/* 0.5 x (1 + tanh(v)) = x sigmoid(2v), v = sqrt(2/pi) x (1 + 0.044715 x^2); u below is 2v. The constants
 * are stock's binary32 values; 2 sqrt(2/pi) is its exact double. */
float df_gelu1(float x) {
    float u = (0x1.988454p+0f * x) * (1.0f + (0x1.6e4e26p-5f * x) * x);
    return x * df_sigmoid1(u);
}

void df_layernorm(const df_kernels *K, const float *x, const float *w, const float *b, int n, float eps, float *y) {
    float mean = K->sum(x, n) / (float)n;
    for (int i = 0; i < n; i++) y[i] = x[i] - mean;
    float r = 1.0f / sqrtf(K->sumsq(y, n) / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = ((y[i] * r) * w[i]) + b[i];
}

/* ---- the file ---- */

static int bad(char *err, int cap, const char *m, const char *a) { snprintf(err, (size_t)cap, m, a); return 1; }

static const float *vec(const df_gguf *g, const char *name, int64_t n, char *err, int cap, int *fail) {
    const df_tensor *t = df_gguf_tensor(g, name);
    if (*fail) return NULL;
    if (!t || t->type != DF_F32 || t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] != n) { *fail = bad(err, cap, "vision tower: %s missing or not F32 of the expected size", name); return NULL; }
    return (const float *)t->data;
}

static df_vis_w mat(const df_gguf *g, const char *name, int64_t n_in, int64_t n_out, char *err, int cap, int *fail) {
    df_vis_w w = {0, NULL};
    const df_tensor *t = df_gguf_tensor(g, name);
    if (*fail) return w;
    if (!t || t->ne[0] != n_in || t->ne[1] != n_out || t->ne[2] != 1 || (t->type != DF_BF16 && t->type != DF_F16 && t->type != DF_F32)) {
        *fail = bad(err, cap, "vision tower: %s missing, not BF16, F16 or F32, or of another shape", name); return w;
    }
    w.type = t->type; w.p = t->data;
    return w;
}

static int key_u(const df_gguf *g, const char *k, uint64_t *v) { return df_gguf_u64(g, k, v); }

int df_vis_open(df_vis *v, const char *path, char *err, int cap) {
    memset(v, 0, sizeof *v);
    v->g = df_gguf_open(NULL, path, err, cap);
    if (!v->g) return 1;
    const df_gguf *g = v->g;
    const char *s; size_t n;
    if (df_gguf_str(g, "clip.projector_type", &s, &n) || n != 14 || memcmp(s, "qwen3vl_merger", 14)) {
        df_vis_close(v); return bad(err, cap, "%s: not a qwen3vl_merger vision tower", path);
    }
    uint64_t e, h, f, L, p, m, o;
    if (key_u(g, "clip.vision.embedding_length", &e) || key_u(g, "clip.vision.attention.head_count", &h) ||
        key_u(g, "clip.vision.feed_forward_length", &f) || key_u(g, "clip.vision.block_count", &L) ||
        key_u(g, "clip.vision.patch_size", &p) || key_u(g, "clip.vision.spatial_merge_size", &m) ||
        key_u(g, "clip.vision.projection_dim", &o) || df_gguf_f32(g, "clip.vision.attention.layer_norm_epsilon", &v->eps)) {
        df_vis_close(v); return bad(err, cap, "%s: vision keys missing", path);
    }
    /* the law holds for this tower only: these are its numbers */
    if (e != 1152 || h != 16 || f != 4304 || L != 27 || p != 16 || m != 2 || o != 2048) {
        df_vis_close(v); return bad(err, cap, "%s: vision shape outside the law", path);
    }
    v->n_embd = 1152; v->n_head = 16; v->d_head = 72; v->n_ff = 4304; v->n_layer = 27; v->patch = 16; v->merge = 2; v->n_out = 2048;
    int et; uint64_t cnt; const uint8_t *ap;
    for (int k = 0; k < 2; k++) {
        if (df_gguf_arr(g, k ? "clip.vision.image_std" : "clip.vision.image_mean", &et, &cnt, &ap) || et != 6 || cnt != 3) {
            df_vis_close(v); return bad(err, cap, "%s: image mean or std missing", path);
        }
        memcpy(k ? v->std : v->mean, ap, 12);
    }
    if (df_gguf_tensor(g, "v.pre_ln.weight")) { df_vis_close(v); return bad(err, cap, "%s: a pre-norm is outside the law", path); }
    const df_tensor *pe = df_gguf_tensor(g, "v.position_embd.weight");
    if (!pe || pe->type != DF_F32 || pe->ne[0] != 1152) { df_vis_close(v); return bad(err, cap, "%s: positions missing", path); }
    v->grid = (int)lround(sqrt((double)pe->ne[1]));
    if ((int64_t)v->grid * v->grid != pe->ne[1]) { df_vis_close(v); return bad(err, cap, "%s: positions not a square", path); }
    v->pos = (const float *)pe->data;
    int fail = 0, E = v->n_embd, F = v->n_ff, P = 3 * v->patch * v->patch;
    v->pk0 = vec(g, "v.patch_embd.weight", (int64_t)P * E, err, cap, &fail);
    v->pk1 = vec(g, "v.patch_embd.weight.1", (int64_t)P * E, err, cap, &fail);
    v->pb = vec(g, "v.patch_embd.bias", E, err, cap, &fail);
    char nm[64];
    for (int l = 0; l < v->n_layer && !fail; l++) {
#define V(f, x, k) (snprintf(nm, sizeof nm, "v.blk.%d." x, l), v->blk[l].f = vec(g, nm, k, err, cap, &fail))
#define M(f, x, i, o) (snprintf(nm, sizeof nm, "v.blk.%d." x, l), v->blk[l].f = mat(g, nm, i, o, err, cap, &fail))
        V(ln1w, "ln1.weight", E); V(ln1b, "ln1.bias", E); V(ln2w, "ln2.weight", E); V(ln2b, "ln2.bias", E);
        V(qkv_b, "attn_qkv.bias", 3 * E); V(o_b, "attn_out.bias", E); V(up_b, "ffn_up.bias", F); V(down_b, "ffn_down.bias", E);
        M(qkv, "attn_qkv.weight", E, 3 * E); M(o, "attn_out.weight", E, E); M(up, "ffn_up.weight", E, F); M(down, "ffn_down.weight", F, E);
#undef V
#undef M
    }
    v->post_w = vec(g, "v.post_ln.weight", E, err, cap, &fail);
    v->post_b = vec(g, "v.post_ln.bias", E, err, cap, &fail);
    v->mm0 = mat(g, "mm.0.weight", 4 * E, 4 * E, err, cap, &fail);
    v->mm0_b = vec(g, "mm.0.bias", 4 * E, err, cap, &fail);
    v->mm2 = mat(g, "mm.2.weight", 4 * E, v->n_out, err, cap, &fail);
    v->mm2_b = vec(g, "mm.2.bias", v->n_out, err, cap, &fail);
    if (fail) { df_vis_close(v); return 1; }
    return 0;
}

void df_vis_close(df_vis *v) { if (v->g) df_gguf_close(v->g); v->g = NULL; }

/* ---- preprocessing ---- */

void df_vis_size(int w, int h, int min_tok, int max_tok, int *W, int *H) {
    const int f = 32;
    const int min_px = min_tok * f * f, max_px = max_tok * f * f;
    int wb = (int)nearbyintf((float)w / (float)f) * f, hb = (int)nearbyintf((float)h / (float)f) * f;
    if (wb < f) wb = f;
    if (hb < f) hb = f;
    if (max_px > 0 && (int64_t)hb * wb > max_px) {
        float beta = sqrtf((float)h * (float)w / (float)max_px);
        hb = (int)floorf((float)h / beta / (float)f) * f; if (hb < f) hb = f;
        wb = (int)floorf((float)w / beta / (float)f) * f; if (wb < f) wb = f;
    } else if (min_px > 0 && (int64_t)hb * wb < min_px) {
        float beta = sqrtf((float)min_px / ((float)h * (float)w));
        hb = (int)ceilf((float)h * beta / (float)f) * f;
        wb = (int)ceilf((float)w * beta / (float)f) * f;
    }
    *W = wb; *H = hb;
}

#define VIS_PREC 22

static double cubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

/* Filter taps for one axis: bounds[2 o] first input, bounds[2 o + 1] count; weights in 2^-22. */
static int taps(int in, int out, int **bounds, int32_t **wts) {
    double scale = (double)in / out, fs = scale < 1.0 ? 1.0 : scale, support = 2.0 * fs;
    int ks = (int)ceil(support) * 2 + 1;
    double *pw = malloc((size_t)out * ks * sizeof *pw);
    *bounds = malloc((size_t)out * 2 * sizeof **bounds);
    *wts = malloc((size_t)out * ks * sizeof **wts);
    if (!pw || !*bounds || !*wts) { free(pw); return 0; }
    for (int o = 0; o < out; o++) {
        double center = (o + 0.5) * scale, ww = 0.0, ss = 1.0 / fs;
        int lo = (int)(center - support + 0.5), hi = (int)(center + support + 0.5), x;
        if (lo < 0) lo = 0;
        if (hi > in) hi = in;
        hi -= lo;
        for (x = 0; x < hi; x++) { double w = cubic((x + lo - center + 0.5) * ss); pw[(size_t)o * ks + x] = w; ww += w; }
        for (x = 0; x < hi; x++) if (ww != 0.0) pw[(size_t)o * ks + x] /= ww;
        for (; x < ks; x++) pw[(size_t)o * ks + x] = 0;
        (*bounds)[2 * o] = lo; (*bounds)[2 * o + 1] = hi;
    }
    for (size_t i = 0; i < (size_t)out * ks; i++)
        (*wts)[i] = (int32_t)(pw[i] * (double)(1 << VIS_PREC) + (pw[i] < 0 ? -0.5 : 0.5));
    free(pw);
    return ks;
}

static uint8_t clip8(int32_t s) { return s < 0 ? 0 : (s >> VIS_PREC) > 255 ? 255 : (uint8_t)(s >> VIS_PREC); }

void df_vis_resize(const uint8_t *src, int w, int h, uint8_t *dst, int W, int H) {
    const uint8_t *cur = src;
    uint8_t *tmp = NULL;
    if (W != w) {
        int *b; int32_t *k; int ks = taps(w, W, &b, &k);
        uint8_t *o = (H != h) ? (tmp = malloc((size_t)W * h * 3)) : dst;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < W; x++) {
                int32_t s0 = 1 << (VIS_PREC - 1), s1 = s0, s2 = s0;
                const uint8_t *p = src + ((size_t)y * w + b[2 * x]) * 3;
                const int32_t *kk = k + (size_t)x * ks;
                for (int j = 0; j < b[2 * x + 1]; j++, p += 3) { s0 += p[0] * kk[j]; s1 += p[1] * kk[j]; s2 += p[2] * kk[j]; }
                uint8_t *q = o + ((size_t)y * W + x) * 3;
                q[0] = clip8(s0); q[1] = clip8(s1); q[2] = clip8(s2);
            }
        free(b); free(k);
        cur = o;
    }
    if (H != h) {
        int *b; int32_t *k; int ks = taps(h, H, &b, &k);
        size_t row = (size_t)W * 3;
        for (int y = 0; y < H; y++)
            for (size_t i = 0; i < row; i++) {
                int32_t s = 1 << (VIS_PREC - 1);
                for (int j = 0; j < b[2 * y + 1]; j++) s += cur[(size_t)(b[2 * y] + j) * row + i] * k[(size_t)y * ks + j];
                dst[(size_t)y * row + i] = clip8(s);
            }
        free(b); free(k);
    }
    if (W == w && H == h) memcpy(dst, src, (size_t)w * h * 3);
    free(tmp);
}

/* ---- the encoder ---- */

/* Y[t * ldy + r] = the L-4 dot of row r of W and vector t of X, for every pair (the kernel set's dots). */
static void pairs(const df_kernels *K, const float *W, int ldw, int rows, const float *X, int ldx, int nv, int n, float *Y, int ldy) {
    if (K->dots) { K->dots(W, ldw, rows, X, ldx, nv, n, Y, ldy); return; }
    for (int t = 0; t < nv; t++)
        for (int r = 0; r < rows; r++) Y[(size_t)t * ldy + r] = K->dot(W + (size_t)r * ldw, X + (size_t)t * ldx, n);
}

/* Y[t][r] = row r of w . X[t] for n vectors: each row decoded once to binary32, then the L-4 dot of the
 * kernel set with every vector, so the bytes are those of the kernel set's matvec on each vector alone.
 * Rows go to the threads in tiles of 32. */
#define VIS_TILE 32
#define VIS_Q 32
static int mm(const df_kernels *K, int threads, df_vis_w w, int n_in, int n_out, const float *X, int n, float *Y) {
#ifdef DF_VK_PROBE
    (void)threads;
    for (int i = 0; i < n; i++)
        K->matvec(w.type, w.p, n_in, n_out, X + (size_t)i * n_in, Y + (size_t)i * n_out);
    return 0;
#else
    const int tiles = (n_out + VIS_TILE - 1) / VIS_TILE;
    const size_t rb = df_row_bytes(w.type, n_in);
    int bad = 0, *badp = &bad;
    VIS_FOR(tl, tiles, threads,
        const int r0 = (int)tl * VIS_TILE, rn = n_out - r0 < VIS_TILE ? n_out - r0 : VIS_TILE;
        float *wt = malloc((size_t)rn * n_in * sizeof *wt);
        if (!wt) __atomic_store_n(badp, 1, __ATOMIC_RELAXED);
        else {
            for (int r = 0; r < rn; r++) df_row_decode(w.type, (const uint8_t *)w.p + (size_t)(r0 + r) * rb, n_in, wt + (size_t)r * n_in);
            pairs(K, wt, n_in, rn, X, n_in, n, n_in, Y + r0, n_out);
            free(wt);
        });
    return bad;
#endif
}

/* Learned positions resized bilinearly with the corners aligned to pw x ph, as ggml_interpolate. */
void df_vis_positions(const df_vis *v, int pw, int ph, float *out) {
    const int G = v->grid, E = v->n_embd;
    if (pw == G && ph == G) { memcpy(out, v->pos, (size_t)G * G * E * sizeof *out); return; }
    float sf0 = pw > 1 ? (float)(pw - 1) / (float)(G - 1) : (float)pw / (float)G;
    float sf1 = ph > 1 ? (float)(ph - 1) / (float)(G - 1) : (float)ph / (float)G;
    for (int i1 = 0; i1 < ph; i1++) {
        float y = (float)i1 / sf1;
        int y0 = (int)floorf(y), y1 = y0 + 1;
        if (y0 > G - 1) y0 = G - 1;
        if (y1 > G - 1) y1 = G - 1;
        float dy = y - (float)y0; dy = dy < 0.0f ? 0.0f : dy > 1.0f ? 1.0f : dy;
        for (int i0 = 0; i0 < pw; i0++) {
            float x = (float)i0 / sf0;
            int x0 = (int)floorf(x), x1 = x0 + 1;
            if (x0 > G - 1) x0 = G - 1;
            if (x1 > G - 1) x1 = G - 1;
            float dx = x - (float)x0; dx = dx < 0.0f ? 0.0f : dx > 1.0f ? 1.0f : dx;
            const float *a = v->pos + (size_t)(y0 * G + x0) * E, *b = v->pos + (size_t)(y0 * G + x1) * E;
            const float *c = v->pos + (size_t)(y1 * G + x0) * E, *d = v->pos + (size_t)(y1 * G + x1) * E;
            float *o = out + (size_t)(i1 * pw + i0) * E;
            for (int e = 0; e < E; e++)
                o[e] = a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
        }
    }
}

/* Rotation of one head: pairs 0..17 by the row, 18..35 by the column; pair k with element k + 36.
 * cs[p][k]: cos, sin of p * step^k, step the correctly rounded 1e4^(-1/18). */
static void rope72(float *q, const float *cy, const float *cx) {
    for (int k = 0; k < 36; k++) {
        const float *t = k < 18 ? cy + 2 * k : cx + 2 * (k - 18);
        float x0 = q[k], x1 = q[k + 36];
        q[k] = x0 * t[0] - x1 * t[1];
        q[k + 36] = x0 * t[1] + x1 * t[0];
    }
}

/* Patch order (2 x 2 groups row by row, each group row by row: py, px of each of the pw ph patches) and
 * the rotation table cs[p][18] of (cos, sin) pairs for p < max(pw, ph). */
void df_vis_layout(int pw, int ph, int *py, int *px, float *cs) {
    for (int i = 0, ty = 0; ty < ph / 2; ty++)
        for (int tx = 0; tx < pw / 2; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++, i++) { py[i] = 2 * ty + dy; px[i] = 2 * tx + dx; }
    const int pmax = pw > ph ? pw : ph;
    for (int p = 0; p < pmax; p++) {
        float th = (float)p;
        for (int k = 0; k < 18; k++) {
            (void)df_sincos(th, &cs[p * 36 + 2 * k + 1], &cs[p * 36 + 2 * k]);   /* |th| < 4096: never refused */
            th = th * 0x1.32ef9ap-1f;
        }
    }
}

/* The normalized pixels of each patch, channel by channel, row by row: pv[i][3 patch^2]. */
void df_vis_patches(const df_vis *v, const uint8_t *rgb, int W, const int *py, const int *px, int n, float *pv) {
    const int PS = v->patch, P = 3 * PS * PS;
    for (int i = 0; i < n; i++)
        for (int c = 0; c < 3; c++)
            for (int ky = 0; ky < PS; ky++)
                for (int kx = 0; kx < PS; kx++) {
                    float q = (float)rgb[((size_t)(py[i] * PS + ky) * W + px[i] * PS + kx) * 3 + c] / 255.0f;
                    pv[(size_t)i * P + c * PS * PS + ky * PS + kx] = (q - v->mean[c]) / v->std[c];
                }
}

int df_vis_tapping(void) { const char *e = getenv("DF_VIS_TAP"); return e && *e && *e != '0'; }
void df_vis_tap(const char *who, int layer, const char *step, const float *p, size_t n) {
    uint8_t h[32]; char hx[65];
    df_sha256(p, n * sizeof *p, h); df_hex(h, 8, hx);
    fprintf(stderr, "tap %s %2d %-5s %s\n", who, layer, step, hx);
}

int df_vis_encode(const df_vis *v, const df_kernels *K, int threads, const uint8_t *rgb, int W, int H, float *out) {
    const int E = v->n_embd, F = v->n_ff, NH = v->n_head, D = v->d_head, PS = v->patch, P = 3 * PS * PS;
    if (W <= 0 || H <= 0 || W % 32 || H % 32 || W > 65536 || H > 65536 || threads < 1) return 1;
    const int pw = W / PS, ph = H / PS, n = pw * ph, pmax = pw > ph ? pw : ph, nt = n / 4, E4 = 4 * E;
    const df_vis_w k0 = {DF_F32, v->pk0}, k1 = {DF_F32, v->pk1};
    size_t big = (size_t)n * (F > 3 * E ? F : 3 * E);
    float *x = malloc((size_t)n * E * sizeof *x), *t = malloc((size_t)n * E * sizeof *t), *a = malloc((size_t)n * E * sizeof *a);
    float *u = malloc(big * sizeof *u), *vt = malloc((size_t)NH * D * n * sizeof *vt);
    float *pos = malloc((size_t)pw * ph * E * sizeof *pos), *cs = malloc((size_t)pmax * 36 * sizeof *cs);
    float *pv = malloc((size_t)n * P * sizeof *pv);
    int *py = malloc((size_t)n * sizeof *py), *px = malloc((size_t)n * sizeof *px), bad = 0;
    if (!x || !t || !a || !u || !vt || !pos || !cs || !pv || !py || !px) bad = 1;

    if (!bad) {
        df_vis_layout(pw, ph, py, px, cs);
        df_vis_positions(v, pw, ph, pos);
        df_vis_patches(v, rgb, W, py, px, n, pv);
        bad = mm(K, threads, k0, P, E, pv, n, t) | mm(K, threads, k1, P, E, pv, n, a);
    }
    if (!bad)
        for (int i = 0; i < n; i++) {
            const float *pp = pos + (size_t)(py[i] * pw + px[i]) * E;
            for (int e = 0; e < E; e++) x[(size_t)i * E + e] = ((t[(size_t)i * E + e] + a[(size_t)i * E + e]) + v->pb[e]) + pp[e];
        }
    const int tap = df_vis_tapping();
    const size_t ne = (size_t)n * E;
    if (tap && !bad) { df_vis_tap("cpu", -1, "pk0", t, ne); df_vis_tap("cpu", -1, "pk1", a, ne); df_vis_tap("cpu", -1, "embed", x, ne); }

    const float scale = 1.0f / sqrtf((float)D);
    for (int l = 0; l < v->n_layer && !bad; l++) {
        const struct df_vis_blk *B = &v->blk[l];
        for (int i = 0; i < n; i++) df_layernorm(K, x + (size_t)i * E, B->ln1w, B->ln1b, E, v->eps, t + (size_t)i * E);
        if (tap) df_vis_tap("cpu", l, "ln1", t, ne);
        if ((bad = mm(K, threads, B->qkv, E, 3 * E, t, n, u))) break;
        VIS_FOR(i, n, threads,
            float *r = u + (size_t)i * 3 * E;
            for (int k = 0; k < 3 * E; k++) r[k] = r[k] + B->qkv_b[k];
            for (int h = 0; h < NH; h++) {
                rope72(r + h * D, cs + py[i] * 36, cs + px[i] * 36);
                rope72(r + E + h * D, cs + py[i] * 36, cs + px[i] * 36);
                for (int d = 0; d < D; d++) vt[((size_t)h * D + d) * n + i] = r[2 * E + h * D + d];
            });
        if (tap) df_vis_tap("cpu", l, "qkv", u, 3 * ne);
        if (tap) {     /* head 0, every query: the scores, then the softmax */
            float *s = malloc((size_t)n * n * sizeof *s);
            if (s) {
                pairs(K, u + E, 3 * E, n, u, 3 * E, n, D, s, n);
                for (size_t k = 0; k < (size_t)n * n; k++) s[k] = s[k] * scale;
                df_vis_tap("cpu", l, "score", s, (size_t)n * n);
                for (int i = 0; i < n; i++) K->softmax(s + (size_t)i * n, n, s + (size_t)i * n);
                df_vis_tap("cpu", l, "prob", s, (size_t)n * n);
                free(s);
            }
        }
        /* each head and block of VIS_Q queries: scores, softmax, the weighted sum of values */
        const int nq = (n + VIS_Q - 1) / VIS_Q;
        int *badp = &bad;
        VIS_FOR(hq, NH * nq, threads,
            const int h = (int)hq / nq, i0 = (int)hq % nq * VIS_Q, qn = n - i0 < VIS_Q ? n - i0 : VIS_Q;
            float *s = malloc((size_t)qn * n * sizeof *s);
            if (!s) __atomic_store_n(badp, 1, __ATOMIC_RELAXED);
            else {
                pairs(K, u + E + h * D, 3 * E, n, u + (size_t)i0 * 3 * E + h * D, 3 * E, qn, D, s, n);
                for (int i = 0; i < qn; i++) {
                    float *si = s + (size_t)i * n;
                    for (int j = 0; j < n; j++) si[j] = si[j] * scale;
                    K->softmax(si, n, si);
                }
                pairs(K, vt + (size_t)h * D * n, n, D, s, n, qn, n, a + (size_t)i0 * E + h * D, E);
                free(s);
            });
        if (!bad && tap) df_vis_tap("cpu", l, "attn", a, ne);
        if (bad || (bad = mm(K, threads, B->o, E, E, a, n, t))) break;
        for (size_t k = 0; k < (size_t)n * E; k++) x[k] = (t[k] + B->o_b[k % E]) + x[k];
        if (tap) df_vis_tap("cpu", l, "res1", x, ne);
        for (int i = 0; i < n; i++) df_layernorm(K, x + (size_t)i * E, B->ln2w, B->ln2b, E, v->eps, t + (size_t)i * E);
        if (tap) df_vis_tap("cpu", l, "ln2", t, ne);
        if ((bad = mm(K, threads, B->up, E, F, t, n, u))) break;
        if (tap) { for (size_t k = 0; k < (size_t)n * F; k++) u[k] = u[k] + B->up_b[k % F]; df_vis_tap("cpu", l, "up", u, (size_t)n * F); }
        VIS_FOR(i, n, threads,
            for (int k = 0; k < F; k++) u[(size_t)i * F + k] = df_gelu1(tap ? u[(size_t)i * F + k] : u[(size_t)i * F + k] + B->up_b[k]););
        if (tap) df_vis_tap("cpu", l, "gelu", u, (size_t)n * F);
        if ((bad = mm(K, threads, B->down, F, E, u, n, t))) break;
        for (size_t k = 0; k < (size_t)n * E; k++) x[k] = x[k] + (t[k] + B->down_b[k % E]);
        if (tap) df_vis_tap("cpu", l, "res2", x, ne);
    }

    /* rows: 4 consecutive patches side by side */
    if (!bad) {
        for (int i = 0; i < n; i++) df_layernorm(K, x + (size_t)i * E, v->post_w, v->post_b, E, v->eps, t + (size_t)i * E);
        float *g = malloc((size_t)nt * E4 * sizeof *g);
        bad = !g || mm(K, threads, v->mm0, E4, E4, t, nt, g);
        if (!bad) {
            for (size_t k = 0; k < (size_t)nt * E4; k++) g[k] = df_gelu1(g[k] + v->mm0_b[k % E4]);
            bad = mm(K, threads, v->mm2, E4, v->n_out, g, nt, out);
        }
        if (!bad) for (size_t k = 0; k < (size_t)nt * v->n_out; k++) out[k] = out[k] + v->mm2_b[k % v->n_out];
        free(g);
    }
    free(x); free(t); free(a); free(u); free(vt); free(pos); free(cs); free(pv); free(py); free(px);
    return bad;
}
