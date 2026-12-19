/* Converter helper for edition 3 (tools/quant_gt.py). Not a law run: it prints no digest.
 * usage: gtcal decode NAME FILE...        binary32 rows of one tensor of the set, on stdout
 *        gtcal tap LAYERS SEQ THREADS IDS FILE...
 *            runs the model token by token over IDS in sequences of SEQ tokens (a fresh context each),
 *            only through the last layer of LAYERS (comma list), and writes, per token and per listed
 *            layer: the FFN input cur [n_embd], then per routed expert its id and weight and the SwiGLU
 *            output h [n_ff_exp], all binary32. A text line comes first: GTCAL1 n_embd n_ff_exp n_used n L...
 *        gtcal tap-card LAYERS SEQ BATCH IDS PTX FILE...   (a build with -DDF_CUDA and src/df_card.c)
 *            the same records from the card, the sequences fed layer by layer in passes of up to BATCH
 *            positions (df_card_prefill); the same bytes as tap. LAYERS may instead name the MTP block
 *            (n_layer) alone: its record at index i is that of the pair (trunk at i, token i + 1), so a
 *            sequence gives SEQ - 1 of them.
 *        gtcal tap-res LAYERS THREADS IDS AT FILE...
 *        gtcal tap-res-card LAYERS BATCH IDS AT PTX FILE...   (a build with -DDF_CUDA and src/df_card.c)
 *            for tools/train_think.py: IDS holds one sequence a line, each run in a fresh context (on the card
 *            fed layer by layer in passes of up to BATCH positions), only through the last of LAYERS (one
 *            layer, A-B or a comma list); AT gives per line the positions to write, strictly ascending ("-":
 *            every position of every line). One layer: a text line GTRES1 n_embd hc n_lines LAYER, then per
 *            line an int32 count and, per written position, the residual streams [hc][n_embd] the FFN's output
 *            joins, the FFN's inject [hc] and its input cur [n_embd], binary32. More layers: GTRES2 n_embd hc
 *            n_lines n_layers and the layers, then per line the count and, per written position, each layer's
 *            inject [hc] and cur [n_embd] in the listed order, then the last layer's residual streams
 *            [hc][n_embd]. The card's records are the CPU's bytes.
 *        gtcal table TYPE THREADS FILE...
 *            the set's n-gram table (per_layer_token_embd.weight, Q8_0) as TYPE 1003, 1004 or 1005 blocks on
 *            stdout, row by row: the same bytes as tools/quant_gt.py table without --gtcal.
 * The backend is AVX2 or NEON when the build has it, else the reference. */
#define _CRT_SECURE_NO_WARNINGS 1
#include "df_model.h"
#ifdef DF_CUDA
#include "df_card.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int want[DF_MAX_LAYER], n_want;
static FILE *out;
#ifdef DF_CUDA
/* a sequence's records from the card, token by token and layer by layer within a token */
static float *seq_buf;
static int rec_n, slot_of[DF_MAX_LAYER];
static void tap_card(void *user, int pos, int layer, const float *rec, int n) {
    (void)user;
    memcpy(seq_buf + ((size_t)pos * (size_t)n_want + (size_t)slot_of[layer]) * (size_t)rec_n, rec, sizeof(float) * (size_t)n);
}
#endif
static void tap(void *user, const char *name, int layer, const float *x, int n) {
    (void)user;
    if (layer < 0 || layer >= DF_MAX_LAYER || !want[layer]) return;
    if (!strcmp(name, "ffn_inp") || !strcmp(name, "ffn_pick") || !strcmp(name, "ffn_swiglu"))
        fwrite(x, 4, (size_t)n, out);
}

/* ---- gtcal tap-res: the FFN side of one or more layers, position by position, for tools/train_think.py ----
   A record in memory: one layer, res | inject | cur (GTRES1); more, per layer inject | cur, then the last
   layer's res (GTRES2). The card delivers a pass layer by layer, so its records wait in slot pos % rs_cap. */
static float *rs_rec; static int rs_slot[DF_MAX_LAYER], rs_nl, rs_last, rs_pos, rs_hcd, rs_hc, rs_e, rs_k, rs_n_at, rs_cap;
static size_t rs_len;               /* floats a record */
static const int32_t *rs_at;        /* the line's positions to write, or NULL: all */
static void rs_write(const float *rec, int pos) {
    if (rs_at && (rs_k >= rs_n_at || rs_at[rs_k] != pos)) return;
    rs_k++;
    fwrite(rec, 4, rs_len, out);
}
static void rs_put(float *rec, const char *name, int j, const float *x, int n) {   /* one part of layer slot j's record */
    size_t at = rs_nl == 1 ? (!strcmp(name, "ffn_res") ? 0 : !strcmp(name, "ffn_inject") ? (size_t)rs_hcd : (size_t)(rs_hcd + rs_hc))
                           : (!strcmp(name, "ffn_res") ? (size_t)rs_nl * (size_t)(rs_hc + rs_e)
                                                       : (size_t)j * (size_t)(rs_hc + rs_e) + (!strcmp(name, "ffn_inject") ? 0 : (size_t)rs_hc));
    memcpy(rec + at, x, sizeof(float) * (size_t)n);
}
static void tap_rs(void *user, const char *name, int layer, const float *x, int n) {
    (void)user;
    if (layer < 0 || layer >= DF_MAX_LAYER || rs_slot[layer] < 0) return;
    if (!strcmp(name, "ffn_res")) { if (layer == rs_last) rs_put(rs_rec, name, 0, x, n); }
    else if (!strcmp(name, "ffn_inject")) rs_put(rs_rec, name, rs_slot[layer], x, n);
    else if (!strcmp(name, "ffn_inp")) { rs_put(rs_rec, name, rs_slot[layer], x, n); if (layer == rs_last) rs_write(rs_rec, rs_pos); }
}
#ifdef DF_CUDA
static void tap_rs_card(void *user, int pos, int layer, const float *rec, int n) {      /* rec: res | inject | cur */
    (void)user; (void)n;
    if (layer < 0 || layer >= DF_MAX_LAYER || rs_slot[layer] < 0) return;
    float *r = rs_rec + (size_t)(pos % rs_cap) * rs_len;
    if (layer == rs_last) rs_put(r, "ffn_res", 0, rec, rs_hcd);
    rs_put(r, "ffn_inject", rs_slot[layer], rec + rs_hcd, rs_hc);
    rs_put(r, "ffn_inp", rs_slot[layer], rec + rs_hcd + rs_hc, rs_e);
    if (layer == rs_last) rs_write(r, pos);
}
#endif
/* LAYERS: one layer, A-B or a comma list, ascending; the count, or -1 */
static int parse_layers(const char *s, int *ls, int max) {
    int n = 0;
    while (*s) {
        char *e; long a = strtol(s, &e, 10), b = a;
        if (e == s || a < 0) return -1;
        if (*e == '-') { const char *f = e + 1; b = strtol(f, &e, 10); if (e == f || b < a) return -1; }
        for (long v = a; v <= b; v++) { if (n == max || (n && v <= ls[n - 1])) return -1; ls[n++] = (int)v; }
        if (*e == ',') e++; else if (*e) return -1;
        s = e;
    }
    return n ? n : -1;
}
/* the lines of a file of decimal integers: tok[off[i] .. off[i + 1]) is line i; blank lines are skipped */
static int32_t *read_lines(const char *path, int **off_out, int *n_lines) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    int32_t *tok = NULL; int *off = (int *)malloc(sizeof(int)); int n = 0, cap = 0, nl = 0, ch, in_line = 0;
    long v = 0; int digits = 0;
    off[0] = 0;
    while ((ch = fgetc(f)) != EOF || digits || in_line) {
        if (ch >= '0' && ch <= '9') { v = v * 10 + (ch - '0'); digits = 1; continue; }
        if (digits) {
            if (n == cap) { cap = cap ? 2 * cap : 1 << 16; tok = (int32_t *)realloc(tok, sizeof *tok * (size_t)cap); }
            tok[n++] = (int32_t)v; v = 0; digits = 0; in_line = 1;
        }
        if (ch == '\n' || ch == EOF) {
            if (in_line) { off = (int *)realloc(off, sizeof(int) * (size_t)(nl + 2)); off[++nl] = n; in_line = 0; }
            if (ch == EOF) break;
        }
    }
    fclose(f);
    *off_out = off; *n_lines = nl;
    return tok ? tok : (int32_t *)malloc(sizeof(int32_t));
}
static int tap_res(int argc, char **argv, int card) {
    char err[256];
    int ls[DF_MAX_LAYER], nl = parse_layers(argv[2], ls, DF_MAX_LAYER), L = nl > 0 ? ls[nl - 1] : -1, arg = atoi(argv[3]), n_lines, *off, n_at = 0, *at_off = NULL;
    if (nl < 1) { fprintf(stderr, "refused: LAYERS %s (one layer, A-B or an ascending comma list)\n", argv[2]); return 3; }
    int32_t *tok = read_lines(argv[4], &off, &n_lines), *at = NULL;
    if (!tok) { fprintf(stderr, "refused: cannot read %s\n", argv[4]); return 3; }
    if (strcmp(argv[5], "-") && (!(at = read_lines(argv[5], &at_off, &n_at)) || n_at != n_lines)) {
        fprintf(stderr, "refused: AT %s needs a line of positions for each of the %d lines\n", argv[5], n_lines); return 3;
    }
    for (int i = 0; at && i < n_lines; i++)
        for (int j = at_off[i]; j < at_off[i + 1]; j++)
            if (at[j] >= off[i + 1] - off[i] || (j > at_off[i] && at[j] <= at[j - 1])) {
                fprintf(stderr, "refused: AT line %d is not strictly ascending positions of its sequence\n", i + 1); return 3;
            }
    df_model *m = df_model_load((const char **)(argv + 6 + card), argc - 6 - card, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    if (m->n_mod) { fprintf(stderr, "refused: %s\n", "gtcal takes no mods (L-9): its taps are of the base"); return 3; }
    if (L >= m->n_layer || arg < 1) { fprintf(stderr, "refused: LAYERS within 0 .. %d, THREADS or BATCH at least 1\n", m->n_layer - 1); return 3; }
    m->n_layer = L + 1; m->mtp = 0;      /* later layers do not change the taps of these */
    for (int j = 0; j < DF_MAX_LAYER; j++) rs_slot[j] = -1;
    for (int j = 0; j < nl; j++) rs_slot[ls[j]] = j;
    rs_nl = nl; rs_last = L; rs_e = m->n_embd; rs_hc = m->hc; rs_hcd = m->hc * m->n_embd;
    rs_len = (size_t)nl * (size_t)(rs_hc + rs_e) + (size_t)rs_hcd;
    rs_cap = card ? arg : 1;
    rs_rec = (float *)malloc(sizeof(float) * rs_len * (size_t)rs_cap);
    int longest = 1;
    for (int i = 0; i < n_lines; i++) if (off[i + 1] - off[i] > longest) longest = off[i + 1] - off[i];
    if (nl == 1) fprintf(out, "GTRES1 %d %d %d %d\n", m->n_embd, m->hc, n_lines, L);
    else {
        fprintf(out, "GTRES2 %d %d %d %d", m->n_embd, m->hc, n_lines, nl);
        for (int j = 0; j < nl; j++) fprintf(out, " %d", ls[j]);
        fputc('\n', out);
    }
    fprintf(stderr, "gtcal: tap-res layers %s (%d), %d lines, the longest %d ids\n", argv[2], nl, n_lines, longest);
#ifdef DF_CUDA
    df_card *c = NULL;
    if (card) {
        char name[128]; uint8_t sha[32], w8[DF_MAX_LAYER] = {0};
        if (df_card_slots(arg)) { fprintf(stderr, "refused: BATCH takes 1 to 1024\n"); return 3; }
        c = df_card_new(m, longest, argv[6], name, (int)sizeof name, sha);
        for (int j = 0; j < nl; j++) w8[ls[j]] = 1;
        df_card_res_tap(c, w8, tap_rs_card, NULL);
    }
#endif
    for (int i = 0; i < n_lines; i++) {
        int n = off[i + 1] - off[i];
        rs_at = at ? at + at_off[i] : NULL; rs_n_at = at ? at_off[i + 1] - at_off[i] : 0; rs_k = 0;
        int32_t cnt = at ? rs_n_at : n;
        fwrite(&cnt, 4, 1, out);
#ifdef DF_CUDA
        if (c) {
            df_card_reset(c);
            if (n && df_card_prefill(c, tok + off[i], n, n, NULL, NULL)) { fprintf(stderr, "refused: prefill of line %d\n", i + 1); return 3; }
            continue;
        }
#endif
        const df_kernels *K = &df_ref;
#ifdef DF_AVX2
        K = &df_avx2;
#endif
#ifdef DF_NEON
        K = &df_neon;
#endif
        df_ctx *x = df_ctx_new(m, K, n > 0 ? n : 1, arg);
        df_ctx_tap(x, tap_rs, NULL);
        for (rs_pos = 0; rs_pos < n; rs_pos++)
            if (df_step(x, tok[off[i] + rs_pos], NULL)) { fprintf(stderr, "refused: line %d step %d\n", i + 1, rs_pos); return 3; }
        df_ctx_free(x);
    }
#ifdef DF_CUDA
    if (c) df_card_free(c);
#endif
    df_model_free(m); free(tok); free(off); free(at); free(at_off); free(rs_rec);
    return fclose(out) != 0;
}

/* ---- gtcal table: the n-gram table as GT*_E128 blocks, the same bytes as tools/quant_gt.py table ----
 * That converter defines the bytes: H_64 in binary64, then per run of 32 the scale with the least squared
 * error in binary32 (numpy's pairwise sums of 32), then one binary16 d per row. Every step here is the
 * same operation in the same order; -ffp-contract=off keeps products and sums apart. */
static float sum32(const float *a) {        /* numpy's pairwise sum of 32 binary32 values */
    float r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    for (int i = 8; i < 32; i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
    return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
}
static void snap(const float *x, float s, float lv, float *t) {     /* clip(rint(x / s), -lv, lv), 0 when s <= 0 */
    if (!(s > 0)) { memset(t, 0, 32 * sizeof *t); return; }
    for (int j = 0; j < 32; j++) { float v = rintf(x[j] / s); v = v < -lv ? -lv : v; t[j] = v > lv ? lv : v; }
}
static float fit_scale(const float *x, int lv) {
    float a[32], t[32], p[32];
    if (lv == 1) {          /* ternary: s is the mean |x| of the k largest, for the k with the largest cs^2 / k */
        for (int j = 0; j < 32; j++) {
            float v = fabsf(x[j]); int i = j;
            for (; i > 0 && a[i - 1] < v; i--) a[i] = a[i - 1];
            a[i] = v;
        }
        double cs = 0, best = -1, csb = 0; int kb = 0;
        for (int k = 0; k < 32; k++) {
            cs += (double)a[k];
            double v = cs * cs / (double)(k + 1);
            if (v > best) { best = v; kb = k; csb = cs; }
        }
        return (float)(csb / (double)(kb + 1));
    }
    static const double f[6] = {1.0, 0.85, 0.7, 0.6, 0.5, 0.42};
    float fl = (float)lv, amax = 0;
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
    float best_s = amax / fl, best_e = INFINITY;
    for (int k = 0; k < 6; k++) {
        float s = amax / fl * (float)f[k];
        for (int it = 0; it < 3; it++) {
            snap(x, s, fl, t);
            for (int j = 0; j < 32; j++) { p[j] = x[j] * t[j]; a[j] = t[j] * t[j]; }
            float num = sum32(p), den = sum32(a);
            s = den > 0 ? num / den : 0.0f;
        }
        snap(x, s, fl, t);
        for (int j = 0; j < 32; j++) { float e = x[j] - s * t[j]; p[j] = e * e; }
        float e = sum32(p);
        if (e < best_e) { best_e = e; best_s = s; }
    }
    return fabsf(best_s);
}
static uint16_t f32_to_half(float x) {      /* round to nearest even, as numpy's astype(float16) */
    uint32_t f; memcpy(&f, &x, 4);
    uint16_t sg = (uint16_t)((f >> 16) & 0x8000u); f &= 0x7fffffffu;
    if (f >= 0x47800000u) return sg | (f > 0x7f800000u ? 0x7e00 : 0x7c00);
    if (f < 0x38800000u) { float v; memcpy(&v, &f, 4); return sg | (uint16_t)rintf(v * 16777216.0f); }
    return sg | (uint16_t)((f + 0xc8000fffu + ((f >> 13) & 1)) >> 13);
}
static void pt5(const int *t, uint8_t *o) {      /* 128 trits -> 26 PT5 bytes, padding trits 0 */
    for (int i = 0; i < 26; i++) {
        int b = 0;
        for (int k = 4; k >= 0; k--) b = 3 * b + (5 * i + k < 128 ? t[5 * i + k] : 0);
        o[i] = (uint8_t)(b & 255);
    }
}
static void table_row(int tt, const uint8_t *q8, uint8_t *o) {
    float x[128], y[128], s[4], sc[4], m = 0;
    int lv = tt == 1003 ? 1 : tt == 1004 ? 4 : 7, ls[4], w[128];
    for (int b = 0; b < 4; b++) {
        float d = df_half_to_f32((uint16_t)(q8[34 * b] | q8[34 * b + 1] << 8));
        for (int j = 0; j < 32; j++) x[32 * b + j] = (float)(int8_t)q8[34 * b + 2 + j] * d;
    }
    for (int b = 0; b < 128; b += 64) {        /* (1/8) H_64 in binary64 */
        double v[64];
        for (int j = 0; j < 64; j++) v[j] = x[b + j];
        for (int h = 1; h < 64; h *= 2)
            for (int i = 0; i < 64; i += 2 * h)
                for (int j = i; j < i + h; j++) { double a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
        for (int j = 0; j < 64; j++) y[b + j] = (float)(v[j] * 0.125);
    }
    for (int g = 0; g < 4; g++) { s[g] = fit_scale(y + 32 * g, lv); m = fmaxf(m, s[g]); }
    uint16_t d = f32_to_half(m / 127.0f);
    if (df_half_to_f32(d) * 127.0f < m) d++;      /* the next binary16 up, so every ls <= 127 */
    float df = df_half_to_f32(d);
    for (int g = 0; g < 4; g++) {
        float l = df > 0 ? fminf(fmaxf(rintf(s[g] / df), 0.0f), 127.0f) : 0.0f;
        ls[g] = (int)l; sc[g] = df * l;
        snap(y + 32 * g, sc[g], (float)lv, x + 32 * g);
        for (int j = 0; j < 32; j++) w[32 * g + j] = (int)x[32 * g + j];
    }
    o[0] = (uint8_t)d; o[1] = (uint8_t)(d >> 8);
    int p = 2;
    if (tt != 1003) { o[2] = o[3] = 0; p = 4; }
    for (int g = 0; g < 4; g++) o[p + g] = (uint8_t)ls[g];
    p += 4;
    if (lv == 7) for (int j = 0; j < 64; j++) o[p + j] = (uint8_t)((w[2 * j] + 8) | (w[2 * j + 1] + 8) << 4);
    else if (lv == 1) pt5(w, o + p);
    else {
        int lo[128], hi[128];
        for (int j = 0; j < 128; j++) { lo[j] = (w[j] + 4) % 3 - 1; hi[j] = (w[j] - lo[j]) / 3; }
        pt5(lo, o + p); pt5(hi, o + p + 26);
    }
}
static int table(int argc, char **argv) {       /* gtcal table TYPE THREADS FILE... */
    char err[256];
    int tt = atoi(argv[2]), threads = atoi(argv[3]), ob = tt == 1003 ? 32 : tt == 1004 ? 60 : tt == 1005 ? 72 : 0;
    if (!ob || threads < 1) { fprintf(stderr, "refused: TYPE is 1003, 1004 or 1005, THREADS at least 1\n"); return 2; }
    df_gguf *g = NULL;
    for (int i = 4; i < argc; i++) if (!(g = df_gguf_open(g, argv[i], err, sizeof err))) { fprintf(stderr, "refused: %s\n", err); return 3; }
    const df_tensor *t = g ? df_gguf_tensor(g, "per_layer_token_embd.weight") : NULL;
    size_t rows = t ? (size_t)t->ne[1] : 0, chunk = (size_t)1 << 18;
    if (!t || t->type != 8 || t->ne[0] != 128 || t->bytes != rows * 136) { fprintf(stderr, "refused: no Q8_0 per_layer_token_embd.weight of rows of 128\n"); return 3; }
    uint8_t *buf = (uint8_t *)malloc(chunk * (size_t)ob);
    if (!buf) return 3;
    for (size_t r0 = 0; r0 < rows; r0 += chunk) {
        long long n = (long long)(rows - r0 < chunk ? rows - r0 : chunk);
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (long long i = 0; i < n; i++) table_row(tt, t->data + (r0 + (size_t)i) * 136, buf + (size_t)i * (size_t)ob);
        if (fwrite(buf, (size_t)ob, (size_t)n, out) != (size_t)n) { fprintf(stderr, "refused: write\n"); return 3; }
        if (r0 % (chunk * 64) == 0) fprintf(stderr, "gtcal: table %zu of %zu rows\n", r0, rows);
    }
    free(buf);
    return fclose(out) != 0;
}

int main(int argc, char **argv) {
    char err[256];
    if (argc < 4) { fprintf(stderr, "usage: gtcal decode NAME FILE... | gtcal tap LAYERS SEQ THREADS IDS FILE... | gtcal tap-res LAYERS THREADS IDS AT FILE... | gtcal table TYPE THREADS FILE...\n"); return 2; }
    out = stdout;
    setvbuf(out, NULL, _IOFBF, 1 << 22);
    if (!strcmp(argv[1], "table")) return table(argc, argv);
    if (!strcmp(argv[1], "tap-res") && argc >= 7) return tap_res(argc, argv, 0);
#ifdef DF_CUDA
    if (!strcmp(argv[1], "tap-res-card") && argc >= 8) return tap_res(argc, argv, 1);
#endif
    if (!strcmp(argv[1], "decode")) {
        df_gguf *g = NULL;
        for (int i = 3; i < argc; i++) if (!(g = df_gguf_open(g, argv[i], err, sizeof err))) { fprintf(stderr, "refused: %s\n", err); return 3; }
        const df_tensor *t = df_gguf_tensor(g, argv[2]);
        if (!t) { fprintf(stderr, "refused: no tensor %s\n", argv[2]); return 3; }
        int n = (int)t->ne[0];
        size_t rb = df_row_bytes(t->type, n), rows = rb ? t->bytes / rb : 0;
        if (!rb || rows * rb != t->bytes) { fprintf(stderr, "refused: type %d of %s\n", t->type, argv[2]); return 3; }
        fprintf(stderr, "%s type %d ne %lld %lld %lld rows %zu\n", t->name, t->type, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], rows);
        float *w = (float *)malloc(sizeof(float) * (size_t)n);
        for (size_t r = 0; r < rows; r++) { df_row_decode(t->type, t->data + r * rb, n, w); fwrite(w, 4, (size_t)n, out); }
        free(w);
        return fclose(out) != 0;
    }
    int card = 0;
#ifdef DF_CUDA
    card = !strcmp(argv[1], "tap-card");
#endif
    if ((strcmp(argv[1], "tap") && !card) || argc < 7 + card) { fprintf(stderr, "refused: unknown mode %s\n", argv[1]); return 2; }
    int top = -1, seq = atoi(argv[3]), threads = atoi(argv[4]);
    for (char *s = argv[2]; *s; ) {
        int l = (int)strtol(s, &s, 10);
        if (l < 0 || l >= DF_MAX_LAYER) { fprintf(stderr, "refused: layer %d\n", l); return 3; }
        want[l] = 1; n_want++; if (l > top) top = l;
        if (*s == ',') s++; else if (*s) { fprintf(stderr, "refused: layers %s\n", argv[2]); return 3; }
    }
    if (top < 0 || seq < 1) return 2;
    FILE *f = fopen(argv[5], "r");     /* tap-card: argv[4] is BATCH, argv[6] the PTX */
    if (!f) { fprintf(stderr, "refused: cannot read %s\n", argv[5]); return 3; }
    int32_t *tok = NULL; int n_tok = 0, cap = 0; long v;
    while (fscanf(f, "%ld", &v) == 1) {
        if (n_tok == cap) { cap = cap ? 2 * cap : 1 << 16; tok = (int32_t *)realloc(tok, sizeof *tok * (size_t)cap); }
        tok[n_tok++] = (int32_t)v;
    }
    fclose(f);
    df_model *m = df_model_load((const char **)(argv + 6 + card), argc - 6 - card, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    if (m->n_mod) { fprintf(stderr, "refused: %s\n", "gtcal takes no mods (L-9): its taps are of the base"); df_model_free(m); return 3; }
    int mtp = m->mtp && want[m->n_layer];     /* the MTP block alone: the whole trunk, and the block at each fed position's index - 1 */
    if (top > m->n_layer - !m->mtp || (mtp && n_want != 1)) { fprintf(stderr, "refused: layers 0 .. %d, or the MTP block %d alone\n", m->n_layer - 1, m->n_layer); return 3; }
    if (!mtp) { m->n_layer = top + 1; m->mtp = 0; }     /* later layers do not change the taps of these */
#ifdef DF_CUDA
    if (card) {
        int k = 0;
        rec_n = m->n_embd + m->n_used * (2 + m->n_ff_exp);
        for (int l = 0; l <= top; l++) if (want[l]) slot_of[l] = k++;
        seq_buf = (float *)calloc((size_t)seq * (size_t)n_want * (size_t)rec_n, sizeof(float));
        char name[128]; uint8_t sha[32], w8[DF_MAX_LAYER];
        if (!seq_buf || df_card_slots(threads)) { fprintf(stderr, "refused: BATCH takes 1 to 1024\n"); return 3; }
        df_card *c = df_card_new(m, seq, argv[6], name, (int)sizeof name, sha);
        for (int l = 0; l < DF_MAX_LAYER; l++) w8[l] = (uint8_t)want[l];
        df_card_ffn_tap(c, w8, tap_card, NULL);
        if (mtp && df_card_mtp(c, 1)) { fprintf(stderr, "refused: MTP\n"); return 3; }
        fprintf(out, "GTCAL1 %d %d %d %d", m->n_embd, m->n_ff_exp, m->n_used, n_want);
        for (int l = 0; l <= top; l++) if (want[l]) fprintf(out, " %d", l);
        fprintf(out, "\n");
        fprintf(stderr, "gtcal: card %s, %d tokens, sequences of %d, passes of up to %d, layers 0..%d%s\n", name, n_tok, seq, threads, top, mtp ? " (the MTP block)" : "");
        for (int s0 = 0; s0 + seq <= n_tok; s0 += seq) {
            df_card_reset(c);
            if (df_card_prefill(c, tok + s0, seq, seq, NULL, NULL)) { fprintf(stderr, "refused: prefill at %d\n", s0); return 3; }
            fwrite(seq_buf, sizeof(float) * (size_t)n_want * (size_t)rec_n, (size_t)(seq - mtp), out);
            fprintf(stderr, "gtcal: %d of %d tokens\n", s0 + seq, n_tok);
        }
        df_card_free(c); df_model_free(m); free(tok); free(seq_buf);
        return fclose(out) != 0;
    }
#endif
    const df_kernels *K = &df_ref;
#ifdef DF_AVX2
    K = &df_avx2;
#endif
#ifdef DF_NEON
    K = &df_neon;
#endif
    fprintf(out, "GTCAL1 %d %d %d %d", m->n_embd, m->n_ff_exp, m->n_used, n_want);
    for (int l = 0; l <= top; l++) if (want[l]) fprintf(out, " %d", l);
    fprintf(out, "\n");
    fprintf(stderr, "gtcal: backend %s, %d tokens, sequences of %d, layers 0..%d\n", K->name, n_tok, seq, top);
    for (int s0 = 0; s0 + seq <= n_tok; s0 += seq) {
        df_ctx *c = df_ctx_new(m, K, seq, threads);
        df_ctx_tap(c, tap, NULL);
        if (mtp && df_ctx_mtp(c, 1)) { fprintf(stderr, "refused: MTP\n"); return 3; }
        for (int i = 0; i < seq; i++)
            if (df_step(c, tok[s0 + i], NULL)) { fprintf(stderr, "refused: step %d\n", s0 + i); return 3; }
        df_ctx_free(c);
        fprintf(stderr, "gtcal: %d of %d tokens\n", s0 + seq, n_tok);
    }
    df_model_free(m); free(tok);
    return fclose(out) != 0;
}
