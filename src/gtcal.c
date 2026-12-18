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
    if (argc < 4) { fprintf(stderr, "usage: gtcal decode NAME FILE... | gtcal tap LAYERS SEQ THREADS IDS FILE... | gtcal table TYPE THREADS FILE...\n"); return 2; }
    out = stdout;
    setvbuf(out, NULL, _IOFBF, 1 << 22);
    if (!strcmp(argv[1], "table")) return table(argc, argv);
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
