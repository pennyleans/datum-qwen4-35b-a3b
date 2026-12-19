/* m2pic: the CPU forward pass with picture cells, for comparison with tools/stock_mm.cpp.
 * usage: m2pic [--backend ref|avx2|neon] [--threads N] [--prefill] [--mtp] [--stash K] --script FILE [--logits OUT]
 *              MODEL.gguf [MORE.gguf ...]
 * The script is tools/stock_mm.cpp's: "t ID" a text token, "p NX NY" a picture of synthetic rows (row k of
 * the script has ((k * 131 + d * 71) % 257 - 128) / 256 in column d). Text goes token by token (df_step),
 * or in runs layer by layer with --prefill (df_prefill); pictures go through df_feed_picture.
 * --stash K: after item K a checkpoint goes to the stash; then the context is reset, the stash restored,
 * and the items after K fed again: their logits must be the same bytes.
 * --mtp: the MTP block follows the trunk (a picture cell's row stands for its token's embedding); same digest.
 * --gen N D: then N tokens by df_generate with D drafts a pass (needs --mtp for D > 0); the next token and the
 * digest do not depend on D.
 * --dump NAME FILE: every intermediate vector NAME (df_ctx_tap) to FILE, a line "cell NAME-layer n" then n binary32.
 * Prints one SHA-256 over the logits of every cell, the cells and the next text position. */
#define _CRT_SECURE_NO_WARNINGS 1
#include "df_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char kind; int a, b; } item;
static const char *dump_name; static FILE *dumpf;
static void tap(void *user, const char *name, int layer, const float *x, int n) {
    if (!strcmp(name, dump_name)) { fprintf(dumpf, "%d %s-%d %d\n", df_ctx_pos((df_ctx *)user), name, layer, n); fwrite(x, 4, (size_t)n, dumpf); fputc('\n', dumpf); }
}
typedef struct { uint8_t chain[64]; FILE *lo; int n_vocab; float *all; long n; } sink_t;
static float *last;     /* the logits of the last cell fed */
static void sink(void *user, int pos, const float *lg) {
    sink_t *k = (sink_t *)user;
    (void)pos;
    memcpy(last, lg, sizeof(float) * (size_t)k->n_vocab);
    df_sha256(lg, (size_t)k->n_vocab * 4, k->chain + 32);
    df_sha256(k->chain, 64, k->chain);
    if (k->lo) fwrite(lg, 4, (size_t)k->n_vocab, k->lo);
    if (k->all) memcpy(k->all + (size_t)k->n++ * (size_t)k->n_vocab, lg, sizeof(float) * (size_t)k->n_vocab);
}
static int pick(void *user, int pos, const float *lg) { sink(user, pos, lg); return 0; }
/* items [i0, i1): text runs by df_step or df_prefill, pictures by df_feed_picture; k counts picture rows */
static int feed(df_ctx *c, const df_model *m, const item *it, int i0, int i1, int prefill, long *k, sink_t *s, float *lg) {
    int E = m->n_embd;
    for (int i = i0; i < i1;) {
        if (it[i].kind == 'p') {
            int n = it[i].a * it[i].b;
            float *rows = (float *)malloc((size_t)n * (size_t)E * sizeof(float));
            if (!rows) return 1;
            for (int r = 0; r < n; r++, (*k)++)
                for (int d = 0; d < E; d++) rows[(size_t)r * E + d] = (float)((*k * 131 + (long)d * 71) % 257 - 128) / 256.0f;
            int bad = df_feed_picture(c, rows, it[i].a, it[i].b, sink, s);
            free(rows);
            if (bad) return 1;
            i++;
            continue;
        }
        int j = i;
        while (j < i1 && it[j].kind == 't') j++;
        if (prefill) {
            int32_t *t = (int32_t *)malloc((size_t)(j - i) * sizeof(int32_t));
            if (!t) return 1;
            for (int q = i; q < j; q++) t[q - i] = it[q].a;
            int bad = df_prefill(c, t, j - i, 0, sink, s);
            free(t);
            if (bad) return 1;
        } else {
            for (int q = i; q < j; q++) {
                if (df_step(c, it[q].a, lg)) return 1;
                sink(s, df_ctx_pos(c) - 1, lg);
            }
        }
        i = j;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *backend = "ref", *script = NULL, *lout = NULL, *paths[8];
    int np = 0, threads = 1, prefill = 0, stash = -1, mtp = 0, gen = 0, drafts = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--script") && i + 1 < argc) script = argv[++i];
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) lout = argv[++i];
        else if (!strcmp(argv[i], "--stash") && i + 1 < argc) stash = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill")) prefill = 1;
        else if (!strcmp(argv[i], "--mtp")) mtp = 1;
        else if (!strcmp(argv[i], "--gen") && i + 2 < argc) { gen = atoi(argv[++i]); drafts = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--dump") && i + 2 < argc) { dump_name = argv[++i]; dumpf = fopen(argv[++i], "wb"); }
        else if (np < 8) paths[np++] = argv[i];
    }
    if (!script || np == 0) { fprintf(stderr, "usage: m2pic [--backend B] [--threads N] [--prefill] [--mtp] [--stash K] --script FILE [--logits OUT] MODEL.gguf [MORE.gguf]\n"); return 2; }
    const df_kernels *K = &df_ref;
#ifdef DF_AVX2
    if (!strcmp(backend, "avx2")) K = &df_avx2;
#endif
#ifdef DF_NEON
    if (!strcmp(backend, "neon")) K = &df_neon;
#endif
    if (strcmp(backend, K->name)) { fprintf(stderr, "refused: backend %s is not in this build\n", backend); return 3; }
    item *it = NULL; int n_it = 0, cells = 0;
    {
        FILE *f = fopen(script, "r"); char kd; int a, b;
        if (!f) { fprintf(stderr, "cannot read %s\n", script); return 2; }
        while (fscanf(f, " %c %d", &kd, &a) == 2) {
            b = 0;
            if (kd == 'p' && fscanf(f, "%d", &b) != 1) return 2;
            if ((kd != 't' && kd != 'p') || a < 0 || (kd == 'p' && (a < 1 || b < 1))) { fprintf(stderr, "bad script\n"); return 2; }
            it = (item *)realloc(it, (size_t)(n_it + 1) * sizeof *it);
            it[n_it++] = (item){kd, a, b};
            cells += kd == 'p' ? a * b : 1;
        }
        fclose(f);
    }
    char err[256];
    df_model *m = df_model_load(paths, np, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 1; }
    df_ctx *c = df_ctx_new(m, K, cells + 8 + gen, threads);
    if (dumpf) df_ctx_tap(c, tap, c);
    if (mtp && df_ctx_mtp(c, 1)) { fprintf(stderr, "refused: no MTP block\n"); return 1; }
    float *lg = (float *)malloc((size_t)m->n_vocab * sizeof(float));
    last = (float *)malloc((size_t)m->n_vocab * sizeof(float));
    sink_t s = {{0}, lout ? fopen(lout, "wb") : NULL, m->n_vocab, NULL, 0};
    if (stash >= 0) s.all = (float *)malloc((size_t)cells * (size_t)m->n_vocab * sizeof(float));
    long k = 0;
    int ks = stash >= 0 && stash < n_it ? stash + 1 : n_it, bad = df_ctx_keep(c, 1);
    bad = bad || feed(c, m, it, 0, ks, prefill, &k, &s, lg);
    int pos_k = df_ctx_pos(c); long k_k = k, n_k = s.n;
    void *host = NULL;
    if (!bad && stash >= 0) {
        host = malloc(df_ctx_stash_bytes(c, pos_k));
        bad = !host || df_ctx_save(c, 0) || df_ctx_stash_out(c, 0, host);
    }
    bad = bad || feed(c, m, it, ks, n_it, prefill, &k, &s, lg);
    if (!bad && gen > 0) {   /* greedy after the script: the argmax of the last cell first */
        int32_t y = 0, next;
        for (int j = 1; j < m->n_vocab; j++) if (last[j] > last[y]) y = j;
        df_mtp_stats st = {0, 0, 0};
        s.all = NULL;
        bad = df_generate(c, y, gen, drafts, pick, &s, &next, &st);
        if (!bad) printf("generated %d after the script with %d drafts a pass: next %d, %ld passes, %ld of %ld drafts kept\n", gen, drafts, next, st.passes, st.accepted, st.drafted);
    }
    if (bad) { fprintf(stderr, "refused at cell %d\n", df_ctx_pos(c)); return 1; }
    uint8_t d[32]; char hex[65];
    memcpy(d, s.chain, 32); df_hex(d, 32, hex);
    printf("backend %s, %d cells, next position %d, logits digest %s\n", K->name, df_ctx_pos(c), df_ctx_rpos(c), hex);
    if (stash >= 0) {
        /* again from the stash: a fresh context state, the stash in, the rest fed */
        int32_t *ids = (int32_t *)calloc((size_t)pos_k + 1, sizeof(int32_t));
        long kk = 0; int cell = 0;
        for (int i = 0; i < ks; i++) {   /* the ids the context held: text tokens, the image token for picture cells */
            if (it[i].kind == 't') ids[cell++] = it[i].a;
            else for (int r = 0; r < it[i].a * it[i].b; r++, kk++) ids[cell++] = (int32_t)m->ple_img;
        }
        df_ctx_reset(c);
        float *again = s.all; long first = n_k;
        sink_t s2 = {{0}, NULL, m->n_vocab, s.all + (size_t)n_k * (size_t)m->n_vocab, 0};
        s2.all = (float *)malloc((size_t)(cells - n_k + 1) * (size_t)m->n_vocab * sizeof(float));
        k = k_k;
        bad = df_ctx_stash_in(c, host, ids, 0, pos_k) || feed(c, m, it, ks, n_it, prefill, &k, &s2, lg);
        int same = !bad && s2.n == s.n - first &&
                   !memcmp(s2.all, again + (size_t)first * (size_t)m->n_vocab, (size_t)s2.n * (size_t)m->n_vocab * sizeof(float));
        printf("stash after item %d (cell %d, next position %d): %s\n", stash, pos_k, df_ctx_rpos(c), same ? "same bytes" : "DIFFER");
        if (!same) return 1;
    }
    if (s.lo) fclose(s.lo);
    return 0;
}
