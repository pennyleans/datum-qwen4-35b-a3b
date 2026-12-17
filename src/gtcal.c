/* Converter helper for edition 3 (tools/quant_gt.py). Not a law run: it prints no digest.
 * usage: gtcal decode NAME FILE...        binary32 rows of one tensor of the set, on stdout
 *        gtcal tap LAYERS SEQ THREADS IDS FILE...
 *            runs the model token by token over IDS in sequences of SEQ tokens (a fresh context each),
 *            only through the last layer of LAYERS (comma list), and writes, per token and per listed
 *            layer: the FFN input cur [n_embd], then per routed expert its id and weight and the SwiGLU
 *            output h [n_ff_exp], all binary32. A text line comes first: GTCAL1 n_embd n_ff_exp n_used n L...
 * The backend is AVX2 or NEON when the build has it, else the reference. */
#define _CRT_SECURE_NO_WARNINGS 1
#include "df_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int want[DF_MAX_LAYER], n_want;
static FILE *out;
static void tap(void *user, const char *name, int layer, const float *x, int n) {
    (void)user;
    if (layer < 0 || layer >= DF_MAX_LAYER || !want[layer]) return;
    if (!strcmp(name, "ffn_inp") || !strcmp(name, "ffn_pick") || !strcmp(name, "ffn_swiglu"))
        fwrite(x, 4, (size_t)n, out);
}

int main(int argc, char **argv) {
    char err[256];
    if (argc < 4) { fprintf(stderr, "usage: gtcal decode NAME FILE... | gtcal tap LAYERS SEQ THREADS IDS FILE...\n"); return 2; }
    out = stdout;
    setvbuf(out, NULL, _IOFBF, 1 << 22);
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
    if (strcmp(argv[1], "tap") || argc < 7) { fprintf(stderr, "refused: unknown mode %s\n", argv[1]); return 2; }
    int top = -1, seq = atoi(argv[3]), threads = atoi(argv[4]);
    for (char *s = argv[2]; *s; ) {
        int l = (int)strtol(s, &s, 10);
        if (l < 0 || l >= DF_MAX_LAYER) { fprintf(stderr, "refused: layer %d\n", l); return 3; }
        want[l] = 1; n_want++; if (l > top) top = l;
        if (*s == ',') s++; else if (*s) { fprintf(stderr, "refused: layers %s\n", argv[2]); return 3; }
    }
    if (top < 0 || seq < 1) return 2;
    FILE *f = fopen(argv[5], "r");
    if (!f) { fprintf(stderr, "refused: cannot read %s\n", argv[5]); return 3; }
    int32_t *tok = NULL; int n_tok = 0, cap = 0; long v;
    while (fscanf(f, "%ld", &v) == 1) {
        if (n_tok == cap) { cap = cap ? 2 * cap : 1 << 16; tok = (int32_t *)realloc(tok, sizeof *tok * (size_t)cap); }
        tok[n_tok++] = (int32_t)v;
    }
    fclose(f);
    df_model *m = df_model_load((const char **)(argv + 6), argc - 6, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    if (top >= m->n_layer) { fprintf(stderr, "refused: the model has %d layers\n", m->n_layer); return 3; }
    m->n_layer = top + 1;           /* later layers do not change the taps of these */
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
        for (int i = 0; i < seq; i++)
            if (df_step(c, tok[s0 + i], NULL)) { fprintf(stderr, "refused: step %d\n", s0 + i); return 3; }
        df_ctx_free(c);
        fprintf(stderr, "gtcal: %d of %d tokens\n", s0 + seq, n_tok);
    }
    df_model_free(m); free(tok);
    return fclose(out) != 0;
}
