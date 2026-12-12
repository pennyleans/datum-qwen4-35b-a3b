/* M2 harness: the CPU forward pass under the law.
 * usage: m2 [--backend ref|avx2|neon] [--threads N] [--ctx N] --ids FILE [--logits OUT] [--last]
 *           [--greedy N] [--stop ID] [--prefill] [--tap NAME] MODEL.gguf [MORE.gguf ...]
 * --ids     text file of token ids separated by white space
 * --logits  write the binary32 logits of every fed position (or only the last with --last)
 * --greedy  after the prompt, generate N tokens by argmax (L-7: lower id wins a tie)
 * --stop    end the generation after a step that picks this token id (repeatable, up to 8)
 * --prefill feed the prompt layer by layer (df_prefill) instead of token by token; same digest
 * --tap     print a SHA-256 per layer for the named intermediate vector (repeatable)
 * --edition 1  not a law run: the float form of L-5 edition 1 on coded weights (for comparisons)
 * --edition 3  not a law run: the draft of edition 3 (df_int3_matvec in df_ref.c), for the quality check
 * --dump    write every intermediate vector to a file (text line "pos name-layer n", then n binary32)
 * Prints one SHA-256 over all logits computed, so two machines compare by one line.
 * The time printed is wall time over the steps and is not part of the result. */
#define _CRT_SECURE_NO_WARNINGS 1   /* MSVC: plain fopen and fscanf are intended */
#include "df_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *taps[16]; static int n_taps;
static FILE *dumpf;
static void tap(void *user, const char *name, int layer, const float *x, int n) {
    if (dumpf) {
        if (layer >= 0) fprintf(dumpf, "%d %s-%d %d\n", *(int *)user, name, layer, n);
        else fprintf(dumpf, "%d %s %d\n", *(int *)user, name, n);
        fwrite(x, 4, (size_t)n, dumpf); fputc('\n', dumpf);
    }
    for (int i = 0; i < n_taps; i++) if (!strcmp(taps[i], name)) {
        uint8_t d[32]; char hex[65];
        df_sha256(x, (size_t)n * 4, d); df_hex(d, 32, hex);
        printf("tap pos %d %s %d n %d %s\n", *(int *)user, name, layer, n, hex);
    }
}
typedef struct { uint8_t chain[64]; FILE *lo; const int32_t *tok; int n_vocab, n_tok, next, cur; } sink_t;
/* running digest: SHA-256 chain over each logits vector */
static void sink(void *user, int pos, const float *lg) {
    sink_t *k = (sink_t *)user;
    df_sha256(lg, (size_t)k->n_vocab * 4, k->chain + 32);
    df_sha256(k->chain, 64, k->chain);
    if (k->lo) fwrite(lg, 4, (size_t)k->n_vocab, k->lo);
    int best = 0;
    for (int j = 1; j < k->n_vocab; j++) if (lg[j] > lg[best]) best = j;
    if (pos >= k->n_tok - 1) printf("pos %d token %d -> argmax %d (%.9g)\n", pos, pos < k->n_tok ? (int)k->tok[pos] : k->cur, best, (double)lg[best]);
    k->next = k->cur = best;
}
static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int main(int argc, char **argv) {
    const char *backend = "ref", *ids = NULL, *lout = NULL, *paths[8];
    int threads = 1, n_ctx = 0, last = 0, greedy = 0, np = 0, prefill = 0, stop[8], n_stop = 0, edition = 2, dump_asked = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids = argv[++i];
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) lout = argv[++i];
        else if (!strcmp(argv[i], "--greedy") && i + 1 < argc) greedy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stop") && i + 1 < argc && n_stop < 8) stop[n_stop++] = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tap") && i + 1 < argc && n_taps < 16) taps[n_taps++] = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) { dumpf = fopen(argv[++i], "wb"); dump_asked = 1; }
        else if (!strcmp(argv[i], "--edition") && i + 1 < argc) edition = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--last")) last = 1;
        else if (!strcmp(argv[i], "--prefill")) prefill = 1;
        else if (np < 8) paths[np++] = argv[i];
    }
    if (!ids || np == 0) { fprintf(stderr, "usage: m2 [--backend B] [--threads N] [--ctx N] --ids FILE [--logits OUT] [--last] [--greedy N] [--stop ID] [--tap NAME] MODEL.gguf [MORE.gguf]\n"); return 2; }
    const df_kernels *K = &df_ref;
#ifdef DF_AVX2
    if (!strcmp(backend, "avx2")) K = &df_avx2;
#endif
#ifdef DF_NEON
    if (!strcmp(backend, "neon")) K = &df_neon;
#endif
    if (strcmp(backend, K->name)) { fprintf(stderr, "refused: backend %s is not in this build\n", backend); return 3; }

    int32_t *tok = NULL; int n_tok = 0, cap = 0;
    FILE *f = fopen(ids, "r");
    if (!f) { fprintf(stderr, "refused: cannot read %s\n", ids); return 3; }
    long v;
    while (fscanf(f, "%ld", &v) == 1) {
        if (n_tok == cap) { cap = cap ? 2 * cap : 1024; tok = (int32_t *)realloc(tok, sizeof *tok * (size_t)cap); }
        if (v < 0 || v > 0x7fffffffL) { fprintf(stderr, "refused: token id %ld in %s is out of range\n", v, ids); return 3; }
        tok[n_tok++] = (int32_t)v;
    }
    /* the loop must have ended at the end of the file, not at a byte that is no number */
    if (!feof(f) || ferror(f)) { fprintf(stderr, "refused: %s holds something other than token ids and white space after id %d\n", ids, n_tok); return 3; }
    fclose(f);
    if (n_tok == 0) { fprintf(stderr, "refused: no token ids in %s\n", ids); return 3; }

    char err[256];
    df_model *m = df_model_load(paths, np, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    if (n_ctx <= 0) n_ctx = n_tok + greedy;
    df_ctx *c = df_ctx_new(m, K, n_ctx, threads);
    if (edition < 1 || edition > 3) { fprintf(stderr, "refused: --edition takes 1, 2 or 3\n"); return 3; }
    if (edition == 3) { df_ctx_edition3(c, 1); printf("EDITION 3 (draft): one integer per output on coded weights; not a law run\n"); }
    if (edition == 1) { df_ctx_edition1(c, 1); printf("EDITION 1: float form on coded weights; not a law run\n"); }
    int pos = 0;
    df_ctx_tap(c, n_taps || dumpf ? tap : NULL, &pos);
    float *lg = (float *)malloc(sizeof(float) * (size_t)m->n_vocab);
    FILE *lo = lout ? fopen(lout, "wb") : NULL;
    if (lout && !lo) { fprintf(stderr, "refused: cannot write %s\n", lout); return 3; }
    if (dump_asked && !dumpf) { fprintf(stderr, "refused: cannot write the --dump file\n"); return 3; }
    printf("backend %s, %d layers, n_embd %d, vocab %d, %d prompt tokens\n", K->name, m->n_layer, m->n_embd, m->n_vocab, n_tok);

    if (prefill && (n_taps || dumpf)) { fprintf(stderr, "refused: --prefill does not take --tap or --dump\n"); return 3; }
    sink_t k; memset(&k, 0, sizeof k); k.lo = lo; k.tok = tok; k.n_vocab = m->n_vocab; k.n_tok = n_tok;
    char hex[65];
    double t0 = now();
    int total = n_tok + greedy, i0 = 0;
    if (prefill) {
        if (df_prefill(c, tok, n_tok, last ? n_tok - 1 : 0, sink, &k)) { fprintf(stderr, "refused: prefill of %d tokens\n", n_tok); return 3; }
        i0 = n_tok;
        for (int j = 0; j < n_stop; j++) if (k.next == stop[j]) total = n_tok;
    }
    for (int i = i0; i < total; i++) {
        int32_t t = i < n_tok ? tok[i] : k.next;
        int want = !last || i >= n_tok - 1;
        pos = i;
        if (df_step(c, t, want ? lg : NULL)) { fprintf(stderr, "refused: step %d (token %d)\n", i, (int)t); return 3; }
        if (want) sink(&k, i, lg);
        if (i >= n_tok - 1) for (int j = 0; j < n_stop; j++) if (k.next == stop[j]) total = i + 1;
    }
    double dt = now() - t0;
    df_hex(k.chain, 32, hex);
    printf("logits digest %s\n", hex);
    printf("wall time %.2f s, %d steps, %.2f tok/s\n", dt, total, dt > 0 ? total / dt : 0.0);
    if (dumpf) { int e = ferror(dumpf); if (fclose(dumpf) != 0 || e) { fprintf(stderr, "refused: the --dump file was not written whole\n"); return 1; } }
    df_ctx_free(c); df_model_free(m); free(lg); free(tok);
    if (lo) { int e = ferror(lo); if (fclose(lo) != 0 || e) { fprintf(stderr, "refused: the logits file was not written whole\n"); return 1; } }
#ifdef DF_ED3_STATS
    if (edition == 3) {
        extern long long df_ed3_r[41];
        long long n = 0;
        for (int i = 0; i < 41; i++) n += df_ed3_r[i];
        printf("edition 3 runs %lld, empty %lld; share by G - g:", n, df_ed3_r[40]);
        for (int i = 0; i < 40; i++) if (df_ed3_r[i]) printf(" %d:%.5f", i, (double)df_ed3_r[i] / (double)n);
        printf("\n");
    }
#endif
    return 0;
}
