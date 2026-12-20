/* Greedy generation for ask.sh. Read prompt IDs from stdin, write one answer ID per line.
 * The only prompt logits we need are the last position's.
 * PROMPT_COUNT 0: many prompts on one loaded model, one prompt a line of stdin; each is answered
 * alone from position 0, and its answer IDs go on one line, written as soon as it ends. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L     /* clock_gettime: a -std=c17 build hides it otherwise */
#endif
#include "df_card.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <time.h>

typedef struct { int vocab, next; } answer;

static void pick(void *user, int pos, const float *logits) {
    answer *a = user;
    int best = 0;
    (void)pos;
    for (int j = 1; j < a->vocab; j++) if (logits[j] > logits[best]) best = j;
    a->next = best;
}

static int number(const char *s) {
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || end == s || *end || n < 0 || n > INT_MAX) {
        fprintf(stderr, "refused: expected a nonnegative integer, got %s\n", s);
        exit(2);
    }
    return (int)n;
}

static double now(void) {
    struct timespec t;
#if defined(_WIN32)
    timespec_get(&t, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);     /* the wall clock jumps when a WSL guest resyncs it with its host */
#endif
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* The prompts of stdin, one a line of decimal IDs; blank lines are skipped. *max: the longest. */
static int lines(int32_t **ids_out, int **len_out, int *n_seq, int *max) {
    size_t cap = 1 << 16, n = 0, lcap = 256;
    int32_t *ids = malloc(cap * sizeof *ids);
    int *len = malloc(lcap * sizeof *len), q = 0, in_line = 0, c;
    long v = -1;
    *max = 0;
    if (!ids || !len) { fprintf(stderr, "refused: host memory\n"); return 1; }
    while ((c = getchar()) != EOF || v >= 0 || in_line) {
        if (c != EOF && isdigit(c)) {
            v = (v < 0 ? 0 : v) * 10 + (c - '0');
            if (v > INT_MAX) { fprintf(stderr, "refused: prompt ID out of range\n"); return 1; }
            continue;
        }
        if (c != EOF && c != '\n' && !isspace(c)) { fprintf(stderr, "refused: invalid ID in prompt %d\n", q + 1); return 1; }
        if (v >= 0) {
            if (n == cap && !(ids = realloc(ids, (cap *= 2) * sizeof *ids))) { fprintf(stderr, "refused: host memory\n"); return 1; }
            ids[n++] = (int32_t)v; v = -1; in_line++;
        }
        if ((c == '\n' || c == EOF) && in_line) {
            if ((size_t)q == lcap && !(len = realloc(len, (lcap *= 2) * sizeof *len))) { fprintf(stderr, "refused: host memory\n"); return 1; }
            len[q++] = in_line;
            if (in_line > *max) *max = in_line;
            in_line = 0;
        }
        if (c == EOF) break;
    }
    if (ferror(stdin) || !q) { fprintf(stderr, "refused: no prompt on stdin\n"); return 1; }
    *ids_out = ids; *len_out = len; *n_seq = q;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        fprintf(stderr, "usage: ask THREADS_OR_PTX PROMPT_COUNT MAX_TOKENS STOP1 STOP2 MODEL [TABLE] (PROMPT_COUNT 0: one prompt a line)\n");
        return 2;
    }
    int n = number(argv[2]), limit = number(argv[3]), stop1 = number(argv[4]), stop2 = number(argv[5]);
    int many = n == 0, n_seq = 1, *len = &n;
    int32_t *ids = NULL;
    if (many) { if (lines(&ids, &len, &n_seq, &n)) return 3; }
    else {
        ids = calloc((size_t)(n ? n : 1), sizeof *ids);
        if (!ids) { fprintf(stderr, "refused: host memory\n"); return 3; }
        char word[32];
        for (int i = 0; i < n; i++) {
            if (scanf("%31s", word) != 1) { fprintf(stderr, "refused: missing prompt ID\n"); return 3; }
            int next = getchar();
            if (next != EOF && !isspace((unsigned char)next)) { fprintf(stderr, "refused: invalid prompt ID\n"); return 3; }
            ids[i] = number(word);
        }
        if (scanf("%31s", word) != EOF || ferror(stdin)) { fprintf(stderr, "refused: invalid prompt length\n"); return 3; }
    }
    /* n: the longest prompt */
    if (!n || !limit || n > INT_MAX - (limit - 1)) { fprintf(stderr, "refused: invalid context size\n"); return 2; }
    int ctx = n + (limit - 1);

    char err[256];
    const char *paths[] = {argv[6], argv[7]};
#ifdef DF_CUDA
    df_model_direct(1);
#endif
    df_model *m = df_model_load(paths, argc - 6, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    answer a = {m->n_vocab, 0};
    /* DATUM_KV=N: the experiment --kv (an integer attention cache; 0 or unset binary32, the law). On a card the
       kernels must be built with the same DF_KV (ptx/kvN/df_fwd.ptx). */
    const char *kv_env = getenv("DATUM_KV");
    int kvf = kv_env ? number(kv_env) : 0;
    if (kvf) fprintf(stderr, "kv cache format %d (experiment, not the law)\n", kvf);
#if defined(DF_CUDA) || defined(DF_METAL)
    char name[128];
    if (df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN, DF_CARD_PAR, DF_CARD_FUSE) ||
        df_card_last_slots(df_card_prompt_batch(n)) || df_card_kv(kvf)) { fprintf(stderr, "refused: invalid card defaults\n"); return 3; }
#ifdef DF_CUDA
    df_card_host_release(1);
#endif
    df_card *c = df_card_new(m, ctx, argv[1], name, (int)sizeof name, NULL);
    int queued = df_card_graph(c, DF_CARD_GRAPH);
#ifdef DF_CUDA
    df_model_release_host(m);
#endif
    float *lg = df_card_logits(c);
    fprintf(stderr, "device %s%s\n", name, queued ? " (queued launches)" : "");
    double start = now();
#else
#ifdef DF_AVX2
    const df_kernels *k = &df_avx2;
#elif defined(DF_NEON)
    const df_kernels *k = &df_neon;
#elif defined(DF_SCALAR)
    const df_kernels *k = &df_ref;
#else
#error Build with DF_CUDA, DF_METAL, DF_AVX2, DF_NEON or DF_SCALAR
#endif
    int threads = number(argv[1]);
    if (!threads) { fprintf(stderr, "refused: expected a positive thread count\n"); return 2; }
    df_ctx *c = NULL;
    float *lg = calloc((size_t)m->n_vocab, sizeof *lg);
    if (!lg) { fprintf(stderr, "refused: host memory\n"); return 3; }
    fprintf(stderr, "device CPU (%s, %d threads)\n", k->name, threads);
    double start = now();
#endif
    int bad = 0;
    const int32_t *p = ids;
    for (int q = 0; q < n_seq && !bad; p += len[q++]) {    /* each prompt alone, from position 0 */
        double t0 = now();
        int np = len[q], i = 0;
#if defined(DF_CUDA) || defined(DF_METAL)
        df_card_reset(c);
        bad = df_card_prefill(c, p, np, np - 1, pick, &a);
#else
        if (c) df_ctx_free(c);
        if (!(c = df_ctx_new(m, k, ctx, threads))) { fprintf(stderr, "refused: host memory\n"); return 3; }
        df_ctx_kv(c, kvf);
        bad = df_prefill(c, p, np, np - 1, pick, &a);
#endif
        for (; !bad; i++) {
            printf(many ? (i ? " %d" : "%d") : "%d\n", a.next);
            if (i + 1 == limit || a.next == stop1 || a.next == stop2) break;
#if defined(DF_CUDA) || defined(DF_METAL)
            bad = df_card_step(c, a.next, lg);
#else
            bad = df_step(c, a.next, lg);
#endif
            if (!bad) pick(&a, np + i, lg);
        }
        if (many && !bad) {
            if (putchar('\n') == EOF || fflush(stdout)) { fprintf(stderr, "refused: cannot write answer IDs\n"); return 3; }
            fprintf(stderr, "prompt %d: %d ids, %d answer ids, %.3f s\n", q + 1, np, i + 1, now() - t0);
        }
    }
    double elapsed = now() - start;
#if defined(DF_CUDA) || defined(DF_METAL)
    df_card_free(c);
#else
    free(lg);
    if (c) df_ctx_free(c);
#endif
    df_model_free(m);
    free(ids);
    if (many) free(len);
    if (bad) { fprintf(stderr, "refused: forward pass failed\n"); return 3; }
    if (fflush(stdout) || ferror(stdout)) { fprintf(stderr, "refused: cannot write answer IDs\n"); return 3; }
    fprintf(stderr, "wall time %.3f s\n", elapsed);
    return 0;
}
