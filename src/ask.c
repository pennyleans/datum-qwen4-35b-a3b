/* Greedy generation for ask.sh. Read prompt IDs from stdin, write one answer ID per line.
 * The only prompt logits we need are the last position's. */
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
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        fprintf(stderr, "usage: ask THREADS_OR_PTX PROMPT_COUNT MAX_TOKENS STOP1 STOP2 MODEL [TABLE]\n");
        return 2;
    }
    int n = number(argv[2]), limit = number(argv[3]), stop1 = number(argv[4]), stop2 = number(argv[5]);
    if (!n || !limit || n > INT_MAX - (limit - 1)) { fprintf(stderr, "refused: invalid context size\n"); return 2; }
    int ctx = n + (limit - 1);
    int32_t *ids = calloc((size_t)n, sizeof *ids);
    if (!ids) { fprintf(stderr, "refused: host memory\n"); return 3; }
    char word[32];
    for (int i = 0; i < n; i++) {
        if (scanf("%31s", word) != 1) { fprintf(stderr, "refused: missing prompt ID\n"); return 3; }
        int next = getchar();
        if (next != EOF && !isspace((unsigned char)next)) { fprintf(stderr, "refused: invalid prompt ID\n"); return 3; }
        ids[i] = number(word);
    }
    if (scanf("%31s", word) != EOF || ferror(stdin)) { fprintf(stderr, "refused: invalid prompt length\n"); return 3; }

    char err[256];
    const char *paths[] = {argv[6], argv[7]};
    df_model *m = df_model_load(paths, argc - 6, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    answer a = {m->n_vocab, 0};
#if defined(DF_CUDA) || defined(DF_METAL)
    char name[128];
    if (df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN, DF_CARD_PAR, DF_CARD_FUSE) ||
        df_card_last_slots(df_card_prompt_batch(n))) { fprintf(stderr, "refused: invalid card defaults\n"); return 3; }
    df_card *c = df_card_new(m, ctx, argv[1], name, (int)sizeof name, NULL);
    int queued = df_card_graph(c, DF_CARD_GRAPH);
    float *lg = df_card_logits(c);
    fprintf(stderr, "device %s%s\n", name, queued ? " (queued launches)" : "");
    double start = now();
    int bad = df_card_prefill(c, ids, n, n - 1, pick, &a);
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
    df_ctx *c = df_ctx_new(m, k, ctx, threads);
    float *lg = calloc((size_t)m->n_vocab, sizeof *lg);
    if (!lg) { fprintf(stderr, "refused: host memory\n"); return 3; }
    fprintf(stderr, "device CPU (%s, %d threads)\n", k->name, threads);
    double start = now();
    int bad = df_prefill(c, ids, n, n - 1, pick, &a);
#endif
    for (int i = 0; !bad; i++) {
        printf("%d\n", a.next);
        if (i + 1 == limit || a.next == stop1 || a.next == stop2) break;
#if defined(DF_CUDA) || defined(DF_METAL)
        bad = df_card_step(c, a.next, lg);
#else
        bad = df_step(c, a.next, lg);
#endif
        if (!bad) pick(&a, n + i, lg);
    }
    double elapsed = now() - start;
#if defined(DF_CUDA) || defined(DF_METAL)
    df_card_free(c);
#else
    free(lg);
    df_ctx_free(c);
#endif
    df_model_free(m);
    free(ids);
    if (bad) { fprintf(stderr, "refused: forward pass failed\n"); return 3; }
    if (fflush(stdout) || ferror(stdout)) { fprintf(stderr, "refused: cannot write answer IDs\n"); return 3; }
    fprintf(stderr, "wall time %.3f s\n", elapsed);
    return 0;
}
