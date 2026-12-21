/* Generation for ask.sh. Read prompt IDs from stdin, write one answer ID per line.
 * The only prompt logits we need are the last position's.
 * PROMPT_COUNT 0: many prompts on one loaded model, one prompt a line of stdin; each is answered
 * alone from position 0, and its answer IDs go on one line, written as soon as it ends.
 * Greedy (L-7) unless leading flags --temp T [--top-k K] [--top-p P] [--seed S] ask for df_sample;
 * prompt q (from 0) of PROMPT_COUNT 0 draws with seed S + q, so each answer is the one it gets alone.
 * --seeds FILE (PROMPT_COUNT 0): prompt q draws with the seed on line q of FILE instead, so prompts from
 * different runs (a longer budget for some answers, say) share one load and still draw as they did alone.
 * --answers FILE (PROMPT_COUNT 0): line q of FILE is an answer drawn earlier for prompt q with the same sampler
 * and seed, by this model or another (a mod in front, say). Its IDs are fed CHUNK at a time (--chunk, 256), each
 * position's pick checked against the next recorded ID; from the first that differs the answer is drawn as usual.
 * The L-7 key is the position and a pass gives the bytes of steps, so the output is the plain run's, byte for byte.
 * --first (with --answers): draw nothing; feed each recorded answer whole and print per prompt the index of its
 * first ID this model picks otherwise (-1: none), how many such IDs, the recorded length, and with --watch ID the
 * index of the first position where this model picks ID and the answer has another (-1: none) and how many. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L     /* clock_gettime: a -std=c17 build hides it otherwise */
#endif
#include "df_card.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int vocab, next; const df_sampler *s; } answer;

static void pick(void *user, int pos, const float *logits) {
    answer *a = user;
    a->next = df_sample(a->s, logits, a->vocab, pos + 1);
}

/* --answers: each fed position's pick against the recorded answer (index t = pos - np + 1 of it) */
typedef struct { answer *a; const int32_t *rec; int nr, np, watch, miss, miss_id, n_miss, w_first, n_watch; } replay;

static void check(void *user, int pos, const float *logits) {
    replay *r = user;
    int t = pos - r->np + 1;
    pick(r->a, pos, logits);
    if (t >= r->nr) return;
    if (r->a->next != r->rec[t]) { if (r->miss < 0) { r->miss = t; r->miss_id = r->a->next; } r->n_miss++; }
    if (r->a->next == r->watch && r->rec[t] != r->watch) { if (r->w_first < 0) r->w_first = t; r->n_watch++; }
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

/* Lines of decimal IDs from f (the prompts of stdin, or --answers); blank lines are skipped. *max: the longest. */
static int lines(FILE *f, int32_t **ids_out, int **len_out, int *n_seq, int *max) {
    size_t cap = 1 << 16, n = 0, lcap = 256;
    int32_t *ids = malloc(cap * sizeof *ids);
    int *len = malloc(lcap * sizeof *len), q = 0, in_line = 0, c;
    long v = -1;
    *max = 0;
    if (!ids || !len) { fprintf(stderr, "refused: host memory\n"); return 1; }
    while ((c = getc(f)) != EOF || v >= 0 || in_line) {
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
    if (ferror(f) || !q) { fprintf(stderr, "refused: no ID lines\n"); return 1; }
    *ids_out = ids; *len_out = len; *n_seq = q;
    return 0;
}

/* --seeds FILE: one decimal seed (0 .. 2^64 - 1) a line, as many lines as prompts */
static uint64_t *seeds(const char *path, int n_seq) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "refused: cannot open --seeds %s\n", path); return NULL; }
    uint64_t *s = calloc((size_t)n_seq, sizeof *s);
    char line[64];
    int q = 0, ok = s != NULL;
    while (ok && fgets(line, sizeof line, f)) {
        char *e = line + strcspn(line, "\r\n");
        if (e == line) continue;                        /* blank lines are skipped, as in the prompts */
        *e = 0;
        df_sampler t = DF_SAMPLER_INIT;
        ok = q < n_seq && df_sampler_flag(&t, "--seed", line) == 1;
        if (ok) s[q++] = t.seed;
    }
    fclose(f);
    if (!ok || q != n_seq) { fprintf(stderr, "refused: --seeds %s needs one seed a line for each of the %d prompts\n", path, n_seq); free(s); return NULL; }
    return s;
}

int main(int argc, char **argv) {
    df_sampler smp = DF_SAMPLER_INIT;
    const char *seed_file = NULL, *ans_file = NULL;
    int r, first = 0, chunk = 256, watch = -1;
    for (;;) {
        if (argc > 1 && !strcmp(argv[1], "--first")) { first = 1; argv[1] = argv[0]; argv++; argc--; continue; }   /* no value */
        if (argc <= 2) break;
        if ((r = df_sampler_flag(&smp, argv[1], argv[2])) < 0) { fprintf(stderr, "refused: %s %s (--seed 0 .. 2^64 - 1, --temp 0 .. 16, --top-k 1 .. %d, --top-p above 0 up to 1, at most 6 decimals)\n", argv[1], argv[2], DF_TOP_K_MAX); return 2; }
        if (r) ;
        else if (!strcmp(argv[1], "--seeds")) seed_file = argv[2];
        else if (!strcmp(argv[1], "--answers")) ans_file = argv[2];
        else if (!strcmp(argv[1], "--chunk")) { chunk = number(argv[2]); if (chunk < 1 || chunk > 1024) { fprintf(stderr, "refused: --chunk 1 .. 1024\n"); return 2; } }
        else if (!strcmp(argv[1], "--watch")) watch = number(argv[2]);
        else break;
        argv[2] = argv[0]; argv += 2; argc -= 2;
    }
    if (argc < 7 || argc > 6 + DF_MAX_MOD + 2) {
        fprintf(stderr, "usage: ask [--temp T] [--top-k K] [--top-p P] [--seed S | --seeds FILE] [--answers FILE [--chunk C] [--first [--watch ID]]] THREADS_OR_PTX PROMPT_COUNT MAX_TOKENS STOP1 STOP2 [MOD ...] MODEL [TABLE] (PROMPT_COUNT 0: one prompt a line)\n");
        return 2;
    }
    int n = number(argv[2]), limit = number(argv[3]), stop1 = number(argv[4]), stop2 = number(argv[5]);
    int many = n == 0, n_seq = 1, *len = &n;
    int32_t *ids = NULL;
    if ((seed_file || ans_file) && !many) { fprintf(stderr, "refused: --seeds and --answers need PROMPT_COUNT 0 (one prompt a line)\n"); return 2; }
    if ((first || watch >= 0) && !ans_file) { fprintf(stderr, "refused: --first and --watch need --answers\n"); return 2; }
    if (many) { if (lines(stdin, &ids, &len, &n_seq, &n)) return 3; }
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
    uint64_t *seed = NULL;
    if (seed_file && !(seed = seeds(seed_file, n_seq))) return 2;
    int32_t *rec_ids = NULL;
    int *rec_len = NULL, n_rec = 0, rec_max = 0;
    if (ans_file) {
        FILE *f = fopen(ans_file, "r");
        int bad_f = !f || lines(f, &rec_ids, &rec_len, &n_rec, &rec_max);
        if (f) fclose(f);
        if (bad_f || n_rec != n_seq) { fprintf(stderr, "refused: --answers %s needs one answer a line for each of the %d prompts\n", ans_file, n_seq); return 2; }
    }
    /* n: the longest prompt */
    if (!n || !limit || n > INT_MAX - (limit - 1)) { fprintf(stderr, "refused: invalid context size\n"); return 2; }
    int ctx = n + (limit - 1);

    char err[256];
#ifdef DF_CUDA
    df_model_direct(1);
#endif
    df_model *m = df_model_load((const char **)(argv + 6), argc - 6, err, sizeof err);   /* mods (L-9), the model, its table */
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    df_sampler sq = smp;
    answer a = {m->n_vocab, 0, smp.temp > 0.0f ? &sq : NULL};
    if (a.s) fprintf(stderr, "sampler: seed %llu, temp %.9g, top-k %d, top-p %u millionths\n", (unsigned long long)smp.seed, (double)smp.temp, smp.top_k, (unsigned)smp.top_p);
#if defined(DF_CUDA) || defined(DF_METAL)
    char name[128];
    if (df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN, DF_CARD_PAR, DF_CARD_FUSE) ||
        (ans_file ? df_card_slots(chunk) : df_card_last_slots(df_card_prompt_batch(n)))) { fprintf(stderr, "refused: invalid card defaults\n"); return 3; }
#ifdef DF_CUDA
    df_card_host_release(1);
#endif
    df_card *c = df_card_new(m, ctx, argv[1], name, (int)sizeof name, NULL);
    int queued = df_card_graph(c, DF_CARD_GRAPH);
    if (ans_file && df_card_keep(c, 1)) { fprintf(stderr, "refused: card memory for a checkpoint\n"); return 3; }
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
#if defined(DF_CUDA) || defined(DF_METAL)
#define PREFILL df_card_prefill
#define SAVE df_card_save
#define BACK df_card_back
#else
#define PREFILL df_prefill
#define SAVE df_ctx_save
#define BACK df_ctx_back
#endif
    int bad = 0;
    const int32_t *p = ids, *rec = rec_ids;
    for (int q = 0; q < n_seq && !bad; p += len[q], rec += ans_file ? rec_len[q] : 0, q++) {    /* each prompt alone, from position 0 */
        double t0 = now();
        int np = len[q], i = 0, nr = 0, done = 0, kept = 0;
        sq.seed = seed ? seed[q] : smp.seed + (uint64_t)q;
#if defined(DF_CUDA) || defined(DF_METAL)
        df_card_reset(c);
#else
        if (c) df_ctx_free(c);
        if (!(c = df_ctx_new(m, k, ctx, threads)) || (ans_file && df_ctx_keep(c, 1))) { fprintf(stderr, "refused: host memory\n"); return 3; }
#endif
        if (!ans_file) bad = PREFILL(c, p, np, np - 1, pick, &a);
        else {
            /* the recorded answer up to its first stop, at most MAX_TOKENS; ends: the plain run stopped where it does */
            nr = rec_len[q];
            for (int t = 0; t < nr; t++) if (rec[t] == stop1 || rec[t] == stop2) { nr = t + 1; break; }
            if (nr > limit) nr = limit;
            int ends = rec[nr - 1] == stop1 || rec[nr - 1] == stop2 || nr == limit, feed = ends ? nr - 1 : nr;
            replay rp = {&a, rec, nr, np, watch, -1, 0, 0, -1, 0};
            bad = PREFILL(c, p, np, np - 1, check, &rp);
            for (int f = 0; !bad && (first || rp.miss < 0) && f < feed; ) {
                int e = feed - f > chunk ? f + chunk : feed;
                if (!first) bad = SAVE(c, 0);
                if (!bad) bad = PREFILL(c, rec + f, e - f, 0, check, &rp);
                if (!bad && !first && rp.miss >= 0 && rp.miss < e) {  /* back to f, then feed up to the first ID that differs */
                    bad = BACK(c, 0) || PREFILL(c, rec + f, rp.miss - f, rp.miss - f - 1, pick, &a);
                    if (!bad && a.next != rp.miss_id) { fprintf(stderr, "refused: prompt %d: the pick at %d changed on a second pass\n", q + 1, rp.miss); return 3; }
                }
                f = e;
            }
            if (bad) break;
            if (first) {
                if (watch >= 0) printf("%d %d %d %d %d\n", rp.miss, rp.n_miss, nr, rp.w_first, rp.n_watch);
                else printf("%d %d %d\n", rp.miss, rp.n_miss, nr);
                if (fflush(stdout)) { fprintf(stderr, "refused: cannot write answer IDs\n"); return 3; }
                fprintf(stderr, "prompt %d: %d ids, %d recorded, first change %d, %.3f s\n", q + 1, np, nr, rp.miss, now() - t0);
                continue;
            }
            i = kept = rp.miss < 0 ? nr : rp.miss;           /* the recorded IDs this model draws too */
            for (int t = 0; t < i; t++) printf(t ? " %d" : "%d", rec[t]);
            if (rp.miss < 0 && ends) { done = 1; i = nr - 1; }   /* the plain run printed these and stopped */
        }
        for (; !bad && !done; i++) {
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
            if (ans_file) fprintf(stderr, "prompt %d: %d ids, %d answer ids, %d kept of %d recorded, %.3f s\n", q + 1, np, i + 1, kept, nr, now() - t0);
            else fprintf(stderr, "prompt %d: %d ids, %d answer ids, %.3f s\n", q + 1, np, i + 1, now() - t0);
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
    free(seed);
    free(rec_ids);
    free(rec_len);
    if (many) free(len);
    if (bad) { fprintf(stderr, "refused: forward pass failed\n"); return 3; }
    if (fflush(stdout) || ferror(stdout)) { fprintf(stderr, "refused: cannot write answer IDs\n"); return 3; }
    fprintf(stderr, "wall time %.3f s\n", elapsed);
    return 0;
}
