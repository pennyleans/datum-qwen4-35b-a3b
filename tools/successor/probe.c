/* Private qualification only. One model load, fresh state per row.
 * Input: number of prompt IDs, output budget (zero for likelihood), then the IDs.
 * A negative budget requests a fixed length even across stop tokens. */
#define _POSIX_C_SOURCE 200809L
#include "df_card.h"
#include <math.h>
#include <stdlib.h>
#include <time.h>

static void check(int good, const char *what) {
    if (!good) { fprintf(stderr, "refused: %s\n", what); exit(3); }
}
static int number(const char *s) {
    char *end;
    long n = strtol(s, &end, 10);
    check(end != s && !*end && n >= -1048576 && n <= 1048576, "integer");
    return (int)n;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
typedef struct {
    int vocab, n, count, hit, next, loss;
    int32_t *ids;
    double sum;
    unsigned char digest[32];
} score;

static void receive(void *arg, int pos, const float *z) {
    score *s = arg;
    check(pos == (s->loss ? s->count : s->n - 1) && pos < s->n, "position order");
    ++s->count;
    int best = 0;
    for (int i = 0; i < s->vocab; ++i) {
        check(isfinite(z[i]), "non-finite logit");
        if (z[i] > z[best]) best = i;
    }
    s->next = best;
    if (pos == s->n - 1) {
        df_sha256(z, sizeof(float) * s->vocab, s->digest);
        return;
    }
    int truth = s->ids[pos + 1];
    double mass = 0;
    for (int i = 0; i < s->vocab; ++i) mass += exp((double)z[i] - z[best]);
    s->sum += log(mass) + ((double)z[best] - z[truth]);
    s->hit += best == truth;
}

int main(int argc, char **argv) {
    if (argc < 9 || argc > 10) {
        fprintf(stderr, "probe THREADS_OR_PTX KV CTX BATCH STOP1 STOP2 LOSS_ONLY MODEL [TABLE]\n");
        return 2;
    }
    int fmt = number(argv[2]), ctx = number(argv[3]), batch = number(argv[4]);
    int stop = number(argv[5]), eos = number(argv[6]), loss = number(argv[7]);
    check(ctx > 0 && batch > 0 && (loss == 0 || loss == 1) && (fmt == 0 || fmt == 8), "options");
    char err[256];
#ifdef DF_CUDA
    df_model_direct(1);
#endif
    const char *paths[] = {argv[8], argv[9]};
    df_model *m = df_model_load(paths, argc - 8, err, sizeof err);
    check(m != NULL, err);
    int32_t *ids = malloc(sizeof *ids * ctx), *out = malloc(sizeof *out * (ctx + 1));
    check(ids && out, "tokens");
#if defined(DF_CUDA) || defined(DF_METAL)
    check(!df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN,
                           DF_CARD_PAR, DF_CARD_FUSE) && !df_card_kv(fmt), "card defaults");
    check(!(loss ? df_card_slots(batch) : df_card_last_slots(batch)), "batch");
#ifdef DF_CUDA
    df_card_host_release(1);
#endif
    char name[128];
    uint8_t sha[32];
    df_card *c = df_card_new(m, ctx, argv[1], name, sizeof name, sha);
    int queued = df_card_graph(c, DF_CARD_GRAPH);
    fprintf(stderr, "device %s, queued %d\n", name, queued);
#ifdef DF_CUDA
    df_model_release_host(m);
#endif
#else
    int threads = number(argv[1]);
    check(threads > 0, "threads");
    df_ctx *c = df_ctx_new(m, &df_avx2, ctx, threads);
    check(c != NULL, "CPU context");
    df_ctx_kv(c, fmt);
    float *lg = malloc(m->n_vocab * sizeof *lg);
    check(lg != NULL, "CPU logits");
#endif
    int rows = 0;
    char word[32];
    while (scanf("%31s", word) == 1) {
        int n = number(word);
        check(scanf("%31s", word) == 1, "missing budget");
        int budget = number(word), limit = abs(budget);
        check(n > 0 && n <= ctx && limit <= ctx - n + 1 &&
              (loss ? n >= 2 && budget == 0 : budget != 0), "length or mode");
        for (int j = 0; j < n; ++j) {
            check(scanf("%31s", word) == 1, "short row");
            ids[j] = number(word);
            check(ids[j] >= 0 && ids[j] < m->n_vocab, "token");
        }
        score s = {.vocab=m->n_vocab, .n=n, .ids=ids, .loss=loss};
        double t = now();
#if defined(DF_CUDA) || defined(DF_METAL)
        df_card_reset(c);
        check(!df_card_prefill(c, ids, n, loss ? 0 : n-1, receive, &s), "card prefill");
#else
        df_ctx_reset(c);
        check(!df_prefill(c, ids, n, loss ? 0 : n-1, receive, &s), "CPU prefill");
#endif
        check(s.count == (loss ? n : 1), "missing logits");
        double p = now();
        int k = 0;
        while (k < limit) {
            out[k++] = s.next;
            if (k == limit || (budget > 0 && (s.next == stop || s.next == eos))) break;
#if defined(DF_CUDA) && !defined(DF_LIVE_TRACE)
            check(!df_card_step_id(c, out[k-1], &s.next), "card decode");
#else
#if defined(DF_METAL) || defined(DF_CUDA)
            float *lg = df_card_logits(c);
            check(!df_card_step(c, out[k-1], lg), "Metal decode");
#else
            check(!df_step(c, out[k-1], lg), "CPU decode");
#endif
#ifdef DF_LIVE_TRACE
            uint8_t digest[32];
            char hex[65];
            df_sha256(lg, sizeof(float) * s.vocab, digest);
            df_hex(digest, 32, hex);
            fprintf(stderr,"decode %d %d %s\n",rows,k,hex);
#endif
            s.next = 0;
            for (int j = 1; j < s.vocab; ++j) if (lg[j] > lg[s.next]) s.next = j;
#endif
            check(s.next >= 0 && s.next < s.vocab, "bad pick");
        }
        double end = now();
        char hex[65], prompt[65];
        df_hex(s.digest, 32, hex);
        df_sha256(ids, sizeof *ids * n, s.digest);
        df_hex(s.digest, 32, prompt);
        printf("{\"row\":%d,\"prompt\":\"%s\",\"last\":\"%s\",\"n\":%d,\"budget\":%d,"
               "\"prefill_s\":%.9f,\"decode_s\":%.9f,\"loss_sum\":%.17g,\"hits\":%d,\"ids\":[",
               rows++, prompt, hex, n, budget, p-t, end-p, s.sum, s.hit);
        for (int j = 0; j < k; ++j) printf("%s%d", j ? "," : "", out[j]);
        check(puts("]}") >= 0 && !fflush(stdout), "write");
    }
    check(!ferror(stdin) && rows > 0, "empty or broken input");
#if defined(DF_CUDA) || defined(DF_METAL)
#ifdef DF_CUDA
    df_card_report(c,stderr);
#endif
    df_card_free(c);
#else
    df_ctx_free(c);
    free(lg);
#endif
    free(out);
    free(ids);
    df_model_free(m);
    return 0;
}
