/* A short control on the five frozen prompt tokens. We check every logit
 * in the first pass. Timed passes request only the last prompt row. */
#include "projections.h"
#include <time.h>

enum { PROMPT = 5, STEPS = 27, TOTAL = PROMPT + STEPS };

static double now_s(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct {
    float *all, *last;
    int n, next_pos;
} Output;

static void record(void *user, int pos, const float *lg) {
    Output *o = user;
    if (pos != o->next_pos++ || pos >= TOTAL) fail("invalid control position");
    o->last = o->all + (size_t)pos*o->n;
    if (lg != o->last) memcpy(o->last, lg, o->n*sizeof(float));
}

static int32_t greedy(const Output *o) {
    int32_t best = 0;
    for (int i = 1; i < o->n; i++) if (o->last[i] > o->last[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc != 6) fail("expected SHADER PIN IDS MODEL ENGRAM");
    setvbuf(stdout, NULL, _IONBF, 0);
    int32_t ids[PROMPT], tokens[STEPS+1];
    FILE *f = fopen(argv[3], "r");
    if (!f) fail("prompt file");
    for (int i = 0; i < PROMPT; i++)
        if (fscanf(f, "%" SCNd32, ids+i) != 1) fail("short prompt");
    if (fscanf(f, " %*c") != EOF) fail("long prompt");
    fclose(f);
    df_kernels k = vk_projections(argv[1]);
    if (audit) fail("disable VK_AUDIT for timing");
    const char *paths[] = {argv[4], argv[5]};
    char error[512];
    df_model *m = df_model_load(paths, 2, error, sizeof error);
    if (!m) fail(error);
    df_ctx *ctx = df_ctx_new(m, &k, 512, 1);
    Output o = {.n=m->n_vocab, .all=malloc((size_t)TOTAL*m->n_vocab*sizeof(float))};
    if (!ctx || !o.all) fail("control context");
    uint8_t reference[TOTAL][32];
    for (int pass = 0; pass <= 3; pass++) {
        df_ctx_reset(ctx);
        o.next_pos = pass ? PROMPT-1 : 0;
        int from = o.next_pos;
        double start = now_s();
        if (df_prefill(ctx, ids, PROMPT, o.next_pos, record, &o) || o.next_pos != PROMPT)
            fail("prefill");
        double split = now_s();
        for (int i = 0; i <= STEPS; i++) {
            int32_t id = greedy(&o);
            if (!pass) tokens[i] = id;
            else if (id != tokens[i]) fail("control repeat mismatch");
            if (i == STEPS) break;
            float *row = o.all + (size_t)(PROMPT+i)*o.n;
            if (df_step(ctx, id, row)) fail("decode");
            record(&o, PROMPT+i, row);
        }
        double end = now_s();
        uint8_t chain[64] = {0};
        for (int i = from; i < TOTAL; i++) {
            const float *row = o.all + (size_t)i*o.n;
            if (df_nonfinite(row, o.n)) fail("nonfinite logits");
            df_sha256(row, o.n*sizeof(float), chain+32);
            if (!pass) memcpy(reference[i], chain+32, 32);
            else if (memcmp(reference[i], chain+32, 32)) fail("control logits changed");
            df_sha256(chain, 64, chain);
        }
        if (!pass) {
            char hex[65];
            df_hex(chain, 32, hex);
            if (strcmp(hex, argv[2])) fail("control pin");
            printf("warmup logits=%zu digest=%s\n", (size_t)m->n_vocab*TOTAL, hex);
        } else {
            printf("pass=%d prefill=%.6f decode=%.6f weight-bytes=%zu evictions=%" PRIu64 "\n",
                   pass, PROMPT/(split-start), STEPS/(end-split), weights.allocated, weights.evicted);
        }
    }
    free(o.all);
    df_ctx_free(ctx);
    df_model_free(m);
    cache_close(&weights, &gpu);
    close_probe(&gpu);
    return 0;
}
