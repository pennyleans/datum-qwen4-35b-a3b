/* df_run.h: one model and one context across many requests. */
#include "df_run.h"
#if defined(DF_CUDA) || defined(DF_METAL)
#include "df_card.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct df_run {
    df_model *m;
#if defined(DF_CUDA) || defined(DF_METAL)
    df_card *c;
#else
    df_ctx *c;
    const df_kernels *k;
    int threads;
#endif
    float *lg;                  /* the logits of the last fed position */
    int n_ctx, n_keep, pos;
    int32_t *ids;               /* the ids the context holds */
    int *ck_pos;                /* each checkpoint's position (-1: none) */
    unsigned *ck_used, tick;    /* when each checkpoint was last saved or used */
    char device[160];
};

#if defined(DF_CUDA) || defined(DF_METAL)
#define B_PREFILL(r, t, n, from, fn, u) df_card_prefill((r)->c, t, n, from, fn, u)
#define B_STEP(r, id) df_card_step((r)->c, id, (r)->lg)
#define B_SAVE(r, s) df_card_save((r)->c, s)
#define B_BACK(r, s) df_card_back((r)->c, s)
#define B_RESET(r) df_card_reset((r)->c)
#else
#define B_PREFILL(r, t, n, from, fn, u) df_prefill((r)->c, t, n, from, fn, u)
#define B_STEP(r, id) df_step((r)->c, id, (r)->lg)
#define B_SAVE(r, s) df_ctx_save((r)->c, s)
#define B_BACK(r, s) df_ctx_back((r)->c, s)
#define B_RESET(r) df_ctx_reset((r)->c)
#endif

df_run *df_run_open(const char *target, const char **paths, int n_paths, int n_ctx, int n_keep, char *err, int cap) {
    if (n_ctx < 2 || n_keep < 1) { snprintf(err, (size_t)cap, "context of %d positions with %d checkpoints", n_ctx, n_keep); return NULL; }
    df_run *r = (df_run *)calloc(1, sizeof *r);
    if (!r) { snprintf(err, (size_t)cap, "host memory"); return NULL; }
    r->n_ctx = n_ctx; r->n_keep = n_keep;
    r->ids = (int32_t *)calloc((size_t)n_ctx, sizeof(int32_t));
    r->ck_pos = (int *)malloc((size_t)n_keep * sizeof(int));
    r->ck_used = (unsigned *)calloc((size_t)n_keep, sizeof(unsigned));
    if (!r->ids || !r->ck_pos || !r->ck_used) { snprintf(err, (size_t)cap, "host memory"); df_run_close(r); return NULL; }
    for (int i = 0; i < n_keep; i++) r->ck_pos[i] = -1;
    if (!(r->m = df_model_load(paths, n_paths, err, cap))) { df_run_close(r); return NULL; }
#if defined(DF_CUDA) || defined(DF_METAL)
    char name[128];
    if (df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN, DF_CARD_PAR, DF_CARD_FUSE) ||
        df_card_last_slots(df_card_prompt_batch(n_ctx))) { snprintf(err, (size_t)cap, "invalid card defaults"); df_run_close(r); return NULL; }
    r->c = df_card_new(r->m, n_ctx, target, name, (int)sizeof name, NULL);
    int queued = df_card_graph(r->c, DF_CARD_GRAPH);
    if (df_card_keep(r->c, n_keep)) { snprintf(err, (size_t)cap, "checkpoints on the card"); df_run_close(r); return NULL; }
    r->lg = df_card_logits(r->c);
    snprintf(r->device, sizeof r->device, "%s%s", name, queued ? " (queued launches)" : "");
#else
#ifdef DF_AVX2
    r->k = &df_avx2;
#elif defined(DF_NEON)
    r->k = &df_neon;
#elif defined(DF_SCALAR)
    r->k = &df_ref;
#else
#error Build with DF_CUDA, DF_METAL, DF_AVX2, DF_NEON or DF_SCALAR
#endif
    r->threads = atoi(target);
    if (r->threads < 1) { snprintf(err, (size_t)cap, "expected a positive thread count, got %s", target); df_run_close(r); return NULL; }
    r->lg = (float *)calloc((size_t)r->m->n_vocab, sizeof(float));
    if (!r->lg || !(r->c = df_ctx_new(r->m, r->k, n_ctx, r->threads)) || df_ctx_keep(r->c, n_keep)) {
        snprintf(err, (size_t)cap, "host memory for %d positions", n_ctx); df_run_close(r); return NULL;
    }
    snprintf(r->device, sizeof r->device, "CPU (%s, %d threads)", r->k->name, r->threads);
#endif
    return r;
}

void df_run_close(df_run *r) {
    if (!r) return;
#if defined(DF_CUDA) || defined(DF_METAL)
    if (r->c) df_card_free(r->c);
#else
    if (r->c) df_ctx_free(r->c);
    free(r->lg);
#endif
    if (r->m) df_model_free(r->m);
    free(r->ids); free(r->ck_pos); free(r->ck_used); free(r);
}

const df_model *df_run_model(const df_run *r) { return r->m; }
const char *df_run_device(const df_run *r) { return r->device; }
int df_run_ctx(const df_run *r) { return r->n_ctx; }
int df_run_pos(const df_run *r) { return r->pos; }
const int32_t *df_run_ids(const df_run *r) { return r->ids; }
const float *df_run_logits(const df_run *r) { return r->lg; }

void df_run_reset(df_run *r) {
    B_RESET(r);
    r->pos = 0;
    for (int i = 0; i < r->n_keep; i++) r->ck_pos[i] = -1;
}

static void last_logits(void *user, int pos, const float *logits) {
    df_run *r = (df_run *)user;
    (void)pos;
    if (logits != r->lg) memcpy(r->lg, logits, sizeof(float) * (size_t)r->m->n_vocab);
}

/* Feed ids[pos .. to) on top of what the context holds; the logits of the last one when want. */
static int feed(df_run *r, const int32_t *ids, int to, int want) {
    int T = to - r->pos;
    if (T <= 0) return 0;
    memcpy(r->ids + r->pos, ids + r->pos, sizeof(int32_t) * (size_t)T);
    if (B_PREFILL(r, ids + r->pos, T, want ? T - 1 : T, want ? last_logits : NULL, r)) return 1;
    r->pos = to;
    return 0;
}

static void save(df_run *r, int at) {
    int s = 0;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] == at) { r->ck_used[i] = ++r->tick; return; }
    for (int i = 1; i < r->n_keep; i++)       /* a free slot, else the one used longest ago */
        if (r->ck_pos[s] >= 0 && (r->ck_pos[i] < 0 || r->ck_used[i] < r->ck_used[s])) s = i;
    if (B_SAVE(r, s)) { r->ck_pos[s] = -1; return; }
    r->ck_pos[s] = at; r->ck_used[s] = ++r->tick;
}

int df_run_feed(df_run *r, const int32_t *ids, int n, const int *marks, int n_marks, int *fed) {
    if (fed) *fed = 0;
    if (n < 1 || n > r->n_ctx) return 1;
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= r->m->n_vocab) return 1;
    int same = 0;
    while (same < r->pos && same < n && r->ids[same] == ids[same]) same++;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > same) r->ck_pos[i] = -1;    /* past the first difference */
    int use = same < n ? same : n - 1;          /* the last id is fed again for its logits */
    if (use < r->pos) {                         /* back to the latest checkpoint at or before use */
        int best = -1;
        for (int i = 0; i < r->n_keep; i++)
            if (r->ck_pos[i] > 0 && r->ck_pos[i] <= use && (best < 0 || r->ck_pos[i] > r->ck_pos[best])) best = i;
        if (best >= 0 && !B_BACK(r, best)) { r->pos = r->ck_pos[best]; r->ck_used[best] = ++r->tick; }
        else { B_RESET(r); r->pos = 0; }
    }
    int from = r->pos, bad = 0;
    for (int i = 0; i < n_marks && !bad; i++) {  /* a mark at the end is kept one id short: a repeat feeds that id again */
        int at = marks[i] < n ? marks[i] : n - 1;
        if (at <= r->pos) continue;
        bad = feed(r, ids, at, 0);
        if (!bad) save(r, at);
    }
    if (!bad) bad = feed(r, ids, n, 1);
    if (bad) { df_run_reset(r); return 1; }
    if (fed) *fed = n - from;
    return 0;
}

int df_run_step(df_run *r, int32_t id) {
    if (r->pos >= r->n_ctx || id < 0 || id >= r->m->n_vocab) return 1;
    r->ids[r->pos] = id;
    if (B_STEP(r, id)) { df_run_reset(r); return 1; }
    r->pos++;
    return 0;
}
