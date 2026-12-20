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
    /* the stash: conversations set aside in host memory, each a checkpoint and the caches before it */
    struct stash { int32_t *ids; int pos; void *host; size_t bytes; unsigned used; } *st;
    int n_st, cap_st, restored;
    size_t st_cap, st_bytes;
};

#if defined(DF_CUDA) || defined(DF_METAL)
#define B_PREFILL(r, t, n, from, fn, u) df_card_prefill((r)->c, t, n, from, fn, u)
#define B_STEP(r, id) df_card_step((r)->c, id, (r)->lg)
#define B_SAVE(r, s) df_card_save((r)->c, s)
#define B_BACK(r, s) df_card_back((r)->c, s)
#define B_RESET(r) df_card_reset((r)->c)
#define B_STASH_BYTES(r, p) df_card_stash_bytes((r)->c, p)
#define B_STASH_OUT(r, s, h) df_card_stash_out((r)->c, s, h)
#define B_STASH_IN(r, h, i, f, p) df_card_stash_in((r)->c, h, i, f, p)
#define B_BIND(r) df_card_bind((r)->c)
#else
#define B_PREFILL(r, t, n, from, fn, u) df_prefill((r)->c, t, n, from, fn, u)
#define B_STEP(r, id) df_step((r)->c, id, (r)->lg)
#define B_SAVE(r, s) df_ctx_save((r)->c, s)
#define B_BACK(r, s) df_ctx_back((r)->c, s)
#define B_RESET(r) df_ctx_reset((r)->c)
#define B_STASH_BYTES(r, p) df_ctx_stash_bytes((r)->c, p)
#define B_STASH_OUT(r, s, h) df_ctx_stash_out((r)->c, s, h)
#define B_STASH_IN(r, h, i, f, p) df_ctx_stash_in((r)->c, h, i, f, p)
#define B_BIND(r) ((void)(r))
#endif

static int run_kv;
int df_run_kv(int fmt) { if (fmt != 0 && fmt != 16 && fmt != 8 && fmt != 3) return 1; run_kv = fmt; return 0; }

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
#ifdef DF_CUDA
    df_model_direct(1);
#endif
    if (!(r->m = df_model_load(paths, n_paths, err, cap))) { df_run_close(r); return NULL; }
#if defined(DF_CUDA) || defined(DF_METAL)
    char name[128];
    if (df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN, DF_CARD_PAR, DF_CARD_FUSE) ||
        df_card_last_slots(df_card_prompt_batch(n_ctx))) { snprintf(err, (size_t)cap, "invalid card defaults"); df_run_close(r); return NULL; }
#ifdef DF_CUDA
    df_card_host_release(1);
#endif
    df_card_kv(run_kv);
    r->c = df_card_new(r->m, n_ctx, target, name, (int)sizeof name, NULL);
    int queued = df_card_graph(r->c, DF_CARD_GRAPH);
#ifdef DF_CUDA
    df_model_release_host(r->m);
#endif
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
    df_ctx_kv(r->c, run_kv);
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
    for (int i = 0; i < r->n_st; i++) { free(r->st[i].ids); free(r->st[i].host); }
    free(r->st);
    free(r->ids); free(r->ck_pos); free(r->ck_used); free(r);
}

const df_model *df_run_model(const df_run *r) { return r->m; }
const char *df_run_device(const df_run *r) { return r->device; }
int df_run_ctx(const df_run *r) { return r->n_ctx; }
int df_run_pos(const df_run *r) { return r->pos; }
const int32_t *df_run_ids(const df_run *r) { return r->ids; }
const float *df_run_logits(const df_run *r) { return r->lg; }

void df_run_reset(df_run *r) {
    B_BIND(r);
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

/* ---- the stash ---- */

#define STASH_MIN 128           /* positions a conversation must hold past the new prompt's to be set aside */

void df_run_stash(df_run *r, size_t bytes) { r->st_cap = bytes; }
void df_run_stash_stats(const df_run *r, int *n, size_t *bytes, int *restored) { *n = r->n_st; *bytes = r->st_bytes; *restored = r->restored; }

static int lcp(const int32_t *a, int na, const int32_t *b, int nb) {
    int k = 0;
    while (k < na && k < nb && a[k] == b[k]) k++;
    return k;
}
static void drop(df_run *r, int i) {
    free(r->st[i].ids); free(r->st[i].host);
    r->st_bytes -= r->st[i].bytes;
    r->st[i] = r->st[--r->n_st];
}
/* Set the context's conversation aside before a prompt that shares only same of its ids writes over it:
   its latest checkpoint and the caches before it, when that checkpoint lies well past same. */
static void stash_live(df_run *r, int same) {
    int k = -1;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > 0 && (k < 0 || r->ck_pos[i] > r->ck_pos[k])) k = i;
    if (k < 0 || r->ck_pos[k] < same + STASH_MIN) return;
    int pos = r->ck_pos[k];
    for (int i = 0; i < r->n_st; i++) {
        struct stash *e = &r->st[i];
        int l = lcp(e->ids, e->pos, r->ids, pos);
        if (l == pos) { e->used = ++r->tick; return; }             /* held already, or a longer one */
        if (l == e->pos) { drop(r, i); i--; }                       /* this one goes further */
    }
    size_t bytes = B_STASH_BYTES(r, pos) + (size_t)pos * sizeof(int32_t);
    if (bytes > r->st_cap) return;
    while (r->n_st && r->st_bytes + bytes > r->st_cap) {             /* the one used longest ago goes */
        int o = 0;
        for (int i = 1; i < r->n_st; i++) if (r->st[i].used < r->st[o].used) o = i;
        drop(r, o);
    }
    if (r->n_st == r->cap_st) {
        int cap = r->cap_st ? 2 * r->cap_st : 8;
        struct stash *v = (struct stash *)realloc(r->st, (size_t)cap * sizeof *v);
        if (!v) return;
        r->st = v; r->cap_st = cap;
    }
    struct stash e = {(int32_t *)malloc((size_t)pos * sizeof(int32_t)), pos, malloc(bytes - (size_t)pos * sizeof(int32_t)), bytes, ++r->tick};
    if (!e.ids || !e.host || B_STASH_OUT(r, k, e.host)) { free(e.ids); free(e.host); return; }
    memcpy(e.ids, r->ids, (size_t)pos * sizeof(int32_t));
    r->st[r->n_st++] = e;
    r->st_bytes += bytes;
}
/* A conversation set aside that this prompt continues further than the context can: back on the card. */
static void restore(df_run *r, const int32_t *ids, int n, int *same) {
    int reach = *same >= r->pos ? r->pos : 0, use = *same < n ? *same : n - 1, b = -1;
    if (*same < r->pos)
        for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > reach && r->ck_pos[i] <= use) reach = r->ck_pos[i];
    for (int i = 0; i < r->n_st; i++) {
        const struct stash *e = &r->st[i];
        if (e->pos <= n - 1 && e->pos > reach + 16 && (b < 0 || e->pos > r->st[b].pos) && !memcmp(e->ids, ids, (size_t)e->pos * sizeof(int32_t))) b = i;
    }
    if (b < 0) return;
    struct stash *e = &r->st[b];
    int from = lcp(r->ids, r->pos, e->ids, e->pos);
    if (B_STASH_IN(r, e->host, e->ids, from, e->pos)) { B_RESET(r); r->pos = 0; *same = 0; for (int i = 0; i < r->n_keep; i++) r->ck_pos[i] = -1; return; }
    memcpy(r->ids + from, e->ids + from, (size_t)(e->pos - from) * sizeof(int32_t));
    r->pos = e->pos;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > from) r->ck_pos[i] = -1;     /* the other conversation's */
    save(r, r->pos);
    *same = e->pos;
    r->restored = 1;
    drop(r, b);
}

int df_run_feed(df_run *r, const int32_t *ids, int n, const int *marks, int n_marks, int *fed) {
    if (fed) *fed = 0;
    if (n < 1 || n > r->n_ctx) return 1;
    B_BIND(r);                                  /* the server drives the model from more than one thread */
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= r->m->n_vocab) return 1;
    int same = lcp(r->ids, r->pos, ids, n);
    r->restored = 0;
    if (r->st_cap && same < r->pos) stash_live(r, same);
    if (r->n_st) restore(r, ids, n, &same);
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
    B_BIND(r);
    r->ids[r->pos] = id;
    if (B_STEP(r, id)) { df_run_reset(r); return 1; }
    r->pos++;
    return 0;
}
