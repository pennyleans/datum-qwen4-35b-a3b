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
    int32_t *ps;                /* per cell: the first cell of its picture, or -1 for a text cell */
    uint8_t (*key)[32];         /* per picture cell: its picture's key */
    /* the prompt being fed: its cells' pictures and keys, and where its rows come from */
    int32_t *nps; uint8_t (*nkey)[32];
    const df_run_pic *pics; int n_pics; df_rows_fn rows; void *rows_user;
    int *ck_pos;                /* each checkpoint's position (-1: none) */
    unsigned *ck_used, tick;    /* when each checkpoint was last saved or used */
    char device[160];
    /* the stash: conversations set aside in host memory, each a checkpoint and the caches before it */
    struct stash { int32_t *ids, *ps; uint8_t (*key)[32]; int pos; void *host; size_t bytes; unsigned used; } *st;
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
#ifdef DF_METAL
#define B_PICTURE(r, rows, nx, ny) ((void)(rows), (void)(nx), (void)(ny), 1)
#define B_HAS_PICTURES 0
#else
#define B_PICTURE(r, rows, nx, ny) df_card_feed_picture((r)->c, rows, nx, ny, NULL, NULL)
#define B_HAS_PICTURES 1
#endif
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
#define B_PICTURE(r, rows, nx, ny) df_feed_picture((r)->c, rows, nx, ny, NULL, NULL)
#define B_HAS_PICTURES 1
#endif

df_run *df_run_open(const char *target, const char **paths, int n_paths, int n_ctx, int n_keep, char *err, int cap) {
    if (n_ctx < 2 || n_keep < 1) { snprintf(err, (size_t)cap, "context of %d positions with %d checkpoints", n_ctx, n_keep); return NULL; }
    df_run *r = (df_run *)calloc(1, sizeof *r);
    if (!r) { snprintf(err, (size_t)cap, "host memory"); return NULL; }
    r->n_ctx = n_ctx; r->n_keep = n_keep;
    r->ids = (int32_t *)calloc((size_t)n_ctx, sizeof(int32_t));
    r->ck_pos = (int *)malloc((size_t)n_keep * sizeof(int));
    r->ck_used = (unsigned *)calloc((size_t)n_keep, sizeof(unsigned));
    r->ps = (int32_t *)malloc((size_t)n_ctx * sizeof(int32_t));
    r->nps = (int32_t *)malloc((size_t)n_ctx * sizeof(int32_t));
    r->key = (uint8_t (*)[32])calloc((size_t)n_ctx, 32);
    r->nkey = (uint8_t (*)[32])calloc((size_t)n_ctx, 32);
    if (!r->ids || !r->ck_pos || !r->ck_used || !r->ps || !r->nps || !r->key || !r->nkey) { snprintf(err, (size_t)cap, "host memory"); df_run_close(r); return NULL; }
    for (int i = 0; i < n_keep; i++) r->ck_pos[i] = -1;
#ifdef DF_CUDA
    df_model_direct(2);     /* the card checks the expert banks as it uploads them: one read of the file */
#endif
    if (!(r->m = df_model_load(paths, n_paths, err, cap))) { df_run_close(r); return NULL; }
#if defined(DF_CUDA) || defined(DF_METAL)
    char name[128];
    if (df_card_options(DF_CARD_BLOCK, DF_CARD_WIDE, DF_CARD_DEEP, DF_CARD_F32_DOWN, DF_CARD_PAR, DF_CARD_FUSE) ||
        df_card_last_slots(df_card_prompt_batch(n_ctx))) { snprintf(err, (size_t)cap, "invalid card defaults"); df_run_close(r); return NULL; }
#ifdef DF_CUDA
    df_card_host_release(1);
#endif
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
    for (int i = 0; i < r->n_st; i++) { free(r->st[i].ids); free(r->st[i].ps); free(r->st[i].key); free(r->st[i].host); }
    free(r->st);
    free(r->ps); free(r->nps); free(r->key); free(r->nkey);
    free(r->ids); free(r->ck_pos); free(r->ck_used); free(r);
}

const df_model *df_run_model(const df_run *r) { return r->m; }
const char *df_run_device(const df_run *r) { return r->device; }
int df_run_ctx(const df_run *r) { return r->n_ctx; }
int df_run_pos(const df_run *r) { return r->pos; }
const int32_t *df_run_ids(const df_run *r) { return r->ids; }
const float *df_run_logits(const df_run *r) { return r->lg; }
int df_run_has_pictures(const df_run *r) { (void)r; return B_HAS_PICTURES; }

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

/* Feed ids[pos .. to) on top of what the context holds: text in runs, each picture whole; the logits of the
   last one (a text cell) when want. */
static int feed(df_run *r, const int32_t *ids, int to, int want) {
    while (r->pos < to) {
        int pi = -1;
        for (int i = 0; i < r->n_pics; i++) if (r->pics[i].at >= r->pos && r->pics[i].at < to) { pi = i; break; }
        int end = pi >= 0 ? r->pics[pi].at : to, T = end - r->pos;
        if (T > 0) {
            int w = want && end == to;
            memcpy(r->ids + r->pos, ids + r->pos, sizeof(int32_t) * (size_t)T);
            for (int t = r->pos; t < end; t++) r->ps[t] = -1;
            if (B_PREFILL(r, ids + r->pos, T, w ? T - 1 : T, w ? last_logits : NULL, r)) return 1;
            r->pos = end;
        }
        if (pi < 0) break;
        const df_run_pic *q = &r->pics[pi];
        int len = q->nx * q->ny;
        if (q->at + len > to) return 1;
        const float *rows = r->rows ? r->rows(r->rows_user, pi) : NULL;
        if (!rows || B_PICTURE(r, rows, q->nx, q->ny)) return 1;
        memcpy(r->ids + q->at, ids + q->at, sizeof(int32_t) * (size_t)len);
        for (int t = q->at; t < q->at + len; t++) { r->ps[t] = q->at; memcpy(r->key[t], q->key, 32); }
        r->pos = q->at + len;
    }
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

/* The cells two sequences share from the start: the same id, and for picture cells the same picture key and
   start; never part of a picture. */
typedef struct { const int32_t *ids, *ps; const uint8_t (*key)[32]; int n; } cells;
static int lcp(cells a, cells b) {
    int k = 0;
    while (k < a.n && k < b.n && a.ids[k] == b.ids[k] && a.ps[k] == b.ps[k] && (a.ps[k] < 0 || !memcmp(a.key[k], b.key[k], 32))) k++;
    if (k > 0 && k < a.n && a.ps[k] >= 0 && a.ps[k] == a.ps[k - 1]) k = a.ps[k];
    if (k > 0 && k < b.n && b.ps[k] >= 0 && b.ps[k] == b.ps[k - 1]) k = b.ps[k];
    return k;
}
static cells live(const df_run *r, int n) { cells c = {r->ids, r->ps, (const uint8_t (*)[32])r->key, n}; return c; }
static cells prompt(const df_run *r, const int32_t *ids, int n) { cells c = {ids, r->nps, (const uint8_t (*)[32])r->nkey, n}; return c; }
static void drop(df_run *r, int i) {
    free(r->st[i].ids); free(r->st[i].ps); free(r->st[i].key); free(r->st[i].host);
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
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        int l = lcp(ec, live(r, pos));
        if (l == pos) { e->used = ++r->tick; return; }             /* held already, or a longer one */
        if (l == e->pos) { drop(r, i); i--; }                       /* this one goes further */
    }
    size_t bytes = B_STASH_BYTES(r, pos) + (size_t)pos * (2 * sizeof(int32_t) + 32);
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
    struct stash e = {(int32_t *)malloc((size_t)pos * sizeof(int32_t)), (int32_t *)malloc((size_t)pos * sizeof(int32_t)),
                      (uint8_t (*)[32])malloc((size_t)pos * 32), pos, malloc(bytes - (size_t)pos * (2 * sizeof(int32_t) + 32)), bytes, ++r->tick};
    if (!e.ids || !e.ps || !e.key || !e.host || B_STASH_OUT(r, k, e.host)) { free(e.ids); free(e.ps); free(e.key); free(e.host); return; }
    memcpy(e.ids, r->ids, (size_t)pos * sizeof(int32_t));
    memcpy(e.ps, r->ps, (size_t)pos * sizeof(int32_t));
    memcpy(e.key, r->key, (size_t)pos * 32);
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
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        if (e->pos <= n - 1 && e->pos > reach + 16 && (b < 0 || e->pos > r->st[b].pos) && lcp(ec, prompt(r, ids, n)) == e->pos) b = i;
    }
    if (b < 0) return;
    struct stash *e = &r->st[b];
    cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
    int from = lcp(live(r, r->pos), ec);
    if (B_STASH_IN(r, e->host, e->ids, from, e->pos)) { B_RESET(r); r->pos = 0; *same = 0; for (int i = 0; i < r->n_keep; i++) r->ck_pos[i] = -1; return; }
    memcpy(r->ids + from, e->ids + from, (size_t)(e->pos - from) * sizeof(int32_t));
    memcpy(r->ps + from, e->ps + from, (size_t)(e->pos - from) * sizeof(int32_t));
    memcpy(r->key + from, e->key + from, (size_t)(e->pos - from) * 32);
    r->pos = e->pos;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > from) r->ck_pos[i] = -1;     /* the other conversation's */
    save(r, r->pos);
    *same = e->pos;
    r->restored = 1;
    drop(r, b);
}

int df_run_feed(df_run *r, const int32_t *ids, int n, const int *marks, int n_marks, int *fed) {
    return df_run_feed_pics(r, ids, n, NULL, 0, NULL, NULL, marks, n_marks, fed);
}

int df_run_feed_pics(df_run *r, const int32_t *ids, int n, const df_run_pic *pics, int n_pics, df_rows_fn rows, void *user,
                     const int *marks, int n_marks, int *fed) {
    if (fed) *fed = 0;
    if (n < 1 || n > r->n_ctx || n_pics < 0 || (n_pics && !B_HAS_PICTURES)) return 1;
    B_BIND(r);                                  /* the server drives the model from more than one thread */
    for (int i = 0; i < n; i++) { if (ids[i] < 0 || ids[i] >= r->m->n_vocab) return 1; r->nps[i] = -1; }
    for (int i = 0, end = 0; i < n_pics; i++) {  /* ascending, apart, inside, ending before the last cell */
        const df_run_pic *q = &pics[i];
        if (q->nx < 1 || q->ny < 1 || q->at < end || (long)q->nx * q->ny > n - 1 - q->at) return 1;
        end = q->at + q->nx * q->ny;
        for (int t = q->at; t < end; t++) {
            if (ids[t] != (int32_t)r->m->ple_img) return 1;
            r->nps[t] = q->at; memcpy(r->nkey[t], q->key, 32);
        }
    }
    r->pics = pics; r->n_pics = n_pics; r->rows = rows; r->rows_user = user;
    int same = lcp(live(r, r->pos), prompt(r, ids, n));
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
        if (at > 0 && r->nps[at] >= 0 && r->nps[at] == r->nps[at - 1]) at = r->nps[at];
        if (at <= r->pos) continue;
        bad = feed(r, ids, at, 0);
        if (!bad) save(r, at);
    }
    if (!bad) bad = feed(r, ids, n, 1);
    r->pics = NULL; r->n_pics = 0; r->rows = NULL;
    if (bad) { df_run_reset(r); return 1; }
    if (fed) *fed = n - from;
    return 0;
}

int df_run_step(df_run *r, int32_t id) {
    if (r->pos >= r->n_ctx || id < 0 || id >= r->m->n_vocab) return 1;
    B_BIND(r);
    r->ids[r->pos] = id; r->ps[r->pos] = -1;
    if (B_STEP(r, id)) { df_run_reset(r); return 1; }
    r->pos++;
    return 0;
}
