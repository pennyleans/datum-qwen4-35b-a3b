/* df_run.h: one model and one context across many requests. */
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include "df_run.h"
#if defined(DF_CUDA) || defined(DF_METAL)
#include "df_card.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <utime.h>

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
    /* the store: conversations set aside on disk, one file each (df_run_store) */
    char *dir; uint8_t model[32];
    struct disk { uint8_t name[32]; int32_t *ids, *ps; uint8_t (*key)[32]; int pos; size_t bytes; time_t used; } *dk;
    int n_dk, cap_dk;
    size_t dk_cap, dk_bytes;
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
#define B_PICTURE(r, rows, nx, ny) df_card_feed_picture((r)->c, rows, nx, ny, NULL, NULL)
#define B_HAS_PICTURES 1
#define B_LAYOUT "card"         /* CUDA and Metal lay the stash out alike */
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
#define B_LAYOUT "cpu"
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
#if defined(DF_CUDA) && defined(MADV_PAGEOUT)
    if (getenv("DATUM_TABLE_PAGEOUT") && r->m->ple_table) {    /* experiment: the n-gram table out of memory, rows read on demand */
        long pg = sysconf(_SC_PAGESIZE);
        uintptr_t a0 = ((uintptr_t)r->m->ple_table->data + (uintptr_t)pg - 1) / (uintptr_t)pg * (uintptr_t)pg;
        uintptr_t b0 = ((uintptr_t)r->m->ple_table->data + r->m->ple_table->bytes) / (uintptr_t)pg * (uintptr_t)pg;
        int rc = b0 > a0 ? madvise((void *)a0, (size_t)(b0 - a0), MADV_PAGEOUT) : -1;
        fprintf(stderr, "datum: n-gram table paged out (%zu MiB, %s)\n", (size_t)(b0 - a0) >> 20, rc ? "failed" : "ok");
    }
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

static void disk_forget(df_run *r);
void df_run_close(df_run *r) {
    if (!r) return;
    if (r->c) df_run_park(r);
    disk_forget(r);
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
/* The latest checkpoint, when it lies at least STASH_MIN past same: its slot, else -1. */
static int latest(const df_run *r, int same) {
    int k = -1;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > 0 && (k < 0 || r->ck_pos[i] > r->ck_pos[k])) k = i;
    return k >= 0 && r->ck_pos[k] >= same + STASH_MIN ? k : -1;
}
/* Checkpoint k and the caches before it into the stash; the state bytes it holds, or NULL. */
static const void *stash_mem(df_run *r, int k) {
    int pos = r->ck_pos[k];
    for (int i = 0; i < r->n_st; i++) {
        struct stash *e = &r->st[i];
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        int l = lcp(ec, live(r, pos));
        if (l == pos) { e->used = ++r->tick; return NULL; }        /* held already, or a longer one */
        if (l == e->pos) { drop(r, i); i--; }                       /* this one goes further */
    }
    size_t bytes = B_STASH_BYTES(r, pos) + (size_t)pos * (2 * sizeof(int32_t) + 32);
    if (bytes > r->st_cap) return NULL;
    while (r->n_st && r->st_bytes + bytes > r->st_cap) {             /* the one used longest ago goes */
        int o = 0;
        for (int i = 1; i < r->n_st; i++) if (r->st[i].used < r->st[o].used) o = i;
        drop(r, o);
    }
    if (r->n_st == r->cap_st) {
        int cap = r->cap_st ? 2 * r->cap_st : 8;
        struct stash *v = (struct stash *)realloc(r->st, (size_t)cap * sizeof *v);
        if (!v) return NULL;
        r->st = v; r->cap_st = cap;
    }
    struct stash e = {(int32_t *)malloc((size_t)pos * sizeof(int32_t)), (int32_t *)malloc((size_t)pos * sizeof(int32_t)),
                      (uint8_t (*)[32])malloc((size_t)pos * 32), pos, malloc(bytes - (size_t)pos * (2 * sizeof(int32_t) + 32)), bytes, ++r->tick};
    if (!e.ids || !e.ps || !e.key || !e.host || B_STASH_OUT(r, k, e.host)) { free(e.ids); free(e.ps); free(e.key); free(e.host); return NULL; }
    memcpy(e.ids, r->ids, (size_t)pos * sizeof(int32_t));
    memcpy(e.ps, r->ps, (size_t)pos * sizeof(int32_t));
    memcpy(e.key, r->key, (size_t)pos * 32);
    r->st[r->n_st++] = e;
    r->st_bytes += bytes;
    return e.host;
}
static void disk_put(df_run *r, int k, const void *host);
/* Set the context's conversation aside before a prompt that shares only same of its ids writes over it:
   its latest checkpoint and the caches before it, when that checkpoint lies well past same; in the stash,
   and on disk when there is a store. */
static void stash_live(df_run *r, int same) {
    int k = latest(r, same);
    if (k < 0) return;
    const void *host = stash_mem(r, k);
    if (r->dir) disk_put(r, k, host);
}
/* Make the context hold e, a conversation set aside, from its state bytes in host. Nonzero: it holds nothing. */
static int take(df_run *r, cells e, const void *host, int *same) {
    int from = lcp(live(r, r->pos), e);
    if (B_STASH_IN(r, host, e.ids, from, e.n)) { B_RESET(r); r->pos = 0; *same = 0; for (int i = 0; i < r->n_keep; i++) r->ck_pos[i] = -1; return 1; }
    memcpy(r->ids + from, e.ids + from, (size_t)(e.n - from) * sizeof(int32_t));
    memcpy(r->ps + from, e.ps + from, (size_t)(e.n - from) * sizeof(int32_t));
    memcpy(r->key + from, e.key + from, (size_t)(e.n - from) * 32);
    r->pos = e.n;
    for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > from) r->ck_pos[i] = -1;     /* the other conversation's */
    save(r, r->pos);
    *same = e.n;
    return 0;
}
static void *disk_get(df_run *r, int i);
/* The conversation set aside, in the stash or on disk, that this prompt continues furthest past what the
   context can reach: back in the context (the stash's first on a tie: a copy, not a read). */
static void restore(df_run *r, const int32_t *ids, int n, int *same) {
    int reach = *same >= r->pos ? r->pos : 0, use = *same < n ? *same : n - 1, b = -1, d = -1;
    if (*same < r->pos)
        for (int i = 0; i < r->n_keep; i++) if (r->ck_pos[i] > reach && r->ck_pos[i] <= use) reach = r->ck_pos[i];
    for (int i = 0; i < r->n_st; i++) {
        const struct stash *e = &r->st[i];
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        if (e->pos <= n - 1 && e->pos > reach + 16 && (b < 0 || e->pos > r->st[b].pos) && lcp(ec, prompt(r, ids, n)) == e->pos) b = i;
    }
    int got = b >= 0 ? r->st[b].pos : reach + 16;
    for (int i = 0; i < r->n_dk; i++) {
        const struct disk *e = &r->dk[i];
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        if (e->ids && e->pos <= n - 1 && e->pos > got && (d < 0 || e->pos > r->dk[d].pos) && lcp(ec, prompt(r, ids, n)) == e->pos) d = i;
    }
    void *h = d >= 0 ? disk_get(r, d) : NULL;     /* read and checked by its digest, else gone from the index */
    if (h) {
        const struct disk *e = &r->dk[d];
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        if (!take(r, ec, h, same)) r->restored = 2;
        free(h);
        return;
    }
    if (b < 0) return;
    struct stash *e = &r->st[b];
    cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
    if (take(r, ec, e->host, same)) return;
    r->restored = 1;
    drop(r, b);
}

/* ---- the store: conversations set aside on disk ----
 * One file a conversation start, named by the hex SHA-256 of the model's fingerprint and its cells. Little
 * endian, as every target is:
 *   0 "DATUMST1"  8 u32 version (1)  12 u32 header bytes (160)  16 the layout, 16 bytes ("card" or "cpu")
 *   32 the model's fingerprint  64 the name  96 the state's digest  128 i32 pos  132 i32 0
 *   136 u64 state bytes  144 u64 cell bytes  152 u64 0
 *   160 the cells: ids [pos] i32, picture starts [pos] i32 (-1: text), picture keys [pos][32] (zero for text)
 *   then the state: the backend's stash bytes for a checkpoint at pos.
 * The state's digest is the Merkle tree hash (RFC 6962) of the SHA-256 of each MiB of the state; a restore
 * reads the state and checks it first. The fingerprint names the model's files and the vision tower's (fp_file).
 * The bound counts every start file in the directory, another model's too; one can pass it while a start is
 * written. */

#define STORE_MAGIC "DATUMST1"
#define STORE_HEAD 160
#define STORE_MIB ((size_t)1 << 20)

static size_t cell_bytes(int pos) { return (size_t)pos * (2 * sizeof(int32_t) + 32); }
static void cells_pack(cells c, uint8_t *b) {
    memcpy(b, c.ids, (size_t)c.n * sizeof(int32_t));
    memcpy(b + (size_t)c.n * sizeof(int32_t), c.ps, (size_t)c.n * sizeof(int32_t));
    uint8_t *k = b + (size_t)c.n * 2 * sizeof(int32_t);
    for (int t = 0; t < c.n; t++) { if (c.ps[t] >= 0) memcpy(k + 32 * (size_t)t, c.key[t], 32); else memset(k + 32 * (size_t)t, 0, 32); }
}
/* SHA-256 of the fingerprint and the packed cells b (bytes of them): the file's name. */
static void cells_name(const df_run *r, const uint8_t *b, size_t bytes, uint8_t out[32]) {
    uint8_t *v = (uint8_t *)malloc(32 + bytes);
    if (!v) { memset(out, 0, 32); return; }
    memcpy(v, r->model, 32); memcpy(v + 32, b, bytes);
    df_sha256(v, 32 + bytes, out);
    free(v);
}

typedef struct { const uint8_t *p; size_t n, i0, i1; uint8_t *out; } hjob;
static void *hash_mibs(void *a) {
    hjob *j = (hjob *)a;
    for (size_t i = j->i0; i < j->i1; i++) {
        size_t o = i * STORE_MIB;
        df_sha256(j->p + o, j->n - o < STORE_MIB ? j->n - o : STORE_MIB, j->out + 32 * i);
    }
    return NULL;
}
/* The state's digest, its MiBs hashed on all cores. Nonzero: no memory. */
static int state_digest(const void *p, size_t n, uint8_t out[32]) {
    size_t nc = (n + STORE_MIB - 1) / STORE_MIB;
    uint8_t *leaves = (uint8_t *)malloc(32 * (nc ? nc : 1));
    if (!leaves) return 1;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = cpus < 1 ? 1 : cpus > 16 ? 16 : (int)cpus;
    if ((size_t)nt > nc) nt = nc ? (int)nc : 1;
    pthread_t th[16]; hjob j[16]; int up[16] = {0};
    for (int t = 0; t < nt; t++) {
        j[t] = (hjob){(const uint8_t *)p, n, nc * (size_t)t / (size_t)nt, nc * (size_t)(t + 1) / (size_t)nt, leaves};
        if (t) up[t] = !pthread_create(&th[t], NULL, hash_mibs, &j[t]);
    }
    hash_mibs(&j[0]);
    for (int t = 1; t < nt; t++) { if (up[t]) pthread_join(th[t], NULL); else hash_mibs(&j[t]); }
    df_merkle_root(leaves, nc, out);
    free(leaves);
    return 0;
}
/* One file's part of the fingerprint: SHA-256 of its size and the Merkle root of the SHA-256 of its chunks: every
   MiB of a file up to 64 MiB; of a larger one its first 16 MiB (a GGUF's header and tensor table), 512 pieces of
   64 KiB evenly between, and its last MiB. */
static int fp_file(const char *path, uint8_t out[32]) {
    FILE *f = fopen(path, "rb");
    struct stat st;
    if (!f || fstat(fileno(f), &st)) { if (f) fclose(f); return 1; }
    uint64_t size = (uint64_t)st.st_size, whole = 64 * (uint64_t)STORE_MIB, head = 16 * (uint64_t)STORE_MIB, piece = 64 << 10;
    size_t nl = size <= whole ? (size_t)((size + STORE_MIB - 1) / STORE_MIB) : 16 + 512 + 1;
    uint8_t *leaves = (uint8_t *)malloc(32 * (nl ? nl : 1) + 40), *buf = (uint8_t *)malloc(STORE_MIB);
    int bad = !leaves || !buf;
    for (size_t i = 0; i < nl && !bad; i++) {
        uint64_t at, n;
        if (size <= whole) { at = i * (uint64_t)STORE_MIB; n = size - at < STORE_MIB ? size - at : STORE_MIB; }
        else if (i < 16) { at = i * (uint64_t)STORE_MIB; n = STORE_MIB; }
        else if (i < 16 + 512) { at = head + (uint64_t)(i - 16) * (size - head - STORE_MIB - piece) / 511; n = piece; }
        else { at = size - STORE_MIB; n = STORE_MIB; }
        bad = fseeko(f, (off_t)at, SEEK_SET) || fread(buf, 1, (size_t)n, f) != (size_t)n;
        if (!bad) df_sha256(buf, (size_t)n, leaves + 32 * i);
    }
    fclose(f);
    if (!bad) {
        uint8_t *t = leaves + 32 * (nl ? nl : 1);
        memcpy(t, &size, 8);
        df_merkle_root(leaves, nl, t + 8);
        df_sha256(t, 40, out);
    }
    free(leaves); free(buf);
    return bad;
}
/* The fingerprint: SHA-256 of the layout and each file's part, in load order. A change to a large file that keeps
   its size, its header and every sampled piece is not seen: give such a file a store of its own. */
static int fingerprint(const char **paths, int n, uint8_t out[32]) {
    uint8_t *v = (uint8_t *)calloc(16 + (size_t)n * 32, 1);
    int bad = !v;
    if (!bad) memcpy(v, B_LAYOUT, strlen(B_LAYOUT));
    for (int i = 0; i < n && !bad; i++) bad = fp_file(paths[i], v + 16 + 32 * (size_t)i);
    if (!bad) df_sha256(v, 16 + (size_t)n * 32, out);
    free(v);
    return bad;
}
static void disk_path(const df_run *r, const uint8_t name[32], char *p, size_t cap) {
    char hx[65];
    df_hex(name, 32, hx);
    snprintf(p, cap, "%s/%s.dst", r->dir, hx);
}
static void disk_drop(df_run *r, int i, int unlink_it) {
    struct disk *e = &r->dk[i];
    if (unlink_it) { char p[4200]; disk_path(r, e->name, p, sizeof p); remove(p); }
    free(e->ids); free(e->ps); free(e->key);
    r->dk_bytes -= e->bytes;
    r->dk[i] = r->dk[--r->n_dk];
}
static void disk_forget(df_run *r) {
    while (r->n_dk) disk_drop(r, r->n_dk - 1, 0);
    free(r->dk); free(r->dir);
    r->dk = NULL; r->dir = NULL; r->cap_dk = 0;
}
static int disk_add(df_run *r, const struct disk *e) {
    if (r->n_dk == r->cap_dk) {
        int cap = r->cap_dk ? 2 * r->cap_dk : 16;
        struct disk *v = (struct disk *)realloc(r->dk, (size_t)cap * sizeof *v);
        if (!v) return 1;
        r->dk = v; r->cap_dk = cap;
    }
    r->dk[r->n_dk++] = *e;
    r->dk_bytes += e->bytes;
    return 0;
}
/* Room for bytes more: the files used longest ago go. */
static void disk_room(df_run *r, size_t bytes) {
    while (r->n_dk && r->dk_bytes + bytes > r->dk_cap) {
        int o = 0;
        for (int i = 1; i < r->n_dk; i++) if (r->dk[i].used < r->dk[o].used) o = i;
        disk_drop(r, o, 1);
    }
}
static uint32_t u32_at(const uint8_t *h, int o) { uint32_t v; memcpy(&v, h + o, 4); return v; }
static uint64_t u64_at(const uint8_t *h, int o) { uint64_t v; memcpy(&v, h + o, 8); return v; }
/* The header and cells of an open file into e (its arrays allocated), and its state's digest and bytes.
   1: not this model's or layout's (left alone); 2: this model's but wrong (to go); 3: no memory. */
static int disk_head(const df_run *r, FILE *f, struct disk *e, uint8_t state[32], size_t *state_bytes) {
    uint8_t h[STORE_HEAD], nm[32];
    char lay[16] = {0};
    memcpy(lay, B_LAYOUT, strlen(B_LAYOUT));
    if (fread(h, 1, STORE_HEAD, f) != STORE_HEAD || memcmp(h, STORE_MAGIC, 8) || u32_at(h, 8) != 1 || u32_at(h, 12) != STORE_HEAD ||
        memcmp(h + 16, lay, 16) || memcmp(h + 32, r->model, 32)) return 1;
    int32_t pos; memcpy(&pos, h + 128, 4);
    if (pos > r->n_ctx) return 1;                                   /* for a larger context: left alone */
    if (pos < 1 || u64_at(h, 136) != B_STASH_BYTES(r, pos) || u64_at(h, 144) != cell_bytes(pos)) return 2;
    size_t cb = cell_bytes(pos);
    uint8_t *b = (uint8_t *)malloc(cb);
    e->ids = (int32_t *)malloc((size_t)pos * sizeof(int32_t)); e->ps = (int32_t *)malloc((size_t)pos * sizeof(int32_t));
    e->key = (uint8_t (*)[32])malloc((size_t)pos * 32);
    int bad = !b || !e->ids || !e->ps || !e->key ? 3 : fread(b, 1, cb, f) != cb ? 2 : 0;
    if (!bad) {
        cells_name(r, b, cb, nm);
        memcpy(e->ids, b, (size_t)pos * sizeof(int32_t));
        memcpy(e->ps, b + (size_t)pos * sizeof(int32_t), (size_t)pos * sizeof(int32_t));
        memcpy(e->key, b + (size_t)pos * 2 * sizeof(int32_t), (size_t)pos * 32);
        if (memcmp(nm, h + 64, 32)) bad = 2;
        for (int t = 0; t < pos && !bad; t++)
            if (e->ps[t] < -1 || e->ps[t] > t || (e->ps[t] >= 0 && e->ids[t] != (int32_t)r->m->ple_img)) bad = 2;
    }
    free(b);
    if (bad) { free(e->ids); free(e->ps); free(e->key); return bad; }
    memcpy(e->name, h + 64, 32); memcpy(state, h + 96, 32);
    e->pos = pos; e->bytes = STORE_HEAD + cb + (size_t)u64_at(h, 136);
    *state_bytes = (size_t)u64_at(h, 136);
    return 0;
}
/* File i's state, read and checked by its digest (the caller frees it), or NULL: then the file is gone from
   the index, and from the disk when its bytes are wrong. */
static void *disk_get(df_run *r, int i) {
    char p[4200];
    disk_path(r, r->dk[i].name, p, sizeof p);
    FILE *f = fopen(p, "rb");
    if (!f) { disk_drop(r, i, 0); return NULL; }
    struct disk e; uint8_t want[32], got[32]; size_t sb = 0;
    int bad = disk_head(r, f, &e, want, &sb);
    void *h = NULL;
    if (!bad) {
        free(e.ids); free(e.ps); free(e.key);
        bad = e.pos != r->dk[i].pos || memcmp(e.name, r->dk[i].name, 32) ? 2 : !(h = malloc(sb)) ? 3 : fread(h, 1, sb, f) != sb ? 2 : 0;
        if (!bad) bad = state_digest(h, sb, got) ? 3 : memcmp(got, want, 32) ? 2 : 0;
    }
    fclose(f);
    if (bad) {
        fprintf(stderr, "datum: the stored start %s was not restored (%s)\n", p, bad == 3 ? "no memory" : "its bytes do not match its digest");
        free(h); disk_drop(r, i, bad == 2);
        return NULL;
    }
    utime(p, NULL);
    r->dk[i].used = time(NULL);
    return h;
}
/* Checkpoint k and the caches before it on disk (from host when the stash holds those bytes already). */
static void disk_put(df_run *r, int k, const void *host) {
    int pos = r->ck_pos[k];
    cells lc = live(r, pos);
    for (int i = 0; i < r->n_dk; i++) {
        struct disk *e = &r->dk[i];
        cells ec = {e->ids, e->ps, (const uint8_t (*)[32])e->key, e->pos};
        if (e->ids && lcp(ec, lc) == pos) {                          /* held already, or a longer one */
            char p[4200]; disk_path(r, e->name, p, sizeof p);
            utime(p, NULL); e->used = time(NULL);
            return;
        }
    }
    size_t sb = B_STASH_BYTES(r, pos), cb = cell_bytes(pos), fb = STORE_HEAD + cb + sb;
    if (fb > r->dk_cap) return;
    void *own = NULL;
    uint8_t *b = (uint8_t *)malloc(cb);
    struct disk e = {{0}, (int32_t *)malloc((size_t)pos * sizeof(int32_t)), (int32_t *)malloc((size_t)pos * sizeof(int32_t)),
                     (uint8_t (*)[32])malloc((size_t)pos * 32), pos, fb, time(NULL)};
    if (!host && (own = malloc(sb)) && !B_STASH_OUT(r, k, own)) host = own;
    uint8_t h[STORE_HEAD] = {0}, state[32];
    int ok = b && e.ids && e.ps && e.key && host && !state_digest(host, sb, state);
    char p[4200], tmp[4300];
    if (ok) {
        cells_pack(lc, b);
        cells_name(r, b, cb, e.name);
        memcpy(e.ids, b, (size_t)pos * sizeof(int32_t));
        memcpy(e.ps, b + (size_t)pos * sizeof(int32_t), (size_t)pos * sizeof(int32_t));
        memcpy(e.key, b + (size_t)pos * 2 * sizeof(int32_t), (size_t)pos * 32);
        uint32_t ver = 1, hb = STORE_HEAD; int32_t ip = pos; uint64_t s8 = sb, c8 = cb;
        memcpy(h, STORE_MAGIC, 8); memcpy(h + 8, &ver, 4); memcpy(h + 12, &hb, 4); memcpy(h + 16, B_LAYOUT, strlen(B_LAYOUT));
        memcpy(h + 32, r->model, 32); memcpy(h + 64, e.name, 32); memcpy(h + 96, state, 32);
        memcpy(h + 128, &ip, 4); memcpy(h + 136, &s8, 8); memcpy(h + 144, &c8, 8);
        disk_path(r, e.name, p, sizeof p);
        snprintf(tmp, sizeof tmp, "%s.%ld.part", p, (long)getpid());   /* whole or not at all: renamed when written */
        FILE *f = fopen(tmp, "wb");
        ok = f && fwrite(h, 1, STORE_HEAD, f) == STORE_HEAD && fwrite(b, 1, cb, f) == cb && fwrite(host, 1, sb, f) == sb;
        if (f && fclose(f)) ok = 0;
        if (!ok || rename(tmp, p)) { remove(tmp); ok = 0; fprintf(stderr, "datum: the store could not write %s\n", p); }
    }
    free(b); free(own);
    if (!ok) { free(e.ids); free(e.ps); free(e.key); return; }
    for (int i = 0; i < r->n_dk; i++) {                              /* written: the starts this one goes past go */
        struct disk *d = &r->dk[i];
        cells dc = {d->ids, d->ps, (const uint8_t (*)[32])d->key, d->pos};
        if (d->ids && lcp(dc, lc) == d->pos) { disk_drop(r, i, 1); i--; }
    }
    if (disk_add(r, &e)) { free(e.ids); free(e.ps); free(e.key); }
    disk_room(r, 0);
}

int df_run_store(df_run *r, const char *dir, size_t bytes, const char **paths, int n_paths) {
    disk_forget(r);
    if (!dir || !bytes) return 0;
    mkdir(dir, 0700);
    struct stat ds;                             /* this user's, and no one else may write it */
    if (stat(dir, &ds) || !S_ISDIR(ds.st_mode) || ds.st_uid != geteuid() || (ds.st_mode & 022)) return 1;
    DIR *d = opendir(dir);
    if (!d || fingerprint(paths, n_paths, r->model) || !(r->dir = strdup(dir))) { if (d) closedir(d); return 1; }
    r->dk_cap = bytes;
    struct dirent *de;
    time_t now = time(NULL);
    while ((de = readdir(d))) {
        size_t l = strlen(de->d_name);
        char p[4200];
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        struct stat st;
        int hex = l >= 68;
        for (int i = 0; i < 64 && hex; i++) hex = (de->d_name[i] >= '0' && de->d_name[i] <= '9') || (de->d_name[i] >= 'a' && de->d_name[i] <= 'f');
        if (!hex || strncmp(de->d_name + 64, ".dst", 4)) continue;
        if (l > 74 && de->d_name[68] == '.' && !strcmp(de->d_name + l - 5, ".part")) {   /* a write cut short an hour ago or more */
            if (!stat(p, &st) && now - st.st_mtime > 3600) remove(p);
            continue;
        }
        if (l != 68) continue;
        FILE *f = fopen(p, "rb");
        if (!f) continue;
        struct disk e; uint8_t state[32]; size_t sb;
        int why = disk_head(r, f, &e, state, &sb);
        struct stat fs;
        if (!why && (fstat(fileno(f), &fs) || (size_t)fs.st_size != e.bytes)) { free(e.ids); free(e.ps); free(e.key); why = 2; }
        fclose(f);
        if (why == 2) remove(p);
        if (why == 1 && !stat(p, &st)) {           /* another model's, layout's or context's: counted, never restored */
            memset(&e, 0, sizeof e);
            for (int i = 0; i < 32; i++) {
                int hi = de->d_name[2 * i], lo = de->d_name[2 * i + 1];
                e.name[i] = (uint8_t)(((hi <= '9' ? hi - '0' : hi - 'a' + 10) << 4) | (lo <= '9' ? lo - '0' : lo - 'a' + 10));
            }
            e.bytes = (size_t)st.st_size; e.used = st.st_mtime;
            disk_add(r, &e);
        }
        if (why) continue;
        e.used = fs.st_mtime;
        if (disk_add(r, &e)) { free(e.ids); free(e.ps); free(e.key); }
    }
    closedir(d);
    disk_room(r, 0);
    return 0;
}
void df_run_store_stats(const df_run *r, int *n, size_t *bytes) { *n = r->n_dk; *bytes = r->dk_bytes; }
void df_run_park(df_run *r) {
    if (!r->dir) return;
    B_BIND(r);
    int k = latest(r, 0);
    if (k >= 0) disk_put(r, k, NULL);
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
    if ((r->st_cap || r->dir) && same < r->pos) stash_live(r, same);
    if (r->n_st || r->n_dk) restore(r, ids, n, &same);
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
