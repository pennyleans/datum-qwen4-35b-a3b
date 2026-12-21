/* GGUF reader. The header is parsed from the mapping; nothing is copied but names. */
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE     /* madvise, MADV_PAGEOUT and O_DIRECT: a -std=c17 build hides them otherwise */
#endif
#include "df_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

typedef struct { char *key; int type; const uint8_t *val; } kv_t;
struct df_gguf {
    const uint8_t **map; size_t *map_n; char **path; int n_map;
    uint64_t *map_id;           /* each mapped file's device and inode (POSIX; 0 elsewhere), two a file */
    kv_t *kv; int n_kv;
    df_tensor *t; int n_t;
};

static const int VSZ[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

int df_type_block(int type, int *elems) {
    int e = 0, b = 0;
    switch (type) {
        case DF_F32: e = 1; b = 4; break;
        case DF_F16: case DF_BF16: e = 1; b = 2; break;
        case DF_Q8_0: e = 32; b = 34; break;
        case DF_Q4_K: e = 256; b = 144; break;
        case DF_Q5_K: e = 256; b = 176; break;
        case DF_Q6_K: e = 256; b = 210; break;
        case DF_IQ4_XS: e = 256; b = 136; break;
        case DF_GT1_XS: e = 256; b = 64; break;
        case DF_GT2_XS: e = 256; b = 116; break;
        case DF_GT1_E128: e = 128; b = 32; break;
        case DF_GT2_E128: e = 128; b = 60; break;
        case DF_GT4_E128: e = 128; b = 72; break;
        default: break;
    }
    if (elems) *elems = e;
    return b;
}

static const uint8_t *map_file(const char *path, size_t *n, uint64_t id[2]) {
    id[0] = id[1] = 0;
#ifdef _WIN32
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) { CloseHandle(f); return NULL; }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(f);
    if (!m) return NULL;
    const uint8_t *p = (const uint8_t *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);
    *n = (size_t)sz.QuadPart;
    return p;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *n = (size_t)st.st_size;
    id[0] = (uint64_t)st.st_dev; id[1] = (uint64_t)st.st_ino;
    return (const uint8_t *)p;
#endif
}

typedef struct { const uint8_t *p, *end; int bad; } cur_t;
static uint64_t rd(cur_t *c, int n) {
    if (c->bad || (size_t)(c->end - c->p) < (size_t)n) { c->bad = 1; return 0; }
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v |= (uint64_t)c->p[i] << (8 * i);
    c->p += n; return v;
}
static const uint8_t *rstr(cur_t *c, uint64_t *n) {
    *n = rd(c, 8);
    if (c->bad || (uint64_t)(c->end - c->p) < *n) { c->bad = 1; return NULL; }
    const uint8_t *s = c->p; c->p += *n; return s;
}
static void skip_val(cur_t *c, int type) {
    if (type == 8) { uint64_t n; rstr(c, &n); return; }
    if (type == 9) {
        int et = (int)rd(c, 4); uint64_t n = rd(c, 8);
        if (et == 8) { for (uint64_t i = 0; i < n && !c->bad; i++) { uint64_t m; rstr(c, &m); } return; }
        if (et < 0 || et > 12 || VSZ[et] == 0 || (uint64_t)(c->end - c->p) / (uint64_t)VSZ[et] < n) { c->bad = 1; return; }
        c->p += n * (uint64_t)VSZ[et]; return;
    }
    if (type < 0 || type > 12 || VSZ[type] == 0) { c->bad = 1; return; }
    rd(c, VSZ[type]);
}
static char *dupstr(const uint8_t *s, uint64_t n) {
    char *d = (char *)malloc((size_t)n + 1);
    if (d) { memcpy(d, s, (size_t)n); d[n] = 0; }
    return d;
}

static void unmap(const uint8_t *m, size_t n) {
#ifdef _WIN32
    (void)n; UnmapViewOfFile(m);
#else
    munmap((void *)m, n);
#endif
}
static void advise(const uint8_t *lo, const uint8_t *hi, size_t pg, size_t *done) {
#if !defined(_WIN32) && defined(MADV_PAGEOUT)
    uintptr_t a = ((uintptr_t)lo + pg - 1) / pg * pg, b = (uintptr_t)hi / pg * pg;
    if (b > a && madvise((void *)a, (size_t)(b - a), MADV_PAGEOUT) == 0) *done += (size_t)(b - a);
#else
    (void)lo; (void)hi; (void)pg; (void)done;
#endif
}
#ifndef _WIN32
/* The whole pages of [at, end) outside the nk kept ranges (rounded out to whole pages). */
static size_t release_in(const uint8_t *at, const uint8_t *end, const uint8_t *const *keep, const size_t *keep_n, int nk, size_t pg) {
    size_t done = 0;
    while (at < end) {      /* the next kept range at or after `at` */
        const uint8_t *klo = end, *khi = end;
        for (int k = 0; k < nk; k++) {
            if (!keep[k] || keep[k] + keep_n[k] <= at || keep[k] >= end) continue;
            const uint8_t *lo = keep[k] < at ? at : keep[k];
            if (lo < klo) { klo = lo; khi = keep[k] + keep_n[k]; }
        }
        advise(at, klo, pg, &done);
        at = khi;
    }
    return done;
}
#endif
size_t df_gguf_release(const df_gguf *g, const uint8_t *const *keep, const size_t *keep_n, int nk) {
    size_t done = 0;
#ifndef _WIN32
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    for (int i = 0; i < g->n_map; i++) done += release_in(g->map[i], g->map[i] + g->map_n[i], keep, keep_n, nk, pg);
#else
    (void)g; (void)keep; (void)keep_n; (void)nk;
#endif
    return done;
}
size_t df_gguf_release_span(const df_gguf *g, const uint8_t *p, size_t n, const uint8_t *const *keep, const size_t *keep_n, int nk) {
    size_t done = 0;
#ifndef _WIN32
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    for (int i = 0; i < g->n_map; i++) {
        const uint8_t *lo = p > g->map[i] ? p : g->map[i], *hi = g->map[i] + g->map_n[i];
        if (p + n < hi) hi = p + n;
        if (lo < hi) done += release_in(lo, hi, keep, keep_n, nk, pg);
    }
#else
    (void)g; (void)p; (void)n; (void)keep; (void)keep_n; (void)nk;
#endif
    return done;
}
#ifndef _WIN32
/* The file of mapping i opened again, only if it is still the file that was mapped (same device, inode
   and size: not replaced, and the path not read against another directory); else -1. */
static int open_same(const df_gguf *g, int i, int flags) {
    int fd = open(g->path[i], flags);
    struct stat st;
    if (fd >= 0 && (fstat(fd, &st) != 0 || (uint64_t)st.st_dev != g->map_id[2 * i] || (uint64_t)st.st_ino != g->map_id[2 * i + 1]
                    || (size_t)st.st_size != g->map_n[i])) { close(fd); fd = -1; }
    return fd;
}
#endif
const uint8_t *df_gguf_read(const df_gguf *g, const uint8_t *p, size_t n, uint8_t **buf, size_t *cap) {
#ifndef _WIN32
    for (int i = 0; i < g->n_map; i++) {
        if (p < g->map[i] || n > g->map_n[i] || (size_t)(p - g->map[i]) > g->map_n[i] - n || !g->path[i]) continue;
        const size_t al = 4096, off = (size_t)(p - g->map[i]), lo = off / al * al, need = (off + n + al - 1) / al * al - lo;
        if (need > *cap) {
            void *q = NULL;
            free(*buf); *buf = NULL; *cap = 0;
            if (posix_memalign(&q, al, need)) return NULL;
            *buf = (uint8_t *)q; *cap = need;
        }
        int direct = 0, fd = -1;
#ifdef O_DIRECT
        fd = open_same(g, i, O_RDONLY | O_DIRECT); direct = fd >= 0;
#endif
        if (fd < 0) fd = open_same(g, i, O_RDONLY);
        if (fd < 0) return NULL;
        size_t got = 0;
        while (got < need) {    /* the last block can run past the end of the file: a short read there */
            const ssize_t r = pread(fd, *buf + got, need - got, (off_t)(lo + got));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && direct) {          /* a file system that takes no O_DIRECT reads */
                close(fd); direct = 0;
                if ((fd = open_same(g, i, O_RDONLY)) < 0) return NULL;
                continue;
            }
            if (r <= 0) break;
            got += (size_t)r;
        }
#ifdef POSIX_FADV_DONTNEED
        if (!direct) (void)posix_fadvise(fd, (off_t)lo, (off_t)need, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        return got >= off - lo + n ? *buf + (off - lo) : NULL;
    }
#else
    (void)g; (void)p; (void)n; (void)buf; (void)cap;
#endif
    return NULL;
}
void df_gguf_random(const uint8_t *p, size_t n) {
#if !defined(_WIN32) && defined(MADV_RANDOM)
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE), a = (uintptr_t)p / pg * pg;
    if (p && n) (void)madvise((void *)a, (size_t)((uintptr_t)p + n - a), MADV_RANDOM);
#else
    (void)p; (void)n;
#endif
}
/* A failed open leaves nothing behind: a g it made is closed, a g it was given keeps what it held
   (plus the file's mapping and the entries read so far, which df_gguf_close releases). */
df_gguf *df_gguf_open(df_gguf *g, const char *path, char *err, int cap) {
    df_gguf *const given = g;
    uint64_t *off = NULL;
    size_t n = 0;
    uint64_t id[2];
    const uint8_t *m = map_file(path, &n, id);
    if (!m) { snprintf(err, (size_t)cap, "%s: cannot map", path); return NULL; }
    cur_t c = {m, m + n, 0};
    if (n < 24 || memcmp(m, "GGUF", 4) != 0) { unmap(m, n); snprintf(err, (size_t)cap, "%s: not GGUF", path); return NULL; }
    c.p += 4;
    uint32_t ver = (uint32_t)rd(&c, 4);
    uint64_t nt = rd(&c, 8), nk = rd(&c, 8);
    if (ver < 2 || ver > 3) { unmap(m, n); snprintf(err, (size_t)cap, "%s: GGUF version %u", path, ver); return NULL; }
    /* an entry takes at least 13 (key) or 24 (tensor) bytes of the file; the counters are int */
    if (nk > n / 13 || nt > n / 24 || nk > 1u << 24 || nt > 1u << 24) { unmap(m, n); snprintf(err, (size_t)cap, "%s: entry counts past the file", path); return NULL; }
    if (!g) g = (df_gguf *)calloc(1, sizeof *g);
    g->map = (const uint8_t **)realloc((void *)g->map, sizeof *g->map * (size_t)(g->n_map + 1));
    g->map_n = (size_t *)realloc(g->map_n, sizeof *g->map_n * (size_t)(g->n_map + 1));
    g->path = (char **)realloc(g->path, sizeof *g->path * (size_t)(g->n_map + 1));
    g->map_id = (uint64_t *)realloc(g->map_id, sizeof *g->map_id * 2 * (size_t)(g->n_map + 1));
    g->path[g->n_map] = dupstr((const uint8_t *)path, strlen(path));
    g->map_id[2 * g->n_map] = id[0]; g->map_id[2 * g->n_map + 1] = id[1];
    g->map[g->n_map] = m; g->map_n[g->n_map++] = n;
    g->kv = (kv_t *)realloc(g->kv, sizeof *g->kv * ((size_t)g->n_kv + (size_t)nk + 1));
    uint64_t align = 32;
    for (uint64_t i = 0; i < nk && !c.bad; i++) {
        uint64_t kn; const uint8_t *ks = rstr(&c, &kn);
        int type = (int)rd(&c, 4);
        if (c.bad) break;
        kv_t *e = &g->kv[g->n_kv];
        e->key = dupstr(ks, kn); e->type = type; e->val = c.p;
        skip_val(&c, type);
        if (c.bad) { free(e->key); break; }
        if (!strcmp(e->key, "general.alignment") && type == 4) { cur_t t = {e->val, c.end, 0}; align = rd(&t, 4); }
        /* the first file's keys win: later shards repeat split bookkeeping only */
        int dup = 0;
        for (int j = 0; j < g->n_kv; j++) if (!strcmp(g->kv[j].key, e->key)) dup = 1;
        if (dup) free(e->key); else g->n_kv++;
    }
    int t0 = g->n_t;
    g->t = (df_tensor *)realloc(g->t, sizeof *g->t * ((size_t)g->n_t + (size_t)nt + 1));
    off = (uint64_t *)malloc(sizeof *off * (size_t)(nt + 1));
    for (uint64_t i = 0; i < nt && !c.bad; i++) {
        uint64_t nn; const uint8_t *ns = rstr(&c, &nn);
        int nd = (int)rd(&c, 4);
        if (c.bad || nd < 1 || nd > 4) { c.bad = 1; break; }
        df_tensor *t = &g->t[g->n_t];
        memset(t, 0, sizeof *t);
        t->n_dims = nd;
        for (int d = 0; d < 4; d++) t->ne[d] = d < nd ? (int64_t)rd(&c, 8) : 1;
        t->type = (int)rd(&c, 4);
        off[i] = rd(&c, 8);
        if (c.bad) break;
        t->name = dupstr(ns, nn);
        g->n_t++;
    }
    if (c.bad) { snprintf(err, (size_t)cap, "%s: truncated header", path); goto fail; }
    if (!align || align > 65536) { snprintf(err, (size_t)cap, "%s: general.alignment outside 1 .. 65536", path); goto fail; }
    uint64_t base = ((uint64_t)(c.p - m) + align - 1) / align * align;
    for (int i = t0; i < g->n_t; i++) {
        df_tensor *t = &g->t[i];
        int el, bb = df_type_block(t->type, &el);
        if (t->type == DF_I32) { el = 1; bb = 4; }      /* held for its bounds only: no product reads I32 */
        if (t->type == DF_I8) { el = 1; bb = 1; }       /* the same: raw bytes (L-9 scale records) */
        uint64_t rows = (uint64_t)(t->ne[1] * t->ne[2] * t->ne[3]);
        t->bytes = bb ? (size_t)((uint64_t)t->ne[0] / (uint64_t)el * (uint64_t)bb * rows) : 0;
        uint64_t o = base + off[i - t0];
        if (bb && ((uint64_t)t->ne[0] % (uint64_t)el != 0 || o > n || n - o < t->bytes)) {
            snprintf(err, (size_t)cap, "%s: tensor %s out of bounds", path, t->name); goto fail;
        }
        t->data = m + o;
    }
    free(off);
    return g;
fail:
    free(off);
    if (!given) df_gguf_close(g);
    return NULL;
}

void df_gguf_close(df_gguf *g) {
    if (!g) return;
    for (int i = 0; i < g->n_map; i++) { unmap(g->map[i], g->map_n[i]); free(g->path[i]); }
    for (int i = 0; i < g->n_kv; i++) free(g->kv[i].key);
    for (int i = 0; i < g->n_t; i++) free((void *)g->t[i].name);
    free((void *)g->map); free(g->map_n); free(g->map_id); free(g->path); free(g->kv); free(g->t); free(g);
}

int df_gguf_map(const df_gguf *g, int i, const uint8_t **p, size_t *n) {
    if (!g || i < 0 || i >= g->n_map) return 1;
    *p = g->map[i]; *n = g->map_n[i]; return 0;
}

void *df_pages(size_t n) {
#ifdef _WIN32
    return VirtualAlloc(NULL, n ? n : 1, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *p = mmap(NULL, n ? n : 1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}
void df_pages_free(void *p, size_t n) {
    if (!p) return;
#ifdef _WIN32
    (void)n; VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, n ? n : 1);
#endif
}

const df_tensor *df_gguf_tensor(const df_gguf *g, const char *name) {
    for (int i = 0; i < g->n_t; i++) if (!strcmp(g->t[i].name, name)) return &g->t[i];
    return NULL;
}
int df_gguf_n_tensors(const df_gguf *g) { return g->n_t; }
const df_tensor *df_gguf_tensor_at(const df_gguf *g, int i) { return &g->t[i]; }

static const kv_t *find(const df_gguf *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++) if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}
static uint64_t le(const uint8_t *p, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
uint64_t df_gguf_arr_u64(int et, const uint8_t *p, uint64_t i) {
    int n = VSZ[et];
    uint64_t v = le(p + i * (uint64_t)n, n);
    if (et == 1) return (uint64_t)(int64_t)(int8_t)v;
    if (et == 3) return (uint64_t)(int64_t)(int16_t)v;
    if (et == 5) return (uint64_t)(int64_t)(int32_t)v;
    return v;
}
int df_gguf_u64(const df_gguf *g, const char *key, uint64_t *v) {
    const kv_t *e = find(g, key);
    if (!e || e->type == 6 || e->type == 8 || e->type == 9 || e->type == 12) return 1;
    *v = df_gguf_arr_u64(e->type, e->val, 0); return 0;
}
int df_gguf_f32(const df_gguf *g, const char *key, float *v) {
    const kv_t *e = find(g, key);
    if (!e || e->type != 6) return 1;
    memcpy(v, e->val, 4); return 0;
}
int df_gguf_str(const df_gguf *g, const char *key, const char **s, size_t *n) {
    const kv_t *e = find(g, key);
    if (!e || e->type != 8) return 1;
    *n = (size_t)le(e->val, 8); *s = (const char *)e->val + 8; return 0;
}
int df_gguf_strs(const df_gguf *g, const char *key, uint64_t *count, const uint8_t **p) {
    const kv_t *e = find(g, key);
    if (!e || e->type != 9 || (int)le(e->val, 4) != 8) return 1;
    *count = le(e->val + 4, 8); *p = e->val + 12;
    return 0;
}
int df_gguf_arr(const df_gguf *g, const char *key, int *et, uint64_t *count, const uint8_t **p) {
    const kv_t *e = find(g, key);
    if (!e || e->type != 9) return 1;
    *et = (int)le(e->val, 4); *count = le(e->val + 4, 8); *p = e->val + 12;
    return (*et == 8 || *et == 9) ? 1 : 0;
}
