/* Tokenizer. Each step follows the stock runtime at llama.cpp 60caf033b so that the ids are equal
 * (THIRD-PARTY.md); tools/check_tok.sh compares the two on a corpus.
 *   1. cut the text at special tokens, longest token first (ties: lower id)
 *   2. decode UTF-8 (a bad byte becomes U+FFFD), split into words by the "qwen35" pattern
 *   3. write each word's bytes as the vocabulary's byte letters
 *   4. merge neighbors by rank: lowest rank first, leftmost on a tie
 * Stock orders special tokens of equal length with an unstable sort; the tie rule here is defined. */
#include "df_tok.h"
#include "df_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "df_unitab.h"

#if DF_UNI_APOS != 0
#error "the apostrophe rule assumes only ASCII letters lower to s t m d r e v l"
#endif

enum { A_UNKNOWN = 1, A_UNUSED = 2, A_NORMAL = 4, A_CONTROL = 8, A_USER = 16, A_BYTE = 32 };
typedef struct { const char *s; uint32_t n; } str;

struct df_tok {
    df_gguf *g;
    int n, n_merge, n_special;
    str *text; uint8_t *attr;
    uint32_t *th, th_cap;            /* token text -> id + 1 */
    str *ml, *mr;                    /* merge i joins ml[i] and mr[i]; i is its rank */
    uint32_t *mh, mh_cap;            /* (left, right) -> rank + 1 */
    int32_t *special;
    int ignore_merges, add_bos, add_eos;
    int32_t bos, eos;
    uint16_t byte_cpt[256];          /* the letter that stands for a byte */
    int16_t cpt_byte[324];
};

static uint32_t hash(const char *s, uint32_t n, uint32_t h) {
    for (uint32_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 16777619u;
    return h;
}
static int32_t tok_find(const df_tok *t, const char *s, size_t n) {
    for (uint32_t i = hash(s, (uint32_t)n, 2166136261u) & (t->th_cap - 1);; i = (i + 1) & (t->th_cap - 1)) {
        uint32_t v = t->th[i];
        if (!v) return -1;
        if (t->text[v - 1].n == n && !memcmp(t->text[v - 1].s, s, n)) return (int32_t)(v - 1);
    }
}
static uint32_t pair_hash(const char *a, uint32_t an, const char *b, uint32_t bn) {
    return hash(b, bn, hash(a, an, 2166136261u) * 31u + 0x9e3779b9u);
}
static int rank_find(const df_tok *t, const char *a, uint32_t an, const char *b, uint32_t bn) {
    if (!t->mh_cap) return -1;
    for (uint32_t i = pair_hash(a, an, b, bn) & (t->mh_cap - 1);; i = (i + 1) & (t->mh_cap - 1)) {
        uint32_t v = t->mh[i];
        if (!v) return -1;
        if (t->ml[v - 1].n == an && t->mr[v - 1].n == bn && !memcmp(t->ml[v - 1].s, a, an) && !memcmp(t->mr[v - 1].s, b, bn))
            return (int)(v - 1);
    }
}
static uint64_t le64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static int key_is(const df_gguf *g, const char *key, const char *want) {
    const char *s; size_t n;
    return !df_gguf_str(g, key, &s, &n) && n == strlen(want) && !memcmp(s, want, n);
}
static uint32_t pow2(uint64_t n) { uint32_t c = 16; while (c < 2 * n) c *= 2; return c; }

/* Names the stock runtime makes control tokens whatever type the file gives them. */
static const char *const CONTROL_NAMES[] = {
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]",
    "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>", "<end_of_utterance>", "<|eom_id|>",
    "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<\xef\xbd\x9c" "fim\xe2\x96\x81" "begin\xef\xbd\x9c>", "<PRE>", "\xe2\x96\x81<PRE>",
    "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>",
    "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<\xef\xbd\x9c" "fim\xe2\x96\x81hole\xef\xbd\x9c>", "<SUF>", "\xe2\x96\x81<SUF>",
    "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>",
    "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<\xef\xbd\x9c" "fim\xe2\x96\x81" "end\xef\xbd\x9c>", "<MID>", "\xe2\x96\x81<MID>",
    "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>",
    "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]",
    "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>", "<|file_sep|>", "<|plamo:file_separator|>",
    "<|eot|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "</s>", "[EOS]", "<eos>", "<turn|>", "<|tool_response>",
    "[e~[", "<|ifm|im_end|>"};
static const char *const USER_NAMES[] = {"<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"};

static const df_tok *g_sort;   /* qsort has no context argument in C17 */
static int by_len_cmp(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    if (g_sort->text[x].n != g_sort->text[y].n) return g_sort->text[x].n > g_sort->text[y].n ? -1 : 1;
    return x < y ? -1 : x > y;
}

df_tok *df_tok_open(const char *path, char *err, int cap) {
    df_gguf *g = df_gguf_open(NULL, path, err, cap);
    if (!g) return NULL;
    df_tok *t = (df_tok *)calloc(1, sizeof *t);
    const uint8_t *p; uint64_t n, nm = 0;
    const char *why = NULL;
    t->g = g;
    if (!key_is(g, "tokenizer.ggml.model", "gpt2")) why = "tokenizer.ggml.model is not gpt2";
    else if (key_is(g, "tokenizer.ggml.pre", "qwen4")) t->ignore_merges = 1;
    else if (!key_is(g, "tokenizer.ggml.pre", "qwen35")) why = "tokenizer.ggml.pre is neither qwen4 nor qwen35";
    if (!why && (df_gguf_strs(g, "tokenizer.ggml.tokens", &n, &p) || n == 0 || n > 0x7fffffff)) why = "no token list";
    if (why) { snprintf(err, (size_t)cap, "%s: %s", path, why); df_tok_close(t); return NULL; }
    t->n = (int)n;
    t->text = (str *)calloc((size_t)n, sizeof *t->text);
    t->attr = (uint8_t *)calloc((size_t)n, 1);
    t->th_cap = pow2(n);
    t->th = (uint32_t *)calloc(t->th_cap, sizeof *t->th);
    for (int i = 0; i < t->n; i++) {
        uint64_t l = le64(p);
        t->text[i].s = (const char *)p + 8; t->text[i].n = (uint32_t)l; p += 8 + l;
        t->attr[i] = A_NORMAL;
        uint32_t h = hash(t->text[i].s, t->text[i].n, 2166136261u) & (t->th_cap - 1);
        while (t->th[h]) {
            const str *o = &t->text[t->th[h] - 1];
            if (o->n == l && !memcmp(o->s, t->text[i].s, l)) { snprintf(err, (size_t)cap, "%s: token %d repeats an earlier token", path, i); df_tok_close(t); return NULL; }
            h = (h + 1) & (t->th_cap - 1);
        }
        t->th[h] = (uint32_t)i + 1;
    }
    int et; uint64_t nt; const uint8_t *tp;
    if (!df_gguf_arr(g, "tokenizer.ggml.token_type", &et, &nt, &tp) && nt == n) {
        static const uint8_t MAP[7] = {0, A_NORMAL, A_UNKNOWN, A_CONTROL, A_USER, A_UNUSED, A_BYTE};
        for (int i = 0; i < t->n; i++) {
            uint64_t ty = df_gguf_arr_u64(et, tp, (uint64_t)i);
            t->attr[i] = ty < 7 ? MAP[ty] : 0;
            /* stock reads a byte-type token of this vocabulary type as "<0xXX>" and fails on any other text */
            if (ty == 6) { snprintf(err, (size_t)cap, "%s: token %d has the byte type, which this tokenizer does not carry", path, i); df_tok_close(t); return NULL; }
        }
    }
    for (size_t i = 0; i < sizeof CONTROL_NAMES / sizeof *CONTROL_NAMES; i++) {
        int32_t id = tok_find(t, CONTROL_NAMES[i], strlen(CONTROL_NAMES[i]));
        if (id >= 0) t->attr[id] |= A_CONTROL;
    }
    for (size_t i = 0; i < sizeof USER_NAMES / sizeof *USER_NAMES; i++) {
        int32_t id = tok_find(t, USER_NAMES[i], strlen(USER_NAMES[i]));
        if (id >= 0) t->attr[id] = A_USER;
    }
    if (!df_gguf_strs(g, "tokenizer.ggml.merges", &nm, &p) && nm > 0 && nm <= 0x7fffffff) {
        t->n_merge = (int)nm;
        t->ml = (str *)calloc((size_t)nm, sizeof *t->ml); t->mr = (str *)calloc((size_t)nm, sizeof *t->mr);
        t->mh_cap = pow2(nm);
        t->mh = (uint32_t *)calloc(t->mh_cap, sizeof *t->mh);
        for (int i = 0; i < t->n_merge; i++) {
            uint64_t l = le64(p);
            const char *w = (const char *)p + 8, *sep = l > 1 ? (const char *)memchr(w + 1, ' ', (size_t)l - 1) : NULL;
            p += 8 + l;
            /* a NUL inside an entry ends it, as the stock C string does */
            const char *z = (const char *)memchr(w, 0, (size_t)l);
            if (z) { l = (uint64_t)(z - w); if (sep && sep >= z) sep = NULL; }
            t->ml[i].s = w; t->ml[i].n = sep ? (uint32_t)(sep - w) : 0;
            t->mr[i].s = sep ? sep + 1 : w + l; t->mr[i].n = sep ? (uint32_t)(l - (uint64_t)(sep + 1 - w)) : 0;
            uint32_t h = pair_hash(t->ml[i].s, t->ml[i].n, t->mr[i].s, t->mr[i].n) & (t->mh_cap - 1);
            int dup = 0;
            while (t->mh[h]) {
                uint32_t v = t->mh[h] - 1;
                if (t->ml[v].n == t->ml[i].n && t->mr[v].n == t->mr[i].n && !memcmp(t->ml[v].s, t->ml[i].s, t->ml[i].n) &&
                    !memcmp(t->mr[v].s, t->mr[i].s, t->mr[i].n)) { dup = 1; break; }   /* the first rank stands */
                h = (h + 1) & (t->mh_cap - 1);
            }
            if (!dup) t->mh[h] = (uint32_t)i + 1;
        }
    }
    uint64_t v;
    t->bos = 11; t->eos = 11;       /* the stock defaults of this vocabulary type */
    if (!df_gguf_u64(g, "tokenizer.ggml.bos_token_id", &v) && v < n) t->bos = (int32_t)v;
    if (!df_gguf_u64(g, "tokenizer.ggml.eos_token_id", &v) && v < n) t->eos = (int32_t)v;
    if (!df_gguf_u64(g, "tokenizer.ggml.add_bos_token", &v)) t->add_bos = v != 0;
    if (!df_gguf_u64(g, "tokenizer.ggml.add_eos_token", &v)) t->add_eos = v != 0;
    t->special = (int32_t *)calloc((size_t)n, sizeof *t->special);
    for (int i = 0; i < t->n; i++) if (t->attr[i] & (A_CONTROL | A_USER | A_UNKNOWN)) {
        if (t->text[i].n == 0) { snprintf(err, (size_t)cap, "%s: special token %d is empty", path, i); df_tok_close(t); return NULL; }
        t->special[t->n_special++] = i;
    }
    g_sort = t;
    qsort(t->special, (size_t)t->n_special, sizeof *t->special, by_len_cmp);
    int k = 0;
    memset(t->cpt_byte, -1, sizeof t->cpt_byte);
    for (int c = 0; c < 256; c++) {
        int plain = (c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF);
        t->byte_cpt[c] = (uint16_t)(plain ? c : 256 + k++);
        t->cpt_byte[t->byte_cpt[c]] = (int16_t)c;
    }
    return t;
}

void df_tok_close(df_tok *t) {
    if (!t) return;
    free(t->text); free(t->attr); free(t->th); free(t->ml); free(t->mr); free(t->mh); free(t->special);
    df_gguf_close(t->g);
    free(t);
}
int df_tok_n(const df_tok *t) { return t->n; }

/* ---- UTF-8, as the stock decoder reads it ---- */
static uint32_t cpt_next(const uint8_t *s, size_t n, size_t *o) {
    size_t i = *o;
    uint8_t c = s[i];
#define CONT(k) (i + (k) < n && (s[i + (k)] & 0xc0) == 0x80)
    if (!(c & 0x80)) { *o = i + 1; return c; }
    if (c & 0x40) {
        if (!(c & 0x20)) {
            if (CONT(1)) { uint32_t r = (uint32_t)(c & 0x1f) << 6 | (s[i + 1] & 0x3f); if (r >= 0x80) { *o = i + 2; return r; } }
        } else if (!(c & 0x10)) {
            if (CONT(1) && CONT(2)) {
                uint32_t r = (uint32_t)(c & 0x0f) << 12 | (uint32_t)(s[i + 1] & 0x3f) << 6 | (s[i + 2] & 0x3f);
                if (r >= 0x800) { *o = i + 3; return r; }
            }
        } else if (!(c & 0x08)) {
            if (CONT(1) && CONT(2) && CONT(3)) {
                uint32_t r = (uint32_t)(c & 0x07) << 18 | (uint32_t)(s[i + 1] & 0x3f) << 12 | (uint32_t)(s[i + 2] & 0x3f) << 6 | (s[i + 3] & 0x3f);
                if (r >= 0x10000 && r <= 0x10ffff) { *o = i + 4; return r; }
            }
        }
    }
#undef CONT
    *o = i + 1;
    return 0xFFFD;
}
static int utf8_put(uint32_t c, uint8_t *b) {
    if (c < 0x80) { b[0] = (uint8_t)c; return 1; }
    if (c < 0x800) { b[0] = (uint8_t)(0xc0 | c >> 6); b[1] = (uint8_t)(0x80 | (c & 0x3f)); return 2; }
    if (c < 0x10000) { b[0] = (uint8_t)(0xe0 | c >> 12); b[1] = (uint8_t)(0x80 | (c >> 6 & 0x3f)); b[2] = (uint8_t)(0x80 | (c & 0x3f)); return 3; }
    b[0] = (uint8_t)(0xf0 | c >> 18); b[1] = (uint8_t)(0x80 | (c >> 12 & 0x3f)); b[2] = (uint8_t)(0x80 | (c >> 6 & 0x3f)); b[3] = (uint8_t)(0x80 | (c & 0x3f));
    return 4;
}

/* class bits of a code point: 1 letter, 2 number, 4 mark, 8 white space; 16 marks "present" */
enum { LET = 1, NUM = 2, MRK = 4, WS = 8, HERE = 16 };
static int cls_of(uint32_t c) {
    int lo = 0, hi = DF_UNI_RANGES - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if ((df_uni_range[mid] >> 4) <= c) lo = mid; else hi = mid - 1;
    }
    return (int)(df_uni_range[lo] & 15) | HERE;
}

/* ---- growable outputs ---- */
typedef struct { int32_t *v; int n, cap, bad; } ids_t;
static void push(ids_t *o, int32_t id) {
    if (o->n == o->cap) {
        int32_t *nv = (int32_t *)realloc(o->v, sizeof *nv * (size_t)(o->cap = o->cap ? 2 * o->cap : 256));
        if (!nv) { o->bad = 1; o->n = 0; o->cap /= 2; if (!o->cap) return; nv = o->v; if (!nv) { o->cap = 0; return; } }
        o->v = nv;
    }
    o->v[o->n++] = id;
}

/* ---- one word: merges ---- */
typedef struct { int prev, next; uint32_t off, n; } sym_t;
typedef struct { int left, right, rank; uint32_t size; } big_t;
typedef struct { sym_t *s; int ns, cs; big_t *q; int nq, cq; uint8_t *w; size_t cw; uint32_t *c; uint8_t *k; size_t cc; int bad; } work_t;

static int before(const big_t *a, const big_t *b) { return a->rank < b->rank || (a->rank == b->rank && a->left < b->left); }
static void q_push(work_t *k, big_t b) {
    if (k->nq == k->cq) {
        big_t *nq = (big_t *)realloc(k->q, sizeof *nq * (size_t)(k->cq = k->cq ? 2 * k->cq : 64));
        if (!nq) { k->bad = 1; k->cq /= 2; return; }
        k->q = nq;
    }
    int i = k->nq++;
    while (i > 0 && before(&b, &k->q[(i - 1) / 2])) { k->q[i] = k->q[(i - 1) / 2]; i = (i - 1) / 2; }
    k->q[i] = b;
}
static big_t q_pop(work_t *k) {
    big_t top = k->q[0], last = k->q[--k->nq];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= k->nq) break;
        if (c + 1 < k->nq && before(&k->q[c + 1], &k->q[c])) c++;
        if (!before(&k->q[c], &last)) break;
        k->q[i] = k->q[c]; i = c;
    }
    if (k->nq) k->q[i] = last;
    return top;
}
static void bigram(const df_tok *t, work_t *k, int l, int r) {
    if (l < 0 || r < 0) return;
    const sym_t *a = &k->s[l], *b = &k->s[r];
    int rank = rank_find(t, (const char *)k->w + a->off, a->n, (const char *)k->w + b->off, b->n);
    if (rank < 0) return;
    q_push(k, (big_t){l, r, rank, a->n + b->n});
}
/* the word is k->w[0 .. n) in byte letters */
static void word(const df_tok *t, work_t *k, size_t n, ids_t *out) {
    k->ns = 0; k->nq = 0;
    if ((size_t)k->cs < n + 1) {
        sym_t *ns = (sym_t *)realloc(k->s, sizeof *ns * (n + 1));
        if (!ns) { k->bad = 1; return; }
        k->s = ns; k->cs = (int)(n + 1);
    }
    size_t off = 0;
    if (t->ignore_merges && tok_find(t, (const char *)k->w, n) >= 0) {
        k->s[k->ns++] = (sym_t){-1, -1, 0, (uint32_t)n};
        off = n;
    }
    int index = 0;
    while (off < n) {
        static const uint8_t LEN[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
        size_t l = LEN[k->w[off] >> 4];
        if (l > n - off) l = n - off;
        sym_t s = {index - 1, off + l == n ? -1 : index + 1, (uint32_t)off, (uint32_t)l};
        off += l; index++;
        k->s[k->ns++] = s;
    }
    for (int i = 1; i < k->ns; i++) bigram(t, k, i - 1, i);
    while (k->nq && !k->bad) {
        big_t b = q_pop(k);
        sym_t *l = &k->s[b.left], *r = &k->s[b.right];
        if (l->n == 0 || r->n == 0 || l->n + r->n != b.size) continue;
        l->n += r->n; r->n = 0;
        l->next = r->next;
        if (r->next >= 0) k->s[r->next].prev = b.left;
        bigram(t, k, l->prev, b.left);
        bigram(t, k, b.left, l->next);
    }
    for (int i = 0; i < k->ns; i++) {
        const sym_t *s = &k->s[i];
        if (s->n == 0) continue;
        int32_t id = tok_find(t, (const char *)k->w + s->off, s->n);
        if (id >= 0) { push(out, id); continue; }
        for (uint32_t j = 0; j < s->n; j++) {
            id = tok_find(t, (const char *)k->w + s->off + j, 1);
            if (id >= 0) push(out, id);
        }
    }
}

/* ---- one stretch of plain text: split into words, then merge each ---- */
static void plain(const df_tok *t, work_t *k, const uint8_t *s, size_t n, ids_t *out) {
    if (n == 0) return;
    if (k->cc < n + 1) {
        uint32_t *nc = (uint32_t *)realloc(k->c, sizeof *nc * (n + 1));
        uint8_t *nk = nc ? (uint8_t *)realloc(k->k, n + 1) : NULL;
        if (nc) k->c = nc;
        if (!nk) { k->bad = 1; return; }
        k->k = nk; k->cc = n + 1;
    }
    size_t m = 0;
    for (size_t o = 0; o < n;) { k->c[m] = cpt_next(s, n, &o); k->k[m] = (uint8_t)cls_of(k->c[m]); m++; }
    const uint32_t *c = k->c;
#define CL(p) ((p) < m ? k->k[p] : 0)
#define CP(p) ((p) < m ? c[p] : 0xFFFFFFFFu)
#define LOW(x) ((x) >= 'A' && (x) <= 'Z' ? (x) + 32 : (x))
    size_t prev = 0;
    for (size_t pos = 0; pos < m;) {
        uint32_t cpt = c[pos];
        int f = k->k[pos];
        size_t end;
        if (cpt == '\'' && pos + 1 < m) {
            uint32_t a = LOW(c[pos + 1]);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') { end = pos + 2; goto emit; }
            if (pos + 2 < m) {
                uint32_t b = LOW(c[pos + 2]);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) { end = pos + 3; goto emit; }
            }
        }
        if (!(cpt == '\r' || cpt == '\n' || (f & NUM)) && ((f & (LET | MRK)) || (CL(pos + 1) & (LET | MRK)))) {
            end = pos + 1;
            while (CL(end) & (LET | MRK)) end++;
            goto emit;
        }
        if (f & NUM) { end = pos + 1; goto emit; }
        {
            int f2 = cpt == ' ' ? CL(pos + 1) : f;
            if (!(f2 & (WS | LET | MRK | NUM))) {
                end = pos + (cpt == ' ');
                while (!(f2 & (WS | LET | MRK | NUM)) && (f2 & HERE)) { end++; f2 = CL(end); }
                while (CP(end) == '\r' || CP(end) == '\n') end++;
                goto emit;
            }
        }
        {
            size_t nws = 0, last_nl = 0;
            while (CL(pos + nws) & WS) {
                uint32_t c2 = c[pos + nws];
                if (c2 == '\r' || c2 == '\n') last_nl = pos + nws + 1;
                nws++;
            }
            if (last_nl > 0) { end = last_nl; goto emit; }
            if (nws > 1 && pos + nws < m) { end = pos + nws - 1; goto emit; }
            if (nws > 0) { end = pos + nws; goto emit; }
            end = pos + 1;
        }
emit:
        if (end > prev) {
            /* the word's UTF-8 bytes, each written as its byte letter */
            size_t need = (end - prev) * 8, w = 0;
            if (k->cw < need) {
                uint8_t *nw = (uint8_t *)realloc(k->w, need);
                if (!nw) { k->bad = 1; return; }
                k->w = nw; k->cw = need;
            }
            for (size_t i = prev; i < end; i++) {
                uint8_t u[4];
                int ul = utf8_put(c[i], u);
                for (int j = 0; j < ul; j++) w += (size_t)utf8_put(t->byte_cpt[u[j]], k->w + w);
            }
            word(t, k, w, out);
            if (k->bad) return;
        }
        prev = end; pos = end;
    }
#undef CL
#undef CP
#undef LOW
}

/* ---- special tokens cut the text ---- */
typedef struct { int32_t tok; size_t off, len; } frag_t;      /* tok < 0: plain text */
typedef struct { frag_t *v; int n, cap, bad; } frags_t;
static void fpush(frags_t *f, frag_t x) {
    if (f->n == f->cap) {
        frag_t *nv = (frag_t *)realloc(f->v, sizeof *nv * (size_t)(f->cap = f->cap ? 2 * f->cap : 16));
        if (!nv) { f->bad = 1; f->cap /= 2; return; }
        f->v = nv;
    }
    f->v[f->n++] = x;
}
static const char *find(const char *h, size_t hn, const char *nd, size_t nn) {
    if (nn > hn) return NULL;
    for (const char *p = h, *e = h + hn - nn + 1; p < e; p++) {
        p = (const char *)memchr(p, nd[0], (size_t)(e - p));
        if (!p) return NULL;
        if (!memcmp(p, nd, nn)) return p;
    }
    return NULL;
}

int df_tok_encode(const df_tok *t, const char *text, size_t n, int add_special, int parse_special, int32_t **ids) {
    frags_t a = {0}, b = {0};
    ids_t out = {0};
    work_t k = {0};
    if (n) fpush(&a, (frag_t){-1, 0, n});
    for (int si = 0; si < t->n_special && n && !a.bad && !b.bad && parse_special != DF_TOK_DATA; si++) {
        int32_t id = t->special[si];
        if (parse_special != DF_TOK_SPECIAL && (t->attr[id] & (A_CONTROL | A_UNKNOWN))) continue;
        const str *sp = &t->text[id];
        if (!find(text, n, sp->s, sp->n)) continue;
        b.n = 0;
        for (int i = 0; i < a.n; i++) {
            frag_t f = a.v[i];
            if (f.tok >= 0) { fpush(&b, f); continue; }
            for (;;) {
                const char *m = find(text + f.off, f.len, sp->s, sp->n);
                if (!m) { fpush(&b, f); break; }
                size_t at = (size_t)(m - text);
                if (at > f.off) fpush(&b, (frag_t){-1, f.off, at - f.off});
                fpush(&b, (frag_t){id, 0, 0});
                size_t rest = at + sp->n;
                if (rest >= f.off + f.len) break;
                f.len = f.off + f.len - rest; f.off = rest;
            }
        }
        frags_t s = a; a = b; b = s;
    }
    if (add_special && t->add_bos) push(&out, t->bos);
    for (int i = 0; i < a.n && !k.bad; i++) {
        if (a.v[i].tok >= 0) push(&out, a.v[i].tok);
        else plain(t, &k, (const uint8_t *)text + a.v[i].off, a.v[i].len, &out);
    }
    if (add_special && t->add_eos) push(&out, t->eos);
    int bad = a.bad || b.bad || k.bad || out.bad;
    free(a.v); free(b.v); free(k.s); free(k.q); free(k.w); free(k.c); free(k.k);
    if (bad) { free(out.v); *ids = NULL; return -1; }
    *ids = out.v;
    return out.n;
}

int df_tok_piece(const df_tok *t, int32_t id, int special, char *buf, int cap) {
    if (id < 0 || id >= t->n) return 0;
    int at = t->attr[id];
    const str *s = &t->text[id];
    if (!special && (at & (A_CONTROL | A_UNKNOWN))) return 0;
    if (at & (A_CONTROL | A_UNKNOWN | A_USER)) {
        if ((uint32_t)cap < s->n) return -(int)s->n;
        memcpy(buf, s->s, s->n);
        return (int)s->n;
    }
    if (!(at & A_NORMAL)) return 0;
    /* byte letters back to bytes; a letter that stands for no byte is spelled out as stock does */
    int w = 0;
    for (int pass = 0; pass < 2; pass++) {
        w = 0;
        for (size_t o = 0; o < s->n;) {
            uint32_t c = cpt_next((const uint8_t *)s->s, s->n, &o);
            if (c < 324 && t->cpt_byte[c] >= 0) { if (pass) buf[w] = (char)t->cpt_byte[c]; w++; continue; }
            uint8_t u[4];
            int ul = utf8_put(c, u);
            char hex[32] = "[UNK_BYTE_0x";
            int hl = 12;
            for (int j = 0; j < ul; j++) hl += snprintf(hex + hl, sizeof hex - (size_t)hl, "%02x", u[j]);
            if (pass) { memcpy(buf + w, hex, (size_t)hl); memcpy(buf + w + hl, s->s, s->n); buf[w + hl + (int)s->n] = ']'; }
            w += hl + (int)s->n + 1;
        }
        if (!pass && w > cap) return -w;
    }
    return w;
}
