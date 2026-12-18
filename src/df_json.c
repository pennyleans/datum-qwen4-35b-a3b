/* df_json.h: parse and write JSON. */
#include "df_json.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- parser ---- */

typedef struct { const char *p, *end; int depth; const char *why; } rd;

static void ws(rd *r) { while (r->p < r->end && (*r->p == ' ' || *r->p == '\t' || *r->p == '\n' || *r->p == '\r')) r->p++; }
static dj *node(rd *r, dj_type t) { dj *v = (dj *)calloc(1, sizeof *v); if (!v) r->why = "out of memory"; else v->t = t; return v; }

static int hex4(const char *p, unsigned *u) {
    *u = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i]; unsigned d;
        if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A' + 10);
        else return 1;
        *u = *u << 4 | d;
    }
    return 0;
}
static size_t utf8(unsigned u, char *o) {
    if (u < 0x80) { o[0] = (char)u; return 1; }
    if (u < 0x800) { o[0] = (char)(0xC0 | u >> 6); o[1] = (char)(0x80 | (u & 63)); return 2; }
    if (u < 0x10000) { o[0] = (char)(0xE0 | u >> 12); o[1] = (char)(0x80 | (u >> 6 & 63)); o[2] = (char)(0x80 | (u & 63)); return 3; }
    o[0] = (char)(0xF0 | u >> 18); o[1] = (char)(0x80 | (u >> 12 & 63)); o[2] = (char)(0x80 | (u >> 6 & 63)); o[3] = (char)(0x80 | (u & 63)); return 4;
}

/* A string at r->p (after its opening quote): its bytes, unescaped, in *s and *n. */
static int string(rd *r, char **s, size_t *n) {
    const char *q = r->p;
    size_t cap = 0;
    while (q < r->end && *q != '"') { if (*q == '\\') q++; q++; cap++; }
    if (q >= r->end) { r->why = "unterminated string"; return 1; }
    char *o = (char *)malloc(cap * 4 + 1);      /* \uXXXX gives at most 3 bytes for 6; a pair 4 for 12 */
    if (!o) { r->why = "out of memory"; return 1; }
    size_t k = 0;
    while (*r->p != '"') {
        unsigned char c = (unsigned char)*r->p++;
        if (c < 0x20) { free(o); r->why = "control character in a string"; return 1; }
        if (c != '\\') { o[k++] = (char)c; continue; }
        char e = *r->p++;
        switch (e) {
        case '"': o[k++] = '"'; break;
        case '\\': o[k++] = '\\'; break;
        case '/': o[k++] = '/'; break;
        case 'b': o[k++] = '\b'; break;
        case 'f': o[k++] = '\f'; break;
        case 'n': o[k++] = '\n'; break;
        case 'r': o[k++] = '\r'; break;
        case 't': o[k++] = '\t'; break;
        case 'u': {
            unsigned u, l;
            if (r->end - r->p < 4 || hex4(r->p, &u)) { free(o); r->why = "bad \\u escape"; return 1; }
            r->p += 4;
            if (u >= 0xD800 && u < 0xDC00 && r->end - r->p >= 6 && r->p[0] == '\\' && r->p[1] == 'u' && !hex4(r->p + 2, &l) && l >= 0xDC00 && l < 0xE000) {
                u = 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00); r->p += 6;
            } else if (u >= 0xD800 && u < 0xE000) u = 0xFFFD;    /* a lone surrogate */
            k += utf8(u, o + k);
            break;
        }
        default: free(o); r->why = "bad escape"; return 1;
        }
    }
    r->p++;
    o[k] = 0; *s = o; *n = k;
    return 0;
}

static dj *value(rd *r) {
    ws(r);
    if (r->p >= r->end) { r->why = "unexpected end"; return NULL; }
    if (++r->depth > 200) { r->why = "nested too deep"; return NULL; }
    dj *v = NULL;
    char c = *r->p;
    if (c == '{' || c == '[') {
        int obj = c == '{';
        if (!(v = node(r, obj ? DJ_OBJ : DJ_ARR))) return NULL;
        r->p++; ws(r);
        dj **tail = &v->kid;
        if (r->p < r->end && *r->p == (obj ? '}' : ']')) { r->p++; r->depth--; return v; }
        for (;;) {
            char *key = NULL; size_t kn = 0;
            if (obj) {
                ws(r);
                if (r->p >= r->end || *r->p != '"') { r->why = "expected a key"; dj_free(v); return NULL; }
                r->p++;
                if (string(r, &key, &kn)) { dj_free(v); return NULL; }
                ws(r);
                if (r->p >= r->end || *r->p != ':') { free(key); r->why = "expected ':'"; dj_free(v); return NULL; }
                r->p++;
            }
            dj *k = value(r);
            if (!k) { free(key); dj_free(v); return NULL; }
            k->key = key; k->kn = kn;
            *tail = k; tail = &k->next;
            ws(r);
            if (r->p < r->end && *r->p == ',') { r->p++; continue; }
            if (r->p < r->end && *r->p == (obj ? '}' : ']')) { r->p++; break; }
            r->why = obj ? "expected ',' or '}'" : "expected ',' or ']'"; dj_free(v); return NULL;
        }
    } else if (c == '"') {
        if (!(v = node(r, DJ_STR))) return NULL;
        r->p++;
        if (string(r, &v->s, &v->n)) { free(v); return NULL; }
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        const char *q = r->p;
        if (*q == '-') q++;
        if (q >= r->end || *q < '0' || *q > '9') { r->why = "bad number"; return NULL; }
        if (*q == '0') q++; else while (q < r->end && *q >= '0' && *q <= '9') q++;
        if (q < r->end && *q == '.') { q++; if (q >= r->end || *q < '0' || *q > '9') { r->why = "bad number"; return NULL; } while (q < r->end && *q >= '0' && *q <= '9') q++; }
        if (q < r->end && (*q == 'e' || *q == 'E')) {
            q++; if (q < r->end && (*q == '+' || *q == '-')) q++;
            if (q >= r->end || *q < '0' || *q > '9') { r->why = "bad number"; return NULL; }
            while (q < r->end && *q >= '0' && *q <= '9') q++;
        }
        if (!(v = node(r, DJ_NUM))) return NULL;
        v->n = (size_t)(q - r->p);
        if (!(v->s = (char *)malloc(v->n + 1))) { free(v); r->why = "out of memory"; return NULL; }
        memcpy(v->s, r->p, v->n); v->s[v->n] = 0;
        r->p = q;
    } else {
        static const struct { const char *w; dj_type t; } lit[] = {{"null", DJ_NULL}, {"true", DJ_TRUE}, {"false", DJ_FALSE}};
        for (int i = 0; i < 3; i++) {
            size_t l = strlen(lit[i].w);
            if ((size_t)(r->end - r->p) >= l && !memcmp(r->p, lit[i].w, l)) { r->p += l; v = node(r, lit[i].t); r->depth--; return v; }
        }
        r->why = "unexpected character"; return NULL;
    }
    r->depth--;
    return v;
}

dj *dj_parse(const char *text, size_t n, char *err, int cap) {
    rd r = {text, text + n, 0, NULL};
    dj *v = value(&r);
    if (v) { ws(&r); if (r.p != r.end) { dj_free(v); v = NULL; r.why = "text after the value"; } }
    if (!v && err) snprintf(err, (size_t)cap, "JSON: %s at byte %ld", r.why ? r.why : "error", (long)(r.p - text));
    return v;
}

void dj_free(dj *v) {
    while (v) {
        dj *next = v->next;
        dj_free(v->kid);
        free(v->s); free(v->key); free(v);
        v = next;
    }
}

dj *dj_get(const dj *o, const char *key) {
    if (!o || o->t != DJ_OBJ) return NULL;
    for (dj *k = o->kid; k; k = k->next) if (!strcmp(k->key, key)) return k;
    return NULL;
}
const char *dj_str(const dj *v) { return v && v->t == DJ_STR ? v->s : NULL; }
double dj_num(const dj *v, double d) { return v && v->t == DJ_NUM ? strtod(v->s, NULL) : d; }
int dj_bool(const dj *v, int d) { return v && v->t == DJ_TRUE ? 1 : v && v->t == DJ_FALSE ? 0 : d; }
int dj_count(const dj *v) { int n = 0; if (v && (v->t == DJ_ARR || v->t == DJ_OBJ)) for (dj *k = v->kid; k; k = k->next) n++; return n; }

/* ---- writer ---- */

void db_put(db *b, const void *s, size_t n) {
    if (b->bad) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->n + n + 1) cap *= 2;
        char *p = (char *)realloc(b->p, cap);
        if (!p) { b->bad = 1; return; }
        b->p = p; b->cap = cap;
    }
    if (n) memcpy(b->p + b->n, s, n);
    b->n += n; b->p[b->n] = 0;
}
void db_s(db *b, const char *s) { db_put(b, s, strlen(s)); }
void db_printf(db *b, const char *fmt, ...) {
    char tmp[512];
    va_list a;
    va_start(a, fmt);
    int k = vsnprintf(tmp, sizeof tmp, fmt, a);
    va_end(a);
    if (k < 0) { b->bad = 1; return; }
    if ((size_t)k < sizeof tmp) { db_put(b, tmp, (size_t)k); return; }
    char *big = (char *)malloc((size_t)k + 1);
    if (!big) { b->bad = 1; return; }
    va_start(a, fmt);
    vsnprintf(big, (size_t)k + 1, fmt, a);
    va_end(a);
    db_put(b, big, (size_t)k);
    free(big);
}
void db_str(db *b, const char *s, size_t n) {
    db_put(b, "\"", 1);
    size_t run = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char *e = NULL; char u[8];
        if (c == '"') e = "\\\""; else if (c == '\\') e = "\\\\"; else if (c == '\n') e = "\\n"; else if (c == '\r') e = "\\r";
        else if (c == '\t') e = "\\t"; else if (c == '\b') e = "\\b"; else if (c == '\f') e = "\\f";
        else if (c < 0x20) { snprintf(u, sizeof u, "\\u%04x", c); e = u; }
        if (!e) continue;
        db_put(b, s + run, i - run); db_s(b, e); run = i + 1;
    }
    db_put(b, s + run, n - run);
    db_put(b, "\"", 1);
}

/* A number as Python prints it after json.loads: an integer as is; a float as repr (shortest round trip,
   scientific below 1e-4 and from 1e16, a ".0" on whole values). */
static void pynum(db *b, const char *t) {
    if (!strpbrk(t, ".eE")) {
        const char *d = t + (*t == '-');
        int zero = 1;
        for (const char *q = d; *q; q++) if (*q != '0') zero = 0;
        db_s(b, zero ? "0" : t);
        return;
    }
    double x = strtod(t, NULL);
    if (isinf(x)) { db_s(b, x > 0 ? "Infinity" : "-Infinity"); return; }
    char s[40];
    int p = 1;
    for (; p <= 17; p++) { snprintf(s, sizeof s, "%.*e", p - 1, x); if (strtod(s, NULL) == x) break; }
    /* s is d.ddde[+-]XX with p digits: split into digits and exponent */
    char dig[20]; int nd = 0, neg = s[0] == '-', ex;
    for (const char *q = s + neg; *q && *q != 'e'; q++) if (*q != '.') dig[nd++] = *q;
    ex = atoi(strchr(s, 'e') + 1);
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    if (neg) db_put(b, "-", 1);
    if (ex < -4 || ex >= 16) {
        db_put(b, dig, 1);
        if (nd > 1) { db_put(b, ".", 1); db_put(b, dig + 1, (size_t)nd - 1); }
        db_printf(b, "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    } else if (ex < 0) {
        db_s(b, "0.");
        for (int i = -1; i > ex; i--) db_put(b, "0", 1);
        db_put(b, dig, (size_t)nd);
    } else {
        for (int i = 0; i <= ex; i++) db_put(b, i < nd ? dig + i : "0", 1);
        db_put(b, ".", 1);
        if (nd > ex + 1) db_put(b, dig + ex + 1, (size_t)(nd - ex - 1)); else db_put(b, "0", 1);
    }
}

static void dump(db *b, const dj *v, int py) {
    switch (v->t) {
    case DJ_NULL: db_s(b, "null"); break;
    case DJ_TRUE: db_s(b, "true"); break;
    case DJ_FALSE: db_s(b, "false"); break;
    case DJ_NUM: if (py) pynum(b, v->s); else db_s(b, v->s); break;
    case DJ_STR: db_str(b, v->s, v->n); break;
    case DJ_ARR: case DJ_OBJ:
        db_put(b, v->t == DJ_OBJ ? "{" : "[", 1);
        for (dj *k = v->kid; k; k = k->next) {
            if (k != v->kid) db_s(b, py ? ", " : ",");
            if (v->t == DJ_OBJ) { db_str(b, k->key, k->kn); db_s(b, py ? ": " : ":"); }
            dump(b, k, py);
        }
        db_put(b, v->t == DJ_OBJ ? "}" : "]", 1);
        break;
    }
}
void db_pyjson(db *b, const dj *v) { dump(b, v, 1); }
void db_json(db *b, const dj *v) { dump(b, v, 0); }
void db_free(db *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; b->bad = 0; }
