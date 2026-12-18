/* df_grammar.h: JSON mode. The schema compiles to nodes; the answer so far is a set of parse stacks (more
 * than one only while anyOf has more than one way to go), each advanced one byte at a time. */
#include "df_grammar.h"
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- the schema as nodes ---- */

enum { G_ANY, G_OBJ, G_ARR, G_STR, G_NUM, G_INT, G_LIT, G_UNION };
enum { N_ANY, N_ANYOBJ, N_ANYARR, N_STR, N_NUM, N_TFN, N_BUILTIN };
#define MAX_PROPS 64
#define MAX_LITS 64
#define MAX_NODES 20000         /* a schema that compiles to more is refused, not built */
#define MAX_WAYS 8              /* anyOf members (GB, the ways the parse can go at once) */

typedef struct {
    int kind;
    int *kid, n_kid;                                    /* union */
    char **name; int *nlen, *pnode, n_prop, addl;       /* object: names as written inside quotes; addl -1: none */
    uint64_t req;
    int items, min_items, max_items;                    /* array */
    int min_len, max_len;                               /* string, in characters */
    double lo, hi; int has_lo, has_hi, lo_ex, hi_ex;    /* number */
    char **lit; int *llen, n_lit;                       /* literals, as compact JSON */
} gnode;

typedef struct {
    gnode *nd; int n, cap;
    const dj *root;
    char **ref; int *ref_node, n_ref, cap_ref;
    char *err; int ecap, bad;
} cc;

static int fail(cc *c, const char *fmt, ...) {
    if (!c->bad) { va_list a; va_start(a, fmt); vsnprintf(c->err, (size_t)c->ecap, fmt, a); va_end(a); }
    c->bad = 1;
    return -1;
}

static int new_node(cc *c, int kind) {
    if (c->n >= MAX_NODES) return fail(c, "the schema is too large (more than %d parts)", MAX_NODES);
    if (c->n == c->cap) {
        int cap = c->cap ? 2 * c->cap : 32;
        gnode *nd = (gnode *)realloc(c->nd, (size_t)cap * sizeof *nd);
        if (!nd) return fail(c, "out of memory");
        c->nd = nd; c->cap = cap;
    }
    gnode *x = &c->nd[c->n];
    memset(x, 0, sizeof *x);
    x->kind = kind; x->addl = -1; x->items = N_ANY; x->max_items = INT_MAX; x->max_len = INT_MAX;
    return c->n++;
}

static int add_lit(cc *c, int node, const char *s, size_t n) {
    gnode *x = &c->nd[node];
    if (x->n_lit == MAX_LITS) return fail(c, "enum has more than %d values", MAX_LITS);
    if (!(x->n_lit & 7)) {
        char **l = (char **)realloc(x->lit, (size_t)(x->n_lit + 8) * sizeof *l);
        int *ll = l ? (int *)realloc(x->llen, (size_t)(x->n_lit + 8) * sizeof *ll) : NULL;
        if (l) x->lit = l;
        if (!ll) return fail(c, "out of memory");
        x->llen = ll;
    }
    char *t = (char *)malloc(n + 1);
    if (!t) return fail(c, "out of memory");
    memcpy(t, s, n); t[n] = 0;
    x->lit[x->n_lit] = t; x->llen[x->n_lit++] = (int)n;
    return 0;
}
/* A const or enum value against a type keyword (a name or a list of them). */
static int of_type(const dj *e, const dj *t) {
    if (!t) return 1;
    for (const dj *m = t->t == DJ_ARR ? t->kid : t; m; m = t->t == DJ_ARR ? m->next : NULL) {
        const char *n = dj_str(m);
        if (!n) continue;
        if ((!strcmp(n, "null") && e->t == DJ_NULL) || (!strcmp(n, "boolean") && (e->t == DJ_TRUE || e->t == DJ_FALSE)) ||
            (!strcmp(n, "string") && e->t == DJ_STR) || (!strcmp(n, "array") && e->t == DJ_ARR) || (!strcmp(n, "object") && e->t == DJ_OBJ) ||
            (!strcmp(n, "number") && e->t == DJ_NUM) || (!strcmp(n, "integer") && e->t == DJ_NUM && dj_num(e, 0.5) == floor(dj_num(e, 0.5)))) return 1;
    }
    return 0;
}
static int lits(cc *c, const dj *v, int one, const dj *type) {     /* const (one value) or enum (an array of them), of type */
    if (!one && (v->t != DJ_ARR || !v->kid)) return fail(c, "enum must be a nonempty array");
    int x = new_node(c, G_LIT);
    if (x < 0) return -1;
    for (const dj *e = one ? v : v->kid; e; e = one ? NULL : e->next) {
        if (!of_type(e, type)) continue;
        db b = {0};
        db_json(&b, e);
        int r = b.bad ? fail(c, "out of memory") : add_lit(c, x, b.p, b.n);
        db_free(&b);
        if (r) return -1;
    }
    if (!c->nd[x].n_lit) return fail(c, "no %s value is of the schema's type", one ? "const" : "enum");
    return x;
}
static int lit_words(cc *c, const char *a, const char *b, const char *d) {
    int x = new_node(c, G_LIT);
    if (x < 0 || add_lit(c, x, a, strlen(a)) || (b && add_lit(c, x, b, strlen(b))) || (d && add_lit(c, x, d, strlen(d)))) return -1;
    return x;
}
static int add_kid(cc *c, int u, int k) {
    if (k < 0) return -1;
    gnode *x = &c->nd[u];
    int *kid = (int *)realloc(x->kid, (size_t)(x->n_kid + 1) * sizeof *kid);
    if (!kid) return fail(c, "out of memory");
    x->kid = kid; kid[x->n_kid++] = k;
    return 0;
}

static const char *const ANNOTATIONS[] = { "title", "description", "default", "examples", "example", "format",
    "$schema", "$id", "$comment", "$defs", "definitions", "deprecated", "readOnly", "writeOnly", "discriminator",
    "contentEncoding", "contentMediaType", "nullable", NULL };
static const char *const CHECKED[] = { "type", "enum", "const", "properties", "required", "additionalProperties",
    "items", "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "anyOf", "oneOf", "allOf", "$ref", NULL };
static int known(const char *k) {
    for (int i = 0; ANNOTATIONS[i]; i++) if (!strcmp(k, ANNOTATIONS[i])) return 1;
    for (int i = 0; CHECKED[i]; i++) if (!strcmp(k, CHECKED[i])) return 1;
    return 0;
}

static int compile(cc *c, const dj *s, int depth);

/* A keyword that decides the value alone ($ref, const, enum, anyOf ...) takes no checked keyword beside it, so
 * that no answer is said to follow a schema it was not held to; also is the one more it allows (or NULL). */
static int alone(cc *c, const dj *s, const char *kw, const char *also) {
    for (const dj *k = s->kid; k; k = k->next) {
        if (!strcmp(k->key, kw) || (also && !strcmp(k->key, also))) continue;
        for (int i = 0; CHECKED[i]; i++) if (!strcmp(k->key, CHECKED[i])) return fail(c, "%s beside %s is not supported", k->key, kw);
    }
    return 0;
}

static int count_of(cc *c, const dj *s, const char *key, int dflt) {
    const dj *v = dj_get(s, key);
    if (!v) return dflt;
    double x = dj_num(v, -1);
    if (v->t != DJ_NUM || x < 0 || x != floor(x)) { fail(c, "%s must be a whole number", key); return dflt; }
    return x > INT_MAX ? INT_MAX : (int)x;
}

static const dj *pointer(const dj *root, const char *ref) {
    if (ref[0] != '#' || (ref[1] && ref[1] != '/')) return NULL;
    const dj *v = root;
    for (const char *p = ref + 1; *p == '/';) {
        char key[256];
        size_t k = 0;
        for (p++; *p && *p != '/';) {
            char ch = *p++;
            if (ch == '~' && (*p == '0' || *p == '1')) ch = *p++ == '0' ? '~' : '/';
            if (k < sizeof key - 1) key[k++] = ch;
        }
        key[k] = 0;
        if (!(v = dj_get(v, key))) return NULL;
    }
    return v;
}
static int compile_ref(cc *c, const dj *r, int depth) {
    const char *ref = dj_str(r);
    if (!ref) return fail(c, "$ref must be a string");
    for (int i = 0; i < c->n_ref; i++) if (!strcmp(c->ref[i], ref)) return c->ref_node[i];
    const dj *t = pointer(c->root, ref);
    if (!t) return fail(c, "$ref %s: only references into this schema (#/$defs/..., #/definitions/...) are taken", ref);
    if (c->n_ref == c->cap_ref) {
        int cap = c->cap_ref ? 2 * c->cap_ref : 8;
        char **rr = (char **)realloc(c->ref, (size_t)cap * sizeof *rr);
        if (rr) c->ref = rr;
        int *rn = rr ? (int *)realloc(c->ref_node, (size_t)cap * sizeof *rn) : NULL;
        if (!rn) return fail(c, "out of memory");
        c->ref_node = rn; c->cap_ref = cap;
    }
    int u = new_node(c, G_UNION);                       /* one member, set once the target compiles */
    size_t rl = strlen(ref);
    char *name = (char *)malloc(rl + 1);
    if (name) memcpy(name, ref, rl + 1);
    if (u < 0 || !name) { free(name); return fail(c, "out of memory"); }
    c->ref[c->n_ref] = name; c->ref_node[c->n_ref++] = u;
    int k = compile(c, t, depth + 1);
    if (k == u) return fail(c, "$ref %s refers to itself", ref);
    return add_kid(c, u, k) ? -1 : u;
}

static int bounds(cc *c, const dj *s, int x, int integer) {
    const dj *mn = dj_get(s, "minimum"), *mx = dj_get(s, "maximum"), *emn = dj_get(s, "exclusiveMinimum"), *emx = dj_get(s, "exclusiveMaximum");
    gnode *n = &c->nd[x];
    if (mn) { if (mn->t != DJ_NUM) return fail(c, "minimum must be a number"); n->has_lo = 1; n->lo = dj_num(mn, 0); }
    if (mx) { if (mx->t != DJ_NUM) return fail(c, "maximum must be a number"); n->has_hi = 1; n->hi = dj_num(mx, 0); }
    if (emn) {
        if (emn->t == DJ_NUM) { double v = dj_num(emn, 0); if (!n->has_lo || v >= n->lo) { n->has_lo = 1; n->lo = v; n->lo_ex = 1; } }
        else if (emn->t == DJ_TRUE) n->lo_ex = n->has_lo;           /* draft 4 */
        else if (emn->t != DJ_FALSE) return fail(c, "exclusiveMinimum must be a number");
    }
    if (emx) {
        if (emx->t == DJ_NUM) { double v = dj_num(emx, 0); if (!n->has_hi || v <= n->hi) { n->has_hi = 1; n->hi = v; n->hi_ex = 1; } }
        else if (emx->t == DJ_TRUE) n->hi_ex = n->has_hi;
        else if (emx->t != DJ_FALSE) return fail(c, "exclusiveMaximum must be a number");
    }
    if (integer) {                                      /* whole bounds, both inclusive */
        if (n->has_lo) { n->lo = n->lo_ex ? floor(n->lo) + 1 : ceil(n->lo); n->lo_ex = 0; }
        if (n->has_hi) { n->hi = n->hi_ex ? ceil(n->hi) - 1 : floor(n->hi); n->hi_ex = 0; }
    }
    if (n->has_lo && n->has_hi && (n->lo > n->hi || (n->lo == n->hi && (n->lo_ex || n->hi_ex))))
        return fail(c, "no %s lies between minimum and maximum", integer ? "integer" : "number");
    return 0;
}

static int compile_type(cc *c, const dj *s, const char *type, int depth) {
    if (!strcmp(type, "null")) return lit_words(c, "null", NULL, NULL);
    if (!strcmp(type, "boolean")) return lit_words(c, "true", "false", NULL);
    if (!strcmp(type, "string")) {
        int x = new_node(c, G_STR);
        if (x < 0) return -1;
        int lo = count_of(c, s, "minLength", 0), hi = count_of(c, s, "maxLength", INT_MAX);
        if (lo > hi) return fail(c, "minLength exceeds maxLength");
        c->nd[x].min_len = lo; c->nd[x].max_len = hi;
        return c->bad ? -1 : x;
    }
    if (!strcmp(type, "number") || !strcmp(type, "integer")) {
        int integer = type[0] == 'i', x = new_node(c, integer ? G_INT : G_NUM);
        return x < 0 || bounds(c, s, x, integer) ? -1 : x;
    }
    if (!strcmp(type, "array")) {
        int x = new_node(c, G_ARR);
        if (x < 0) return -1;
        const dj *it = dj_get(s, "items");
        int items = it ? compile(c, it, depth + 1) : N_ANY;
        int lo = count_of(c, s, "minItems", 0), hi = count_of(c, s, "maxItems", INT_MAX);
        if (items < 0 || c->bad) return -1;
        if (lo > hi) return fail(c, "minItems exceeds maxItems");
        c->nd[x].items = items; c->nd[x].min_items = lo; c->nd[x].max_items = hi;
        return x;
    }
    if (!strcmp(type, "object")) {
        int x = new_node(c, G_OBJ);
        if (x < 0) return -1;
        const dj *pr = dj_get(s, "properties"), *rq = dj_get(s, "required"), *ad = dj_get(s, "additionalProperties");
        if (pr && pr->t != DJ_OBJ) return fail(c, "properties must be an object");
        int np = dj_count(pr);
        if (np > MAX_PROPS) return fail(c, "an object may name at most %d properties", MAX_PROPS);
        if (np) {
            gnode *n = &c->nd[x];
            n->name = (char **)calloc((size_t)np, sizeof(char *));
            n->nlen = (int *)calloc((size_t)np, sizeof(int));
            n->pnode = (int *)calloc((size_t)np, sizeof(int));
            if (!n->name || !n->nlen || !n->pnode) return fail(c, "out of memory");
        }
        int i = 0;
        for (const dj *p = pr ? pr->kid : NULL; p; p = p->next, i++) {
            db b = {0};
            db_str(&b, p->key, p->kn);
            char *t = b.bad ? NULL : (char *)malloc(b.n - 1);
            if (!t) { db_free(&b); return fail(c, "out of memory"); }
            memcpy(t, b.p + 1, b.n - 2); t[b.n - 2] = 0;
            c->nd[x].name[i] = t; c->nd[x].nlen[i] = (int)b.n - 2; c->nd[x].n_prop = i + 1;
            db_free(&b);
            int k = compile(c, p, depth + 1);
            if (k < 0) return -1;
            c->nd[x].pnode[i] = k;
        }
        if (rq) {
            if (rq->t != DJ_ARR) return fail(c, "required must be an array");
            for (const dj *r = rq->kid; r; r = r->next) {
                int j = 0;
                if (r->t != DJ_STR) return fail(c, "required must list names");
                for (const dj *p = pr ? pr->kid : NULL; p; p = p->next, j++) if (p->kn == r->n && !memcmp(p->key, r->s, r->n)) break;
                if (j == np) return fail(c, "required names %s, which properties does not give", r->s);
                c->nd[x].req |= 1ull << j;
            }
        }
        int addl = -1;
        if (!ad) addl = pr ? -1 : N_ANY;
        else if (ad->t == DJ_TRUE) addl = N_ANY;
        else if (ad->t != DJ_FALSE && (addl = compile(c, ad, depth + 1)) < 0) return -1;
        c->nd[x].addl = addl;
        return x;
    }
    return fail(c, "type %s is not a JSON schema type", type);
}

static int compile(cc *c, const dj *s, int depth) {
    if (c->bad) return -1;
    if (depth > 64) return fail(c, "the schema nests deeper than 64");
    if (!s || s->t == DJ_TRUE) return N_ANY;
    if (s->t == DJ_FALSE) return fail(c, "a false schema allows no value");
    if (s->t != DJ_OBJ) return fail(c, "a schema must be an object");
    for (const dj *k = s->kid; k; k = k->next)
        if (!known(k->key)) return fail(c, "JSON schema keyword %s is not supported", k->key);
    int x;
    const dj *v;
    if ((v = dj_get(s, "$ref"))) x = alone(c, s, "$ref", NULL) ? -1 : compile_ref(c, v, depth);
    else if ((v = dj_get(s, "const"))) x = alone(c, s, "const", "type") ? -1 : lits(c, v, 1, dj_get(s, "type"));
    else if ((v = dj_get(s, "enum"))) x = alone(c, s, "enum", "type") ? -1 : lits(c, v, 0, dj_get(s, "type"));
    else if ((v = dj_get(s, "anyOf")) || (v = dj_get(s, "oneOf")) || (v = dj_get(s, "allOf"))) {
        if (alone(c, s, v->key, NULL)) return -1;
        if (v->t != DJ_ARR || !v->kid) return fail(c, "%s must be a nonempty array", v->key);
        if (!strcmp(v->key, "allOf") && v->kid->next) return fail(c, "allOf with more than one schema is not supported");
        if (dj_count(v) > MAX_WAYS) return fail(c, "%s with more than %d schemas is not supported (enum takes up to %d values)", v->key, MAX_WAYS, MAX_LITS);
        if (!v->kid->next) x = compile(c, v->kid, depth + 1);
        else {
            x = new_node(c, G_UNION);
            for (const dj *m = v->kid; m && x >= 0; m = m->next) if (add_kid(c, x, compile(c, m, depth + 1))) x = -1;
        }
    } else {
        const dj *t = dj_get(s, "type");
        if (t && t->t == DJ_STR) x = compile_type(c, s, t->s, depth);
        else if (t && t->t == DJ_ARR && t->kid) {
            for (const dj *m = t->kid; m; m = m->next) {
                if (m->t != DJ_STR) return fail(c, "type must name types");
                for (const dj *o = t->kid; o != m; o = o->next) if (!strcmp(o->s, m->s)) return fail(c, "type names %s twice", m->s);
            }
            if (!t->kid->next) x = compile_type(c, s, t->kid->s, depth);
            else {
                x = new_node(c, G_UNION);
                for (const dj *m = t->kid; m && x >= 0; m = m->next) if (add_kid(c, x, compile_type(c, s, m->s, depth))) x = -1;
            }
        } else if (t) return fail(c, "type must be a string or an array of them");
        else if (dj_get(s, "properties") || dj_get(s, "required") || dj_get(s, "additionalProperties")) x = compile_type(c, s, "object", depth);
        else if (dj_get(s, "items") || dj_get(s, "minItems") || dj_get(s, "maxItems")) x = compile_type(c, s, "array", depth);
        else if (dj_get(s, "minLength") || dj_get(s, "maxLength")) x = compile_type(c, s, "string", depth);
        else if (dj_get(s, "minimum") || dj_get(s, "maximum") || dj_get(s, "exclusiveMinimum") || dj_get(s, "exclusiveMaximum")) x = compile_type(c, s, "number", depth);
        else x = N_ANY;
    }
    if (x >= 0 && dj_bool(dj_get(s, "nullable"), 0)) {        /* OpenAPI */
        int u = new_node(c, G_UNION);
        if (u < 0 || add_kid(c, u, x) || add_kid(c, u, lit_words(c, "null", NULL, NULL))) return -1;
        x = u;
    }
    return c->bad ? -1 : x;
}

/* ---- the parse ---- */

enum { F_END, F_VALUE, F_OBJ, F_KEY, F_ARR, F_STR, F_NUM, F_LIT };
enum { O_FIRST, O_KEY, O_COLON, O_AFTER };
enum { A_FIRST, A_NEXT, A_AFTER };
enum { N_START, N_SIGN, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP };
#define GD 64                   /* nesting */
#define GB 8                    /* ways at once */
#define WS_LEAD 8               /* white space before the value (the answer's own "\n\n" after </think>) */
#define WS_INDENT 32            /* spaces or tabs after a newline */

typedef struct {
    int32_t node, n, cur;       /* n: items, characters, bytes of a key or literal, digits */
    uint8_t k, st, neg, esc, urem, ulo, uhi, pad;
    uint64_t m;                 /* object: keys seen; key, literal: names still matching */
    double a, sc;               /* number: the digits as an integer, and 10 to the fraction digits */
} frame;
typedef struct { int d, ws; frame f[GD]; } branch;
typedef struct { int n; branch b[GB]; } gstate;

enum { K_NEVER, K_TEXT, K_END };
struct df_gvocab { int n; uint32_t *off; uint8_t *bytes, *kind; int32_t think_close; };

struct df_grammar {
    gnode *nd; int n_nd;
    const df_gvocab *v;
    int thinking, dead;
    gstate *s, *t;              /* the answer so far; scratch */
};

static void bcopy_(branch *d, const branch *s) { d->d = s->d; d->ws = s->ws; memcpy(d->f, s->f, (size_t)s->d * sizeof(frame)); }
static void scopy(gstate *d, const gstate *s) { d->n = s->n; for (int i = 0; i < s->n; i++) bcopy_(&d->b[i], &s->b[i]); }
static int push(branch *b, int k, int node) {
    if (b->d == GD) return 1;
    frame *f = &b->f[b->d++];
    memset(f, 0, sizeof *f);
    f->k = (uint8_t)k; f->node = node;
    return 0;
}
static int is_ws(uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
/* White space between tokens: none, one space, or a newline and its indent (no loops of blank lines). */
static int ws(branch *b, uint8_t c) {
    if (b->d == 2 && b->f[1].k == F_VALUE) return ++b->ws > WS_LEAD;
    if (!b->ws) { b->ws = c == ' ' ? 1 : c == '\n' ? 2 : 0; return !b->ws; }
    return b->ws == 1 || c == '\n' || c == '\r' || ++b->ws > 2 + WS_INDENT;
}

/* One byte inside a string: 0 taken, 1 the closing quote, -1 not JSON. *chr: the byte starts a character. */
static int str_byte(frame *f, uint8_t c, int *chr) {
    *chr = 0;
    if (f->urem) { if (c < f->ulo || c > f->uhi) return -1; f->urem--; f->ulo = 0x80; f->uhi = 0xBF; return 0; }
    if (f->esc == 1) {
        if (c == 'u') { f->esc = 5; return 0; }
        if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') { f->esc = 0; return 0; }
        return -1;
    }
    if (f->esc) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return -1;
        if (--f->esc == 1) f->esc = 0;
        return 0;
    }
    if (c == '"') return 1;
    if (c < 0x20) return -1;
    *chr = 1;
    if (c == '\\') { f->esc = 1; return 0; }
    if (c < 0x80) return 0;
    if (c < 0xC2 || c > 0xF4) return -1;
    if (c < 0xE0) { f->urem = 1; f->ulo = 0x80; f->uhi = 0xBF; }
    else if (c < 0xF0) { f->urem = 2; f->ulo = c == 0xE0 ? 0xA0 : 0x80; f->uhi = c == 0xED ? 0x9F : 0xBF; }
    else { f->urem = 3; f->ulo = c == 0xF0 ? 0x90 : 0x80; f->uhi = c == 0xF4 ? 0x8F : 0xBF; }
    return 0;
}

/* Some magnitude in [a, b) gives a value within the bounds. */
static int room(const gnode *x, int neg, double a, double b) {
    int has_lo = neg ? x->has_hi : x->has_lo, has_hi = neg ? x->has_lo : x->has_hi, hi_ex = neg ? x->lo_ex : x->hi_ex;
    double lo = neg ? -x->hi : x->lo, hi = neg ? -x->lo : x->hi;
    if (has_lo && !(b > lo)) return 0;
    if (has_hi && (hi_ex ? !(a < hi) : !(a <= hi))) return 0;
    return 1;
}
#define DIGITS_BOUNDED 15       /* exact in a double */
#define DIGITS 40
static int num_end(const gnode *x, const frame *f);
static int num_ok(const gnode *x, const frame *f) {     /* the digits so far can still end within the bounds */
    if (!x->has_lo && !x->has_hi) return 1;
    if ((f->st == N_INT || f->st == N_FRAC) && f->n >= DIGITS_BOUNDED) return num_end(x, f);      /* no digit more */
    switch (f->st) {
    case N_SIGN: return room(x, f->neg, 0, INFINITY);
    case N_ZERO: return room(x, f->neg, 0, 1);
    case N_INT: {
        double p = 1;
        for (int k = 0; f->n + k <= DIGITS_BOUNDED; k++, p *= 10) if (room(x, f->neg, f->a * p, (f->a + 1) * p)) return 1;
        return 0;
    }
    default: return room(x, f->neg, f->a / f->sc, (f->a + 1) / f->sc);
    }
}
static int num_end(const gnode *x, const frame *f) {
    if (f->st != N_ZERO && f->st != N_INT && f->st != N_FRAC && f->st != N_EXP) return 0;
    if (!x->has_lo && !x->has_hi) return 1;
    double v = f->a / f->sc;
    if (f->neg) v = -v;
    if (x->has_lo && (x->lo_ex ? !(v > x->lo) : !(v >= x->lo))) return 0;
    if (x->has_hi && (x->hi_ex ? !(v < x->hi) : !(v <= x->hi))) return 0;
    return 1;
}
static uint64_t lit_next(const gnode *x, uint64_t m, int pos, uint8_t c) {
    uint64_t r = 0;
    for (int i = 0; i < x->n_lit; i++) if ((m >> i & 1) && x->llen[i] > pos && (uint8_t)x->lit[i][pos] == c) r |= 1ull << i;
    return r;
}
static int lit_whole(const gnode *x, uint64_t m, int pos) {
    for (int i = 0; i < x->n_lit; i++) if ((m >> i & 1) && x->llen[i] == pos) return 1;
    return 0;
}
static uint64_t all_props(const gnode *x) { return x->n_prop == 64 ? ~0ull : (1ull << x->n_prop) - 1; }
static int key_room(const gnode *x, uint64_t seen) { return x->addl >= 0 || (all_props(x) & ~seen); }

/* One byte on branch bi; 0: the branch lives. A union forks the branch: the copies take the byte later in
 * the same pass. */
static int step(const df_grammar *g, gstate *s, int bi, uint8_t c) {
    branch *b = &s->b[bi];
    int forks = 0;
    if (!is_ws(c)) b->ws = 0;
    for (;;) {
        frame *f = &b->f[b->d - 1];
        const gnode *x = &g->nd[f->node];
        switch (f->k) {
        case F_END: return 1;
        case F_VALUE:
            if (x->kind == G_UNION) {
                if (++forks > 64) return 1;
                for (int i = 1; i < x->n_kid && s->n < GB; i++) { branch *o = &s->b[s->n++]; bcopy_(o, b); o->f[o->d - 1].node = x->kid[i]; }
                f->node = x->kid[0];
                continue;
            }
            if (is_ws(c)) return ws(b, c);
            switch (x->kind) {
            case G_ANY:
                f->node = c == '{' ? N_ANYOBJ : c == '[' ? N_ANYARR : c == '"' ? N_STR : c == '-' || (c >= '0' && c <= '9') ? N_NUM : N_TFN;
                continue;
            case G_OBJ: if (c != '{') return 1; f->k = F_OBJ; f->st = O_FIRST; return 0;
            case G_ARR: if (c != '[') return 1; f->k = F_ARR; f->st = A_FIRST; return 0;
            case G_STR: if (c != '"') return 1; f->k = F_STR; return 0;
            case G_NUM: case G_INT:
                if (c != '-' && !(c >= '0' && c <= '9')) return 1;
                f->k = F_NUM; f->st = N_START; f->a = 0; f->sc = 1;
                continue;
            case G_LIT: f->k = F_LIT; f->m = x->n_lit == 64 ? ~0ull : (1ull << x->n_lit) - 1; continue;
            }
            return 1;
        case F_OBJ:
            if (is_ws(c)) return ws(b, c);
            switch (f->st) {
            case O_FIRST: case O_KEY:
                if (c == '"') {
                    if (!key_room(x, f->m)) return 1;
                    f->st = O_COLON;
                    if (push(b, F_KEY, f->node)) return 1;
                    b->f[b->d - 1].m = all_props(x);
                    return 0;
                }
                if (c == '}' && f->st == O_FIRST && !(x->req & ~f->m)) { b->d--; return 0; }
                return 1;
            case O_COLON:
                if (c != ':') return 1;
                f->st = O_AFTER;
                return push(b, F_VALUE, f->cur);
            default:
                if (c == ',') { if (!key_room(x, f->m)) return 1; f->st = O_KEY; return 0; }
                if (c == '}' && !(x->req & ~f->m)) { b->d--; return 0; }
                return 1;
            }
        case F_KEY: {
            int chr, r = str_byte(f, c, &chr);
            frame *o = f - 1;
            if (r < 0) return 1;
            if (!r) {
                if (c == '\\' && x->n_prop) return 1;      /* an escaped name would pass for another */
                uint64_t m = 0;
                for (int i = 0; i < x->n_prop; i++) if ((f->m >> i & 1) && x->nlen[i] > f->n && (uint8_t)x->name[i][f->n] == c) m |= 1ull << i;
                f->m = m; f->n++;
                return x->addl < 0 && !(m & ~o->m);
            }
            int p = -1;
            for (int i = 0; i < x->n_prop; i++) if ((f->m >> i & 1) && x->nlen[i] == f->n) p = i;
            if (p >= 0) { if (o->m >> p & 1) return 1; o->m |= 1ull << p; o->cur = x->pnode[p]; }
            else if (x->addl >= 0) o->cur = x->addl;
            else return 1;
            b->d--;
            return 0;
        }
        case F_ARR:
            if (is_ws(c)) return ws(b, c);
            if (f->st == A_AFTER) {
                if (c == ',' && f->n < x->max_items) { f->st = A_NEXT; return 0; }
                if (c == ']' && f->n >= x->min_items) { b->d--; return 0; }
                return 1;
            }
            if (c == ']' && f->st == A_FIRST && x->min_items == 0) { b->d--; return 0; }
            if (f->n >= x->max_items) return 1;
            f->n++; f->st = A_AFTER;
            if (push(b, F_VALUE, x->items)) return 1;
            continue;
        case F_STR: {
            int chr, r = str_byte(f, c, &chr);
            if (r < 0) return 1;
            if (r) { if (f->n < x->min_len) return 1; b->d--; return 0; }
            if (chr && f->n++ >= x->max_len) return 1;
            return 0;
        }
        case F_NUM: {
            int d = c >= '0' && c <= '9', bounded = x->has_lo || x->has_hi, cap = bounded ? DIGITS_BOUNDED : DIGITS;
            switch (f->st) {
            case N_START:
                f->st = N_SIGN;
                if (c == '-') { f->neg = 1; return !num_ok(x, f); }
                continue;
            case N_SIGN:
                if (!d) return 1;
                f->a = c - '0'; f->n = 1; f->st = c == '0' ? N_ZERO : N_INT;
                return !num_ok(x, f);
            case N_ZERO: case N_INT: case N_FRAC:
                if (d && f->st != N_ZERO) {
                    if (f->n >= cap) return 1;
                    f->a = f->a * 10 + (c - '0'); f->n++;
                    if (f->st == N_FRAC) f->sc *= 10;
                    return !num_ok(x, f);
                }
                if (c == '.' && f->st != N_FRAC && x->kind == G_NUM) { f->st = N_DOT; return f->n >= cap || !num_ok(x, f); }   /* a digit must follow */
                if ((c == 'e' || c == 'E') && x->kind == G_NUM && !bounded) { f->st = N_E; return 0; }
                break;
            case N_DOT:
                if (!d || f->n >= cap) return 1;
                f->a = f->a * 10 + (c - '0'); f->n++; f->sc *= 10; f->st = N_FRAC;
                return !num_ok(x, f);
            case N_E:
                if (c == '+' || c == '-') { f->st = N_ESIGN; return 0; }
                /* fall through */
            case N_ESIGN:
                if (!d) return 1;
                f->st = N_EXP; f->esc = 1;
                return 0;
            case N_EXP:
                if (d) return ++f->esc > 3;
                break;
            }
            if (!num_end(x, f)) return 1;
            b->d--;
            continue;                                   /* the byte after the number is the parent's */
        }
        case F_LIT: {
            uint64_t m = lit_next(x, f->m, f->n, c);
            if (m) { f->m = m; f->n++; return 0; }
            if (!lit_whole(x, f->m, f->n)) return 1;
            b->d--;
            continue;
        }
        }
        return 1;
    }
}

static int feed(const df_grammar *g, gstate *s, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n && s->n; i++) {
        for (int k = 0; k < s->n;) {
            if (!step(g, s, k, p[i])) { k++; continue; }
            if (k != s->n - 1) bcopy_(&s->b[k], &s->b[s->n - 1]);
            s->n--;
        }
        for (int k = 1; k < s->n; k++)                  /* ways that met again go on as one */
            for (int j = 0; j < k; j++)
                if (s->b[j].d == s->b[k].d && s->b[j].ws == s->b[k].ws && !memcmp(s->b[j].f, s->b[k].f, (size_t)s->b[k].d * sizeof(frame))) {
                    if (k != s->n - 1) bcopy_(&s->b[k], &s->b[s->n - 1]);
                    s->n--; k--;
                    break;
                }
    }
    return s->n > 0;
}

static int whole(const df_grammar *g, const branch *b) {
    const frame *f = &b->f[b->d - 1];
    if (f->k == F_END) return 1;
    if (b->d < 2 || f[-1].k != F_END) return 0;
    const gnode *x = &g->nd[f->node];
    if (f->k == F_NUM) return num_end(x, f);
    if (f->k == F_LIT) return lit_whole(x, f->m, f->n);
    return 0;
}

/* ---- the API ---- */

/* 1 when unions lead round to themselves ($ref a to b to a): such a way takes no byte and the answer could not go on. */
static int union_cycle(const gnode *nd, int n) {
    unsigned char *st = (unsigned char *)calloc((size_t)n, 1);           /* 1: on the path, 2: done */
    int *node = (int *)malloc((size_t)n * sizeof(int)), *at = (int *)malloc((size_t)n * sizeof(int)), cyc = 0;
    if (!st || !node || !at) { free(st); free(node); free(at); return 1; }
    for (int r = 0; r < n && !cyc; r++) {
        if (nd[r].kind != G_UNION || st[r]) continue;
        int d = 0;
        node[0] = r; at[0] = 0; st[r] = 1;
        while (d >= 0 && !cyc) {
            const gnode *x = &nd[node[d]];
            if (at[d] == x->n_kid) { st[node[d]] = 2; d--; continue; }
            int k = x->kid[at[d]++];
            if (nd[k].kind != G_UNION || st[k] == 2) continue;
            if (st[k] == 1) { cyc = 1; break; }
            st[k] = 1; d++; node[d] = k; at[d] = 0;
        }
    }
    free(st); free(node); free(at);
    return cyc;
}

static void free_nodes(gnode *nd, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < nd[i].n_prop; j++) free(nd[i].name[j]);
        for (int j = 0; j < nd[i].n_lit; j++) free(nd[i].lit[j]);
        free(nd[i].kid); free(nd[i].name); free(nd[i].nlen); free(nd[i].pnode); free(nd[i].lit); free(nd[i].llen);
    }
    free(nd);
}

df_grammar *df_grammar_new(const df_gvocab *v, const dj *schema, int thinking, char *err, int cap) {
    cc c;
    memset(&c, 0, sizeof c);
    c.root = schema; c.err = err; c.ecap = cap;
    new_node(&c, G_ANY);
    new_node(&c, G_OBJ);
    new_node(&c, G_ARR);
    new_node(&c, G_STR);
    new_node(&c, G_NUM);
    lit_words(&c, "true", "false", "null");
    int root = -1;
    if (!c.bad) { c.nd[N_ANYOBJ].addl = N_ANY; root = schema ? compile(&c, schema, 0) : N_ANYOBJ; }
    if (root >= 0 && union_cycle(c.nd, c.n)) root = fail(&c, "$ref leads round to itself without a value between");
    for (int i = 0; i < c.n_ref; i++) free(c.ref[i]);
    free(c.ref); free(c.ref_node);
    df_grammar *g = root >= 0 ? (df_grammar *)calloc(1, sizeof *g) : NULL;
    if (g) { g->s = (gstate *)malloc(sizeof(gstate)); g->t = (gstate *)malloc(sizeof(gstate)); }
    if (!g || !g->s || !g->t) {
        if (root >= 0) snprintf(err, (size_t)cap, "out of memory");
        if (g) { free(g->s); free(g->t); free(g); }
        free_nodes(c.nd, c.n);
        return NULL;
    }
    g->nd = c.nd; g->n_nd = c.n; g->v = v; g->thinking = thinking;
    g->s->n = 1;
    g->s->b[0].d = 0; g->s->b[0].ws = 0;
    push(&g->s->b[0], F_END, N_ANY);
    push(&g->s->b[0], F_VALUE, root);
    return g;
}

void df_grammar_free(df_grammar *g) {
    if (!g) return;
    free_nodes(g->nd, g->n_nd);
    free(g->s); free(g->t); free(g);
}

int df_grammar_text(df_grammar *g, const char *s, size_t n) {
    if (!g->dead && !feed(g, g->s, (const uint8_t *)s, n)) g->dead = 1;
    return !g->dead;
}
int df_grammar_done(const df_grammar *g) {
    if (g->dead) return 0;
    for (int i = 0; i < g->s->n; i++) if (whole(g, &g->s->b[i])) return 1;
    return 0;
}

void df_grammar_push(df_grammar *g, int32_t id) {
    const df_gvocab *v = g->v;
    if (!v || id < 0 || id >= v->n) return;
    if (g->thinking) { if (id == v->think_close) g->thinking = 0; return; }
    if (v->kind[id] == K_TEXT) df_grammar_text(g, (const char *)v->bytes + v->off[id], v->off[id + 1] - v->off[id]);
}

void df_grammar_allow(df_grammar *g, const int32_t *cand, int n, uint8_t *ok) {
    const df_gvocab *v = g->v;
    if (g->thinking) { memset(ok, 1, (size_t)n); return; }
    memset(ok, 0, (size_t)n);
    if (g->dead || !v) return;
    uint8_t first[256];                                 /* the bytes that can come next: most ids end here */
    for (int c = 0; c < 256; c++) { uint8_t b = (uint8_t)c; scopy(g->t, g->s); first[c] = (uint8_t)feed(g, g->t, &b, 1); }
    int end = df_grammar_done(g);
    for (int i = 0; i < n; i++) {
        int32_t id = cand[i];
        if (id < 0 || id >= v->n) continue;
        if (v->kind[id] == K_END) { ok[i] = (uint8_t)end; continue; }
        if (v->kind[id] != K_TEXT) continue;
        const uint8_t *p = v->bytes + v->off[id];
        size_t len = v->off[id + 1] - v->off[id];
        if (!first[p[0]]) continue;
        if (len == 1) { ok[i] = 1; continue; }
        scopy(g->t, g->s);
        ok[i] = (uint8_t)feed(g, g->t, p, len);
    }
}

df_gvocab *df_gvocab_new(const df_chat *c) {
    const df_tok *t = df_chat_tok(c);
    int n = df_tok_n(t);
    df_gvocab *v = (df_gvocab *)calloc(1, sizeof *v);
    if (!v) return NULL;
    v->n = n;
    v->off = (uint32_t *)malloc(((size_t)n + 1) * sizeof(uint32_t));
    v->kind = (uint8_t *)malloc((size_t)n);
    size_t cap = (size_t)n * 8 + 256, at = 0;
    v->bytes = (uint8_t *)malloc(cap);
    if (!v->off || !v->kind || !v->bytes) { df_gvocab_free(v); return NULL; }
    for (int id = 0; id < n; id++) {
        int k = df_tok_piece(t, id, 0, (char *)v->bytes + at, (int)(cap - at > INT_MAX ? INT_MAX : cap - at));
        if (k < 0) {
            size_t want = cap * 2 + (size_t)-k;
            uint8_t *nb = (uint8_t *)realloc(v->bytes, want);
            if (!nb) { df_gvocab_free(v); return NULL; }
            v->bytes = nb; cap = want;
            k = df_tok_piece(t, id, 0, (char *)v->bytes + at, (int)(cap - at > INT_MAX ? INT_MAX : cap - at));
        }
        v->off[id] = (uint32_t)at;
        v->kind[id] = k > 0 ? K_TEXT : K_NEVER;
        at += (size_t)(k > 0 ? k : 0);
    }
    v->off[n] = (uint32_t)at;
    for (int i = 0; i < DF_N_CONTROL; i++) {
        int32_t id = df_chat_id(c, i);
        if (id >= 0 && id < n) v->kind[id] = i == DF_IM_END || i == DF_EOT ? K_END : K_NEVER;
    }
    v->think_close = df_chat_id(c, DF_THINK_C);
    return v;
}

void df_gvocab_free(df_gvocab *v) {
    if (!v) return;
    free(v->off); free(v->bytes); free(v->kind); free(v);
}
