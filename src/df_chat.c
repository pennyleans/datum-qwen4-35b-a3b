/* df_chat.h: the upstream Qwen4 chat encoder, segment for segment, and the answer's parser. */
#include "df_chat.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const control[DF_N_CONTROL] = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"};

struct df_chat {
    df_tok *t;
    int32_t id[DF_N_CONTROL];
};

df_chat *df_chat_open(const char *path, char *err, int cap) {
    df_chat *c = (df_chat *)calloc(1, sizeof *c);
    if (!c) { snprintf(err, (size_t)cap, "host memory"); return NULL; }
    if (!(c->t = df_tok_open(path, err, cap))) { free(c); return NULL; }
    for (int i = 0; i < DF_N_CONTROL; i++) {
        int32_t *ids = NULL;
        int k = df_tok_encode(c->t, control[i], strlen(control[i]), 0, 1, &ids);
        if (k != 1) { snprintf(err, (size_t)cap, "the model file has no single token %s", control[i]); free(ids); df_chat_close(c); return NULL; }
        c->id[i] = ids[0]; free(ids);
    }
    return c;
}
void df_chat_close(df_chat *c) { if (c) { if (c->t) df_tok_close(c->t); free(c); } }
const df_tok *df_chat_tok(const df_chat *c) { return c->t; }
int32_t df_chat_id(const df_chat *c, int k) { return c->id[k]; }

/* ---- white space as Python's str.strip sees it ---- */

/* The length of the white space character at p (0: none). */
static size_t space_at(const unsigned char *p, size_t n) {
    if (!n) return 0;
    unsigned c = p[0];
    if (c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f)) return 1;
    if (n >= 2 && c == 0xC2 && (p[1] == 0x85 || p[1] == 0xA0)) return 2;
    if (n >= 3 && c == 0xE1 && p[1] == 0x9A && p[2] == 0x80) return 3;
    if (n >= 3 && c == 0xE2 && p[1] == 0x80 && (p[2] <= 0x8A || p[2] == 0xA8 || p[2] == 0xA9 || p[2] == 0xAF)) return 3;
    if (n >= 3 && c == 0xE2 && p[1] == 0x81 && p[2] == 0x9F) return 3;
    if (n >= 3 && c == 0xE3 && p[1] == 0x80 && p[2] == 0x80) return 3;
    return 0;
}
static size_t lstrip(const char *s, size_t n) {        /* bytes of leading white space */
    size_t i = 0, k;
    while ((k = space_at((const unsigned char *)s + i, n - i))) i += k;
    return i;
}
static size_t rstrip(const char *s, size_t n) {        /* length without trailing white space */
    for (;;) {
        size_t start = n, k = 0;
        while (start > 0 && n - start < 3 && ((unsigned char)s[start - 1] & 0xC0) == 0x80) start--;
        if (start > 0) start--;
        if (start >= n || (k = space_at((const unsigned char *)s + start, n - start)) != n - start || !k) return n;
        n = start;
    }
}

/* ---- rendering: segments, then ids ---- */

typedef struct { char *s; size_t n; int sp; } seg;      /* sp 2: a picture, s the pad token, n its rows */
typedef struct { seg *v; int n, cap; int bad; const df_chat_opts *o; } segs;

static void add(segs *q, const char *s, size_t n, int sp) {
    if (!n || q->bad) return;           /* the encoder skips empty text */
    if (q->n == q->cap) {
        int cap = q->cap ? 2 * q->cap : 64;
        seg *v = (seg *)realloc(q->v, (size_t)cap * sizeof *v);
        if (!v) { q->bad = 1; return; }
        q->v = v; q->cap = cap;
    }
    char *p = (char *)malloc(n + 1);
    if (!p) { q->bad = 1; return; }
    memcpy(p, s, n); p[n] = 0;
    q->v[q->n++] = (seg){p, n, sp};
}
static void sp(segs *q, const char *s) { add(q, s, strlen(s), 1); }
static void pad(segs *q, int rows) {
    add(q, "<|image_pad|>", 13, 2);
    if (!q->bad) q->v[q->n - 1].n = (size_t)rows;
}
static void dt(segs *q, const char *s, size_t n) { add(q, s, n, 0); }
static void segs_free(segs *q) { for (int i = 0; i < q->n; i++) free(q->v[i].s); free(q->v); }

typedef struct { char *why; int cap; } fail;
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static int refuse(fail *f, const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    vsnprintf(f->why, (size_t)f->cap, fmt, a);
    va_end(a);
    return 1;
}
#define REFUSE refuse

static int picture(segs *q, const dj *part, fail *f) {
    if (!q->o || !q->o->image) return REFUSE(f, "content part image: this server reads no pictures (start datum with --mmproj)");
    int rows = q->o->image(q->o->image_user, part, f->why, f->cap);
    if (rows < 1) return 1;
    sp(q, "<|vision_start|>"); pad(q, rows); sp(q, "<|vision_end|>");
    return 0;
}

/* an Ollama message's images, ahead of its text */
static int images(segs *q, const dj *m, fail *f) {
    const dj *im = dj_get(m, "images");
    if (!im || im->t == DJ_NULL) return 0;
    if (im->t != DJ_ARR) return REFUSE(f, "images: expected an array of base64 strings");
    for (dj *p = im->kid; p; p = p->next) {
        if (p->t != DJ_STR) return REFUSE(f, "images: expected an array of base64 strings");
        if (picture(q, p, f)) return 1;
    }
    return 0;
}

static int content(segs *q, const dj *v, fail *f) {
    if (!v || v->t == DJ_NULL) return 0;
    if (v->t == DJ_STR) { dt(q, v->s, v->n); return 0; }
    if (v->t == DJ_ARR) {
        for (dj *p = v->kid; p; p = p->next) {
            if (p->t == DJ_STR) { dt(q, p->s, p->n); continue; }
            const char *ty = dj_str(dj_get(p, "type"));
            if (ty && !strcmp(ty, "text")) { const dj *x = dj_get(p, "text"); if (x && x->t == DJ_STR) dt(q, x->s, x->n); continue; }
            if (ty && (!strcmp(ty, "image") || !strcmp(ty, "image_url"))) { if (picture(q, p, f)) return 1; continue; }
            if (ty && (!strcmp(ty, "video") || !strcmp(ty, "video_url") || !strcmp(ty, "audio") || !strcmp(ty, "audio_url") || !strcmp(ty, "input_audio")))
                return REFUSE(f, "content part %s: Datum reads text and pictures only", ty);
            return REFUSE(f, "unsupported content part type: %s", ty ? ty : "(none)");
        }
        return 0;
    }
    db b = {0}; db_pyjson(&b, v); dt(q, b.p, b.n); db_free(&b);
    return 0;
}

/* reasoning_content (or reasoning) as the think block's text: a string, or text parts joined */
static void reasoning(db *b, const dj *v) {
    if (!v || v->t == DJ_NULL) return;
    if (v->t == DJ_STR) { db_put(b, v->s, v->n); return; }
    if (v->t == DJ_ARR) {
        for (dj *p = v->kid; p; p = p->next) {
            const char *ty = dj_str(dj_get(p, "type"));
            if (p->t == DJ_STR) db_put(b, p->s, p->n);
            else if (p->t == DJ_OBJ && (!ty || !strcmp(ty, "text"))) { const dj *x = dj_get(p, "text"); if (x && x->t == DJ_STR) db_put(b, x->s, x->n); }
            else db_pyjson(b, p);
        }
        return;
    }
    db_pyjson(b, v);
}

static int call(segs *q, const dj *tc, fail *f) {
    const dj *fn = dj_get(tc, "function");
    const dj *src = fn && fn->t == DJ_OBJ ? fn : tc;
    const char *name = dj_str(dj_get(src, "name"));
    const dj *a = dj_get(src, "arguments");
    dj *parsed = NULL;
    if (a && a->t == DJ_STR) {
        size_t i = lstrip(a->s, a->n), e = rstrip(a->s, a->n);
        if (e > i) {
            char why[160];
            if (!(parsed = dj_parse(a->s + i, e - i, why, sizeof why))) return REFUSE(f, "tool arguments not valid JSON (%s)", why);
            a = parsed;
        } else a = NULL;
    }
    db body = {0};
    db_s(&body, "<function="); if (name) db_s(&body, name); db_s(&body, ">\n");
    int bad = 0;
    if (a && a->t != DJ_NULL) {
        const dj *list[2] = {a, NULL};
        if (a->t == DJ_ARR) list[0] = NULL;
        for (const dj *o = a->t == DJ_ARR ? a->kid : list[0]; o && !bad; o = a->t == DJ_ARR ? o->next : NULL) {
            if (o->t != DJ_OBJ) { bad = REFUSE(f, "tool arguments: expected an object"); break; }
            for (dj *k = o->kid; k; k = k->next) {
                db_s(&body, "<parameter="); db_put(&body, k->key, k->kn); db_s(&body, ">\n");
                if (k->t == DJ_STR) db_put(&body, k->s, k->n); else db_pyjson(&body, k);
                db_s(&body, "\n</parameter>\n");
            }
        }
    }
    db_s(&body, "</function>\n");
    if (!bad) { sp(q, "<tool_call>\n"); dt(q, body.p, body.n); sp(q, "</tool_call>"); }
    db_free(&body); dj_free(parsed);
    return bad;
}

static int assistant(segs *q, const dj *m, int keep_reasoning, int off, fail *f) {
    sp(q, "<|im_start|>assistant\n");
    segs cb = {0};
    cb.o = q->o;
    if (images(&cb, m, f) || content(&cb, dj_get(m, "content"), f)) { segs_free(&cb); return 1; }
    for (int i = 0; i < cb.n; i++) {            /* outer white space of the content's data text */
        if (cb.v[i].sp) break;      /* a picture (sp 2) ends the trim too */
        size_t k = lstrip(cb.v[i].s, cb.v[i].n);
        memmove(cb.v[i].s, cb.v[i].s + k, cb.v[i].n - k + 1); cb.v[i].n -= k;
        if (cb.v[i].n) break;
    }
    for (int i = cb.n - 1; i >= 0; i--) {
        if (cb.v[i].sp) break;
        cb.v[i].n = rstrip(cb.v[i].s, cb.v[i].n); cb.v[i].s[cb.v[i].n] = 0;
        if (cb.v[i].n) break;
    }
    db r = {0};
    if (keep_reasoning) { const dj *x = dj_get(m, "reasoning_content"); reasoning(&r, x ? x : dj_get(m, "reasoning")); }
    size_t a = r.n ? lstrip(r.p, r.n) : 0, e = r.n ? rstrip(r.p, r.n) : 0;
    sp(q, "<think>");
    if (e > a) dt(q, r.p + a, e - a);
    sp(q, "</think>");
    (void)off;
    db_free(&r);
    for (int i = 0; i < cb.n; i++) { if (cb.v[i].sp == 2) pad(q, (int)cb.v[i].n); else add(q, cb.v[i].s, cb.v[i].n, cb.v[i].sp); }
    segs_free(&cb);
    const dj *tcs = dj_get(m, "tool_calls");
    if (tcs && tcs->t == DJ_ARR) for (dj *tc = tcs->kid; tc; tc = tc->next) if (call(q, tc, f)) return 1;
    sp(q, "<|im_end|>"); sp(q, "\n");
    return 0;
}

static void tools_block(segs *q, const dj *tools) {
    sp(q, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (dj *t = tools->kid; t; t = t->next) {
        db b = {0};
        const char *ty = dj_str(dj_get(t, "type"));
        const dj *fn = dj_get(t, "function");
        if (ty && !strcmp(ty, "function") && fn) db_pyjson(&b, t);
        else if (fn) { db_s(&b, "{\"type\": \"function\", \"function\": "); db_pyjson(&b, fn); db_s(&b, "}"); }
        else { db_s(&b, "{\"type\": \"function\", \"function\": "); db_pyjson(&b, t); db_s(&b, "}"); }
        dt(q, b.p, b.n); db_free(&b);
        sp(q, "\n");
    }
    sp(q, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp(q, "<tool_call>\n");
    static const char ex[] = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
    dt(q, ex, sizeof ex - 1);
    sp(q, "</tool_call>");
}

static const char *role_of(const dj *m) {
    const char *r = dj_str(dj_get(m, "role"));
    return r && !strcmp(r, "developer") ? "system" : r;
}

/* A tool message's or call's id as Python's str() of it, for matching. */
static void id_text(db *b, const dj *v) { b->n = 0; if (v->t == DJ_STR) db_put(b, v->s, v->n); else db_pyjson(b, v); db_put(b, "", 0); }

/* The order of the messages to render: each run of tool messages after an assistant turn is sorted to the
   order of that turn's tool_calls by tool_call_id, when every message of the run names one of its calls
   (the first call with an id wins). */
static const dj **order(const dj *msgs, int n) {
    const dj **o = (const dj **)malloc((size_t)(n ? n : 1) * sizeof *o);
    int *pos = (int *)malloc((size_t)(n ? n : 1) * sizeof *pos);
    if (!o || !pos) { free(o); free(pos); return NULL; }
    int i = 0;
    for (const dj *m = msgs->kid; m; m = m->next) o[i++] = m;
    const dj *calls = NULL;
    db want = {0}, have = {0};
    for (i = 0; i < n;) {
        const char *r = role_of(o[i]);
        if (strcmp(r, "tool")) { if (!strcmp(r, "assistant")) calls = dj_get(o[i], "tool_calls"); i++; continue; }
        int j = i, ok = 1;
        for (; j < n && !strcmp(role_of(o[j]), "tool"); j++) {
            const dj *cid = dj_get(o[j], "tool_call_id");
            if (!cid) cid = dj_get(o[j], "id");
            pos[j] = 0;
            if (!cid || cid->t == DJ_NULL || !calls || calls->t != DJ_ARR) { ok = 0; continue; }
            id_text(&want, cid);
            int at = 0;
            for (const dj *c = calls->kid; c && !pos[j]; c = c->next) {
                at++;
                const dj *id = dj_get(c, "id");
                if (c->t != DJ_OBJ || !id || id->t == DJ_NULL) continue;
                id_text(&have, id);
                if (have.n == want.n && !memcmp(have.p, want.p, have.n)) pos[j] = at;
            }
            if (!pos[j]) ok = 0;
        }
        if (ok)             /* a stable insertion sort by the call's position */
            for (int a = i + 1; a < j; a++) {
                const dj *m = o[a]; int pm = pos[a], b = a - 1;
                while (b >= i && pos[b] > pm) { o[b + 1] = o[b]; pos[b + 1] = pos[b]; b--; }
                o[b + 1] = m; pos[b + 1] = pm;
            }
        i = j;
    }
    db_free(&want); db_free(&have); free(pos);
    return o;
}

static int encode(df_chat *c, const segs *q, int32_t **ids, int *at_seg, char *err, int cap) {
    size_t n = 0, cp = 1024;
    int32_t *v = (int32_t *)malloc(cp * sizeof *v);
    if (!v) { snprintf(err, (size_t)cap, "host memory"); return -1; }
    for (int i = 0; i < q->n; i++) {
        if (at_seg) at_seg[i] = (int)n;
        int32_t *t = NULL;
        int k = q->v[i].sp == 2 ? df_tok_encode(c->t, q->v[i].s, 13, 0, DF_TOK_SPECIAL, &t)
                                : df_tok_encode(c->t, q->v[i].s, q->v[i].n, 0, q->v[i].sp ? DF_TOK_SPECIAL : DF_TOK_DATA, &t);
        if (k == 1 && q->v[i].sp == 2) {        /* the pad id, once per row */
            int32_t id = t[0], *w = (int32_t *)realloc(t, q->v[i].n * sizeof *t);
            if (!w) { free(v); free(t); snprintf(err, (size_t)cap, "host memory"); return -1; }
            t = w; k = (int)q->v[i].n;
            for (int j = 0; j < k; j++) t[j] = id;
        } else if (q->v[i].sp == 2) k = -1;
        if (k < 0) { free(v); free(t); snprintf(err, (size_t)cap, "host memory"); return -1; }
        if (n + (size_t)k > cp) {
            while (n + (size_t)k > cp) cp *= 2;
            int32_t *w = (int32_t *)realloc(v, cp * sizeof *v);
            if (!w) { free(v); free(t); snprintf(err, (size_t)cap, "host memory"); return -1; }
            v = w;
        }
        memcpy(v + n, t, (size_t)k * sizeof *t); n += (size_t)k; free(t);
    }
    if (at_seg) at_seg[q->n] = (int)n;
    *ids = v;
    return (int)n;
}

int df_chat_render(df_chat *c, const dj *msgs, const dj *tools, const df_chat_opts *o, int32_t **ids, int marks[3], int *n_marks,
                   char *err, int cap) {
    fail f = {err, cap};
    if (!msgs || msgs->t != DJ_ARR || !msgs->kid) { REFUSE(&f, "messages: expected a nonempty array"); return -1; }
    const char *effort = o && o->effort ? o->effort : "high";
    if (strcmp(effort, "xhigh") && strcmp(effort, "high") && strcmp(effort, "low") && strcmp(effort, "off")) {
        REFUSE(&f, "reasoning effort %s: expected xhigh, high, low or off", effort); return -1;
    }
    int n = dj_count(msgs), last_user = -1, i = 0;
    for (const dj *m = msgs->kid; m; m = m->next, i++) {
        const char *r = role_of(m);
        if (m->t != DJ_OBJ || !r || (strcmp(r, "system") && strcmp(r, "user") && strcmp(r, "assistant") && strcmp(r, "tool"))) {
            REFUSE(&f, "message %d: unsupported role %s", i, r ? r : "(none)"); return -1;
        }
        if (!strcmp(r, "user")) last_user = i;
    }
    const dj **ord = order(msgs, n);
    if (!ord) { REFUSE(&f, "host memory"); return -1; }
    int has_tools = tools && tools->t == DJ_ARR && tools->kid;
    if (tools && tools->t != DJ_ARR && tools->t != DJ_NULL) { free(ord); REFUSE(&f, "tools: expected an array"); return -1; }
    segs q = {0};
    q.o = o;
    int *seg_of_msg = (int *)malloc(((size_t)n + 2) * sizeof(int));
    if (!seg_of_msg) { free(ord); REFUSE(&f, "host memory"); return -1; }
    /* the effort's system turn comes first and carries the tools */
    char line[64];
    snprintf(line, sizeof line, "Reasoning effort is set to %s.", effort);
    sp(&q, "<|im_start|>system\n"); dt(&q, line, strlen(line));
    if (has_tools) { sp(&q, "\n\n"); tools_block(&q, tools); }
    sp(&q, "<|im_end|>\n");
    int bad = 0, lead = 1, lead_end = q.n;
    for (i = 0; i < n && !bad; i++) {
        const dj *m = ord[i];
        const char *r = role_of(m);
        seg_of_msg[i] = q.n;
        if (lead && strcmp(r, "system")) { lead = 0; lead_end = q.n; }
        if (!strcmp(r, "system")) { sp(&q, "<|im_start|>system\n"); bad = content(&q, dj_get(m, "content"), &f); sp(&q, "<|im_end|>\n"); }
        else if (!strcmp(r, "user")) { sp(&q, "<|im_start|>user\n"); bad = images(&q, m, &f) || content(&q, dj_get(m, "content"), &f); sp(&q, "<|im_end|>\n"); }
        else if (!strcmp(r, "tool")) { sp(&q, "<|im_start|>tool\n"); bad = content(&q, dj_get(m, "content"), &f); sp(&q, "\n<|im_end|>\n"); }
        else {
            /* the original index decides whether reasoning stays: preserve, or after the last user turn */
            int orig = 0;
            for (const dj *x = msgs->kid; x != m; x = x->next) orig++;
            bad = assistant(&q, m, (o && o->preserve) || orig > last_user, !strcmp(effort, "off"), &f);
        }
    }
    if (lead) lead_end = q.n;
    int last_msg = q.n ? seg_of_msg[n - 1] : 0;
    sp(&q, "<|im_start|>assistant\n"); sp(&q, "<think>");
    if (!strcmp(effort, "off")) sp(&q, "</think>");
    free(ord);
    if (q.bad) bad = REFUSE(&f, "host memory");
    int k = -1;
    if (!bad && o && o->seg) for (int j = 0; j < q.n; j++) o->seg(o->seg_user, q.v[j].sp != 0, q.v[j].s, q.v[j].sp == 2 ? 13 : q.v[j].n);
    if (!bad) {
        int *at = (int *)malloc(((size_t)q.n + 1) * sizeof(int));
        if (!at) REFUSE(&f, "host memory");
        else {
            k = encode(c, &q, ids, at, err, cap);
            if (k >= 0) {
                int m3[3] = {at[lead_end], at[last_msg], k}, nm = 0;
                for (int j = 0; j < 3; j++) if (m3[j] > 0 && (!nm || m3[j] > marks[nm - 1])) marks[nm++] = m3[j];
                *n_marks = nm;
            }
            free(at);
        }
    }
    free(seg_of_msg); segs_free(&q);
    return k;
}

int df_chat_render_text(df_chat *c, const char *text, const char *effort, int32_t **ids, char *err, int cap) {
    char eb[96];
    snprintf(eb, sizeof eb, "Reasoning effort is set to %s.", effort);
    segs q = {0};
    sp(&q, "<|im_start|>system\n"); dt(&q, eb, strlen(eb)); sp(&q, "<|im_end|>\n");
    sp(&q, "<|im_start|>user\n"); dt(&q, text, strlen(text)); sp(&q, "<|im_end|>\n");
    sp(&q, "<|im_start|>assistant\n"); sp(&q, "<think>");
    if (!strcmp(effort, "off")) sp(&q, "</think>");
    int k = q.bad ? -1 : encode(c, &q, ids, NULL, err, cap);
    segs_free(&q);
    return k;
}

/* ---- the answer ---- */

struct df_stream {
    const df_chat *c;
    int part;                   /* DF_PART_* now */
    int started;                /* the part has shown a non-space character */
    db hold;                    /* bytes not yet shown: an incomplete UTF-8 tail, trailing white space, a stop string's start */
    db call;                    /* a tool call's bytes */
    const char *const *stops; int n_stops;
    df_emit_fn emit; void *user;
    int done;
};

df_stream *df_stream_new(const df_chat *c, int thinking, const char *const *stops, int n_stops, df_emit_fn emit, void *user) {
    df_stream *s = (df_stream *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->c = c; s->part = thinking ? DF_PART_THINK : DF_PART_TEXT;
    s->stops = stops; s->n_stops = n_stops; s->emit = emit; s->user = user;
    return s;
}
void df_stream_free(df_stream *s) { if (s) { db_free(&s->hold); db_free(&s->call); free(s); } }

/* The length of the longest prefix of p[0 .. n) that is whole UTF-8 characters, and with fix, writes
   the bytes with each invalid sequence as U+FFFD into out. */
static size_t whole(const char *p, size_t n) {
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)p[i];
        size_t k = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + k > n) {
            size_t j = i + 1;
            while (j < n && ((unsigned char)p[j] & 0xC0) == 0x80) j++;
            if (j == n) return i;       /* a character still arriving */
        }
        i += k;
    }
    return n;
}
static void show(df_stream *s, const char *p, size_t n) {
    if (!n) return;
    db o = {0};                 /* valid UTF-8 only */
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)p[i];
        size_t k = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 && c >= 0xC2 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 && c <= 0xF4 ? 4 : 0;
        int ok = k > 0 && i + k <= n;
        for (size_t j = 1; ok && j < k; j++) ok = ((unsigned char)p[i + j] & 0xC0) == 0x80;
        if (ok && k == 3) { unsigned u = (c & 15u) << 12 | ((unsigned char)p[i + 1] & 63u) << 6 | ((unsigned char)p[i + 2] & 63u); ok = u >= 0x800 && (u < 0xD800 || u > 0xDFFF); }
        if (ok && k == 4) { unsigned u = (c & 7u) << 18 | ((unsigned char)p[i + 1] & 63u) << 12; ok = u >= 0x10000 && u <= 0x10FFFF; }
        if (ok) { db_put(&o, p + i, k); i += k; } else { db_put(&o, "\xEF\xBF\xBD", 3); i++; }
    }
    s->emit(s->user, s->part, o.p, o.n);
    db_free(&o);
}

/* Show what hold allows: leading white space dropped, trailing white space, an incomplete character and
   a stop string's possible start kept back. Returns 1 when a stop string was found (the text before it shown). */
static int release(df_stream *s, int final) {
    db *h = &s->hold;
    if (!s->started) {
        size_t k = lstrip(h->p ? h->p : "", h->n);
        if (k) { memmove(h->p, h->p + k, h->n - k); h->n -= k; }
        if (h->n && whole(h->p, h->n) == 0 && !final) return 0;
        if (h->n) s->started = 1;
    }
    if (!h->n) return 0;
    if (s->part == DF_PART_TEXT)
        for (int i = 0; i < s->n_stops; i++) {
            size_t L = strlen(s->stops[i]);
            if (!L) continue;
            for (size_t j = 0; j + L <= h->n; j++)
                if (!memcmp(h->p + j, s->stops[i], L)) { show(s, h->p, rstrip(h->p, j)); h->n = 0; return 1; }
        }
    size_t keep_from = final ? h->n : whole(h->p, h->n);
    if (!final) {
        size_t r = rstrip(h->p, keep_from);
        keep_from = r;
        if (s->part == DF_PART_TEXT)            /* a tail that may begin a stop string */
            for (int i = 0; i < s->n_stops; i++) {
                size_t L = strlen(s->stops[i]);
                for (size_t t = L > 1 ? L - 1 : 0; t > 0; t--)
                    if (t <= h->n && !memcmp(h->p + h->n - t, s->stops[i], t)) { if (h->n - t < keep_from) keep_from = h->n - t; break; }
            }
    } else keep_from = rstrip(h->p, h->n);
    show(s, h->p, keep_from);
    if (final) h->n = 0;
    else { memmove(h->p, h->p + keep_from, h->n - keep_from); h->n -= keep_from; }
    return 0;
}
static void switch_part(df_stream *s, int part) {
    release(s, 1);
    s->part = part; s->started = 0;
}

int df_stream_push(df_stream *s, int32_t id) {
    const df_chat *c = s->c;
    if (s->done) return 1;
    if (id == c->id[DF_IM_END] || id == c->id[DF_EOT]) { df_stream_end(s); return s->done = 1; }
    if (s->part == DF_PART_CALL) {
        if (id == c->id[DF_CALL_C]) { s->emit(s->user, DF_PART_CALL, s->call.p ? s->call.p : "", s->call.n); s->call.n = 0; s->part = DF_PART_TEXT; s->started = 0; return 0; }
        char b[512];
        int k = df_tok_piece(c->t, id, 1, b, (int)sizeof b);
        if (k > 0) db_put(&s->call, b, (size_t)k);
        return 0;
    }
    if (id == c->id[DF_THINK_C] && s->part == DF_PART_THINK) { switch_part(s, DF_PART_TEXT); return 0; }
    if (id == c->id[DF_CALL_O] && s->part == DF_PART_TEXT) { release(s, 1); s->part = DF_PART_CALL; s->call.n = 0; return 0; }
    char b[512];
    int k = df_tok_piece(c->t, id, 0, b, (int)sizeof b);
    if (k > 0) db_put(&s->hold, b, (size_t)k);
    if (release(s, 0)) { s->done = 1; return 1; }
    return 0;
}
void df_stream_end(df_stream *s) {
    if (s->part == DF_PART_CALL) { s->part = DF_PART_TEXT; db_put(&s->hold, "<tool_call>", 11); db_put(&s->hold, s->call.p ? s->call.p : "", s->call.n); s->call.n = 0; }
    release(s, 1);
}

/* ---- a tool call's markup ---- */

static const char *find(const char *p, const char *end, const char *w) {
    size_t L = strlen(w);
    for (; p + L <= end; p++) if (!memcmp(p, w, L)) return p;
    return NULL;
}
static const char *nl(const char *p, const char *end) {      /* past "\n" or "\r\n" at p, or NULL */
    if (p < end && *p == '\n') return p + 1;
    if (p + 1 < end && p[0] == '\r' && p[1] == '\n') return p + 2;
    return NULL;
}
/* The schema of parameter key of the function named nm among tools (OpenAI or bare form), or NULL. */
static const dj *param_schema(const dj *tools, const char *nm, size_t nn, const char *key, size_t kn) {
    for (const dj *t = tools && tools->t == DJ_ARR ? tools->kid : NULL; t; t = t->next) {
        const dj *f = dj_get(t, "function") ? dj_get(t, "function") : t, *fn = dj_get(f, "name");
        if (!fn || fn->t != DJ_STR || fn->n != nn || memcmp(fn->s, nm, nn)) continue;
        const dj *pr = dj_get(dj_get(f, "parameters"), "properties");
        for (const dj *p = pr && pr->t == DJ_OBJ ? pr->kid : NULL; p; p = p->next)
            if (p->kn == kn && !memcmp(p->key, key, kn)) return p;
        return NULL;
    }
    return NULL;
}
enum { T_NULL = 1, T_BOOL = 2, T_NUM = 4, T_STR = 8, T_ARR = 16, T_OBJ = 32, T_ANY = 63 };
static int type_bit(const char *t) {
    if (!t) return 0;
    return !strcmp(t, "null") ? T_NULL : !strcmp(t, "boolean") ? T_BOOL : !strcmp(t, "number") || !strcmp(t, "integer") ? T_NUM :
           !strcmp(t, "string") ? T_STR : !strcmp(t, "array") ? T_ARR : !strcmp(t, "object") ? T_OBJ : 0;
}
static int value_bit(const dj *v) {
    switch (v->t) {
    case DJ_NULL: return T_NULL;
    case DJ_TRUE: case DJ_FALSE: return T_BOOL;
    case DJ_NUM: return T_NUM;
    case DJ_STR: return T_STR;
    case DJ_ARR: return T_ARR;
    default: return T_OBJ;
    }
}
/* The JSON types a parameter's schema admits, as T_ bits, from "type", "enum", "const", "nullable" and the
   members of "anyOf" and "oneOf"; T_ANY when it names none ($ref, {}, a member that names none). */
static int admits(const dj *s, int depth) {
    if (!s || s->t != DJ_OBJ || depth > 8) return T_ANY;
    int b = 0, named = 0;
    const dj *ty = dj_get(s, "type");
    if (ty) { named = 1; for (const dj *m = ty->t == DJ_ARR ? ty->kid : ty; m; m = ty->t == DJ_ARR ? m->next : NULL) b |= type_bit(dj_str(m)); }
    const dj *e = dj_get(s, "enum"), *c = dj_get(s, "const");
    if (e && e->t == DJ_ARR) { named = 1; for (const dj *m = e->kid; m; m = m->next) b |= value_bit(m); }
    if (c) { named = 1; b |= value_bit(c); }
    static const char *const ofs[] = {"anyOf", "oneOf"};
    for (int i = 0; i < 2; i++) {
        const dj *o = dj_get(s, ofs[i]);
        if (!o || o->t != DJ_ARR) continue;
        named = 1;
        for (const dj *m = o->kid; m; m = m->next) b |= admits(m, depth + 1);
    }
    if (dj_get(s, "nullable") && dj_get(s, "nullable")->t == DJ_TRUE) b |= T_NULL;
    return named && b ? b : T_ANY;
}
int df_chat_call(const char *s, size_t n, const dj *tools, db *name, db *args) {
    const char *p = s, *end = s + n;
    if (!(p = nl(p, end))) return 1;
    if ((size_t)(end - p) < 10 || memcmp(p, "<function=", 10)) return 1;
    p += 10;
    const char *gt = find(p, end, ">");     /* the name: the shortest text up to ">" followed by a new line */
    while (gt && !nl(gt + 1, end)) gt = find(gt + 1, end, ">");
    if (!gt) return 1;
    const char *body = nl(gt + 1, end);
    /* the body ends at the last "</function>" followed by a new line and the end */
    const char *fe = NULL;
    for (const char *q = find(body, end, "</function>"); q; q = find(q + 1, end, "</function>")) {
        const char *t = nl(q + 11, end);
        if (t && t == end) fe = q;
    }
    if (!fe) return 1;
    name->n = 0; db_put(name, p, (size_t)(gt - p));
    args->n = 0; db_s(args, "{");
    int first = 1;
    const char *q = body;
    for (;;) {              /* (^|\r?\n)<parameter=KEY>\r?\nVALUE\r?\n</parameter>, in order */
        const char *ps = find(q, fe, "<parameter=");
        while (ps && ps != body && ps[-1] != '\n') ps = find(ps + 1, fe, "<parameter=");
        if (!ps) break;
        const char *k = ps + 11, *kgt = find(k, fe, ">");
        while (kgt && !nl(kgt + 1, fe)) kgt = find(kgt + 1, fe, ">");
        if (!kgt) break;
        const char *v = nl(kgt + 1, fe), *ve = find(v, fe, "\n</parameter>");
        if (!ve) { q = ps + 1; continue; }
        const char *vend = ve > v && ve[-1] == '\r' ? ve - 1 : ve;
        if (!first) db_s(args, ",");
        first = 0;
        db_str(args, k, (size_t)(kgt - k));
        db_s(args, ":");
        dj *j = dj_parse(v, (size_t)(vend - v), NULL, 0);
        /* A string is written as its text, anything else as JSON; so where the schema admits a string, a value
           that reads as a string literal, or as a type the schema does not admit, is the text itself */
        const dj *sc = param_schema(tools, p, (size_t)(gt - p), k, (size_t)(kgt - k));
        int ok = sc ? admits(sc, 0) : T_ANY;
        if (j && sc && (ok & T_STR) && (j->t == DJ_STR || !(ok & value_bit(j)))) { dj_free(j); j = NULL; }
        if (j) { db_json(args, j); dj_free(j); } else db_str(args, v, (size_t)(vend - v));
        q = ve + 13;
    }
    db_s(args, "}");
    return 0;
}

static int tool_named(const dj *tools, const char *nm, size_t nn) {
    for (const dj *t = tools && tools->t == DJ_ARR ? tools->kid : NULL; t; t = t->next) {
        const dj *f = dj_get(t, "function") ? dj_get(t, "function") : t, *fn = dj_get(f, "name");
        if (fn && fn->t == DJ_STR && fn->n == nn && !memcmp(fn->s, nm, nn)) return 1;
    }
    return 0;
}
static int ends_with(const char *r, size_t e, const char *w) { size_t L = strlen(w); return e >= L && !memcmp(r + e - L, w, L); }

int df_chat_tail_calls(const char *r, size_t n, const dj *tools, size_t *cut, size_t *at, size_t *to, int max) {
    size_t a[16], b[16];
    int k = 0;
    size_t e = rstrip(r, n);
    *cut = n;
    if (max > 16) max = 16;
    while (k < max) {
        size_t x = e;
        if (ends_with(r, x, "</tool_call>")) x = rstrip(r, x - 12);
        if (!ends_with(r, x, "</function>")) break;
        size_t s0 = x - 11;                     /* the last "<function=" at the start of a line before it */
        int found = 0;
        while (s0 > 0) {
            s0--;
            if (s0 + 10 <= x && !memcmp(r + s0, "<function=", 10) && (s0 == 0 || r[s0 - 1] == '\n')) { found = 1; break; }
        }
        if (!found) break;
        db m = {0}, nm = {0}, ar = {0};
        db_s(&m, "\n"); db_put(&m, r + s0, x - s0); db_s(&m, "\n");
        int ok = !df_chat_call(m.p, m.n, tools, &nm, &ar) && nm.n && tool_named(tools, nm.p, nm.n);
        db_free(&m); db_free(&nm); db_free(&ar);
        if (!ok) break;
        a[k] = s0; b[k] = x; k++;
        e = rstrip(r, s0);
        if (ends_with(r, e, "<tool_call>")) e = rstrip(r, e - 11);
        *cut = e;
    }
    for (int i = 0; i < k; i++) { at[i] = a[k - 1 - i]; to[i] = b[k - 1 - i]; }
    return k;
}
