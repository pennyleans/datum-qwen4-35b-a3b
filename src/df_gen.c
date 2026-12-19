/* df_gen.h: one answer. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L     /* clock_gettime: a -std=c17 build hides it otherwise */
#endif
#include "df_gen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double df_now(void) {
    struct timespec t;
#if defined(_WIN32)
    timespec_get(&t, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);     /* the wall clock jumps when a WSL guest resyncs it with its host */
#endif
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

void df_ids_sha(const int32_t *ids, int n, char sep, char hex[65]) {
    size_t cap = (size_t)n * 12 + 2, k = 0;
    char *t = (char *)malloc(cap);
    uint8_t h[32];
    if (!t) { hex[0] = 0; return; }
    for (int i = 0; i < n; i++) k += (size_t)snprintf(t + k, cap - k, "%d%c", ids[i], i + 1 == n ? '\n' : sep);
    if (!n) t[k++] = '\n';
    df_sha256(t, k, h);
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", h[i]);
    free(t);
}

/* L-7 order: the larger value first, then the lower id. */
static int before(const float *lg, int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); }

/* df_sample's draw over the candidates idx[0 .. k) (L-7 order), the same arithmetic: with every id allowed
   and k = top_k this is df_sample. */
static int32_t draw(const df_sampler *s, const float *lg, const int32_t *idx, int k, int64_t pos) {
    uint64_t w[DF_TOP_K_MAX], all, keep = 0;
    int m = 0;
    if (!(s->temp > 0.0f) || s->top_k <= 1 || k == 1) return idx[0];
    if (k > s->top_k) k = s->top_k;
    if (k > DF_TOP_K_MAX) k = DF_TOP_K_MAX;
    uint64_t top_p = s->top_p < 1000000u ? s->top_p : 1000000u;
    w[0] = all = (uint64_t)1 << 24;
    for (int i = 1; i < k; i++) {
        float e = df_exp1((lg[idx[i]] - lg[idx[0]]) / s->temp);
        w[i] = e >= 1.0f ? (uint64_t)1 << 24 : e > 0.0f ? (uint64_t)(e * 0x1p24f) : 0;
        all += w[i];
    }
    while (keep * 1000000u < top_p * all) keep += w[m++];
    uint64_t u = ((df_counter(s->seed, (uint64_t)pos) >> 32) * keep) >> 32;
    for (int i = 0;; i++) { if (u < w[i]) return idx[i]; u -= w[i]; }
}

/* The next id under a constraint: the best allowed ids in L-7 order, then the draw. -1: none allowed. */
static int32_t pick_allowed(const df_gen_opts *o, const float *lg, int V, int64_t pos, int32_t *cand, uint8_t *ok) {
    int want = o->s.temp > 0.0f && o->s.top_k > 1 ? (o->s.top_k < DF_TOP_K_MAX ? o->s.top_k : DF_TOP_K_MAX) : 1;
    int32_t got[DF_TOP_K_MAX];
    int n = 0;
    int k = V < 64 ? V : 64;
    df_topk(lg, V, k, cand);                    /* most steps: an allowed id among the best 64 */
    o->allow(o->allow_user, cand, k, ok);
    for (int i = 0; i < k && n < want; i++) if (ok[i]) got[n++] = cand[i];
    if (n < want) {                             /* else every id, kept best first */
        n = 0;
        for (int i = 0; i < V; i++) cand[i] = i;
        o->allow(o->allow_user, cand, V, ok);
        for (int i = 0; i < V; i++) {
            if (!ok[i] || (n == want && !before(lg, i, got[want - 1]))) continue;
            int j = n < want ? n++ : want - 1;      /* the last place, then up to i's place */
            while (j > 0 && before(lg, i, got[j - 1])) { got[j] = got[j - 1]; j--; }
            got[j] = i;
        }
    }
    return n ? draw(&o->s, lg, got, n, pos) : -1;
}

int df_gen(df_run *r, const int32_t *prompt, int n, const int *marks, int n_marks, const df_gen_opts *o, df_gen_out *out) {
    const df_model *m = df_run_model(r);
    int V = m->n_vocab, cap = o->max > 0 ? o->max : 1;
    memset(out, 0, sizeof *out);
    out->n_prompt = n;
    out->ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *cand = o->allow ? (int32_t *)malloc((size_t)V * sizeof(int32_t)) : NULL;
    uint8_t *ok = o->allow ? (uint8_t *)malloc((size_t)V) : NULL;
    df_ids_sha(prompt, n, ' ', out->prompt_sha);
    if (!out->ids || (o->allow && (!cand || !ok))) { free(cand); free(ok); out->finish = DF_FIN_REFUSED; return 1; }
    double t0 = df_now();
    if (df_run_feed_pics(r, prompt, n, o->pics, o->n_pics, o->rows, o->rows_user, marks, n_marks, &out->fed)) { free(cand); free(ok); out->finish = DF_FIN_REFUSED; return 1; }
    double t1 = df_now();
    out->t_feed = t1 - t0;
    out->finish = DF_FIN_LENGTH;
    int thinking = o->think_max > 0, n_think = 0;
    for (;;) {
        if (o->cancel && *o->cancel) { out->finish = DF_FIN_CANCEL; break; }
        const float *lg = df_run_logits(r);
        int64_t pos = df_run_pos(r);
        int32_t id = o->allow ? pick_allowed(o, lg, V, pos, cand, ok) : df_sample(&o->s, lg, V, pos);
        if (id < 0) { out->finish = o->allow ? DF_FIN_DEAD : DF_FIN_REFUSED; break; }
        if (thinking && (id == o->think_close || ++n_think >= o->think_max)) {   /* the model closes it, or the budget does */
            if (id != o->think_close) out->think_capped = 1;
            id = o->think_close; thinking = 0;
        }
        out->ids[out->n++] = id;
        if (o->on_id && o->on_id(o->user, id)) { out->finish = DF_FIN_STOP; break; }
        if (out->n == cap || df_run_pos(r) == df_run_ctx(r)) break;
        if (df_run_step(r, id)) { out->finish = DF_FIN_REFUSED; break; }
    }
    out->t_gen = df_now() - t1;
    df_ids_sha(out->ids, out->n, '\n', out->answer_sha);
    free(cand); free(ok);
    return out->finish == DF_FIN_REFUSED;
}

void df_gen_free(df_gen_out *out) { free(out->ids); out->ids = NULL; }
