/* Research probe for the routed experts on the card. Not a law run: it prints no logits digest.
 * usage: route_probe score  --ptx PTX [--experts K] [--batch N] [--out FILE] TEXTS MODEL.gguf [MORE.gguf ...]
 *        route_probe census --ptx PTX [--batch N] --out FILE TEXTS MODEL.gguf [MORE.gguf ...]
 * TEXTS holds one text a line: A, then the text's ids. Each text is fed from position 0 on a fresh
 * context (df_card_reset), layer by layer (df_card_prefill), with the weights loaded once.
 * score: for each position t from A - 1 to the text's last but one, the negative log-likelihood of
 *   id t + 1 under the logits of t (natural log, in binary64: log of the sum of exp(l - max), plus max,
 *   minus l of the id) and its L-7 pick (the largest logit, the lower id on a tie). --out writes one
 *   line a scored position: text, t, nll (%.17g), hit (the pick is id t + 1), pick. stdout: the totals,
 *   and "pick digest", SHA-256 over the picks as little-endian int32, text after text.
 * census: every trunk layer's router at every position, with the file's expert count: the card's FFN
 *   input is read back (df_card_ffn_tap, router part only) and the router is run again on the host with
 *   the CPU kernels (the same bytes under the law): softmax over the experts, then the 16 most probable
 *   (L-7 order: larger first, then lower index). The host's first n_used must equal the card's picks;
 *   a difference is counted and named. --out gets "ROUTE1 n_layer n_expert 16 texts" and then, text
 *   after text and position by position, per trunk layer 16 expert ids (uint8) and their probabilities
 *   (binary32, little-endian), 80 bytes a layer. Positions before A - 1 are written too.
 * --experts K (score only) routes each token to K experts (1 to 32) in place of the file's count.
 * --tensor 0|1 as m3: a pass's coded products on the integer tensor cores (1 unless given) or not; same bytes. */
#define _CRT_SECURE_NO_WARNINGS 1
#include "df_model.h"
#include "df_card.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef DF_AVX2
#define HOST_K (&df_avx2)
#else
#define HOST_K (&df_ref)
#endif
#define TOPN 16
#define NCH 64

static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

typedef struct { int a, n; int32_t *ids; } text_t;

static text_t *read_texts(const char *path, int *n_text, int *max_len) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    text_t *t = NULL; int nt = 0, cap = 0; *max_len = 0;
    char *line = NULL; size_t lcap = 0; long r;
    while ((r = (long)getline(&line, &lcap, f)) > 0) {
        char *p = line, *e; long v; int ic = 0, first = 1; text_t x = {0, 0, NULL};
        while ((v = strtol(p, &e, 10)), e != p) {
            p = e;
            if (first) { x.a = (int)v; first = 0; continue; }
            if (x.n == ic) { ic = ic ? 2 * ic : 1024; x.ids = (int32_t *)realloc(x.ids, sizeof(int32_t) * (size_t)ic); }
            x.ids[x.n++] = (int32_t)v;
        }
        if (first) continue;                         /* a blank line */
        if (x.a < 1 || x.n < 2 || x.a >= x.n) { fprintf(stderr, "refused: text %d: A must lie in 1 .. ids - 1\n", nt); exit(2); }
        if (nt == cap) { cap = cap ? 2 * cap : 64; t = (text_t *)realloc(t, sizeof *t * (size_t)cap); }
        t[nt++] = x;
        if (x.n > *max_len) *max_len = x.n;
    }
    free(line); fclose(f);
    *n_text = nt;
    return t;
}

/* ---- score ---- */
typedef struct { const text_t *t; int ti, V; FILE *out; double sum; long n, hits; int32_t *picks; long n_picks, cap; } score_t;

static void on_logits(void *user, int pos, const float *lg) {
    score_t *s = (score_t *)user;
    if (pos + 1 >= s->t->n) return;
    int y = s->t->ids[pos + 1], best = 0, V = s->V, c;
    /* NCH fixed chunks, each summed in order, then the chunks in order: the same binary64 sum for any
       thread count */
    float cm[NCH]; int cb[NCH]; double cs[NCH];
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (c = 0; c < NCH; c++) {
        int lo = (int)((long)V * c / NCH), hi = (int)((long)V * (c + 1) / NCH), b = lo;
        for (int i = lo + 1; i < hi; i++) if (lg[i] > lg[b]) b = i;     /* strict: the lower id keeps a tie */
        cb[c] = b; cm[c] = lg[b];
    }
    for (c = 1; c < NCH; c++) if (cm[c] > cm[best]) best = c;
    best = cb[best];
    const double mx = (double)lg[best];
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (c = 0; c < NCH; c++) {
        int lo = (int)((long)V * c / NCH), hi = (int)((long)V * (c + 1) / NCH);
        double a = 0.0;
        for (int i = lo; i < hi; i++) a += exp((double)lg[i] - mx);
        cs[c] = a;
    }
    double acc = 0.0;
    for (c = 0; c < NCH; c++) acc += cs[c];
    double nll = log(acc) + mx - (double)lg[y];
    s->sum += nll; s->n++; s->hits += best == y;
    if (s->n_picks == s->cap) { s->cap = s->cap ? 2 * s->cap : 1 << 16; s->picks = (int32_t *)realloc(s->picks, sizeof(int32_t) * (size_t)s->cap); }
    s->picks[s->n_picks++] = best;
    if (s->out) fprintf(s->out, "%d %d %.17g %d %d\n", s->ti, pos, nll, best == y, best);
}

/* ---- census ---- */
typedef struct { const df_model *m; int NE, L, U; uint8_t *buf; long bad; float *lg, *pr; df_act32 a; } census_t;

static void on_tap(void *user, int pos, int layer, const float *rec, int n) {
    census_t *c = (census_t *)user;
    const df_model *m = c->m; const df_tensor *w = m->L[layer].gate_inp;
    int E = m->n_embd, NE = c->NE;
    (void)n;
    if (df_int_covers(w->type, E)) { HOST_K->act32(rec, &c->a); HOST_K->int_matvec(w->type, w->data, E, NE, &c->a, c->lg); }
    else HOST_K->matvec(w->type, w->data, E, NE, rec, c->lg);
    HOST_K->softmax(c->lg, NE, c->pr);
    int32_t top[TOPN];
    HOST_K->topk(c->pr, NE, TOPN, top);
    for (int a = 0; a < c->U; a++) if ((int32_t)rec[E + a * (2 + m->n_ff_exp)] != top[a]) {
        if (c->bad < 8) fprintf(stderr, "census: position %d layer %d rank %d: card %d, host %d\n", pos, layer, a, (int)rec[E + a * (2 + m->n_ff_exp)], top[a]);
        c->bad++;
    }
    uint8_t *r = c->buf + ((size_t)pos * (size_t)c->L + (size_t)layer) * (TOPN * 5);
    for (int k = 0; k < TOPN; k++) { r[k] = (uint8_t)top[k]; memcpy(r + TOPN + 4 * k, &c->pr[top[k]], 4); }
}

int main(int argc, char **argv) {
    const char *ptx = NULL, *outp = NULL, *mode = argc > 1 ? argv[1] : "";
    int experts = 0, batch = 512, i = 2;
    for (; i < argc && argv[i][0] == '-' && argv[i][1] == '-'; i++) {
        if (!strcmp(argv[i], "--ptx") && i + 1 < argc) ptx = argv[++i];
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) experts = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) { if (df_card_tensor(atoi(argv[++i]))) { fprintf(stderr, "refused: --tensor takes 0 or 1\n"); return 2; } }
        else break;
    }
    int census = !strcmp(mode, "census");
    if ((!census && strcmp(mode, "score")) || !ptx || argc - i < 2 || (census && (!outp || experts))) {
        fprintf(stderr, "usage: route_probe score|census --ptx PTX [--experts K] [--batch N] [--tensor 0|1] [--out FILE] TEXTS MODEL.gguf [MORE.gguf ...]\n");
        return 2;
    }
    int n_text, max_len;
    text_t *tx = read_texts(argv[i], &n_text, &max_len);
    if (!tx || !n_text) { fprintf(stderr, "refused: no texts in %s\n", argv[i]); return 2; }
    char err[256], name[128]; uint8_t sha[32];
    df_model_direct(1);         /* as m3: each weight's host pages go back once the card holds it; the census */
    df_card_host_release(1);    /* router reads its gate_inp rows again from the file mapping */
    df_model *m = df_model_load((const char **)(argv + i + 1), argc - i - 1, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    int file_used = m->n_used;
    if (experts) {
        if (experts < 1 || experts > m->n_expert || experts > 32) { fprintf(stderr, "refused: --experts takes 1 to min(expert_count, 32)\n"); return 2; }
        m->n_used = experts;
    }
    if (census && (m->n_expert > 256 || m->n_expert < TOPN)) { fprintf(stderr, "refused: census takes 16 to 256 experts\n"); return 2; }
    if (df_card_slots(batch)) { fprintf(stderr, "refused: --batch takes 1 to 1024\n"); return 2; }
    double t0 = now();
    df_card *c = df_card_new(m, max_len, ptx, name, (int)sizeof name, sha);
    if (!c) { fprintf(stderr, "refused: the card\n"); return 3; }
    double t1 = now();
    printf("route_probe %s: card %s, %d texts, longest %d, experts %d a token (the file says %d), passes of %d; load %.1f s\n",
           mode, name, n_text, max_len, m->n_used, file_used, batch, t1 - t0);
    FILE *out = outp ? fopen(outp, census ? "wb" : "w") : NULL;
    if (outp && !out) { fprintf(stderr, "refused: cannot write %s\n", outp); return 3; }
    long fed = 0;
    if (census) {
        census_t cs = {m, m->n_expert, m->n_layer, m->n_used, NULL, 0, NULL, NULL, {0}};
        cs.buf = (uint8_t *)calloc((size_t)max_len * (size_t)cs.L, TOPN * 5);
        cs.lg = (float *)calloc((size_t)cs.NE, sizeof(float)); cs.pr = (float *)calloc((size_t)cs.NE, sizeof(float));
        cs.a.n = m->n_embd; cs.a.q = (int8_t *)calloc((size_t)m->n_embd, 1);
        cs.a.d = (float *)calloc((size_t)m->n_embd / 32 + 1, sizeof(float)); cs.a.sub = (int32_t *)calloc((size_t)m->n_embd / 32 + 1, sizeof(int32_t));
        uint8_t want[DF_MAX_LAYER] = {0};
        for (int l = 0; l < m->n_layer; l++) want[l] = 2;
        df_card_ffn_tap(c, want, on_tap, &cs);
        fprintf(out, "ROUTE1 %d %d %d %d\n", cs.L, cs.NE, TOPN, n_text);
        for (int t = 0; t < n_text; t++) {
            df_card_reset(c);
            if (df_card_prefill(c, tx[t].ids, tx[t].n, tx[t].n, NULL, NULL)) { fprintf(stderr, "refused: prefill of text %d\n", t); return 3; }
            fwrite(cs.buf, (size_t)cs.L * TOPN * 5, (size_t)tx[t].n, out);
            fed += tx[t].n;
        }
        printf("census: %ld positions x %d layers, host picks differ from the card's at %ld of %ld\n", fed, cs.L, cs.bad, fed * cs.L * cs.U);
        if (cs.bad) { fclose(out); return 1; }
    } else {
        score_t s = {NULL, 0, m->n_vocab, out, 0.0, 0, 0, NULL, 0, 0};
        for (int t = 0; t < n_text; t++) {
            s.t = tx + t; s.ti = t;
            df_card_reset(c);
            if (df_card_prefill(c, tx[t].ids, tx[t].n, tx[t].a - 1, on_logits, &s)) { fprintf(stderr, "refused: prefill of text %d\n", t); return 3; }
            fed += tx[t].n;
        }
        uint8_t d[32]; char hex[65];
        df_sha256(s.picks, sizeof(int32_t) * (size_t)s.n_picks, d);
        for (int k = 0; k < 32; k++) sprintf(hex + 2 * k, "%02x", d[k]);
        printf("score: %ld positions scored, mean nll %.9f, hit %.6f\n", s.n, s.sum / (double)(s.n ? s.n : 1), (double)s.hits / (double)(s.n ? s.n : 1));
        printf("pick digest %s\n", hex);
    }
    double t2 = now();
    printf("fed %ld positions in %.1f s (%.0f a second)\n", fed, t2 - t1, (double)fed / (t2 - t1));
    if (out && fclose(out)) { fprintf(stderr, "refused: writing %s\n", outp); return 3; }
    df_card_free(c); df_model_free(m);
    return 0;
}
