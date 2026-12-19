/* runpic: df_run with pictures on the synthetic model (check.sh step 2c'). A prompt of text and a picture is
 * fed, then continued, then sent with another picture in the same place, then set aside and brought back from
 * the stash; each time the last logits must equal a fresh context's, and the cells fed and the pictures the
 * tower is asked for must be the ones the context lacks.
 * usage: runpic [--target T] MODEL.gguf [MORE.gguf]   (T: df_run_open's target; 1 thread unless given) */
#include "df_run.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *rows_a, *rows_b;
static int asked;
static const float *rows(void *user, int i) { asked++; return ((const float **)user)[i]; }

static float *make(int n, int E, int salt) {
    float *r = (float *)malloc((size_t)n * (size_t)E * sizeof(float));
    for (long k = 0; k < n; k++)
        for (int d = 0; d < E; d++) r[k * E + d] = (float)(((k + salt) * 131 + (long)d * 71) % 257 - 128) / 256.0f;
    return r;
}

typedef struct { int32_t ids[512]; int n; df_run_pic pic[2]; const float *src[2]; int np; } prompt;
static void text(prompt *p, int32_t t, int k) { for (int i = 0; i < k; i++) p->ids[p->n++] = (int32_t)((t + 37 * i) % 500 + 1); }
static void picture(prompt *p, int32_t img, int nx, int ny, const float *src, int key) {
    df_run_pic *q = &p->pic[p->np];
    memset(q, 0, sizeof *q);
    q->at = p->n; q->nx = nx; q->ny = ny; q->key[0] = (uint8_t)key;
    p->src[p->np++] = src;
    for (int i = 0; i < nx * ny; i++) p->ids[p->n++] = img;
}

static int fails;
/* feed p on r, then on a fresh context; the logits, the cells fed and the tower's pictures */
static void check(df_run *r, df_run *fresh, const prompt *p, const char *what, int want_fed, int want_asked, int want_restored) {
    int fed = 0, marks[2] = {p->np ? p->pic[0].at : 1, p->n};     /* turn starts: before the first picture, the end */
    asked = 0;
    if (df_run_feed_pics(r, p->ids, p->n, p->pic, p->np, rows, (void *)p->src, marks, 2, &fed)) { printf("FAIL %s: refused\n", what); fails++; return; }
    int got_asked = asked, n_st, restored; size_t b;
    df_run_stash_stats(r, &n_st, &b, &restored);
    const df_model *m = df_run_model(r);
    float *lg = (float *)malloc((size_t)m->n_vocab * sizeof(float));
    memcpy(lg, df_run_logits(r), (size_t)m->n_vocab * sizeof(float));
    df_run_reset(fresh);
    int ok = !df_run_feed_pics(fresh, p->ids, p->n, p->pic, p->np, rows, (void *)p->src, NULL, 0, NULL) &&
             !memcmp(lg, df_run_logits(fresh), (size_t)m->n_vocab * sizeof(float));
    ok = ok && fed == want_fed && got_asked == want_asked && restored == want_restored;
    printf("%s %s: %d cells, %d fed, %d picture(s) from the tower%s\n", ok ? "PASS" : "FAIL", what, p->n, fed, got_asked, restored ? ", from the stash" : "");
    if (!ok) { printf("  wanted %d fed, %d from the tower, restored %d\n", want_fed, want_asked, want_restored); fails++; }
    free(lg);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);     /* a crash keeps the lines before it in the log */
    const char *target = "1";
    if (argc > 2 && !strcmp(argv[1], "--target")) { target = argv[2]; argv += 2; argc -= 2; }
    if (argc < 2) { fprintf(stderr, "usage: runpic [--target T] MODEL.gguf [MORE.gguf]\n"); return 2; }
    char err[256];
    df_run *r = df_run_open(target, (const char **)argv + 1, argc - 1, 512, 4, err, sizeof err);
    df_run *fresh = r ? df_run_open(target, (const char **)argv + 1, argc - 1, 512, 1, err, sizeof err) : NULL;
    if (!r || !fresh) { fprintf(stderr, "refused: %s\n", err); return 1; }
    const df_model *m = df_run_model(r);
    int E = m->n_embd; int32_t img = (int32_t)m->ple_img;
    rows_a = make(15, E, 0); rows_b = make(15, E, 999);
    df_run_stash(r, 64u << 20);
    prompt p1 = {.n = 0}; text(&p1, 1, 3); picture(&p1, img, 5, 3, rows_a, 1); text(&p1, 42, 3);
    check(r, fresh, &p1, "text, a 5 x 3 picture, text", 21, 1, 0);
    prompt p2 = p1; text(&p2, 5, 2);
    check(r, fresh, &p2, "the same, continued", 2, 0, 0);
    prompt p3 = {.n = 0}; text(&p3, 1, 3); picture(&p3, img, 5, 3, rows_b, 2); text(&p3, 42, 3);
    check(r, fresh, &p3, "another picture in its place", 18, 1, 0);
    prompt p4 = {.n = 0}; text(&p4, 1, 3); picture(&p4, img, 3, 5, rows_a, 3); text(&p4, 42, 3);
    check(r, fresh, &p4, "the first rows as 3 x 5 (another key)", 18, 1, 0);
    /* a long conversation set aside by an unrelated prompt, then continued */
    prompt la = {.n = 0}; text(&la, 9, 150); picture(&la, img, 5, 3, rows_a, 1); text(&la, 11, 20);
    check(r, fresh, &la, "a long one with a picture", la.n, 1, 0);
    prompt ub = {.n = 0}; text(&ub, 400, 10);
    check(r, fresh, &ub, "an unrelated prompt", 10, 0, 0);
    prompt lc = la; text(&lc, 77, 4);
    check(r, fresh, &lc, "the long one again, continued", 5, 0, 1);     /* from its checkpoint one id short */
    prompt lx = {.n = 0}; text(&lx, 9, 150); picture(&lx, img, 5, 3, rows_b, 2); text(&lx, 11, 20); text(&lx, 77, 4);
    check(r, fresh, &lx, "the long one with another picture", lx.n, 1, 0);     /* not from the stash: its picture differs */
    df_run_close(r); df_run_close(fresh);
    free(rows_a); free(rows_b);
    printf("%s\n", fails ? "runpic: FAIL" : "runpic: all PASS");
    return fails != 0;
}
