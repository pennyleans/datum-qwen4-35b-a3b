/* The vision tower on the card, host side (VISION.md): weights uploaded once, then per picture the steps
 * of df_vis_encode as launches of ptx/df_vis.ptx (src/df_vis.cu), the rows copied back. The driver glue
 * is df_cuda.c's (the primary context, shared with the forward pass in one process). With DF_EMU the
 * kernels run on the host (df_fwd_emu.cpp), so the cloud checks them against the CPU without a card. */
#define DF_CARD 1
#define DF_GLUE_ONLY 1
#include "df_cuda.c"
#include "df_vis.h"
#include <math.h>

#ifdef DF_EMU
void *df_fwd_emu_lookup(const char *name);
void df_fwd_emu_launch(void *fn, unsigned threads, unsigned bx, void **params);
static void *vfn(void *mod, const char *n) { (void)mod; void *f = df_fwd_emu_lookup(n); if (!f) refuse(n, 0); return f; }
static void go(void *fn, size_t threads, unsigned bx, void **p) { df_fwd_emu_launch(fn, (unsigned)((threads + bx - 1) / bx * bx), bx, p); }
static void vwait(void) {}
static void dev_free(cu_ptr p) { free((void *)(uintptr_t)p); }
#else
static void *vfn(void *mod, const char *n) { return function_in(mod, n); }
static void go(void *fn, size_t threads, unsigned bx, void **p) { launch_q(fn, (unsigned)((threads + bx - 1) / bx), bx, p); }
static void vwait(void) { cu_wait(); }
static void dev_free(cu_ptr p) {
    int (CU_API *f)(cu_ptr) = (int (CU_API *)(cu_ptr))lib_sym(cu_lib, "cuMemFree_v2");
    if (f) (void)f(p);
}
#endif

enum { VBX = 128, VIS_SCORES = 64 << 20 };     /* threads per block (4 warps: trees32 takes 4 KiB of shared memory each); bytes of scores at once */

struct df_vis_card {
    const df_vis *v;
    void *f_mm, *f_ln, *f_rope, *f_softmax, *f_gelu, *f_add, *f_embed;
    cu_ptr pk0, pk1, pb, post_w, post_b, mm0, mm0_b, mm2, mm2_b;
    int mm0_t, mm2_t;
    struct { cu_ptr ln1w, ln1b, ln2w, ln2b, qkv_b, o_b, up_b, down_b, qkv, o, up, down; int qkv_t, o_t, up_t, down_t; } blk[DF_VIS_LAYERS];
    cu_ptr buf;          /* the picture's working memory, grown as needed */
    size_t cap;
};

static cu_ptr upload(const void *h, size_t n) { cu_ptr p = dev_alloc(n); htod(p, h, n); return p; }
static int wtype(int t) { return t == DF_BF16 ? 30 : 0; }
static size_t wbytes(df_vis_w w, size_t n_in, size_t n_out) { return n_in * n_out * (w.type == DF_BF16 ? 2 : 4); }

df_vis_card *df_vis_card_new(const df_vis *v, const char *ptx_path, char *err, int cap) {
    const int E = v->n_embd, F = v->n_ff, P = 3 * v->patch * v->patch, E4 = 4 * E;
    for (int l = 0; l < v->n_layer; l++) {
        const df_vis_w *m[4] = {&v->blk[l].qkv, &v->blk[l].o, &v->blk[l].up, &v->blk[l].down};
        for (int k = 0; k < 4; k++)
            if (m[k]->type != DF_BF16 && m[k]->type != DF_F32) { snprintf(err, (size_t)cap, "vision tower on the card: BF16 or F32 matrices only"); return NULL; }
    }
    if ((v->mm0.type != DF_BF16 && v->mm0.type != DF_F32) || (v->mm2.type != DF_BF16 && v->mm2.type != DF_F32)) {
        snprintf(err, (size_t)cap, "vision tower on the card: BF16 or F32 matrices only"); return NULL;
    }
    df_vis_card *c = (df_vis_card *)calloc(1, sizeof *c);
    if (!c) { snprintf(err, (size_t)cap, "host memory"); return NULL; }
    c->v = v;
    char name[128];
    void *mod = NULL;
#ifdef DF_EMU
    (void)ptx_path;
    open_driver(NULL, 0, name, (int)sizeof name);
#else
    FILE *f = fopen(ptx_path, "rb");
    if (!f) { snprintf(err, (size_t)cap, "%s: cannot read", ptx_path); free(c); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *ptx = (char *)malloc((size_t)n + 1);
    if (!ptx || fread(ptx, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(ptx); snprintf(err, (size_t)cap, "%s: cannot read", ptx_path); free(c); return NULL; }
    ptx[n] = 0;
    fclose(f);
    open_driver(NULL, 0, name, (int)sizeof name);
    mod = load_module(ptx);
    free(ptx);
#endif
    c->f_mm = vfn(mod, "k_vis_mm"); c->f_ln = vfn(mod, "k_vis_ln"); c->f_rope = vfn(mod, "k_vis_rope");
    c->f_softmax = vfn(mod, "k_vis_softmax"); c->f_gelu = vfn(mod, "k_vis_gelu"); c->f_add = vfn(mod, "k_vis_add");
    c->f_embed = vfn(mod, "k_vis_embed");
    c->pk0 = upload(v->pk0, (size_t)P * E * 4); c->pk1 = upload(v->pk1, (size_t)P * E * 4); c->pb = upload(v->pb, (size_t)E * 4);
    for (int l = 0; l < v->n_layer; l++) {
        const struct df_vis_blk *B = &v->blk[l];
        c->blk[l].ln1w = upload(B->ln1w, (size_t)E * 4); c->blk[l].ln1b = upload(B->ln1b, (size_t)E * 4);
        c->blk[l].ln2w = upload(B->ln2w, (size_t)E * 4); c->blk[l].ln2b = upload(B->ln2b, (size_t)E * 4);
        c->blk[l].qkv_b = upload(B->qkv_b, (size_t)3 * E * 4); c->blk[l].o_b = upload(B->o_b, (size_t)E * 4);
        c->blk[l].up_b = upload(B->up_b, (size_t)F * 4); c->blk[l].down_b = upload(B->down_b, (size_t)E * 4);
        c->blk[l].qkv = upload(B->qkv.p, wbytes(B->qkv, E, 3 * (size_t)E)); c->blk[l].qkv_t = wtype(B->qkv.type);
        c->blk[l].o = upload(B->o.p, wbytes(B->o, E, E)); c->blk[l].o_t = wtype(B->o.type);
        c->blk[l].up = upload(B->up.p, wbytes(B->up, E, F)); c->blk[l].up_t = wtype(B->up.type);
        c->blk[l].down = upload(B->down.p, wbytes(B->down, F, E)); c->blk[l].down_t = wtype(B->down.type);
    }
    c->post_w = upload(v->post_w, (size_t)E * 4); c->post_b = upload(v->post_b, (size_t)E * 4);
    c->mm0 = upload(v->mm0.p, wbytes(v->mm0, E4, E4)); c->mm0_t = wtype(v->mm0.type); c->mm0_b = upload(v->mm0_b, (size_t)E4 * 4);
    c->mm2 = upload(v->mm2.p, wbytes(v->mm2, E4, v->n_out)); c->mm2_t = wtype(v->mm2.type); c->mm2_b = upload(v->mm2_b, (size_t)v->n_out * 4);
    vwait();
    return c;
}

void df_vis_card_free(df_vis_card *c) {
    if (!c) return;
    cu_ptr all[] = {c->pk0, c->pk1, c->pb, c->post_w, c->post_b, c->mm0, c->mm0_b, c->mm2, c->mm2_b, c->buf};
    for (unsigned i = 0; i < sizeof all / sizeof *all; i++) if (all[i]) dev_free(all[i]);
    for (int l = 0; l < c->v->n_layer; l++) {
        cu_ptr b[] = {c->blk[l].ln1w, c->blk[l].ln1b, c->blk[l].ln2w, c->blk[l].ln2b, c->blk[l].qkv_b, c->blk[l].o_b,
                      c->blk[l].up_b, c->blk[l].down_b, c->blk[l].qkv, c->blk[l].o, c->blk[l].up, c->blk[l].down};
        for (unsigned i = 0; i < sizeof b / sizeof *b; i++) dev_free(b[i]);
    }
    free(c);
}

/* Y[t][r] = dot(row r of W, X[t]) (op 1: + b[r]; op 2: * scale) */
static void mm(df_vis_card *c, cu_ptr W, int wt, int ldw, int rows, cu_ptr X, int ldx, int nv, int n, cu_ptr Y, int ldy, cu_ptr b, float scale, int op) {
    void *p[] = {&W, &wt, &ldw, &rows, &X, &ldx, &nv, &n, &Y, &ldy, &b, &scale, &op};
    go(c->f_mm, (size_t)32 * ((rows + 7) / 8) * ((nv + 7) / 8), VBX, p);
}
static void ln(df_vis_card *c, cu_ptr X, cu_ptr w, cu_ptr b, cu_ptr Y, int n, int nv) {
    float eps = c->v->eps;
    void *p[] = {&X, &w, &b, &Y, &n, &nv, &eps};
    go(c->f_ln, (size_t)32 * nv, VBX, p);
}
static void ew(void *fn, cu_ptr a, cu_ptr b, long n) {
    void *p2[] = {&a, &b, &n}, *p1[] = {&a, &n};
    go(fn, (size_t)n, VBX, b ? p2 : p1);
}

int df_vis_card_encode(df_vis_card *c, const uint8_t *rgb, int W, int H, float *out) {
    const df_vis *v = c->v;
    const int E = v->n_embd, F = v->n_ff, NH = v->n_head, D = v->d_head, PS = v->patch, P = 3 * PS * PS;
    if (W <= 0 || H <= 0 || W % 32 || H % 32 || W > 65536 || H > 65536) return 1;
    const int pw = W / PS, ph = H / PS, n = pw * ph, pmax = pw > ph ? pw : ph, nt = n / 4, E4 = 4 * E;
    int qc = (int)(VIS_SCORES / ((size_t)n * 4));     /* queries whose scores are held at once (DF_VIS_QC: fewer, for a check) */
    const char *e = getenv("DF_VIS_QC");
    if (e && atoi(e) > 0 && atoi(e) < qc) qc = atoi(e);
    if (qc < 1) qc = 1;
    if (qc > n) qc = n;
    /* host side: the same layout, positions and pixels as df_vis_encode */
    int *py = (int *)malloc((size_t)n * sizeof *py), *px = (int *)malloc((size_t)n * sizeof *px);
    float *cs = (float *)malloc((size_t)pmax * 36 * sizeof *cs), *grid = (float *)malloc((size_t)n * E * sizeof *grid);
    float *pos = (float *)malloc((size_t)n * E * sizeof *pos), *pv = (float *)malloc((size_t)n * P * sizeof *pv);
    int bad = !py || !px || !cs || !grid || !pos || !pv;
    if (!bad) {
        df_vis_layout(pw, ph, py, px, cs);
        df_vis_positions(v, pw, ph, grid);
        for (int i = 0; i < n; i++) memcpy(pos + (size_t)i * E, grid + (size_t)(py[i] * pw + px[i]) * E, (size_t)E * sizeof *pos);
        df_vis_patches(v, rgb, W, py, px, n, pv);
    }
    if (bad) { free(py); free(px); free(cs); free(grid); free(pos); free(pv); return 1; }
#ifndef DF_EMU
    cu_bind();
#endif
    /* working memory: x, t, a (n E), u (n max(F, 3E)), vt (n E), scores (qc n), pv (n P), pos (n E), cs, py, px, out (nt n_out) */
    const size_t big = (size_t)n * (F > 3 * E ? F : 3 * E), ne = (size_t)n * E;
    const size_t floats = 5 * ne + big + (size_t)qc * n + (size_t)n * P + (size_t)pmax * 36 + 2 * (size_t)n + (size_t)nt * v->n_out;
    if (floats * 4 > c->cap) { if (c->buf) dev_free(c->buf); c->buf = dev_alloc(floats * 4); c->cap = floats * 4; }
    cu_ptr at = c->buf;
#define TAKE(nf) (at += (cu_ptr)(nf) * 4, at - (cu_ptr)(nf) * 4)
    cu_ptr x = TAKE(ne), t = TAKE(ne), a = TAKE(ne), vt = TAKE(ne), dpos = TAKE(ne), u = TAKE(big), S = TAKE((size_t)qc * n);
    cu_ptr dpv = TAKE((size_t)n * P), dcs = TAKE((size_t)pmax * 36), dpy = TAKE(n), dpx = TAKE(n), dout = TAKE((size_t)nt * v->n_out);
#undef TAKE
    htod(dpv, pv, (size_t)n * P * 4); htod(dpos, pos, ne * 4); htod(dcs, cs, (size_t)pmax * 36 * 4);
    htod(dpy, py, (size_t)n * 4); htod(dpx, px, (size_t)n * 4);
    free(py); free(px); free(cs); free(grid); free(pos); free(pv);

    const cu_ptr none = 0;
    mm(c, c->pk0, 0, P, E, dpv, P, n, P, t, E, none, 1.0f, 0);
    mm(c, c->pk1, 0, P, E, dpv, P, n, P, a, E, none, 1.0f, 0);
    { long nn = (long)ne; void *p[] = {&x, &t, &a, &c->pb, &dpos, &nn, (void *)&E}; go(c->f_embed, ne, VBX, p); }
    const float scale = 1.0f / sqrtf((float)D);
    for (int l = 0; l < v->n_layer; l++) {
        ln(c, x, c->blk[l].ln1w, c->blk[l].ln1b, t, E, n);
        mm(c, c->blk[l].qkv, c->blk[l].qkv_t, E, 3 * E, t, E, n, E, u, 3 * E, c->blk[l].qkv_b, 1.0f, 1);
        { int nh = NH, e = E, nn = n; void *p[] = {&u, &vt, &dcs, &dpy, &dpx, &nn, &nh, &e}; go(c->f_rope, (size_t)n * NH, VBX, p); }
        for (int h = 0; h < NH; h++)
            for (int i0 = 0; i0 < n; i0 += qc) {
                const int qn = n - i0 < qc ? n - i0 : qc;
                mm(c, u + (cu_ptr)(E + h * D) * 4, 0, 3 * E, n, u + ((cu_ptr)i0 * 3 * E + (cu_ptr)h * D) * 4, 3 * E, qn, D, S, n, none, scale, 2);
                { int nn = n, q = qn; void *p[] = {&S, &nn, &q}; go(c->f_softmax, (size_t)32 * qn, VBX, p); }
                mm(c, vt + (cu_ptr)h * D * n * 4, 0, n, D, S, n, qn, n, a + ((cu_ptr)i0 * E + (cu_ptr)h * D) * 4, E, none, 1.0f, 0);
            }
        mm(c, c->blk[l].o, c->blk[l].o_t, E, E, a, E, n, E, t, E, c->blk[l].o_b, 1.0f, 1);
        ew(c->f_add, x, t, (long)ne);
        ln(c, x, c->blk[l].ln2w, c->blk[l].ln2b, t, E, n);
        mm(c, c->blk[l].up, c->blk[l].up_t, E, F, t, E, n, E, u, F, c->blk[l].up_b, 1.0f, 1);
        ew(c->f_gelu, u, 0, (long)n * F);
        mm(c, c->blk[l].down, c->blk[l].down_t, F, E, u, F, n, F, t, E, c->blk[l].down_b, 1.0f, 1);
        ew(c->f_add, x, t, (long)ne);
    }
    /* rows: 4 consecutive patches side by side */
    ln(c, x, c->post_w, c->post_b, t, E, n);
    mm(c, c->mm0, c->mm0_t, E4, E4, t, E4, nt, E4, u, E4, c->mm0_b, 1.0f, 1);
    ew(c->f_gelu, u, 0, (long)nt * E4);
    mm(c, c->mm2, c->mm2_t, E4, v->n_out, u, E4, nt, E4, dout, v->n_out, c->mm2_b, 1.0f, 1);
    vwait();
    dtoh(out, dout, (size_t)nt * v->n_out * 4);
    return 0;
}
