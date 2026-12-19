/* The vision tower on Apple's GPU, host side (VISION.md): src/df_vis.metal compiled from source with
 * fast-math off, weights copied into shared buffers once, then per picture the steps of df_vis_card.c as
 * dispatches in one serial compute encoder, the rows read back. The same API as the CUDA card tower
 * (df_vis.h), so vis and datum call either. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "df_vis.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VBX = 128, VIS_SCORES = 64 << 20 };     /* threads per group (4 simdgroups, trees32 takes 4 KiB of threadgroup memory each); bytes of scores at once */

struct vis_mm_args { int wtype, ldw, rows, ldx, nv, n, ldy, op; float scale; };
struct vis_ln_args { int n, nv; float eps; };
struct vis_rope_args { int n, nh, E; };
struct vis_sm_args { int n, nv; };

typedef struct { __unsafe_unretained id<MTLBuffer> b; size_t off; } vref;     /* a buffer and a byte offset in it */

struct df_vis_card {
    const df_vis *v;
    void *dev, *queue, *pso[8];                  /* id<MTLDevice>, id<MTLCommandQueue>, pipelines (retained by the bridge) */
    void *bufs[8 + 12 * DF_VIS_LAYERS + 1];      /* every buffer, released at free */
    int nbufs;
    vref pk0, pk1, pb, post_w, post_b, mm0, mm0_b, mm2, mm2_b;
    int mm0_t, mm2_t;
    struct { vref ln1w, ln1b, ln2w, ln2b, qkv_b, o_b, up_b, down_b, qkv, o, up, down; int qkv_t, o_t, up_t, down_t; } blk[DF_VIS_LAYERS];
    vref flags;                                  /* one word per tile of a product: 1 when k_vis_mmx redoes it */
    void *buf;                                   /* the picture's working memory, grown as needed */
    size_t cap;
};
enum { P_MM, P_LN, P_ROPE, P_SM, P_GELU, P_ADD, P_EMBED, P_MMX };
static const char *const pnames[8] = {"k_vis_mm", "k_vis_ln", "k_vis_rope", "k_vis_softmax", "k_vis_gelu", "k_vis_add", "k_vis_embed", "k_vis_mmx"};

#define DEV(c) ((__bridge id<MTLDevice>)(c)->dev)

static vref upload(df_vis_card *c, const void *h, size_t n) {
    id<MTLBuffer> b = [DEV(c) newBufferWithBytes:h length:n options:MTLResourceStorageModeShared];
    vref r = {b, 0};
    if (b) c->bufs[c->nbufs++] = (__bridge_retained void *)b;
    return r;
}
static int wtype(int t) { return t == DF_BF16 ? 30 : 0; }
static size_t wbytes(df_vis_w w, size_t n_in, size_t n_out) { return n_in * n_out * (w.type == DF_BF16 ? 2 : 4); }

df_vis_card *df_vis_card_new(const df_vis *v, const char *src_path, char *err, int cap) {
    const int E = v->n_embd, F = v->n_ff, P = 3 * v->patch * v->patch, E4 = 4 * E;
    for (int l = 0; l < v->n_layer; l++) {
        const df_vis_w *m[4] = {&v->blk[l].qkv, &v->blk[l].o, &v->blk[l].up, &v->blk[l].down};
        for (int k = 0; k < 4; k++)
            if (m[k]->type != DF_BF16 && m[k]->type != DF_F32) { snprintf(err, (size_t)cap, "vision tower on the GPU: BF16 or F32 matrices only"); return NULL; }
    }
    if ((v->mm0.type != DF_BF16 && v->mm0.type != DF_F32) || (v->mm2.type != DF_BF16 && v->mm2.type != DF_F32)) {
        snprintf(err, (size_t)cap, "vision tower on the GPU: BF16 or F32 matrices only"); return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { snprintf(err, (size_t)cap, "no Metal device"); return NULL; }
        FILE *f = fopen(src_path, "rb");
        if (!f) { snprintf(err, (size_t)cap, "%s: cannot read", src_path); return NULL; }
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        char *src = (char *)malloc((size_t)n + 1);
        if (!src || n <= 0 || fread(src, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(src); snprintf(err, (size_t)cap, "%s: cannot read", src_path); return NULL; }
        src[n] = 0;
        fclose(f);
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&e];
        free(src);
        if (!lib) { snprintf(err, (size_t)cap, "%s: %s", src_path, e ? [[e localizedDescription] UTF8String] : "compile failed"); return NULL; }
        df_vis_card *c = (df_vis_card *)calloc(1, sizeof *c);
        if (!c) { snprintf(err, (size_t)cap, "host memory"); return NULL; }
        c->v = v;
        c->dev = (__bridge_retained void *)dev;
        c->queue = (__bridge_retained void *)[dev newCommandQueue];
        for (int i = 0; i < 8; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:pnames[i]]];
            id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
            if (!p || p.maxTotalThreadsPerThreadgroup < VBX) {
                snprintf(err, (size_t)cap, "%s: %s", pnames[i], p ? "fewer than 128 threads a group" : "no pipeline");
                df_vis_card_free(c); return NULL;
            }
            c->pso[i] = (__bridge_retained void *)p;
        }
        c->pk0 = upload(c, v->pk0, (size_t)P * E * 4); c->pk1 = upload(c, v->pk1, (size_t)P * E * 4); c->pb = upload(c, v->pb, (size_t)E * 4);
        for (int l = 0; l < v->n_layer; l++) {
            const struct df_vis_blk *B = &v->blk[l];
            c->blk[l].ln1w = upload(c, B->ln1w, (size_t)E * 4); c->blk[l].ln1b = upload(c, B->ln1b, (size_t)E * 4);
            c->blk[l].ln2w = upload(c, B->ln2w, (size_t)E * 4); c->blk[l].ln2b = upload(c, B->ln2b, (size_t)E * 4);
            c->blk[l].qkv_b = upload(c, B->qkv_b, (size_t)3 * E * 4); c->blk[l].o_b = upload(c, B->o_b, (size_t)E * 4);
            c->blk[l].up_b = upload(c, B->up_b, (size_t)F * 4); c->blk[l].down_b = upload(c, B->down_b, (size_t)E * 4);
            c->blk[l].qkv = upload(c, B->qkv.p, wbytes(B->qkv, E, 3 * (size_t)E)); c->blk[l].qkv_t = wtype(B->qkv.type);
            c->blk[l].o = upload(c, B->o.p, wbytes(B->o, E, E)); c->blk[l].o_t = wtype(B->o.type);
            c->blk[l].up = upload(c, B->up.p, wbytes(B->up, E, F)); c->blk[l].up_t = wtype(B->up.type);
            c->blk[l].down = upload(c, B->down.p, wbytes(B->down, F, E)); c->blk[l].down_t = wtype(B->down.type);
        }
        c->post_w = upload(c, v->post_w, (size_t)E * 4); c->post_b = upload(c, v->post_b, (size_t)E * 4);
        c->mm0 = upload(c, v->mm0.p, wbytes(v->mm0, E4, E4)); c->mm0_t = wtype(v->mm0.type); c->mm0_b = upload(c, v->mm0_b, (size_t)E4 * 4);
        c->mm2 = upload(c, v->mm2.p, wbytes(v->mm2, E4, v->n_out)); c->mm2_t = wtype(v->mm2.type); c->mm2_b = upload(c, v->mm2_b, (size_t)v->n_out * 4);
        if (c->nbufs != 9 + 12 * v->n_layer) { snprintf(err, (size_t)cap, "GPU memory for the tower's weights"); df_vis_card_free(c); return NULL; }
        return c;
    }
}

void df_vis_card_free(df_vis_card *c) {
    if (!c) return;
    for (int i = 0; i < c->nbufs; i++) (void)(__bridge_transfer id)c->bufs[i];
    if (c->buf) (void)(__bridge_transfer id)c->buf;
    for (int i = 0; i < 8; i++) if (c->pso[i]) (void)(__bridge_transfer id)c->pso[i];
    if (c->queue) (void)(__bridge_transfer id)c->queue;
    if (c->dev) (void)(__bridge_transfer id)c->dev;
    free(c);
}

/* One dispatch: pipeline k, buffers at 0.., small arguments after them, threads rounded up to whole groups. */
static void go(df_vis_card *c, id<MTLComputeCommandEncoder> enc, int k, const vref *b, int nb, const void *arg, size_t an,
               const void *arg2, size_t an2, size_t threads) {
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso[k]];
    for (int i = 0; i < nb; i++) [enc setBuffer:b[i].b offset:b[i].off atIndex:(NSUInteger)i];
    if (arg) [enc setBytes:arg length:an atIndex:(NSUInteger)nb];
    if (arg2) [enc setBytes:arg2 length:an2 atIndex:(NSUInteger)nb + 1];
    [enc dispatchThreadgroups:MTLSizeMake((threads + VBX - 1) / VBX, 1, 1) threadsPerThreadgroup:MTLSizeMake(VBX, 1, 1)];
}
static vref at(vref r, size_t floats) { r.off += floats * 4; return r; }
static vref take(vref *r, size_t floats) { vref h = *r; r->off += floats * 4; return h; }

/* Y[t][r] = dot(row r of W, X[t]) (op 1: + b[r]; op 2: * scale) */
static void mm(df_vis_card *c, id<MTLComputeCommandEncoder> enc, vref W, int wt, int ldw, int rows, vref X, int ldx, int nv, int n,
               vref Y, int ldy, vref b, float scale, int op) {
    struct vis_mm_args a = {wt, ldw, rows, ldx, nv, n, ldy, op, scale};
    if (!b.b) b = Y;     /* unread unless op 1 */
    const vref bs[5] = {W, X, Y, b, c->flags};
    const size_t threads = (size_t)32 * ((rows + 7) / 8) * ((nv + 7) / 8);
    for (int k = 0; k < 2; k++) {     /* the hardware path, then the guarded one on the tiles it left */
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso[k ? P_MMX : P_MM]];
        for (int i = 0; i < 5; i++) [enc setBuffer:bs[i].b offset:bs[i].off atIndex:(NSUInteger)(i < 4 ? i : 5)];
        [enc setBytes:&a length:sizeof a atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((threads + VBX - 1) / VBX, 1, 1) threadsPerThreadgroup:MTLSizeMake(VBX, 1, 1)];
    }
}
static void ln(df_vis_card *c, id<MTLComputeCommandEncoder> enc, vref X, vref w, vref b, vref Y, int n, int nv) {
    struct vis_ln_args a = {n, nv, c->v->eps};
    const vref bs[4] = {X, w, b, Y};
    go(c, enc, P_LN, bs, 4, &a, sizeof a, NULL, 0, (size_t)32 * nv);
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
    const int tap = df_vis_tapping();
    if (tap && (size_t)n * n * 4 <= (size_t)VIS_SCORES) qc = n;     /* head 0's scores in one piece */
    /* working memory: x, t, a, vt, pos (n E), u (n max(F, 3E)), scores (qc n), pv (n P), cs, py, px, out (nt n_out) */
    const size_t big = (size_t)n * (F > 3 * E ? F : 3 * E), ne = (size_t)n * E;
    int wide = F > 3 * E ? F : 3 * E;
    if (n > wide) wide = n;
    if (E4 > wide) wide = E4;
    if (v->n_out > wide) wide = v->n_out;
    const size_t tiles = (size_t)(wide / 8 + 1) * (size_t)(n / 8 + 1);     /* the most tiles of any product */
    const size_t floats = 5 * ne + big + (size_t)qc * n + (size_t)n * P + (size_t)pmax * 36 + 2 * (size_t)n + (size_t)nt * v->n_out + tiles;
    @autoreleasepool {
        if (floats * 4 > c->cap) {
            if (c->buf) { (void)(__bridge_transfer id)c->buf; c->buf = NULL; c->cap = 0; }
            id<MTLBuffer> b = [DEV(c) newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared];
            if (!b) return 1;
            c->buf = (__bridge_retained void *)b; c->cap = floats * 4;
        }
        vref r = {(__bridge id<MTLBuffer>)c->buf, 0};
        float *base = (float *)[r.b contents];
#define TAKE(nf) take(&r, (size_t)(nf))
        vref x = TAKE(ne), t = TAKE(ne), a = TAKE(ne), vt = TAKE(ne), dpos = TAKE(ne), u = TAKE(big), S = TAKE((size_t)qc * n);
        vref dpv = TAKE((size_t)n * P), dcs = TAKE((size_t)pmax * 36), dpy = TAKE(n), dpx = TAKE(n), dout = TAKE((size_t)nt * v->n_out);
        c->flags = TAKE(tiles);
#undef TAKE
        /* host side: the same layout, positions and pixels as df_vis_encode, written in place */
        int *py = (int *)(void *)(base + dpy.off / 4), *px = (int *)(void *)(base + dpx.off / 4);
        float *grid = (float *)malloc(ne * sizeof *grid);
        if (!grid) return 1;
        df_vis_layout(pw, ph, py, px, base + dcs.off / 4);
        df_vis_positions(v, pw, ph, grid);
        for (int i = 0; i < n; i++) memcpy(base + dpos.off / 4 + (size_t)i * E, grid + (size_t)(py[i] * pw + px[i]) * E, (size_t)E * sizeof *grid);
        free(grid);
        df_vis_patches(v, rgb, W, py, px, n, base + dpv.off / 4);

        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        [enc setThreadgroupMemoryLength:(NSUInteger)(VBX / 32) * 1024 * 4 atIndex:0];
        /* DF_VIS_TAP: run each step to its end and print the digest of what it wrote */
#define TAP(l, name, ref, nf) do { if (tap) { \
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; \
            cb = [q commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial]; \
            [enc setThreadgroupMemoryLength:(NSUInteger)(VBX / 32) * 1024 * 4 atIndex:0]; \
            df_vis_tap("card", (l), (name), base + (ref).off / 4, (size_t)(nf)); } } while (0)
        const vref none = {nil, 0};
        mm(c, enc, c->pk0, 0, P, E, dpv, P, n, P, t, E, none, 1.0f, 0);
        mm(c, enc, c->pk1, 0, P, E, dpv, P, n, P, a, E, none, 1.0f, 0);
        TAP(-1, "pk0", t, ne); TAP(-1, "pk1", a, ne);
        { long nn = (long)ne; const vref bs[5] = {x, t, a, c->pb, dpos}; go(c, enc, P_EMBED, bs, 5, &nn, sizeof nn, &E, sizeof E, ne); }
        TAP(-1, "embed", x, ne);
        const float scale = 1.0f / sqrtf((float)D);
        for (int l = 0; l < v->n_layer; l++) {
            ln(c, enc, x, c->blk[l].ln1w, c->blk[l].ln1b, t, E, n);
            TAP(l, "ln1", t, ne);
            mm(c, enc, c->blk[l].qkv, c->blk[l].qkv_t, E, 3 * E, t, E, n, E, u, 3 * E, c->blk[l].qkv_b, 1.0f, 1);
            { struct vis_rope_args ra = {n, NH, E}; const vref bs[5] = {u, vt, dcs, dpy, dpx}; go(c, enc, P_ROPE, bs, 5, &ra, sizeof ra, NULL, 0, (size_t)n * NH); }
            TAP(l, "qkv", u, 3 * ne);
            for (int h = 0; h < NH; h++)
                for (int i0 = 0; i0 < n; i0 += qc) {
                    const int qn = n - i0 < qc ? n - i0 : qc;
                    mm(c, enc, at(u, (size_t)E + (size_t)h * D), 0, 3 * E, n, at(u, (size_t)i0 * 3 * E + (size_t)h * D), 3 * E, qn, D, S, n, none, scale, 2);
                    if (h == 0 && qn == n) TAP(l, "score", S, (size_t)n * n);
                    { struct vis_sm_args sa = {n, qn}; go(c, enc, P_SM, &S, 1, &sa, sizeof sa, NULL, 0, (size_t)32 * qn); }
                    if (h == 0 && qn == n) TAP(l, "prob", S, (size_t)n * n);
                    mm(c, enc, at(vt, (size_t)h * D * n), 0, n, D, S, n, qn, n, at(a, (size_t)i0 * E + (size_t)h * D), E, none, 1.0f, 0);
                }
            TAP(l, "attn", a, ne);
            mm(c, enc, c->blk[l].o, c->blk[l].o_t, E, E, a, E, n, E, t, E, c->blk[l].o_b, 1.0f, 1);
            { long nn = (long)ne; const vref bs[2] = {x, t}; go(c, enc, P_ADD, bs, 2, &nn, sizeof nn, NULL, 0, ne); }
            TAP(l, "res1", x, ne);
            ln(c, enc, x, c->blk[l].ln2w, c->blk[l].ln2b, t, E, n);
            TAP(l, "ln2", t, ne);
            mm(c, enc, c->blk[l].up, c->blk[l].up_t, E, F, t, E, n, E, u, F, c->blk[l].up_b, 1.0f, 1);
            TAP(l, "up", u, (size_t)n * F);
            { long nn = (long)n * F; go(c, enc, P_GELU, &u, 1, &nn, sizeof nn, NULL, 0, (size_t)nn); }
            TAP(l, "gelu", u, (size_t)n * F);
            mm(c, enc, c->blk[l].down, c->blk[l].down_t, F, E, u, F, n, F, t, E, c->blk[l].down_b, 1.0f, 1);
            { long nn = (long)ne; const vref bs[2] = {x, t}; go(c, enc, P_ADD, bs, 2, &nn, sizeof nn, NULL, 0, ne); }
            TAP(l, "res2", x, ne);
        }
        /* rows: 4 consecutive patches side by side */
        ln(c, enc, x, c->post_w, c->post_b, t, E, n);
        mm(c, enc, c->mm0, c->mm0_t, E4, E4, t, E4, nt, E4, u, E4, c->mm0_b, 1.0f, 1);
        { long nn = (long)nt * E4; go(c, enc, P_GELU, &u, 1, &nn, sizeof nn, NULL, 0, (size_t)nn); }
        mm(c, enc, c->mm2, c->mm2_t, E4, v->n_out, u, E4, nt, E4, dout, v->n_out, c->mm2_b, 1.0f, 1);
#undef TAP
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return 1;
        memcpy(out, base + dout.off / 4, (size_t)nt * v->n_out * sizeof *out);
    }
    return 0;
}
