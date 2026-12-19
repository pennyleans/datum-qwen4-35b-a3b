/* The vision tower of Qwen4-35B-A3B (the stock mmproj file, projector qwen3vl_merger): a picture in, rows of
 * the trunk's width out. VISION.md is the map; this is its CPU form under the law. */
#ifndef DF_VIS_H
#define DF_VIS_H
#include <stdint.h>
#include "df.h"
#include "df_gguf.h"

#define DF_VIS_LAYERS 32

typedef struct { int type; const void *p; } df_vis_w;      /* a matrix: GGUF type, rows of n_in */

typedef struct {
    df_gguf *g;
    int n_embd, n_head, d_head, n_ff, n_layer, patch, merge, n_out, grid;
    float eps, mean[3], std[3];
    const float *pk0, *pk1, *pb;          /* the two patch kernels [3 * patch * patch] per channel, and the bias */
    const float *pos;                     /* learned positions [grid * grid][n_embd], row y * grid + x */
    struct df_vis_blk {
        const float *ln1w, *ln1b, *ln2w, *ln2b, *qkv_b, *o_b, *up_b, *down_b;
        df_vis_w qkv, o, up, down;
    } blk[DF_VIS_LAYERS];
    const float *post_w, *post_b, *mm0_b, *mm2_b;
    df_vis_w mm0, mm2;
} df_vis;

/* Opens the tower file; nonzero with a message in err when the file is not this tower. */
int df_vis_open(df_vis *v, const char *path, char *err, int cap);
void df_vis_close(df_vis *v);

/* The size a w x h picture is resized to (smart_resize): multiples of 32 each way, between min_tok and
 * max_tok rows out (a row is 32 x 32 pixels). */
void df_vis_size(int w, int h, int min_tok, int max_tok, int *W, int *H);
/* Bicubic (a = -0.5) in 22-bit fixed point, separable, horizontal pass first; RGB bytes in and out. */
void df_vis_resize(const uint8_t *src, int w, int h, uint8_t *dst, int W, int H);
/* rgb: W x H x 3 bytes, W and H multiples of 32. out: (W / 32) * (H / 32) rows of n_out, row by row.
 * 0 on success; 1 on a refused size or an allocation failure. The bytes do not depend on threads. */
int df_vis_encode(const df_vis *v, const df_kernels *K, int threads, const uint8_t *rgb, int W, int H, float *out);

/* The steps df_vis_encode and the card share: patch order and rotation table (cs: max(pw, ph) x 36),
 * learned positions resized to pw x ph ([ph][pw][n_embd]), normalized patch pixels ([n][3 patch^2]). */
void df_vis_layout(int pw, int ph, int *py, int *px, float *cs);
void df_vis_positions(const df_vis *v, int pw, int ph, float *out);
void df_vis_patches(const df_vis *v, const uint8_t *rgb, int W, const int *py, const int *px, int n, float *pv);
/* With DF_VIS_TAP set, each step of the tower prints "tap WHO LAYER STEP DIGEST" to stderr (WHO cpu or
 * card): the first line that differs names the first step whose bytes differ. */
int df_vis_tapping(void);
void df_vis_tap(const char *who, int layer, const char *step, const float *p, size_t n);

/* The tower on the card (df_vis_card.c with ptx/df_vis.ptx, with DF_EMU on the host; on Apple's GPU
 * df_vis_metal.m with src/df_vis.metal): the same rows as df_vis_encode. new: uploads the weights (BF16 or
 * F32 matrices), NULL with a message in err when it cannot. */
typedef struct df_vis_card df_vis_card;
df_vis_card *df_vis_card_new(const df_vis *v, const char *module_path, char *err, int cap);
int df_vis_card_encode(df_vis_card *c, const uint8_t *rgb, int W, int H, float *out);
void df_vis_card_free(df_vis_card *c);

/* L-6 drafts used by the tower (VISION.md): GELU in the tanh form as x * sigmoid(u) (VISION.md), LayerNorm. */
float df_gelu1(float x);
void df_layernorm(const df_kernels *K, const float *x, const float *w, const float *b, int n, float eps, float *y);
#endif
