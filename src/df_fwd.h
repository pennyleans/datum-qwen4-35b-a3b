/* Layouts shared by the card forward pass: the host (df_card.c) fills these and uploads them once;
   the device kernels (df_fwd.cu) read them. Pointers are device addresses held as 64-bit integers.
   Only 64-bit integers, int and float, 8-byte fields first, so both compilers agree on the layout. */
#ifndef DF_FWD_H
#define DF_FWD_H

#include "df_pack.h"

typedef unsigned long long dptr;

/* One product y = post(W x) inside a k_mv launch: warp per output row, rows row0 .. row0 + n_out. */
typedef struct {
    dptr w, x, y, aux, aux2;
    dptr pick;               /* int[]: when set, the rows start at row pick[pick_i] * pick_rows of w */
    dptr ws;                 /* Q8_0: the block scales of w as binary32, one per 32 weights */
    dptr w2, ws2;            /* DF_POST_SWIGLU: the second matrix (same storage type and shape) and its scales */
    dptr pl;                 /* an IQ4_XS tensor stored place by place (df_fwd.cu iq4_hd): the row's count of 256 blocks; 0: block by block */
    dptr xq;                 /* a coded type: the L-5 codes of x (n_in bytes, n_in / 32 scales, n_in / 32 sums) */
    int type, n_in, n_out, row0;
    int rb;                  /* bytes per row */
    int post;                /* DF_POST_* */
    int pick_i, pick_rows;
    int y_step;              /* y advances by y_step floats per position (caches) */
    float c;
    int q0;                  /* k_act32: the first warp of this job's input codes in the stage's launch, or -1 */
    int pad;
} df_job;

enum {
    DF_POST_NONE = 0,        /* y = v */
    DF_POST_SCALE,           /* y = v * c */
    DF_POST_SCALE_SILU,      /* y = silu(v * c) */
    DF_POST_GATE,            /* y = aux[r] * sigmoid(v) */
    DF_POST_SIGMOID,         /* y = sigmoid(v) */
    DF_POST_DECAY,           /* y = exp(softplus(v + aux[r]) * aux2[r]) */
    DF_POST_SWIGLU           /* y = silu(v) * (row r of w2 . x) */
};

/* Integers of the current step, uploaded with the step input and read by the kernels, so the
   launches of a step are the same from one position to the next and can be recorded as a graph. */
enum { DF_ST_POS = 0, DF_ST_KEEP, DF_ST_IDENT, DF_ST_ZERO, DF_ST_NEXP, DF_ST_NV, DF_ST_N = 8 };   /* NV: visible pools */
#define DF_STEP(g) ((const int *)((const float *)(g)->in + (g)->E + 128))

#define DF_RMS_W 8           /* warps per stream in k_rms when it writes no codes */
#define DF_QR 16             /* most query heads per KV head in the sparse attention kernels */
#define DF_FR 4              /* rows and */
#define DF_FP 8              /* positions a warp of k_mvf_b takes: DF_FR * DF_FP = 32 */
#define DF_GR 8              /* state rows a warp of k_gdn_ab_b carries through a prefill pass */
#define DF_GQ 4              /* elements of a state row a lane holds there: ssm state size <= 32 DF_GQ */
#define DF_GW 8              /* passes of at most this many positions take k_gdn_ab_w, a warp a state row */
#define DF_DW 8              /* passes of at most this many positions code a few-row launch's outputs in it (counters a slot) */
#define DF_VR 4              /* query heads a warp of the value kernel serves in a prefill pass */
#define DF_AM_W 256          /* warps a slot of k_am_part: the greedy pick on the card (L-7) */
#define DF_SMW 8             /* warps of k_softmax a vector takes (a block of 32 DF_SMW threads) */
#define DF_VH 2              /* query heads a block of k_qsa_valc serves (a step's value sums) */

/* Buffers and constants of one context. */
typedef struct {
    dptr res;                /* [hc][E] residual streams; the step input block starts here */
    dptr in;                 /* n-gram rows [E], then cos[32] sin[32] at the position, then cos sin at the pool's first
                                position, then the step integers (DF_ST_*) */
    dptr xn, lo, inj, cur;
    dptr a, b, c;            /* scratch vectors */
    dptr g;                  /* FFN: silu(gate) * up of the picked experts and the shared one [n_used * F + Fs] */
    dptr pick, pw, sg;       /* picked experts (int), their probabilities, shared gate */
    dptr qf, kv, qh, qi, att;
    dptr cells, lg, aw;      /* kept cells (int), attention logits and weights [n_head][max_sel] */
    dptr sd, score;          /* indexer dots [idx_heads][n_pool], scores [n_pool] */
    dptr beta, eg;           /* linear layer: per value head */
    dptr gated, nrm;         /* n-gram layer */
    dptr logits, flag;
    dptr injw;               /* [hc] 2 sigmoid(inject): the weights a block output joins the streams with */
    dptr sel;                /* [n_pool] int: 1 for a pool the selection keeps */
    dptr qa;                 /* the slot's arena of L-5 codes (df_card.c codes_of) */
    dptr dn;                 /* [n_used][E] a pass's down products of the picked experts (k_ffd_m writes, k_ffn_mix_m reads) */
    int E, hc, lr, n_head, n_head_kv, head_dim, n_expert, n_used, F, Fs;
    int idx_heads, idx_dim, kpool, max_sel, n_pool;
    int S, nk, nvh, dc, ple_kern, ple_ngram, pad;
    float eps, kq_scale, expert_scale, inv_hc, isn, epsn, idx_w, ik, isq, pad2;
} df_dev;

/* Vectors and caches of one layer. */
typedef struct {
    dptr hc_norm[2];
    dptr q_norm, k_norm, idx_q_norm, idx_k_norm, kc, vc, ir, ip;
    dptr ssm_conv, ssm_norm, cs, st;
    dptr ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv, ph;
    dptr ks, vs;                /* --kv: the exponents of the K and V codes, a byte a run of 32 (0 otherwise) */
    dptr is;                    /* --kv: the exponents of the indexer raw key codes (ir), a byte a run of 32 */
} df_dlayer;

#endif
