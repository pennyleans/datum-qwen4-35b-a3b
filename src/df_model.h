/* Qwen4 (GGUF arch qwen4exp) forward pass under the arithmetic law. One sequence, one token per
 * step: there is no batch axis, so the bytes cannot depend on how a caller splits its input.
 * Graph: GRAPH.md. Law: LAW.md. */
#ifndef DF_MODEL_H
#define DF_MODEL_H
#include "df.h"
#include "df_gguf.h"

#define DF_MAX_LAYER 64
#define DF_MAX_PLE_HEADS 32

typedef struct {
    /* attention block mixer, FFN block mixer */
    const float *hc_norm[2];             /* [n_embd * hc] */
    const df_tensor *hc_down_inject[2];  /* [hc_dim] -> [hc_lr + hc], or NULL */
    const df_tensor *hc_down[2], *hc_inject[2];
    const df_tensor *hc_up[2];           /* [hc_lr] -> [hc_dim] */
    /* sparse attention (QSA) */
    const df_tensor *wq, *wk, *wv, *wo, *idx_q, *idx_k;
    const float *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
    /* linear attention (Gated DeltaNet) */
    const df_tensor *wqkv_z, *wqkv, *wqkv_gate, *ssm_ba, *ssm_beta, *ssm_alpha, *ssm_out;
    const float *ssm_conv, *ssm_dt, *ssm_a, *ssm_norm;
    /* PLE */
    const df_tensor *ple_key, *ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv;
    /* FFN */
    const df_tensor *gate_inp, *up_exps, *gate_exps, *gate_up_exps, *down_exps;
    const df_tensor *gate_shexp, *up_shexp, *down_shexp, *gate_inp_shexp;
    uint8_t rot_in, rot_mid;             /* edition 3, L-5b: the routed gate and up read H_64 x, down reads H_64 h */
} df_layer;

typedef struct {
    df_gguf *g;
    float **own; int n_own;     /* the vectors the load decoded: this model's to free */
    int n_embd, n_layer, n_vocab, hc, hc_lr;
    int n_head, n_head_kv, head_dim;
    int n_expert, n_used, n_ff_exp, n_ff_shexp;
    int idx_heads, idx_dim, idx_top_k, kpool;
    int ssm_conv_k, ssm_state, ssm_k_heads, ssm_v_heads;
    int n_rot;
    float theta_scale, eps, kq_scale, expert_scale;
    int ple_layer, ple_ngram, ple_per_gram, ple_heads, ple_head_dim, ple_kern;
    int64_t ple_eos;
    uint64_t ple_mult[8];
    uint32_t ple_off[DF_MAX_PLE_HEADS], ple_vocab[DF_MAX_PLE_HEADS];
    uint8_t recr[DF_MAX_LAYER];
    int gt;                              /* edition 3: the set holds DF_GT* tensors (datum.gt.law_edition 3) */
    uint8_t rot_engram;                  /* edition 3, L-5b: n-gram rows are stored rotated by H_64 */
    const df_tensor *tok_embd, *output, *ple_table;
    const float *head_norm;
    const df_tensor *head_down, *head_up;
    df_layer L[DF_MAX_LAYER];
} df_model;

typedef struct df_ctx df_ctx;

/* Load from one or more GGUF files (the main file, then the PLE table file). NULL on refusal,
 * with the reason in err. */
df_model *df_model_load(const char **paths, int n_paths, char *err, int cap);
void df_model_free(df_model *m);

/* A context holds the caches for n_ctx positions. threads <= 1 runs single-threaded; the result
 * does not depend on the thread count. */
df_ctx *df_ctx_new(const df_model *m, const df_kernels *k, int n_ctx, int threads);
void df_ctx_free(df_ctx *c);
int df_ctx_pos(const df_ctx *c);

/* Feed one token. logits (n_vocab) may be NULL to skip the output product. Returns nonzero on
 * refusal (L-8): bad token, full context, or a non-finite value. */
/* 1 when any of the n values is an infinity or a NaN (L-1: such a result is a refusal). */
int df_nonfinite(const float *x, size_t n);
int df_step(df_ctx *c, int32_t token, float *logits);

/* Feed T tokens layer by layer instead of token by token. The bytes are those of T calls of
 * df_step. fn, if not NULL, receives the logits of each fed position from index `from` on, in
 * ascending order. Nonzero on refusal. */
typedef void (*df_logits_fn)(void *user, int pos, const float *logits);
int df_prefill(df_ctx *c, const int32_t *tok, int T, int from, df_logits_fn fn, void *user);

/* Host-side parts the card path shares: the RoPE table of one position (cos and sin, n_rot / 2
 * each; nonzero = refused) and the n-gram rows of position p as binary32 [n_embd]. */
int df_rope_table(const df_model *m, int pos, float *rc, float *rs);
void df_ple_rows(const df_model *m, const int32_t *tok, int p, float *emb);

#ifndef DF_INFERENCE
/* Optional tap: called with named intermediate vectors (for comparison with a stock run). */
typedef void (*df_tap_fn)(void *user, const char *name, int layer, const float *x, int n);
void df_ctx_tap(df_ctx *c, df_tap_fn fn, void *user);
/* Not a law run: edition 1 of L-5, binary32 activations against decoded weights for every tensor.
 * Kept for comparisons and as the referee of a backend that still runs edition 1. */
void df_ctx_edition1(df_ctx *c, int on);
#endif
#endif
