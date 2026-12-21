/* Qwen4 (GGUF arch qwen4exp) forward pass under the arithmetic law. One sequence, one token per
 * step: there is no batch axis, so the bytes cannot depend on how a caller splits its input.
 * Graph: GRAPH.md. Law: LAW.md. */
#ifndef DF_MODEL_H
#define DF_MODEL_H
#include "df.h"
#include "df_gguf.h"

#define DF_MAX_LAYER 64
#define DF_MAX_PLE_HEADS 32
#define DF_MAX_MOD 8                     /* mods mounted in one set (LAW.md L-9) */

/* One splice mod's experts in one layer (L-9): k new experts after the base bank and those of the
   mods mounted before it. gate and up are [n_embd, n_ff_exp, k], down [n_ff_exp, n_embd, k]. */
typedef struct {
    const df_tensor *gate, *up, *down;
    const float *router, *margin;        /* [k][n_embd] router rows, [k] margins (>= 0, +inf allowed) */
    int k;
} df_splice;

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
    df_splice sp[DF_MAX_MOD]; int n_sp, k_sp;   /* L-9: splice mods in mount order; k_sp experts in all */
    const uint8_t *(*scales)[3];         /* L-9: per base expert, a patch mod's scale records for gate, up and down, or NULL */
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
    int64_t ple_eos, ple_img;            /* ple_img: the token a picture cell's n-gram rows read (ple.image_token_id, else ple_eos) */
    int rope_sec[3];                     /* RoPE pairs of the t, y and x sections (IMROPE: pair i takes section i % 3) */
    uint64_t ple_mult[8];
    uint32_t ple_off[DF_MAX_PLE_HEADS], ple_vocab[DF_MAX_PLE_HEADS];
    uint8_t recr[DF_MAX_LAYER];
    int gt;                              /* edition 3: the set holds DF_GT* tensors (datum.gt.law_edition 3) */
    int gt_card_check;                   /* df_model_direct(2): the card's upload checks the routed banks (df_model_gt_check) */
    uint8_t rot_engram;                  /* edition 3, L-5b: n-gram rows are stored rotated by H_64 */
    const df_tensor *tok_embd, *output, *ple_table;
    const float *head_norm;
    const df_tensor *head_down, *head_up;
    /* MTP block (GRAPH.md "MTP block"), layer L[n_layer] when mtp is 1: eh_proj [2 n_embd -> n_embd],
       the norms of the token row and of the trunk residual, and its own head mixer */
    int mtp;
    const df_tensor *mtp_eh, *mtp_head_down, *mtp_head_up;
    const float *mtp_enorm, *mtp_hnorm, *mtp_head_norm;
    df_layer L[DF_MAX_LAYER];
    /* L-9: mounted mods, in the order of the paths */
    df_gguf *mod[DF_MAX_MOD]; int n_mod, n_splice, k_sp_max;
    int n_scaled;                        /* L-9: base experts whose block scales a patch mod gives */
    df_tensor *mod_copy[4 * DF_MAX_LAYER]; int n_mod_copy;   /* L-9: the banks and routers patch mods write, copied at load */
} df_model;

typedef struct df_ctx df_ctx;

/* Load from one or more GGUF files (the main file, then the PLE table file). NULL on refusal,
 * with the reason in err. A file whose header holds datum.mod.version is a mod (L-9): it is
 * mounted on the rest of the set, in path order, and must name the first other file's SHA-256. */
df_model *df_model_load(const char **paths, int n_paths, char *err, int cap);
#define DF_LOAD_ANY_BASE 1   /* L-9: mount mods whose datum.mod.base_sha256 names another file (not a law run) */
df_model *df_model_load_flags(const char **paths, int n_paths, int flags, char *err, int cap);
/* L-9 scales (df_mod.c): records (d and ls, 10 B a block) put over n_blocks blocks of rows; a copy of bank t
   with every mounted record for it, or NULL when it has none (the caller frees it) */
void df_mod_scales_put(int type, const uint8_t *rec, uint8_t *rows, size_t n_blocks);
uint8_t *df_mod_scaled_copy(const df_model *m, const df_tensor *t);
/* 1: the load's checks of the edition 3 expert banks read the files past the page cache (df_gguf_read),
 * so a load leaves none of their pages behind in host memory; for a run whose weights then go to a card
 * (CUDA) with no CPU pass over them. The n-gram table's check still reads the mapping: the table stays
 * in host memory, read a row per position. Same checks, same refusals. Before df_model_load.
 * 2: the load leaves the expert banks' check to the card, which checks each span of the file it reads
 * for the upload (df_model_gt_check) and refuses before any answer: the banks are read once, not twice.
 * Only for a run that builds a CUDA card (df_card_new) right after the load. */
void df_model_direct(int on);
/* Blocks [b0, b0 + k) of the edition 3 tensor t, whose bytes start at d (block b0 at d): 0 when every
 * block is canonical (L-8b), else 1 with the first that is not named in msg, worded as the load words it.
 * All cores; the lowest failing block wins. */
int df_model_gt_check(const df_tensor *t, const uint8_t *d, size_t b0, size_t k, char *msg, int cap);
void df_model_free(df_model *m);
/* Once a card holds copies of the weights (CUDA): the host pages of the model's files go back to the
 * system, all but the tables read per token (tok_embd, the n-gram table); a page read later comes
 * back from its file. Bytes advised. Not for a card that reads the mapping itself (Metal). */
size_t df_model_release_host(const df_model *m);
/* The same for the whole pages inside [p, p + bytes) only: the bytes of a tensor the card now holds. */
size_t df_model_release_span(const df_model *m, const uint8_t *p, size_t bytes);

/* A context holds the caches for n_ctx positions. threads <= 1 runs single-threaded; the result
 * does not depend on the thread count. */
df_ctx *df_ctx_new(const df_model *m, const df_kernels *k, int n_ctx, int threads);
void df_ctx_free(df_ctx *c);
int df_ctx_pos(const df_ctx *c);    /* cells fed */
int df_ctx_rpos(const df_ctx *c);   /* the RoPE position the next text token takes: the cells fed, until a picture */
int df_ctx_size(const df_ctx *c);    /* n_ctx */

/* Checkpoints: going back to an earlier position of the same token path (a chat's earlier turn) without
 * feeding it again. A checkpoint holds the recurrent state and the residual streams of the last fed
 * position; the sparse layers' caches are kept by position, so going back needs nothing else. The bytes
 * after going back are those of the same tokens fed from position 0. keep allocates n slots (once);
 * save writes the state at df_ctx_pos into a slot; back restores it, position included, and clears a
 * refusal. Nonzero on a bad slot, an empty slot or no memory. */
int df_ctx_keep(df_ctx *c, int n);
int df_ctx_save(df_ctx *c, int slot);
int df_ctx_back(df_ctx *c, int slot);
/* The stash: a checkpoint and the caches of the positions before it, in host memory (df_ctx_stash_bytes for
 * a checkpoint at pos). out writes checkpoint slot's; in makes the context hold them again, the caches from
 * position from on (the context holds the same before from), at pos, with ids[from .. pos) as those positions'
 * tokens (the n-gram rows read them). Nonzero on refusal. */
size_t df_ctx_stash_bytes(const df_ctx *c, int pos);
int df_ctx_stash_out(df_ctx *c, int slot, void *host);
int df_ctx_stash_in(df_ctx *c, const void *host, const int32_t *ids, int from, int pos);
/* A fresh context on the same caches: position 0, the recurrent state zero (df_card_reset's). */
void df_ctx_reset(df_ctx *c);

/* Feed one token. logits (n_vocab) may be NULL to skip the output product. Returns nonzero on
 * refusal (L-8): bad token, full context, or a non-finite value. */
/* 1 when any of the n values is an infinity or a NaN (L-1: such a result is a refusal). */
int df_nonfinite(const float *x, size_t n);
int df_step(df_ctx *c, int32_t token, float *logits);
/* L-9: the (position, layer) steps in which a splice mod's expert entered the top n_used, so far. */
long df_ctx_mod_entries(const df_ctx *c);

/* Feed T tokens layer by layer instead of token by token. The bytes are those of T calls of
 * df_step. fn, if not NULL, receives the logits of each fed position from index `from` on, in
 * ascending order. Nonzero on refusal. */
typedef void (*df_logits_fn)(void *user, int pos, const float *logits);
int df_prefill(df_ctx *c, const int32_t *tok, int T, int from, df_logits_fn fn, void *user);

/* Feed a picture: nx * ny rows of n_embd (row i is the cell at column i % nx, row i / nx), each in place of
 * a token's embedding. Row i takes RoPE position [t, y, x] = [r, r + i / nx, r + i % nx] with r = df_ctx_rpos,
 * its n-gram rows read the token ple_img, and the next text position is r + max(nx, ny) (stock mtmd's
 * M-RoPE layout). Layer by layer as df_prefill; fn (or NULL) receives each cell's logits. Nonzero on refusal. */
int df_feed_picture(df_ctx *c, const float *rows, int nx, int ny, df_logits_fn fn, void *user);

/* MTP. With it on (nonzero when the model has no MTP block), feeding the token at position q also
 * runs the block at index q - 1 on the pair (the trunk's residual streams at q - 1, the token), so
 * the block's caches follow the trunk. The trunk's bytes do not change. */
int df_ctx_mtp(df_ctx *c, int on);
#define DF_MTP_MAX 7
/* Generation by s (df_sample, L-7; NULL: greedy), D drafts of the MTP block per trunk pass (0 <= D <= DF_MTP_MAX; D > 0
 * needs df_ctx_mtp on and a fed position). y0 is the next token, not yet fed. Feeds up to n tokens; fn
 * receives the logits of each fed position in ascending order and returns nonzero to end after it.
 * *next is the pick of the last fed position. A trunk pass takes the drafts as a window of D + 1
 * tokens and keeps the longest prefix the trunk itself picks, so the tokens and the bytes are those
 * of the same tokens fed by df_step. Nonzero on refusal. */
typedef int (*df_pick_fn)(void *user, int pos, const float *logits);
typedef struct { long passes, drafted, accepted; } df_mtp_stats;
int df_generate(df_ctx *c, int32_t y0, int n, int D, const df_sampler *s, df_pick_fn fn, void *user, int32_t *next, df_mtp_stats *st);

/* Host-side parts the card path shares: the RoPE table of one position (cos and sin, n_rot / 2
 * each; nonzero = refused) and the n-gram rows of position p as binary32 [n_embd]. */
int df_rope_table(const df_model *m, int pos, float *rc, float *rs);
/* The same for M-RoPE position [t, y, x]: one binary32 chain per section, pair i from section i % 3. With
 * t = y = x it is df_rope_table's. */
int df_rope_table3(const df_model *m, int t, int y, int x, float *rc, float *rs);
void df_ple_rows(const df_model *m, const int32_t *tok, int p, float *emb);

#ifndef DF_INFERENCE
/* Optional tap: called with named intermediate vectors (for comparison with a stock run). */
typedef void (*df_tap_fn)(void *user, const char *name, int layer, const float *x, int n);
void df_ctx_tap(df_ctx *c, df_tap_fn fn, void *user);
/* Not a law run: edition 1 of L-5, binary32 activations against decoded weights for every tensor.
 * Kept for comparisons and as the referee of a backend that still runs edition 1. */
void df_ctx_edition1(df_ctx *c, int on);
/* Not a law run either: a test of df_generate's drafts, commit and rollback. fn sees the block's
 * logits and pick for position pos and returns the draft. The tokens and bytes stay those of df_step. */
typedef int32_t (*df_draft_fn)(void *user, int pos, int32_t pick, const float *logits);
void df_ctx_draft(df_ctx *c, df_draft_fn fn, void *user);
#endif
#endif
