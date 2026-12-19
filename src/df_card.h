/* Qwen4 forward pass on an NVIDIA card under the arithmetic law: the same bytes as df_step.
 * Weights, caches and every intermediate stay on the card; a step queues its launches and waits
 * once. The device code is ptx/df_fwd.ptx, loaded through the driver library with no toolkit.
 * df_card_prefill feeds many positions layer by layer, several positions in each launch: every
 * position runs the code a step runs, so the bytes are those of the steps for any pass size. */
#ifndef DF_CARD_H
#define DF_CARD_H
#include "df_model.h"
#include "df_pack.h"
#include <stdio.h>

typedef struct df_card df_card;

/* Shared command-line defaults for m3 and ask. */
enum {
    DF_CARD_BLOCK = 64, DF_CARD_WIDE = 256, DF_CARD_DEEP = 256,
    DF_CARD_F32_DOWN = 0, DF_CARD_MMA_MIN = 9, DF_CARD_SHORT = 8, DF_CARD_SHORT_KINDS = 12,
#ifdef DF_METAL
    DF_CARD_PAR = 0, DF_CARD_FUSE = 13,     /* the M4 decodes 21.9 tok/s with these, 19.4 with the CUDA pair */
#else
    DF_CARD_PAR = 1, DF_CARD_FUSE = 15,
#endif
    DF_CARD_BATCH = 64, DF_CARD_GRAPH = 1
};

/* Packed edition 2 can share the final logits buffer across a long prompt.
 * A shorter prompt needs no more slots than it has tokens. */
static inline int df_card_prompt_batch(int n) {
#ifdef DF_PACKED
    return n < 1536 ? n : 1536;
#else
    (void)n;
    return DF_CARD_BATCH;
#endif
}

/* Uploads the weights of m. Refuses (message on stderr, exit 3) on any driver error.
 * With DF_INFERENCE the digest is omitted and ptx_sha may be NULL.
 * Otherwise ptx_sha must point to 32 writable bytes. */
df_card *df_card_new(const df_model *m, int n_ctx, const char *ptx_path, char *name, int cap, uint8_t ptx_sha[32]);
void df_card_free(df_card *c);
/* A buffer of n_vocab floats to pass to df_card_step as logits: page-locked where the driver gives
 * it, so the copy out is faster into it. It belongs to the card. */
float *df_card_logits(df_card *c);

/* Before df_card_new. block: threads per block of the large product launches (a multiple of 32
 * up to 1024; 64 unless set); block_wide: the same for the other launches; block_deep: the same
 * for the few-row launches (k_mv_deep), where small blocks spread the few warps over more of the card. f32_down: the hyper-connection down weights are held on the card as the
 * binary32 values the decoder gives, so the product reads them with no decode. Same bytes out
 * either way. par: in a recorded step, the launches of one stage do not wait for each other.
 * fuse (0 unless set): in a step a kernel that writes a vector writes its L-5 codes too, so the step
 * has a launch fewer: 1 the mixer's norm (also the recurrent norm with DF_PACKED), 2 its down product, 4 its up product, or a sum of these
 * (8 the edition 3 turns); a pass off the tensor cores takes them the same way (2 up to DF_DW positions).
 * Same bytes out either way.
 * Nonzero on a bad block size. */
int df_card_options(int block, int block_wide, int block_deep, int f32_down, int par, int fuse);
/* Before df_card_new: the positions one prefill pass can hold (1 unless set; up to 1024). Each
 * takes card memory for its buffers (about 2 MB on the 35B model). Nonzero on a bad count. */
int df_card_slots(int n);
/* For a prompt that needs only its last logits, all slots can share the output
 * buffer. Up to 2048 positions. A request for earlier logits then fails. */
int df_card_last_slots(int n);
/* Before df_card_new: 1 (the default) lets a prefill pass run its coded products on the integer
 * tensor cores where the card has them (sm_80 on, with ptx/df_fwd80.ptx beside the PTX file); 0
 * keeps a warp per (output, position). The bytes are the same. */
/* 1: the expert tensors are stored place by place on the card (same bytes out). Before df_card_new. */
int df_card_place(int on);
/* CUDA: 1, the load reads each weight from its file past the page cache (df_gguf_read) into host
   buffers it reuses, and hands back any mapped pages of it right after its upload (df_model_release_span),
   not only at the end (df_model_release_host); the token and n-gram tables, read a row per position,
   get no read-around (df_gguf_random). The load leaves no file pages behind in host memory. For a run
   with no CPU pass over the weights. Before df_card_new. Same bytes either way. */
int df_card_host_release(int on);
/* The bytes so released. */
size_t df_card_host_released(void);
int df_card_tensor(int on);
/* A pass of fewer than n positions runs each position's step bodies (the _b twins), not the tensor
   cores (DF_CARD_MMA_MIN unless set: an MTP trunk pass of up to 8 rows; 1: every pass; same bytes either way). Any time. */
int df_card_mma_min(int n);
/* A pass of at most n positions (0 to 8; DF_CARD_SHORT unless set; 0: never) not on the tensor cores
   reads each row of a product with no pick once for all its positions. Same bytes. Any time. */
int df_card_short(int n);
/* Which products such a pass reads that way, bits (DF_CARD_SHORT_KINDS unless set; 127 all): rows of
   1 any type without its own kernel, 2 Q8_0, 4 Q4_K, 8 Q6_K, 16 IQ4_XS; the output products with the
   residual add, 32 of any type, 64 of Q8_0. Same bytes. Any time. */
int df_card_short_kinds(int bits);
/* A step's attention kernels, bits (3 unless set): 1 the softmax a block a head (else a warp),
   2 the value sums a block per (two heads, 32 elements) (else a warp per 4 elements), 4 the logits
   in the form a pass takes them, a warp per (KV head, 32 cells) (else a warp per (head, cell)).
   Same bytes. Any time. */
int df_card_attn(int bits);
/* Record a step once per shape and replay it with one driver call. Traced and profiled
 * steps stay queued. Nonzero if graph entry points are unavailable. */
int df_card_graph(df_card *c, int on);

/* One token, as df_step. Nonzero on refusal. */
int df_card_step(df_card *c, int32_t token, float *logits);
/* One token, and the card picks the next (L-7: the largest logit, the lower id on a tie) into *next:
   4 bytes come back in place of the logits. The same bytes on the card as df_card_step. */
int df_card_step_id(df_card *c, int32_t token, int32_t *next);
/* T tokens, as df_prefill: layer by layer, up to the set number of positions in a pass. The bytes
 * are those of T calls of df_card_step. fn, if not NULL, receives the logits of each fed position
 * from index `from` on, in ascending order. Nonzero on refusal. */
int df_card_prefill(df_card *c, const int32_t *tok, int T, int from, df_logits_fn fn, void *user);
/* df_feed_picture on the card: the same cells, positions and bytes as the CPU pass. */
int df_card_feed_picture(df_card *c, const float *rows, int nx, int ny, df_logits_fn fn, void *user);
/* MTP (GRAPH.md "MTP block"), as df_ctx_mtp and df_generate (df_model.h), the same bytes. A context
   that drafts D tokens needs at least D + 1 slots (df_card_slots) and every position's logits (not
   --last). Nonzero when the model has no MTP block or the arguments are refused. */
int df_card_mtp(df_card *c, int on);
int df_card_generate(df_card *c, int32_t y0, int n, int D, const df_sampler *s, df_pick_fn fn, void *user, int32_t *next, df_mtp_stats *st);
/* df_card_generate with the picks made on the card: fn receives each fed position's greedy token in
   place of its logits (nonzero: stop after it), and only tokens come back from the card. The same
   tokens, drafts and card bytes as df_card_generate. */
typedef int (*df_id_fn)(void *user, int pos, int32_t id);
int df_card_generate_ids(df_card *c, int32_t y0, int n, int D, df_id_fn fn, void *user, int32_t *next, df_mtp_stats *st);
#ifndef DF_INFERENCE
void df_card_draft(df_card *c, df_draft_fn fn, void *user);    /* a test: fn may replace each draft (df_ctx_draft); NULL logits under df_card_generate_ids */
#endif
/* A fresh context on the same weights: position 0, the recurrent state zero (the caches hold nothing a
   later position reads before writing it). */
void df_card_reset(df_card *c);
/* The cells fed so far, and the RoPE position the next text token takes (df_ctx_pos, df_ctx_rpos). */
int df_card_pos(const df_card *c);
int df_card_rpos(const df_card *c);
/* Checkpoints, as df_ctx_keep, df_ctx_save and df_ctx_back (df_model.h): the recurrent region and the
   trunk's last residual streams, copied on the card. */
int df_card_keep(df_card *c, int n);
int df_card_save(df_card *c, int slot);
int df_card_back(df_card *c, int slot);
/* Before a thread other than the one that made the card drives it (CUDA keeps a context per thread). */
void df_card_bind(df_card *c);
/* The stash: a checkpoint and the caches of the positions before it, in host memory (df_card_stash_bytes
 * for a checkpoint at pos). out writes checkpoint slot's; in makes the card hold them again, the caches from
 * position from on (the card holds the same before from), at pos, with ids[from .. pos) as those positions'
 * tokens (the n-gram rows read them). Nonzero on refusal. */
size_t df_card_stash_bytes(const df_card *c, int pos);
int df_card_stash_out(df_card *c, int slot, void *host);
int df_card_stash_in(df_card *c, const void *host, const int32_t *ids, int from, int pos);
#ifndef DF_INFERENCE
/* Converter taps (src/gtcal.c, tools/quant_gt.py; not a law run): after the routed experts' products
   of each layer il with want[il] (n_layer: the MTP block), fn gets per position the record df_ctx_tap's
   ffn_inp, ffn_pick and ffn_swiglu give: cur [n_embd], then per routed expert its id, its weight and its
   SwiGLU output [n_ff_exp], before any H_64. A tapped layer's experts run position by position. */
typedef void (*df_ffn_tap_fn)(void *user, int pos, int layer, const float *rec, int n);
void df_card_ffn_tap(df_card *c, const uint8_t *want, df_ffn_tap_fn fn, void *user);
/* The same taps with another record (gtcal tap-res-card, tools/train_think.py): the residual streams
   [hc][n_embd] the FFN's output joins, the FFN's inject [hc] and its input cur [n_embd], what df_ctx_tap's
   ffn_res, ffn_inject and ffn_inp give. */
void df_card_res_tap(df_card *c, const uint8_t *want, df_ffn_tap_fn fn, void *user);
#endif

#ifndef DF_INFERENCE
int df_card_regs(int n);    /* a measurement: the most registers a thread of the tensor-core module may take (0: the driver's choice) */
/* Whether the tensor-core kernels are loaded; then sha is the SHA-256 of their PTX. */
int df_card_tensor_on(const df_card *c, uint8_t sha[32]);
/* Called with the residual streams [hc * n_embd] of a position after every layer (costs one wait
 * per layer; in a prefill pass the positions of a layer come in ascending order). */
typedef void (*df_layer_fn)(void *user, int pos, int layer, const float *res, int n);
void df_card_trace(df_card *c, df_layer_fn fn, void *user);

/* With profiling on, every group of launches is waited for and timed. */
void df_card_profile(df_card *c, int on);
/* Kernel timing waits for each launch and records its duration by kind.
 * Dry runs use the empty p_nop kernel with the real grid to measure launch costs.
 * df_card_dry returns nonzero when unavailable. */
void df_card_kernel_times(df_card *c, int on);
int df_card_dry(df_card *c, const char *probe_ptx);
void df_card_report(const df_card *c, FILE *f);
#endif
#endif
