/* Card forward pass, host side. See df_card.h. The driver glue is df_cuda.c, included here so
 * the build has one file that talks to the driver. With -DDF_EMU the kernels run on the CPU
 * (df_fwd_emu.cpp). The order of operations is that of df_model.c, launch for launch.
 *
 * Slots. Everything that belongs to one position of a launch (its buffers, the df_dev that points
 * at them, its job tables, its step integers) is one stretch of card memory, a slot, with the same
 * layout in every slot. A step runs the kernels on slot 0. A prefill pass runs each kernel's twin
 * (name_b) over up to n_slot positions, position b in slot b: the twin finds a position's slot from
 * its thread index and runs the step kernel's body there. One schedule serves both. */
#define DF_CARD 1
#ifndef DF_EMU
#define DF_GRAPH 1
#endif
#include "df_cuda.c"
#include "df_card.h"
#include "df_fwd.h"
#include <math.h>
#include <stddef.h>
#include <time.h>
#ifndef _WIN32
#include <pthread.h>
#endif

static unsigned BXF = 64;   /* threads per block of the large products: a multiple of 32, so warps are whole */
static unsigned BXW = 256;  /* threads per block of the other launches */
static unsigned BXD = 256;  /* threads per block of the few-row launches (k_mv_deep) */
enum { BXP = 256 };         /* threads per block of a prefill pass's launches (measured on the 3090 Ti: the binary32 products of the n-gram layer run at their least time, 45 against 77 ms) */
static int opt_f32_down;    /* hyper-connection down weights held decoded (binary32) on the card */
static int opt_par;         /* launches of one stage as graph nodes that do not wait for each other */
static int opt_place = 1;
static int opt_host_release;   /* each weight's host pages go back to the system right after its upload (df_card_host_release) */
static size_t host_released;
#ifndef DF_INFERENCE
static int opt_regs;        /* a measurement: a cap on the registers of the tensor-core module (df_card_regs) */
#endif
/* the experts' gate and up tensors go up place by place (iq4_hd in df_fwd.cu): what a pass's tile kernels read next lies next */
static int opt_fuse;        /* in a step the kernel that writes a vector writes its L-5 codes too: 1 the mixer's norm, 2 its down product, 4 its up product,
                               8 the edition 3 turns (k_fwht64 codes H_64 cur; k_act64r turns the picked experts' vectors and codes the down inputs) */
static int opt_last;
static int opt_slots = 1;   /* positions a prefill pass can hold */
static int opt_tensor = 1;  /* a prefill pass runs its coded products on the integer tensor cores (_m kernels) where the card has them */
static int opt_mma_min = DF_CARD_MMA_MIN; /* ... when it holds at least this many positions (fewer: each position's step bodies, the _b twins) */
static int opt_kv;          /* the attention cache's cell format (df_card_kv; the module must be built with the same DF_KV) */
static int opt_short = DF_CARD_SHORT;     /* a pass of at most this many positions reads each row with no pick once for all of them (the _t kernels; 0: never) */
static int opt_short_kinds = DF_CARD_SHORT_KINDS;     /* which of the _t forms (bits in KT order) such a pass takes */
static int opt_attn = 3;    /* a step's attention: 1 the softmax a block a head (else a warp), 2 the value sums a block per (two heads, 32 elements)
                               (else a warp per 4 elements), 4 the logits as a pass takes them, a warp per (KV head, 32 cells) (else per (head, cell)) */
#ifdef DF_EMU
void *df_fwd_emu_lookup(const char *name);
void df_fwd_emu_launch(void *fn, unsigned threads, unsigned bx, void **params);
static void *kfn(const char *n) { void *f = df_fwd_emu_lookup(n); if (!f) refuse(n, 0); return f; }
static void *kfind(const char *n) { return df_fwd_emu_lookup(n); }
static void *kfn_m(const char *n) { return opt_tensor ? kfn(n) : NULL; }
static void go(void *fn, size_t threads, unsigned bx, void **p) { df_fwd_emu_launch(fn, (unsigned)((threads + bx - 1) / bx * bx), bx, p); }
static void wait_all(void) {}
static int fits(void *fn, int threads) { (void)fn; (void)threads; return 1; }
/* Recorded launches in emulation: the list, with each launch's parameters and the launches it waits for
   copied when it is added, replayed in order. With DF_EMU_REV=1 the last launch whose waits are all
   done runs first: a group runs back to front, so a launch that reads another's output without
   waiting for it reads old bytes and the check fails. */
void **df_fwd_emu_snap(void *fn, void **params);
typedef struct { void *fn; unsigned threads, bx; void **p; int nd, dep[8]; } emu_node;
typedef struct { emu_node *n; int len, cap; } emu_graph;
static const char *graph_open(void) { return NULL; }
static void *graph_new(void) { emu_graph *g = (emu_graph *)calloc(1, sizeof *g); if (!g) refuse("host memory", 0); return g; }
static void *graph_add(void *gp, void **deps, int n, void *fn, unsigned gx, unsigned bx, void **params) {
    emu_graph *g = (emu_graph *)gp;
    if (g->len == g->cap && !(g->n = (emu_node *)realloc(g->n, sizeof *g->n * (size_t)(g->cap = g->cap ? 2 * g->cap : 1024)))) refuse("host memory", 0);
    emu_node *e = &g->n[g->len++];
    *e = (emu_node){fn, gx * bx, bx, df_fwd_emu_snap(fn, params), n, {0}};
    for (int i = 0; i < n; i++) e->dep[i] = (int)(intptr_t)deps[i] - 1;
    return (void *)(intptr_t)g->len;      /* the node's place + 1: the list moves as it grows */
}
static void *graph_exec(void *g) { return g; }
static void graph_run(void *gp) {
    emu_graph *g = (emu_graph *)gp;
    const char *v = getenv("DF_EMU_REV");
    char *done = (char *)calloc((size_t)g->len + 1, 1);
    if (!done) refuse("host memory", 0);
    for (int k = 0; k < g->len; k++) {
        int i = k;
        if (v && *v == '1') {
            for (i = g->len - 1; i >= 0; i--) {
                int ready = !done[i];
                for (int d = 0; ready && d < g->n[i].nd; d++) ready = done[g->n[i].dep[d]];
                if (ready) break;
            }
            if (i < 0) refuse("a recorded graph with a cycle", 0);
        }
        done[i] = 1;
        df_fwd_emu_launch(g->n[i].fn, g->n[i].threads, g->n[i].bx, g->n[i].p);
    }
    free(done);
}
static inline int dev_sm_count(void) { return 0; }
#else
static void *fwd_mod, *fwd80_mod;     /* fwd80_mod: the tensor-core kernels (ptx/df_fwd80.ptx), on a card from sm_80 on */
static void *kfn(const char *n) { return function_in(fwd_mod, n); }
static void *kfind(const char *n) { void *f; return cu.module_function(&f, fwd_mod, n) ? NULL : f; }
static void *kfn_m(const char *n) { return fwd80_mod ? function_in(fwd80_mod, n) : NULL; }
static void go(void *fn, size_t threads, unsigned bx, void **p) { launch_q(fn, (unsigned)((threads + bx - 1) / bx), bx, p); }
static void wait_all(void) { cu_wait(); }
/* Code fusion in the mixer's launches needs one whole block of 32 warps. If the driver cannot
   confirm a block fits, keep the separate coding launch. */
static int fits(void *fn, int threads) {
    typedef int (CU_API *occupancy_fn)(int *, void *, int, size_t);
    occupancy_fn occupancy = (occupancy_fn)lib_sym(cu_lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    int blocks = 0;
    return occupancy && !occupancy(&blocks, fn, threads, 0) && blocks > 0;
}
#endif

typedef struct { void *f, *b, *m; const unsigned *bx; int bar; void *t; int tk; void *t4; } kern;   /* a kernel, its prefill twin, its tensor-core form if it has one, its threads per block; bar: the driver takes it in blocks of 32 warps (1 the step form, 2 the twin); t: its short-pass form (name_t) if it has one, tk its bit in --short-kinds, t4 the form for at most 4 positions */
static const unsigned BX32W = 1024;
typedef struct {
    cu_ptr jobs;
    int n, rows, deep, fam, qw, tiles, m_ok, riders, picks;
    cu_ptr rjobs;
    int rrows, ftiles;
    cu_ptr cnt;                 /* a few-row stage: a count per run of 32 outputs for the codes of a step (last_code) */
#ifndef DF_INFERENCE
    const char *tag;
#endif
} stage_t;
/* fam: the storage family of all its jobs, or -1; qw: warps of its k_act32 launch; tiles: 16-row tiles
   of its jobs; m_ok: a tensor-core launch can take its coded jobs; riders: the jobs that launch cannot take
   (rows held as binary32), again as a table of their own at rjobs, rrows rows; picks: its jobs with a pick */
typedef struct { stage_t s[5]; int n; } stages_t;       /* a stage as one launch per storage family */
typedef struct {
    stage_t down[2], up[2], attn_out, ffn_exp, ffn_down, ple_in;
    stages_t attn_in, ffn_in;
    int down_qk8, down_gt8, down_gt;               /* ffn_down: experts in a 4 or 5 bit K type (in GT1_XS or GT2_XS), the shared expert in Q8_0; experts in GT1_XS or GT2_XS */
    int ffn_m;                                     /* a pass can take the experts' products on the tensor cores, pairs grouped by expert */
    int rot_in, rot_mid;                           /* edition 3, L-5b: the routed experts read H_64 cur (xr) and H_64 h (in place) */
    cu_ptr pc[7];               /* attention layers, for the stash: kc, vc, ir (a row a position), ip (a row a pool), ks, vs, is (--kv: a row a position; else 0) */
    cu_ptr L, hc_norm[2];
} clayer;
enum { GTIERS = 16 };       /* 4 tiers of kept cells (steps that keep every cell), then tiers of visible pools (steps that select) */
typedef struct {
    void *exec;
#ifndef DF_INFERENCE
    long launches;
#endif
} graph_slot;
#ifdef DF_INFERENCE
#define DIAG(stmt) ((void)0)
#define mark(c, what) ((void)0)
#else
#define DIAG(stmt) do { stmt; } while (0)
enum { P_IO, P_HC, P_LINEAR, P_SPARSE, P_SELECT, P_FFN, P_NGRAM, P_HEAD, P_N };
static const char *const prof_name[P_N] = {"copy in and out", "hyper-connection", "linear attention", "sparse attention",
                                           "sparse selection", "FFN", "n-gram layer", "head"};
static double now(void) {
    struct timespec t;
#if defined(_WIN32)
    timespec_get(&t, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);     /* the wall clock jumps when a WSL guest resyncs it with its host */
#endif
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

struct df_card {
#if defined(DF_QSA_JOINT) && defined(DF_PACKED)
    void *f_qsa_joint;
#endif
#ifdef DF_QSA_COMPACT
    kern k_qsa_keep;
#endif
#ifdef DF_EXPERT_TIER
    cu_ptr tier_data[40];
    void *tier_host[40], *tier_plan, *tier_fill;
#ifdef DF_TIER_STEP
    void *tier_step,*tier_mix;
#ifdef DF_TIER_RESOLVE
    void *tier_gate[2];
#endif
#endif
#ifdef DF_TIER_PIPE
    void *tier_stream, *tier_ready[3], *tier_pair, *tier_down, *tier_hot, *tier_late;
    int (CU_API *tier_record)(void *,void *);
    int (CU_API *tier_wait)(void *,void *,unsigned);
    int (CU_API *tier_drop_event)(void *), (CU_API *tier_drop_stream)(void *);
#endif
#endif
    const df_model *m;
    int n_ctx, pos, bad;
    int32_t *tok;
    int rpos;                          /* the RoPE position of the next text token (pos until a picture) */
    int32_t *rp;                       /* [cell][3]: the RoPE position t, y, x each cell took (df_model.c) */
    const float *pic; int pic_p0, pic_n;   /* df_card_feed_picture: the rows of cells pic_p0 .. pic_p0 + pic_n - 1 */
    float *host, *logits;              /* host and logits: page-locked where the driver gives it */
    float *host_all; cu_ptr stage;                 /* a pass: the host parts of its positions side by side, and their place on the card */
    float rope[128]; int rope_pos, rope_bad, rope_q[6];     /* RoPE tables of cell rope_pos (-1: none) at positions rope_q (the cell's, its pool's first cell's) */
    df_dev g;
    cu_ptr G, head_norm;
    cu_ptr slab0, slab;         /* slot 0; bytes per slot */
    int n_slot, n_jobs, job_cap, last_only;
    uint8_t *img;               /* slot 0's df_dev and job tables (the rest of a slot starts as zeros) */
    size_t head;                /* bytes of img */
    int nb;                     /* positions of the running prefill pass; 0 in a step */
    cu_ptr qx; int qn;          /* the vector (and its length) whose codes the last launch wrote with it; 0: none */
    cu_ptr so;                  /* the running launches start at this many bytes past slot 0 */
    clayer L[DF_MAX_LAYER];
    stage_t head_down, head_up, head_out;
#ifndef DF_INFERENCE
    long pre_n, pre_launches;   /* prefilled positions and their launches */
    double mtp_t[3]; long mtp_rounds, mtp_l[3];     /* MTP rounds with drafts: seconds and launches in the drafts, the trunk pass, the commit */
    double step_s[3];           /* a step's seconds the same way: host inputs, queueing, waiting for the flag and pick */
    double mtp_s[3][3];         /* the same seconds split: the host's inputs (and their copy to the card), queueing the recorded launches, waiting for the card's picks or flag */
    size_t bytes;
    float *trace_buf;
    df_layer_fn trace; void *trace_user;
    double prof[P_N], t_last;
    long launches, steps, graphed;
    int profile, kprof, dry, n_kt, sms;
    struct { void *fn; const char *tag; size_t threads; long n; double t, tmin; } kt[256];
    const char *tag;
    void *f_nop;
    cu_ptr nop_arg;
    const char *nop_only;   /* dry 2: only the kernels named here (DF_NOP, a comma list) run empty, in recorded steps only */
    uint8_t sha80[32];          /* SHA-256 of the tensor-core PTX */
#endif
    int graph, gmode;           /* this step: 0 launches queued, 1 recorded into a graph, 2 replayed from one */
    graph_slot gexec[3 * GTIERS];    /* without the head, with it, with it and the pick on the card; by tier of kept cells or of visible pools */
    /* MTP, by the tier of the last index the launches serve: the block before a step's trunk (0), a draft
       from the trunk's streams or from the draft before (1, 2) and the same with the pick on the card
       (3, 4); a trunk pass of T positions, with or without the picks; the commit of a kept drafts (with
       or without going back to a snapshot first) */
    graph_slot mexec[5 * GTIERS], vexec[2 * (DF_MTP_MAX + 1) * GTIERS], cexec[2 * (DF_MTP_MAX + 1) * GTIERS];
    long l_rec;                 /* launches before the recording that is open */
    cu_ptr step;                /* the step integers on the card (DF_ST_*) */
    void *gr;
    void *gdep[8], *gbase[8], *gnew[8];            /* recording: what the next launch waits for; inside a group of launches that
                                                      do not depend on each other, what the group waits for and its members */
    int n_gdep, n_gbase, n_gnew, par;
    kern k_act32, k_mv, k_mv_q8, k_mv_qk, k_mv_q6, k_mv_iq4, k_mv_deep, k_mv_q8_deep, k_rms, k_out_res, k_out_res_q8, k_up_mix, k_up_mix_q6,
         k_finite, k_gdn_conv, k_gdn_ab, k_gdn_norm, k_softmax, k_route, k_ffn_out, k_ffn_out_qk8, k_mv_gt, k_ffn_out_gt8, k_qsa_norm, k_qsa_pool, k_qsa_dot,
         k_qsa_score, k_qsa_rank, k_qsa_top, k_qsa_cells, k_qsa_logit, k_qsa_val, k_ple_gate, k_ple_conv, k_fwht64, k_act64r;
    cu_ptr xr;                  /* edition 3: [E] H_64 cur, the routed experts' input, a slot buffer (0 without edition 3 tensors) */
    void *f_gdn_hist_b, *f_gdn_ab_w, *f_ple_hist_b, *f_mvf_b, *f_in_b, *f_qsa_valc, *f_softmax1, *f_qsa_logit_s;
    /* The recurrent state of every layer (GDN st and cs, the n-gram history ph) in one region, so a
       snapshot of it is one block and goes back in one copy. */
    cu_ptr rec, rec_n;          /* the region; its bytes */
    uint8_t *ck_host;          /* a tight memory budget keeps completed checkpoints in host RAM */
    cu_ptr ck; size_t ck_stride; int *ck_pos, *ck_rpos, n_ck;    /* checkpoints (df_card_keep): the region and each one's position (-1: none) */
    size_t pc_row[7];           /* bytes of a row of kc, vc, ir, ip, ks, vs and is (clayer pc) */
    /* MTP (GRAPH.md "MTP block"; m->mtp): the block is layer n_layer of L */
    int mtp_on, snap_on;        /* the block's caches follow the trunk; the running pass writes snapshots */
    cu_ptr sd;                  /* snapshot b of live address x is at x + sd + b rec_n (df_card_mtp; 0: none) */
    cu_ptr mp;                  /* [hc][2 E] the block's pairs, the input of eh_proj, a slot buffer */
    cu_ptr mh;                  /* [hc][E] the trunk's residual streams at the last fed position */
    cu_ptr mtp_hnorm, mtp_enorm, mtp_head_norm;
    stage_t mtp_eh, mtp_down, mtp_up;
    void *f_copy, *f_mtp_pair;
    void *f_am_part, *f_am_pick;    /* L-7 on the card (pick_on_card) */
    cu_ptr am, am_tok;          /* their candidates [DF_MTP_MAX + 1][DF_AM_W][2] and picks [DF_MTP_MAX + 1] */
#ifndef DF_INFERENCE
    df_draft_fn draft; void *draft_user;
    df_ffn_tap_fn ffn_tap; void *ffn_tap_user;     /* converter taps (df_card_ffn_tap) */
    uint8_t tap_want[DF_MAX_LAYER];
    float *tap_buf;
#endif
#ifdef DF_PACKED_EXPERT
    cu_ptr group_codes;
    void *f_ff_pack;
#endif
    void *f_ffn_cnt, *f_ffn_grp, *f_ffx, *f_ffx_iq4, *f_ffd, *f_ffd_qk;   /* a pass's FFN by expert (tensor-core module) */
    void *f_ffx_gt, *f_ffd_gt, *f_ff_pack_gt;   /* the same for GT1_XS and GT2_XS experts (edition 3; packed codes only) */
    kern k_ffn_mix, k_ffn_mix_q8;
    cu_ptr cnt, perm, grp;      /* pairs per expert; the pass's (position, pick) pairs by expert; their groups of at most 32 */
    int mma;                    /* the tensor-core kernels are loaded */
    cu_ptr pq, qcap;            /* the codes of a pass side by side (32 qcap bytes per 32 slots); bytes of a slot's code arena */
#ifndef DF_INFERENCE
    struct { void *fn; char name[24]; } kn[160];    /* every loaded kernel, for the report */
    int n_kn;
#endif
};
#define HEAD_G ((sizeof(df_dev) + 15) & ~(size_t)15)   /* a slot: the df_dev, the job tables, the buffers */

static void *xalloc(size_t n, size_t sz) { void *p = calloc(n ? n : 1, sz); if (!p) refuse("host memory", 0); return p; }

/* ---- card memory ---- */

static cu_ptr room(df_card *c, size_t bytes) {            /* zero-filled */
    (void)c;
    bytes = bytes ? (bytes + 255) & ~(size_t)255 : 256;     /* a card refuses a request for nothing */
    cu_ptr p = dev_alloc(bytes);
    dev_zero(p, bytes);
    DIAG(c->bytes += bytes);
    return p;
}
static cu_ptr floats(df_card *c, size_t n) { return room(c, 4 * n); }
static cu_ptr put(df_card *c, const void *host, size_t bytes) {
    (void)c;
    cu_ptr p = dev_alloc(bytes ? bytes : 1);
    htod(p, host, bytes);
    DIAG(c->bytes += bytes);
    return p;
}
static cu_ptr fvec(df_card *c, const float *v, size_t n) { return v ? put(c, v, 4 * n) : 0; }
/* The bytes [p, p + n) of the model's files are on the card now: their whole pages can go. */
static void drop(const df_card *c, const uint8_t *p, size_t n) { if (opt_host_release) host_released += df_model_release_span(c->m, p, n); }
/* Host buffers of the upload, reused tensor by tensor (slot 0 the file's bytes, 1 and 2 what goes up)
   so the load touches the same host pages again rather than new ones; freed once the card holds the weights. */
static struct { uint8_t *p; size_t cap; } scr[3];
static void *hbuf(int k, size_t n) {
    if (n > scr[k].cap) { free(scr[k].p); scr[k].p = (uint8_t *)malloc(n); scr[k].cap = n; if (!scr[k].p) refuse("host memory", 0); }
    return scr[k].p;
}
static void hbuf_free(void) { for (int k = 0; k < 3; k++) { free(scr[k].p); scr[k].p = NULL; scr[k].cap = 0; } }
/* The bytes [p, p + n) of the model's files to copy to the card: with the host release on, read past
   the page cache into slot 0 (df_gguf_read), else (or if that read fails) the mapping. Same bytes. */
static const uint8_t *file_bytes(const df_card *c, const uint8_t *p, size_t n) {
    const uint8_t *q = opt_host_release ? df_gguf_read(c->m->g, p, n, &scr[0].p, &scr[0].cap) : NULL;
    return q ? q : p;
}
/* The next n floats of the recurrent state's region (c->rec), rounded up to 256 bytes as room gives them. */
static cu_ptr carve(df_card *c, size_t *off, size_t n) { cu_ptr p = c->rec + *off; *off += (4 * n + 255) & ~(size_t)255; return p; }

/* The block formats on the card (L-5 edition 2; df_fwd.cu lane_int reads them): the codes a run of
   32 weights at a time, the 4 low bits of each in 16 bytes with element i in the low half of byte i
   and element 16 + i in the high half. IQ4_XS is that already and goes up as the file has it.
   Q4_K (144 bytes): header kept, then 8 runs of 16 bytes. Q5_K (176): the same, then a word per run
   with the fifth bit of element e at bit e. Q6_K (210 in the file, 224 on the card): 8 runs of 16
   bytes, 8 bytes per run with the two high bits of element e at bits 2e and 2e + 1, the 16 scale
   bytes, d as binary32 (the value the half conversion gives), 12 zero bytes. */
static size_t card_block(int type) { return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 224 : 0; }
static size_t card_row_bytes(int type, int n) { return card_block(type) ? (size_t)(n / 256) * card_block(type) : df_row_bytes(type, n); }
static void relay_block(int type, const uint8_t *in, uint8_t *out) {
    if (type == 12 || type == 13) {
        const uint8_t *ql = in + (type == 13 ? 48 : 16);
        memcpy(out, in, 16);
        for (int j = 0; j < 8; j++) {
            const uint8_t *src = ql + 32 * (j >> 1);
            int sh = 4 * (j & 1);
            for (int i = 0; i < 16; i++) out[16 + 16 * j + i] = (uint8_t)(((src[i] >> sh) & 15) | (((src[16 + i] >> sh) & 15) << 4));
            if (type == 13) {
                uint32_t hb = 0;
                for (int e = 0; e < 32; e++) hb |= (uint32_t)((in[16 + e] >> j) & 1) << e;
                memcpy(out + 144 + 4 * j, &hb, 4);
            }
        }
    } else {
        float d = df_half_to_f32((uint16_t)(in[208] | (in[209] << 8)));
        memset(out, 0, 224);
        for (int j = 0; j < 8; j++) {
            const uint8_t *ql = in + 64 * (j >> 2) + 32 * (j & 1), *qh = in + 128 + 32 * (j >> 2);
            int sh = 4 * ((j >> 1) & 1);
            uint64_t hw = 0;
            for (int i = 0; i < 16; i++) out[16 * j + i] = (uint8_t)(((ql[i] >> sh) & 15) | (((ql[16 + i] >> sh) & 15) << 4));
            for (int e = 0; e < 32; e++) hw |= (uint64_t)((qh[e] >> (2 * (j & 3))) & 3) << (2 * e);
            memcpy(out + 128 + 8 * j, &hw, 8);
        }
        memcpy(out + 192, in + 192, 16);
        memcpy(out + 208, &d, 4);
    }
}
/* An IQ4_XS row of pl blocks place by place (df_fwd.cu iq4_hd): the headers of its blocks, then the
   runs of place 0 of every block, of place 1, ... */
static void place_row(int pl, const uint8_t *in, uint8_t *out) {
    for (int b = 0; b < pl; b++) {
        memcpy(out + 8 * (size_t)b, in + 136 * (size_t)b, 8);
        for (int j = 0; j < 8; j++) memcpy(out + 8 * (size_t)pl + 16 * ((size_t)pl * j + b), in + 136 * (size_t)b + 8 + 16 * j, 16);
    }
}
static struct { const df_tensor *t; cu_ptr p; int pl; } seen[2048];  /* a tensor is uploaded once */
static int n_seen;

/* Edition 3 routed banks when the load left their check to the card (df_model_direct(2)): the file
   read past the page cache a span at a time into two page-locked buffers: while one span is checked
   (L-8b) on all cores and queued to the card, a reader thread fills the other buffer with the next span.
   Same bytes on the card as put(). */
#define UP_SPAN ((size_t)64 << 20)
static struct { uint8_t *p[2]; size_t cap; int pinned; } bankbuf;
static void bankbuf_free(void) {
    for (int k = 0; k < 2; k++) { if (bankbuf.pinned) pin_free(bankbuf.p[k]); else free(bankbuf.p[k]); bankbuf.p[k] = NULL; }
    bankbuf.cap = 0; bankbuf.pinned = 0;
}
#ifdef DF_INFERENCE
static double tick(void) { return 0; }
#else
static double tick(void) { return now(); }
#endif
static struct { double t0, bank, rd, chk, cp; size_t bytes; } upt;    /* where a load goes (m3 prints it) */
static void refuse_bank(const char *msg) { fprintf(stderr, "df_card: refused: %s\n", msg); exit(3); }
typedef struct { const df_gguf *g; const uint8_t *src; size_t n; int k; const uint8_t *q; } span_rd;
static void *span_read(void *a) {              /* touches only its own buffer: no card calls here */
    span_rd *r = (span_rd *)a;
    size_t cap = bankbuf.cap;
    r->q = df_gguf_read(r->g, r->src, r->n, &bankbuf.p[r->k], &cap);     /* cap holds: no realloc */
    if (!r->q) r->q = r->src;                                            /* the mapping: same bytes */
    return NULL;
}
static cu_ptr bank_up(df_card *c, const df_tensor *t) {
    int el, bb = df_type_block(t->type, &el);
    size_t span = UP_SPAN;
#ifdef DF_EMU
    if (getenv("DF_EMU_SPAN")) span = (size_t)strtoull(getenv("DF_EMU_SPAN"), NULL, 10);    /* many spans from a tiny file */
#endif
    const size_t nb = t->bytes / (size_t)bb, step = span / (size_t)bb ? span / (size_t)bb : 1;
    char msg[192];
    if (bankbuf.cap && bankbuf.cap < step * (size_t)bb + 8192) bankbuf_free();
    if (!bankbuf.cap) {      /* a span plus the 4096-byte rounding df_gguf_read adds at either end */
        bankbuf.cap = step * (size_t)bb + 8192;
        bankbuf.pinned = 1;
        for (int k = 0; k < 2; k++) if (!(bankbuf.p[k] = (uint8_t *)pin_alloc(bankbuf.cap))) bankbuf.pinned = 0;
        if (!bankbuf.pinned) {
            for (int k = 0; k < 2; k++) {
                pin_free(bankbuf.p[k]);
#ifdef _WIN32
                bankbuf.p[k] = (uint8_t *)malloc(bankbuf.cap);         /* no direct reads there: the mapping is read */
#else
                void *q = NULL;
                bankbuf.p[k] = posix_memalign(&q, 4096, bankbuf.cap) ? NULL : (uint8_t *)q;
#endif
            }
            if (!bankbuf.p[0] || !bankbuf.p[1]) refuse("host memory", 0);
        }
    }
    cu_ptr d = dev_alloc(t->bytes ? t->bytes : 1);
    DIAG(c->bytes += t->bytes);
    const double ta = tick();
    double tx = ta;
    span_rd rd[2];
    rd[0] = (span_rd){ c->m->g, t->data, (nb < step ? nb : step) * (size_t)bb, 0, NULL };
    if (nb) span_read(&rd[0]);
    upt.rd += tick() - tx;
    int k = 0;
    for (size_t b0 = 0; b0 < nb; b0 += step, k ^= 1) {
        const size_t kb = nb - b0 < step ? nb - b0 : step, b1 = b0 + step;
        const int more = b1 < nb;
        int ahead = 0;
#ifndef _WIN32
        pthread_t th;
#endif
        if (more) {
            tx = tick();
            wait_all();                 /* the copy out of the other buffer is done: the next span may fill it */
            upt.cp += tick() - tx;
            rd[k ^ 1] = (span_rd){ c->m->g, t->data + b1 * (size_t)bb, (nb - b1 < step ? nb - b1 : step) * (size_t)bb, k ^ 1, NULL };
#ifndef _WIN32
            ahead = !pthread_create(&th, NULL, span_read, &rd[k ^ 1]);
#endif
        }
        tx = tick();
        if (df_model_gt_check(t, rd[k].q, b0, kb, msg, (int)sizeof msg)) refuse_bank(msg);
        upt.chk += tick() - tx; tx = tick();
        htod_queue(d + b0 * (size_t)bb, rd[k].q, kb * (size_t)bb);
        upt.cp += tick() - tx; tx = tick();
#ifndef _WIN32
        if (ahead) pthread_join(th, NULL);
#endif
        if (more && !ahead) span_read(&rd[k ^ 1]);
        upt.rd += tick() - tx;
    }
    tx = tick();
    wait_all();
    upt.cp += tick() - tx;
    drop(c, t->data, t->bytes);
    upt.bank += tick() - ta; upt.bytes += t->bytes;
    return d;
}
/* Every routed bank the load left to the card is on it and checked; a bank that went up some other way
   (decoded rows) is checked here from its file. */
static void banks_checked(df_card *c) {
    const df_gguf *g = c->m->g;
    uint8_t *buf = NULL; size_t cap = 0;
    char msg[192];
    for (int i = 0; i < df_gguf_n_tensors(g); i++) {
        const df_tensor *t = df_gguf_tensor_at(g, i);
        if (t->type != DF_GT1_XS && t->type != DF_GT2_XS) continue;
        int done = 0;
        for (int j = 0; j < n_seen && !done; j++) done = seen[j].t == t && !seen[j].pl;
        if (done) continue;
        int el, bb = df_type_block(t->type, &el);
        const size_t nb = t->bytes / (size_t)bb, step = UP_SPAN / (size_t)bb;
        for (size_t b0 = 0; b0 < nb; b0 += step) {
            const size_t kb = nb - b0 < step ? nb - b0 : step;
            const uint8_t *src = t->data + b0 * (size_t)bb, *q = df_gguf_read(g, src, kb * (size_t)bb, &buf, &cap);
            if (df_model_gt_check(t, q ? q : src, b0, kb, msg, (int)sizeof msg)) refuse_bank(msg);
        }
    }
    free(buf);
}
/* pl: the count of blocks in a row when the tensor goes up place by place (IQ4_XS), else 0 */
static cu_ptr tensor(df_card *c, const df_tensor *t, int pl) {
    for (int i = 0; i < n_seen; i++) if (seen[i].t == t) {
        if (seen[i].pl != pl) refuse("a tensor asked for in two layouts", 0);
        return seen[i].p;
    }
    if (n_seen == 2048) refuse("tensor table full", 0);
    size_t cb = card_block(t->type);
    if (c->m->gt_card_check && !pl && (t->type == DF_GT1_XS || t->type == DF_GT2_XS)) {
        seen[n_seen].t = t; seen[n_seen].pl = 0; seen[n_seen].p = bank_up(c, t);
        return seen[n_seen++].p;
    }
    const uint8_t *data = file_bytes(c, t->data, t->bytes);
    seen[n_seen].t = t; seen[n_seen].pl = pl;
    if (pl) {       /* IQ4_XS only (job) */
        size_t rb = 136 * (size_t)pl;
        long long rows = (long long)(t->bytes / rb), r;
        uint8_t *h = (uint8_t *)hbuf(1, (size_t)rows * rb);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (r = 0; r < rows; r++) place_row(pl, data + (size_t)r * rb, h + (size_t)r * rb);
        seen[n_seen].p = put(c, h, (size_t)rows * rb);
    } else if (!cb) seen[n_seen].p = put(c, data, t->bytes);
    else {
        size_t fb = t->type == 14 ? 210 : cb;
        long long nb = (long long)(t->bytes / fb), b;
        uint8_t *h = (uint8_t *)hbuf(1, (size_t)nb * cb);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (b = 0; b < nb; b++) relay_block(t->type, data + (size_t)b * fb, h + (size_t)b * cb);
        seen[n_seen].p = put(c, h, (size_t)nb * cb);
    }
    drop(c, t->data, t->bytes);
    return seen[n_seen++].p;
}

/* Q8_0 on the card: the 32 code bytes of each block together, and the block scales in a table of
   binary32, one per block: the values the decoder's half conversion gives. */
static struct { const df_tensor *t; cu_ptr q, sc; } q8[2048];
static int n_q8;
static int q8_card(df_card *c, const df_tensor *t, int n_in) {
    for (int i = 0; i < n_q8; i++) if (q8[i].t == t) return i;
    if (n_q8 == 2048) refuse("Q8_0 table full", 0);
    size_t nb = (size_t)n_in / 32, rows = t->bytes / (34 * nb);
    const uint8_t *d = file_bytes(c, t->data, rows * nb * 34);
    uint8_t *q = (uint8_t *)hbuf(1, rows * nb * 32);
    float *sc = (float *)hbuf(2, rows * nb * sizeof(float));
    for (size_t b = 0; b < rows * nb; b++) {
        const uint8_t *blk = d + b * 34;
        sc[b] = df_half_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        memcpy(q + 32 * b, blk + 2, 32);
    }
    q8[n_q8].t = t; q8[n_q8].q = put(c, q, rows * nb * 32); q8[n_q8].sc = put(c, sc, 4 * rows * nb);
    drop(c, t->data, rows * nb * 34);
    return n_q8++;
}

/* The L-5 codes of an input vector live in the slot's code arena: one record per (vector, length),
   n bytes of codes, n / 32 scales, n / 32 sums. */
static struct { cu_ptr x, q; int n; } qreg[64];
static int n_qreg;
static size_t qa_used, qa_cap;
static cu_ptr codes_of(df_card *c, cu_ptr x, int n) {
    for (int i = 0; i < n_qreg; i++) if (qreg[i].x == x && qreg[i].n == n) return qreg[i].q;
    size_t need = ((size_t)n + 8 * (size_t)(n / 32) + 255) & ~(size_t)255;
    if (n_qreg == 64 || qa_used + need > qa_cap) refuse("code arena of a slot full", 0);
    qreg[n_qreg].x = x; qreg[n_qreg].n = n; qreg[n_qreg].q = c->g.qa + qa_used;
    qa_used += need;
    return qreg[n_qreg++].q;
}

/* ---- job tables ---- */

/* The storage family a kernel can be compiled for (TYPE_OF in df_fwd.cu), or -1. */
static int fam(int type) { return type == 13 ? 12 : type == 1002 ? 1001 : type == 8 || type == 12 || type == 14 || type == 23 || type == 1001 ? type : -1; }
static df_job JB[64];
static int nJ, rowsJ, decode_next, place_next;   /* place_next: the next job's tensor goes up place by place if it is IQ4_XS */
/* The inputs whose codes the launches gathered so far already write (k_act32 runs once per input and
   launch group). q_carry: the next stage reads inputs the stage before it left coded and unchanged. */
static struct { cu_ptr x; int n; } qseen[64];
static int n_qseen, q_carry, q_group;
static df_job *job(df_card *c, const df_tensor *t, size_t first_row, int n_in, int n_out, cu_ptr x, cu_ptr y, int post) {
    if (nJ == 64) refuse("job table full", 0);
    df_job *j = &JB[nJ++];
    size_t rb = df_row_bytes(t->type, n_in);
    memset(j, 0, sizeof *j);
    j->x = x; j->y = y;
    /* the rows as the decoder gives them, the same binary32 values: on request, and for coded rows of
       a length the exact form does not cover (the CPU pass takes those through the decoder too) */
    if (DF_IS_GT(t->type) && !df_int_covers(t->type, n_in) && !decode_next) refuse("an edition 3 product the card has no kernel for (GT1_XS and GT2_XS rows of whole blocks only)", 0);   /* L-8 */
    if (t->type != 0 && !df_int_covers(t->type, n_in) && (decode_next || fam(t->type) >= 0)) {
        const uint8_t *d = file_bytes(c, t->data + first_row * rb, (size_t)n_out * rb);
        float *h = (float *)hbuf(1, sizeof(float) * (size_t)n_out * (size_t)n_in);
        for (int r = 0; r < n_out; r++) df_row_decode(t->type, d + (size_t)r * rb, n_in, h + (size_t)r * (size_t)n_in);
        j->w = put(c, h, 4 * (size_t)n_out * (size_t)n_in);
        drop(c, t->data + first_row * rb, (size_t)n_out * rb);
        j->type = 0; j->rb = 4 * n_in;
    } else if (t->type == 8) {
        int i = q8_card(c, t, n_in);
        j->w = q8[i].q + first_row * (size_t)n_in; j->ws = q8[i].sc + 4 * (cu_ptr)(first_row * (size_t)(n_in / 32));
        j->type = 8; j->rb = n_in;
    } else {
        size_t cb = card_row_bytes(t->type, n_in);
        j->pl = place_next && t->type == 23 ? (dptr)(n_in / 256) : 0;
        j->w = tensor(c, t, (int)j->pl) + first_row * cb;
        j->type = t->type; j->rb = (int)cb;
    }
    decode_next = place_next = 0;
    j->q0 = -1;
    if (df_int_covers(j->type, n_in)) j->xq = codes_of(c, x, n_in);
    j->n_in = n_in; j->n_out = n_out; j->row0 = rowsJ; j->post = post;
    j->c = c->g.inv_hc;
    rowsJ += n_out;
    return j;
}
/* The second matrix of a DF_POST_SWIGLU job: same storage type and shape as the first. */
static void second(df_card *c, df_job *j, const df_tensor *t, size_t first_row) {
    if (t->type != j->type) refuse("gate and up weights of different storage types", 0);
    if (t->type == 8) {
        int i = q8_card(c, t, j->n_in);
        j->w2 = q8[i].q + first_row * (size_t)j->rb; j->ws2 = q8[i].sc + 4 * (cu_ptr)(first_row * (size_t)(j->rb / 32));
    } else {
        j->w2 = tensor(c, t, (int)j->pl) + first_row * (size_t)j->rb;
    }
}
static const df_job *jobs_of(const df_card *c, stage_t s) { return (const df_job *)(c->img + (s.jobs - c->slab0)); }
/* a product the tensor-core kernels take: a coded type with codes for its input */
static int mcoded(const df_job *j) { return (j->type == 8 || j->type == 12 || j->type == 13 || j->type == 14 || j->type == 23 || j->type == 1001 || j->type == 1002) && j->xq; }
/* a product k_mvf_b takes in a pass: rows held as binary32 or BF16, no pick */
static int fl32(const df_job *j) { return (j->type == 0 || j->type == 30) && !j->pick; }
/* One launch of the jobs gathered so far. Its kernel is that of the storage family all its jobs
   share; rows held as binary32 ride with any family, except in a few-row (deep) launch. */
static stage_t stage(df_card *c, const char *tag, int deep) {
    size_t off = HEAD_G + sizeof(df_job) * (size_t)c->n_jobs;     /* the table's place in a slot */
    stage_t s = {0};
    s.jobs = c->slab0 + off; s.n = nJ; s.rows = rowsJ; s.deep = deep; s.fam = -2;
    if (deep) s.cnt = room(c, 4 * (size_t)DF_DW * (size_t)((rowsJ + 31) / 32));     /* a run's count, for each of DF_DW slots */
    (void)tag;
    DIAG(s.tag = tag);
    if (c->n_jobs + nJ > c->job_cap) refuse("job tables of a slot full", 0);
    if (!q_carry && !q_group) n_qseen = 0;
    q_carry = 0;
    for (int i = 0; i < nJ; i++) {              /* the first job of the group that reads an input writes its codes */
        int k = 0;
        JB[i].q0 = -1;
        if (!JB[i].xq) continue;
        while (k < n_qseen && !(qseen[k].x == JB[i].x && qseen[k].n == JB[i].n_in)) k++;
        if (k < n_qseen) continue;
        if (n_qseen == 64) refuse("code table of a stage full", 0);
        qseen[n_qseen].x = JB[i].x; qseen[n_qseen].n = JB[i].n_in; n_qseen++;
        JB[i].q0 = s.qw; s.qw += JB[i].n_in / 32;
    }
    memcpy(c->img + off, JB, sizeof(df_job) * (size_t)nJ);
    c->n_jobs += nJ;
    for (int i = 0; i < nJ; i++) {
        if (JB[i].type == 0 && !deep) continue;
        int f = fam(JB[i].type);
        s.fam = s.fam == -2 || s.fam == f ? f : -1;
    }
    if (s.fam == -2) s.fam = -1;
    /* a tensor-core launch takes the stage's rows of a coded type that have codes, no pick and at most
       8192 inputs (a block stages a tile's weights in up to 4 parts of 64 runs); rows held as binary32 or
       BF16 are left to a launch over a table of their own; any other job keeps the stage off it */
    for (int i = 0; i < nJ; i++) {
        s.tiles += (JB[i].n_out + 15) / 16;
        if (JB[i].pick) s.picks++;
        if (mcoded(JB + i) && !JB[i].pick && JB[i].n_in <= 8192) s.m_ok |= 1;
        else if (fl32(JB + i)) { s.riders++; s.ftiles += (JB[i].n_out + DF_FR - 1) / DF_FR; }
        else s.m_ok |= 2;
    }
    s.m_ok = s.m_ok == 1;
    if (s.m_ok && s.riders) {
        if (c->n_jobs + s.riders > c->job_cap) refuse("job tables of a slot full", 0);
        s.rjobs = c->slab0 + HEAD_G + sizeof(df_job) * (size_t)c->n_jobs;
        for (int i = 0; i < nJ; i++) if (fl32(JB + i)) {
            df_job r = JB[i];
            r.row0 = s.rrows; r.q0 = -1; s.rrows += r.n_out;
            memcpy(c->img + HEAD_G + sizeof(df_job) * (size_t)c->n_jobs++, &r, sizeof r);
        }
    }
    nJ = rowsJ = 0;
    return s;
}
/* The jobs gathered so far as one launch per storage family, so each runs the kernel that holds its decoder alone. */
static stages_t stages(df_card *c, const char *tag) {
    static df_job all[64];
    stages_t r;
    int n = nJ, used[64] = {0}, key[64], f0 = -1;
    memcpy(all, JB, sizeof(df_job) * (size_t)n);
    r.n = 0;
    if (!q_carry) n_qseen = 0;
    q_carry = 0; q_group = 1;
    for (int i = 0; i < n; i++) if (f0 < 0 && all[i].type != 0) f0 = fam(all[i].type);
    for (int i = 0; i < n; i++) key[i] = all[i].type == 0 ? f0 : fam(all[i].type);      /* binary32 rows ride with the first family */
    for (int i = 0; i < n; i++) if (!used[i]) {
        nJ = rowsJ = 0;
        for (int k = i; k < n; k++) if (!used[k] && key[k] == key[i]) {
            used[k] = 1; JB[nJ] = all[k]; JB[nJ].row0 = rowsJ; rowsJ += all[k].n_out; nJ++;
        }
        r.s[r.n++] = stage(c, tag, 0);
    }
    q_group = 0;
    return r;
}

/* ---- build ---- */

static void *lookup(df_card *c, const char *name, int variant) {
    if (variant == 2 && !c->mma) return NULL;
    char symbol[24];
    snprintf(symbol, sizeof symbol, "%s%s", name, variant == 4 ? "_t4" : variant == 3 ? "_t" : variant == 2 ? "_m" : variant ? "_b" : "");
    void *fn = variant == 2 ? kfn_m(symbol) : kfn(symbol);
#ifndef DF_INFERENCE
    if (c->n_kn == 160) refuse("kernel table full", 0);
    snprintf(c->kn[c->n_kn].name, sizeof c->kn[0].name, "%s", symbol);
    c->kn[c->n_kn++].fn = fn;
#endif
    return fn;
}
static kern kget(df_card *c, const char *name, const unsigned *bx, int twin) {
    kern k = {NULL, NULL, NULL, bx, 0, NULL, 0, NULL};
    k.f = lookup(c, name, 0);
    if (twin >= 1) k.b = lookup(c, name, 1);
    if (twin >= 2) k.m = lookup(c, name, 2);
    return k;
}
static void *kget_m(df_card *c, const char *name) {
    return lookup(c, name, 2);
}
/* Slot b's df_dev and job tables: slot 0's, with every address that lies in slot 0 moved b slots on. */
static void slots_up(df_card *c) {
    size_t used = HEAD_G + sizeof(df_job) * (size_t)c->n_jobs, nd = offsetof(df_dev, E) / sizeof(dptr), nj = offsetof(df_job, type) / sizeof(dptr);
    uint8_t *im = (uint8_t *)xalloc(used, 1);
    for (int b = 0; b < c->n_slot; b++) {
        memcpy(im, c->img, used);
        for (size_t k = 0; k < nd + (size_t)c->n_jobs * nj; k++) {
            /* the addresses: the first nd fields of the df_dev, the first nj fields of every job */
            uint8_t *q = k < nd ? im + k * sizeof(dptr) : im + HEAD_G + (k - nd) / nj * sizeof(df_job) + (k - nd) % nj * sizeof(dptr);
            dptr v;
            memcpy(&v, q, sizeof v);
            if (v >= c->slab0 && v < c->slab0 + c->slab) { v += (dptr)b * c->slab; memcpy(q, &v, sizeof v); }
        }
        htod(c->slab0 + (cu_ptr)b * c->slab, im, used);
    }
    free(im);
}

#ifdef DF_EXPERT_TIER
#include "df_tier_host.h"
#endif

df_card *df_card_new(const df_model *m, int n_ctx, const char *ptx_path, char *name, int cap, uint8_t ptx_sha[32]) {
    df_card *c = (df_card *)xalloc(1, sizeof *c);
    upt.t0 = tick();
    (void)ptx_sha;
    char *ptx = NULL;
    size_t n = 0;
#ifndef DF_EMU
    FILE *f = fopen(ptx_path, "rb");
    if (!f) refuse(ptx_path, 0);
    fseek(f, 0, SEEK_END); n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    ptx = (char *)malloc(n + 1);
    if (!ptx || fread(ptx, 1, n, f) != n) refuse("read PTX", 0);
    ptx[n] = 0;
    fclose(f);
    if (ptx_sha) DIAG(df_sha256(ptx, n, ptx_sha));
    open_driver(NULL, 0, name, cap);
    fwd_mod = load_module(ptx);
    free(ptx);
    fwd80_mod = NULL;
    if (opt_tensor && dev_attr(75) >= 8) {      /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR; the file beside the first: name.ptx -> name80.ptx */
        size_t pl = strlen(ptx_path);
        char *p80 = (char *)xalloc(pl + 3, 1);
        memcpy(p80, ptx_path, pl);
        if (pl > 4 && !strcmp(ptx_path + pl - 4, ".ptx")) memcpy(p80 + pl - 4, "80.ptx", 7);
        if ((f = fopen(p80, "rb"))) {
            fseek(f, 0, SEEK_END); n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
            ptx = (char *)malloc(n + 1);
            if (!ptx || fread(ptx, 1, n, f) != n) refuse("read PTX", 0);
            ptx[n] = 0;
            fclose(f);
            DIAG(df_sha256(ptx, n, c->sha80));
            DIAG(jit_regs = opt_regs);
            fwd80_mod = load_module(ptx);
            DIAG(jit_regs = 0);
            free(ptx);
        }
        free(p80);
    }
    c->mma = fwd80_mod != NULL;
#else
    (void)ptx_path;
    if (ptx_sha) DIAG(df_sha256("", 0, ptx_sha));
    open_driver(ptx, n, name, cap);
    c->mma = opt_tensor;
#endif
    {   /* the cache format of the module (its k_kv<N> entry) and of the host agree */
        int mk = kfind("k_kv16") ? 16 : kfind("k_kv8") ? 8 : kfind("k_kv3") ? 3 : 0;
        if (mk != opt_kv) refuse("the kernels' cache format (DF_KV) differs from --kv", 0);
    }
    /* the kernels fix two shapes: RoPE pairs (s, s + 32), and vectors of at least 64 under it */
    if (m->n_rot != 64 || m->head_dim < 64 || m->head_dim % 32 || m->head_dim > 256 || m->n_head > 8 * m->n_head_kv || m->idx_dim < 64 || m->n_used > 32 || m->n_expert > 256 || m->ssm_state > 32 * DF_GQ || m->ssm_conv_k > 4 || m->kpool > 32 ||
        m->n_head_kv < 1 || m->n_head % m->n_head_kv || m->n_head / m->n_head_kv > DF_QR) refuse("model shape outside the card kernels", 0);

    int E = m->n_embd, hc = m->hc, hcd = hc * E, lr = m->hc_lr, hd = m->head_dim, nh = m->n_head, nkv = m->n_head_kv;
    int S = m->ssm_state, kd = S * m->ssm_k_heads, vd = S * m->ssm_v_heads, cd = 2 * kd + vd, U = m->n_used, F = m->n_ff_exp, Fs = m->n_ff_shexp;
    int id = m->idx_dim, ih = m->idx_heads, max_sel = m->idx_top_k + m->kpool, n_pool = n_ctx / m->kpool + 1;
    /* a holds QKV and its gate, the embedding keys or the router scores.
       b holds the recurrent output or the embedding values. c holds the convolution. */
    size_t na = (size_t)cd + vd;
    if (na < (size_t)hcd) na = (size_t)hcd;
    if (na < (size_t)m->n_expert) na = (size_t)m->n_expert;
    c->last_only = opt_last;
    /* Draft verification requires every position's logits. */
    const int draft = m->mtp && !c->last_only;
    c->m = m; c->n_ctx = n_ctx; c->rope_pos = -1;
    if (opt_host_release) {     /* the tables the host reads a row of per position stay mapped: no read-around */
        df_gguf_random(m->tok_embd->data, m->tok_embd->bytes);
        if (m->ple_table) df_gguf_random(m->ple_table->data, m->ple_table->bytes);
    }
    c->tok = (int32_t *)xalloc((size_t)n_ctx, sizeof(int32_t));
    c->rp = (int32_t *)xalloc((size_t)n_ctx * 3, sizeof(int32_t));
    c->host = (float *)host_alloc(sizeof(float) * ((size_t)hcd + (size_t)E + 128 + DF_ST_N));
    c->logits = (float *)host_alloc(sizeof(float) * (size_t)m->n_vocab);

    df_dev *g = &c->g;
    /* Within each slot, the layer schedule completes the n-gram block, then
       either linear or sparse attention, then the FFN. Only the largest of these
       temporary layouts needs space. Keep all inputs, mixer state and codes separate. */
#define SLOT_COMMON(X) \
    X(res, (size_t)hcd + (size_t)E + 128 + DF_ST_N) X(xn, hcd) X(lo, lr) X(inj, hc) X(cur, E) \
    X(logits, c->last_only ? 0 : m->n_vocab) X(injw, hc) X(qa, qa_floats)
#define SLOT_AB(X) X(a, na) X(b, vd > E ? vd : E)
#define SLOT_CONV(X) X(c, cd) X(beta, m->ssm_v_heads) X(eg, m->ssm_v_heads)
#define SLOT_PLE(X) X(gated, hcd) X(nrm, hcd)
#define SLOT_FFN(X) X(g, (size_t)U * F + Fs) X(pick, U) X(pw, U) X(sg, 1) X(dn, opt_slots > 1 ? (size_t)U * E : 1)
#define SLOT_QSA(X) \
    X(qf, (size_t)2 * hd * nh) X(kv, (size_t)hd * nkv * (opt_kv ? 2 : 1) + (opt_kv ? (size_t)id : 0)) X(qh, (size_t)hd * nh) \
    X(qi, (size_t)ih * id) X(att, (size_t)hd * nh) X(cells, max_sel)
#define SLOT_SELECT(X) X(sd, (size_t)ih * n_pool) X(score, n_pool) X(sel, n_pool)
#define SLOT_WEIGHTS(X) X(lg, (size_t)nh * max_sel)
    /* At most one code record each for xn, lo, cur, in, xr, att, b, the U
       routed and one shared FFN vectors, and hc draft pairs. Each needs 40
       bytes per 32 elements and up to 255 bytes of alignment (codes_of). */
    size_t elems = (size_t)hcd + lr + (m->gt ? 3 : 2) * (size_t)E + (size_t)hd * nh + vd
                 + (size_t)U * F + Fs + (draft ? 2 * (size_t)hcd : 0);
    size_t qa_floats = (elems * 5 + 15) / 16 + 64 * (8 + (size_t)U + (draft ? (size_t)hc : 0));
    n_qreg = 0; qa_used = 0; qa_cap = 4 * qa_floats;
    c->n_slot = opt_slots;
#ifdef DF_INFERENCE
    /* Only the default chat and generation batch is elastic. Keep diagnostic
       batch requests exact. A full cache competes with the prompt workspace. */
    if (m->gt && c->last_only) {
        size_t available, total;
        dev_mem(&available, &total);
        if (total && (available >> 20) < 17 * 1024) {
            int limit = n_ctx <= 8192 ? 512 : 128;
            if (c->n_slot > limit) c->n_slot = limit;
        }
    }
#endif
    c->job_cap = (m->n_layer + draft) * 48 + 8 + (draft ? hc + 2 : 0);
    c->host_all = (float *)host_alloc(sizeof(float) * ((size_t)hcd + (size_t)E + 128 + DF_ST_N) * (size_t)c->n_slot);
    c->stage = floats(c, ((size_t)hcd + (size_t)E + 128 + DF_ST_N) * (size_t)c->n_slot);
    c->head = HEAD_G + sizeof(df_job) * (size_t)c->job_cap;
    c->img = (uint8_t *)xalloc(c->head, 1);
    {
        size_t off = (c->head + 255) & ~(size_t)255;
#define X(f, n) g->f = off; off += (4 * (size_t)(n) + 255) & ~(size_t)255;
        SLOT_COMMON(X)
        size_t scratch = off;
        SLOT_AB(X)
        size_t ab = off;
        SLOT_CONV(X)
        size_t end = off;
        off = ab;
        SLOT_PLE(X)
        if (off > end) end = off;
        off = ab;
        SLOT_FFN(X)
        if (off > end) end = off;
        off = scratch;
        SLOT_QSA(X)
        size_t scores = off;
        SLOT_SELECT(X)
        if (off > end) end = off;
        /* The cell list remains live, the scores and ranks do not. Softmax
           finishes reading each logit before replacing it in the same lane. */
        off = scores;
        SLOT_WEIGHTS(X)
        if (off < end) off = end;
#undef X
        c->xr = m->gt ? off : 0; off += m->gt ? (4 * (size_t)E + 255) & ~(size_t)255 : 0;
        c->mp = draft ? off : 0; off += draft ? (8 * (size_t)hcd + 255) & ~(size_t)255 : 0;
        c->slab = (off + 4095) & ~(size_t)4095;
        c->slab0 = dev_alloc((size_t)c->n_slot * c->slab);
        dev_zero(c->slab0, (size_t)c->n_slot * c->slab);
        DIAG(c->bytes += (size_t)c->n_slot * c->slab);
#define X(f, n) g->f += c->slab0;
        SLOT_COMMON(X) SLOT_AB(X) SLOT_CONV(X) SLOT_PLE(X) SLOT_FFN(X)
        SLOT_QSA(X) SLOT_SELECT(X) SLOT_WEIGHTS(X)
#undef X
#undef SLOT_COMMON
#undef SLOT_AB
#undef SLOT_CONV
#undef SLOT_PLE
#undef SLOT_FFN
#undef SLOT_QSA
#undef SLOT_SELECT
#undef SLOT_WEIGHTS
        g->aw = g->lg;
        if (m->gt) c->xr += c->slab0;
        if (draft) c->mp += c->slab0;
    }
    g->in = g->res + 4 * (cu_ptr)hcd;
    c->step = g->in + 4 * (cu_ptr)(E + 128);
    /* slots_up moves only addresses inside the first slot. */
    if (c->last_only) g->logits = floats(c, (size_t)m->n_vocab);
    g->flag = room(c, 4);
    g->E = E; g->hc = hc; g->lr = lr; g->n_head = nh; g->n_head_kv = nkv; g->head_dim = hd;
    g->n_expert = m->n_expert; g->n_used = U; g->F = F; g->Fs = Fs;
    g->idx_heads = ih; g->idx_dim = id; g->kpool = m->kpool; g->max_sel = max_sel; g->n_pool = n_pool;
    g->S = S; g->nk = m->ssm_k_heads; g->nvh = m->ssm_v_heads; g->dc = m->ssm_conv_k;
    g->ple_kern = m->ple_kern; g->ple_ngram = m->ple_ngram;
    /* constants, each by the expression df_model.c uses */
    g->eps = m->eps; g->kq_scale = m->kq_scale; g->expert_scale = m->expert_scale;
    g->inv_hc = 1.0f / (float)hc; g->isn = 1.0f / sqrtf((float)S); g->epsn = m->eps / (float)S;
    g->idx_w = 1.0f / sqrtf((float)id); g->ik = 1.0f / (float)m->kpool; g->isq = 1.0f / sqrtf((float)E);
    c->G = c->slab0;
    {   /* the recurrent state's region: each part rounded up to 256 bytes, as room gives them */
        size_t n = 0;
        for (int il = 0; il < m->n_layer; il++) if (m->recr[il])
            n += ((4 * (size_t)(m->ssm_conv_k - 1) * cd + 255) & ~(size_t)255) + ((4 * (size_t)m->ssm_v_heads * S * S + 255) & ~(size_t)255);
        if (m->ple_layer >= 0) n += (4 * (size_t)((m->ple_kern - 1) * m->ple_ngram) * hcd + 255) & ~(size_t)255;
        c->rec_n = n;
        c->rec = room(c, n);
    }
    size_t rec_off = 0;
#ifdef DF_EXPERT_TIER
    tier_open(c);
#endif

    for (int il = 0; il < m->n_layer + draft; il++) {
        const df_layer *y = &m->L[il];
        clayer *L = &c->L[il];
        df_dlayer d;
        df_job *j;
        memset(&d, 0, sizeof d);
        for (int b = 0; b < 2; b++) {
            L->hc_norm[b] = d.hc_norm[b] = fvec(c, y->hc_norm[b], (size_t)hcd);
            if (y->hc_down_inject[b]) {
                decode_next = opt_f32_down; job(c, y->hc_down_inject[b], 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
                decode_next = opt_f32_down; job(c, y->hc_down_inject[b], (size_t)lr, hcd, hc, g->xn, g->inj, DF_POST_SCALE);
            } else {
                decode_next = opt_f32_down; job(c, y->hc_down[b], 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
                decode_next = opt_f32_down; job(c, y->hc_inject[b], 0, hcd, hc, g->xn, g->inj, DF_POST_SCALE);
            }
            L->down[b] = stage(c, "down", 1);
            j = job(c, y->hc_up[b], 0, lr, hcd, g->lo, 0, DF_POST_GATE); j->aux = g->xn;
            L->up[b] = stage(c, "up", 0);
        }
        if (!m->recr[il]) {
            d.q_norm = fvec(c, y->q_norm, (size_t)hd); d.k_norm = fvec(c, y->k_norm, (size_t)hd);
            d.idx_q_norm = fvec(c, y->idx_q_norm, (size_t)id); d.idx_k_norm = fvec(c, y->idx_k_norm, (size_t)id);
            const size_t ncv = (size_t)n_ctx * (size_t)(nkv * hd);    /* values of the K cache, and of the V cache */
            if (!opt_kv) { d.kc = floats(c, ncv); d.vc = floats(c, ncv); }
            else {      /* --kv: integer codes (2 bytes a value for 16, else 1) and an exponent byte a run of 32 */
                d.kc = room(c, (opt_kv == 16 ? 2 : 1) * ncv); d.vc = room(c, (opt_kv == 16 ? 2 : 1) * ncv);
                d.ks = room(c, ncv / 32); d.vs = room(c, ncv / 32);
            }
            const size_t cb = !opt_kv ? 4 : opt_kv == 16 ? 2 : 1;      /* bytes of a cached value */
            if (!opt_kv) d.ir = floats(c, (size_t)n_ctx * (size_t)id);
            else { d.ir = room(c, cb * (size_t)n_ctx * (size_t)id); d.is = room(c, (size_t)n_ctx * (size_t)id / 32); }
            d.ip = floats(c, (size_t)n_pool * (size_t)id);
            L->pc[0] = d.kc; L->pc[1] = d.vc; L->pc[2] = d.ir; L->pc[3] = d.ip; L->pc[4] = d.ks; L->pc[5] = d.vs; L->pc[6] = d.is;
            c->pc_row[0] = c->pc_row[1] = cb * (size_t)(nkv * hd); c->pc_row[2] = cb * (size_t)id; c->pc_row[3] = 4 * (size_t)id;
            c->pc_row[4] = c->pc_row[5] = opt_kv ? (size_t)(nkv * hd) / 32 : 0; c->pc_row[6] = opt_kv ? (size_t)id / 32 : 0;
            /* the small products of a stage are held as binary32 (the decoder's values), so they
               ride in the launch of its large product whatever that one's storage type */
            if (opt_kv) { decode_next = 1; job(c, y->idx_k, 0, E, id, g->cur, g->kv + 8 * (cu_ptr)(hd * nkv), DF_POST_NONE); }   /* k_qsa_norm stores it */
            else { decode_next = 1; j = job(c, y->idx_k, 0, E, id, g->cur, d.ir, DF_POST_NONE); j->y_step = id; }
            job(c, y->wq, 0, E, 2 * hd * nh, g->cur, g->qf, DF_POST_NONE);
            job(c, y->wk, 0, E, hd * nkv, g->cur, g->kv, DF_POST_NONE);
            if (opt_kv) job(c, y->wv, 0, E, hd * nkv, g->cur, g->kv + 4 * (cu_ptr)(hd * nkv), DF_POST_NONE);    /* k_qsa_norm stores it */
            else { j = job(c, y->wv, 0, E, hd * nkv, g->cur, d.vc, DF_POST_NONE); j->y_step = nkv * hd; }
            decode_next = 1; job(c, y->idx_q, 0, E, ih * id, g->cur, g->qi, DF_POST_NONE);
            L->attn_in = stages(c, "attn_in");
            job(c, y->wo, 0, hd * nh, E, g->att, g->cur, DF_POST_NONE);
            L->attn_out = stage(c, "attn_out", 0);
        } else {
            int nvh = m->ssm_v_heads;
            cu_ptr dt = fvec(c, y->ssm_dt, (size_t)nvh), sa = fvec(c, y->ssm_a, (size_t)nvh);
            d.ssm_conv = fvec(c, y->ssm_conv, (size_t)m->ssm_conv_k * cd); d.ssm_norm = fvec(c, y->ssm_norm, (size_t)S);
            d.cs = carve(c, &rec_off, (size_t)(m->ssm_conv_k - 1) * (size_t)cd); d.st = carve(c, &rec_off, (size_t)nvh * S * S);
            if (y->wqkv_z) job(c, y->wqkv_z, 0, E, cd + vd, g->cur, g->a, DF_POST_NONE);
            else {
                job(c, y->wqkv, 0, E, cd, g->cur, g->a, DF_POST_NONE);
                job(c, y->wqkv_gate, 0, E, vd, g->cur, g->a + 4 * (cu_ptr)cd, DF_POST_NONE);
            }
            const df_tensor *tb = y->ssm_ba ? y->ssm_ba : y->ssm_beta, *ta = y->ssm_ba ? y->ssm_ba : y->ssm_alpha;
            decode_next = 1; job(c, tb, 0, E, nvh, g->cur, g->beta, DF_POST_SIGMOID);
            decode_next = 1; j = job(c, ta, y->ssm_ba ? (size_t)nvh : 0, E, nvh, g->cur, g->eg, DF_POST_DECAY); j->aux = dt; j->aux2 = sa;
            L->attn_in = stages(c, "attn_in");
            job(c, y->ssm_out, 0, vd, E, g->b, g->cur, DF_POST_NONE);
            L->attn_out = stage(c, "attn_out", 0);
        }
        if (il == m->ple_layer) {
            d.ple_norm_key = fvec(c, y->ple_norm_key, (size_t)hcd); d.ple_norm_query = fvec(c, y->ple_norm_query, (size_t)hcd);
            d.ple_norm_conv = fvec(c, y->ple_norm_conv, (size_t)hcd); d.ple_conv = fvec(c, y->ple_conv, (size_t)m->ple_kern * hcd);
            d.ph = carve(c, &rec_off, (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd);
            job(c, y->ple_key, 0, E, hcd, g->in, g->a, DF_POST_NONE);
            job(c, y->ple_value, 0, E, E, g->in, g->b, DF_POST_NONE);
            L->ple_in = stage(c, "ple_in", 0);
        }
        /* FFN: router and the shared expert's inputs; then the picked experts, rows chosen on the card */
        decode_next = 1; job(c, y->gate_inp, 0, E, m->n_expert, g->cur, g->a, DF_POST_NONE);
        j = job(c, y->gate_shexp, 0, E, Fs, g->cur, g->g + 4 * (cu_ptr)(U * F), DF_POST_SWIGLU);
        second(c, j, y->up_shexp, 0);
        decode_next = 1; job(c, y->gate_inp_shexp, 0, E, 1, g->cur, g->sg, DF_POST_SIGMOID);
        L->ffn_in = stages(c, "ffn_in");
        for (int a = 0; a < U; a++) {
            const df_tensor *tg = y->gate_up_exps ? y->gate_up_exps : y->gate_exps, *tu = y->gate_up_exps ? y->gate_up_exps : y->up_exps;
            int per = y->gate_up_exps ? 2 * F : F;
            place_next = opt_place; j = job(c, tg, 0, E, F, y->rot_in ? c->xr : g->cur, g->g + 4 * (cu_ptr)(a * F), DF_POST_SWIGLU);
            j->pick = g->pick; j->pick_i = a; j->pick_rows = per;
#ifdef DF_EXPERT_TIER
            if (il<40) j->aux=c->tier_data[il]+offsetof(df_tier,gates);
#endif
            second(c, j, tu, y->gate_up_exps ? (size_t)F : 0);
        }
        q_carry = !y->rot_in;   /* the stage before (ffn_in) read cur, and nothing writes it in between; H_64 cur has codes of its own */
        L->ffn_exp = stage(c, "ffn_exp", 0);
        L->rot_in = y->rot_in; L->rot_mid = y->rot_mid;
        for (int a = 0; a < U; a++) {
            j = job(c, y->down_exps, 0, F, E, g->g + 4 * (cu_ptr)(a * F), 0, DF_POST_NONE);
            j->pick = g->pick; j->pick_i = a; j->pick_rows = E;
#ifdef DF_EXPERT_TIER
            if (il<40) j->aux=c->tier_data[il]+offsetof(df_tier,downs);
#endif
        }
        job(c, y->down_shexp, 0, Fs, E, g->g + 4 * (cu_ptr)(U * F), 0, DF_POST_NONE);
        L->down_qk8 = fam(y->down_exps->type) == 12 && y->down_shexp->type == 8;
        L->down_gt8 = fam(y->down_exps->type) == 1001 && y->down_shexp->type == 8;
        L->down_gt = fam(y->down_exps->type) == 1001;
        L->ffn_down = stage(c, "ffn_down", 0);
#ifdef DF_TIER_DIRECT
        if (il<40) {
            const df_job *a=jobs_of(c,L->ffn_exp),*b=jobs_of(c,L->ffn_down);
            for (int u=0;u<8;u++) {
                if (a[u].xq!=a->xq || a[u].y!=a->y+2048u*u || b[u].xq!=b->xq+768u*u ||
                    a[u].w!=a->w || a[u].w2!=a->w2 || b[u].w!=b->w || b[u].rb!=232)
                    refuse("unexpected GT1 code or row layout",il);
            }
        }
#endif
        L->ffn_m = U > 0;
        for (int a = 0; a < U; a++) L->ffn_m &= mcoded(jobs_of(c, L->ffn_exp) + a) && mcoded(jobs_of(c, L->ffn_down) + a);
        L->ffn_m &= mcoded(jobs_of(c, L->ffn_down) + U);
        L->L = put(c, &d, sizeof d);
    }
    c->head_norm = fvec(c, m->head_norm, (size_t)hcd);
    decode_next = opt_f32_down; job(c, m->head_down, 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
    c->head_down = stage(c, "head_down", 1);
    { df_job *j = job(c, m->head_up, 0, lr, hcd, g->lo, 0, DF_POST_GATE); j->aux = g->xn; }
    c->head_up = stage(c, "head_up", 0);
    job(c, m->output, 0, E, m->n_vocab, g->cur, g->logits, DF_POST_NONE);
    c->head_out = stage(c, "head_out", 0);
    if (draft) {   /* the MTP block's own products: eh_proj stream by stream, its head mixer; the output is the trunk's */
        c->mtp_hnorm = fvec(c, m->mtp_hnorm, (size_t)hcd); c->mtp_enorm = fvec(c, m->mtp_enorm, (size_t)E);
        c->mtp_head_norm = fvec(c, m->mtp_head_norm, (size_t)hcd);
        for (int s = 0; s < hc; s++) job(c, m->mtp_eh, 0, 2 * E, E, c->mp + 8 * (cu_ptr)E * (cu_ptr)s, g->res + 4 * (cu_ptr)E * (cu_ptr)s, DF_POST_NONE);
        c->mtp_eh = stage(c, "mtp_eh", 0);
        decode_next = opt_f32_down; job(c, m->mtp_head_down, 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
        c->mtp_down = stage(c, "mtp_head_down", 1);
        { df_job *j = job(c, m->mtp_head_up, 0, lr, hcd, g->lo, 0, DF_POST_GATE); j->aux = g->xn; }
        c->mtp_up = stage(c, "mtp_head_up", 0);
    }
    /* Keep the last residual streams in the common checkpoint format. */
    if (m->mtp) c->mh = floats(c, (size_t)hcd);

#define K(name, bx) c->name = kget(c, #name, &bx, 1)
#define KM(name, bx) c->name = kget(c, #name, &bx, 2)
#ifdef DF_PACKED_EXPERT
    /* The compact grid needs eight positions per warp. A distinct
       symbol rejects modules that encode only one position per warp. */
    K(k_act32, BXW);
    c->k_act32.m = kget_m(c, "k_act32_x8");
#else
    KM(k_act32, BXW);
#endif
    KM(k_mv, BXF); KM(k_mv_q8, BXF); KM(k_mv_qk, BXF); K(k_mv_q6, BXW); KM(k_mv_iq4, BXF); K(k_mv_deep, BXD); K(k_mv_q8_deep, BXD);
    KM(k_out_res, BXF); KM(k_out_res_q8, BXF); K(k_ffn_out, BXF); K(k_ffn_out_qk8, BXF);
    K(k_rms, BXW); KM(k_up_mix, BXW); KM(k_up_mix_q6, BXW); K(k_finite, BXW); K(k_gdn_conv, BXW); K(k_gdn_ab, BXW);
#ifdef DF_PACKED
    c->k_gdn_norm = kget(c, "k_gdn_norm_code", &BXW, 1);
    c->k_route = kget(c, "k_route_group", &BXW, 1);
#else
    K(k_gdn_norm, BXW); K(k_route, BXW);
#endif
    K(k_softmax, BXW); K(k_qsa_norm, BXW); K(k_qsa_pool, BXW); K(k_qsa_dot, BXW); K(k_qsa_score, BXW); K(k_qsa_rank, BXW); K(k_qsa_top, BX32W); K(k_qsa_cells, BXW);
#ifdef DF_QSA_COMPACT
    K(k_qsa_keep, BX32W);
#endif
#if defined(DF_QSA_JOINT) && defined(DF_PACKED)
    c->f_qsa_joint=kfn("k_qsa_joint_b");
#endif
    K(k_qsa_logit, BXW);
#ifdef DF_PACKED_QSA
    /* Different entry names prevent a host and a module with different grids from running together. */
    c->k_qsa_val = kget(c, "k_qsa_val4", &BXW, 1);
#else
    K(k_qsa_val, BXW);
#endif
    K(k_ple_gate, BXW);
    if (m->gt) { K(k_fwht64, BXW); K(k_act64r, BXW); K(k_mv_gt, BXF); K(k_ffn_out_gt8, BXF); }
#define KT(name, bit) c->name.t = lookup(c, #name, 3), c->name.t4 = lookup(c, #name, 4), c->name.tk = bit
    KT(k_mv, 1); KT(k_mv_q8, 2); KT(k_mv_qk, 4); KT(k_mv_q6, 8); KT(k_mv_iq4, 16); KT(k_out_res, 32); KT(k_out_res_q8, 64);
#undef K
#undef KM
#undef KT
    c->k_ple_conv = kget(c, "k_ple_conv", &BXW, 1);
    c->f_ple_hist_b = kget(c, "k_ple_hist_b", &BXW, 0).f;
    c->f_in_b = kget(c, "k_in_b", &BXW, 0).f;
    c->f_gdn_hist_b = kget(c, "k_gdn_hist_b", &BXW, 0).f;
    c->f_gdn_ab_w = kget(c, "k_gdn_ab_w", &BXW, 0).f;
    c->f_mvf_b = kget(c, "k_mvf_b", &BXW, 0).f;
    c->f_qsa_valc = kget(c, "k_qsa_valc", &BXW, 0).f;
    c->f_softmax1 = kget(c, "k_softmax1", &BXW, 0).f;
    c->f_qsa_logit_s = kget(c, "k_qsa_logit_s", &BXW, 0).f;
    if (m->mtp) { c->f_copy = kget(c, "k_copy", &BXW, 0).f; c->f_mtp_pair = kget(c, "k_mtp_pair_b", &BXW, 0).f; }
    c->f_am_part = kget(c, "k_am_part", &BXW, 0).f; c->f_am_pick = kget(c, "k_am_pick", &BXW, 0).f;
    c->am = floats(c, 2 * (size_t)DF_AM_W * (DF_MTP_MAX + 1)); c->am_tok = floats(c, DF_MTP_MAX + 1);
    c->f_ffn_cnt = kget_m(c, "k_ffn_cnt");
#ifdef DF_TIER_GROUP
    c->f_ffn_grp = kget_m(c, "k_tier_grp");
#else
    c->f_ffn_grp = kget_m(c, "k_ffn_grp");
#endif
    c->f_ffx = kget_m(c, "k_ffx"); c->f_ffd = kget_m(c, "k_ffd");
#ifdef DF_PACKED_EXPERT
    c->f_ff_pack = kget_m(c, "k_ff_pack");
    c->f_ffx_iq4 = kget_m(c, "k_ffx_iq4_packed"); c->f_ffd_qk = kget_m(c, "k_ffd_qk_packed");
    if (m->gt) { c->f_ff_pack_gt = kget_m(c, "k_ff_pack_gt"); c->f_ffx_gt = kget_m(c, "k_ffx_gt_packed"); c->f_ffd_gt = kget_m(c, "k_ffd_gt_packed"); }
#else
    c->f_ffx_iq4 = kget_m(c, "k_ffx_iq4"); c->f_ffd_qk = kget_m(c, "k_ffd_qk");
#endif
    c->k_ffn_mix.m = kget_m(c, "k_ffn_mix"); c->k_ffn_mix_q8.m = kget_m(c, "k_ffn_mix_q8"); c->k_ffn_mix.bx = c->k_ffn_mix_q8.bx = &BXF;
    /* The tensor-core layout can use the exact span registered by codes_of. */
    c->qcap = qa_used;
    if (c->mma && c->n_slot > 1) {
        c->pq = room(c, (size_t)((c->n_slot + 31) / 32) * 32 * c->qcap);
        c->cnt = room(c, 4 * 33 * (size_t)m->n_expert); c->perm = room(c, 4 * (size_t)c->n_slot * (size_t)U);
        const size_t groups = ((size_t)c->n_slot * (size_t)U + 31) / 32 + (size_t)m->n_expert;
        c->grp = room(c, 12 * groups);
#ifdef DF_PACKED_EXPERT
        /* Gate and up use 64 runs per group. Down reuses the same space for 16. */
        if (E == 2048 || F == 512) c->group_codes = room(c, groups * (E == 2048 ? 64 * 1152 : 16 * 1280));
#endif
    }
    memcpy(c->img, g, sizeof *g);
    slots_up(c);
    wait_all();
    c->k_up_mix.bar = fits(c->k_up_mix.f, BX32W) | fits(c->k_up_mix.b, BX32W) << 1;
    c->k_up_mix_q6.bar = fits(c->k_up_mix_q6.f, BX32W) | fits(c->k_up_mix_q6.b, BX32W) << 1;
    if (m->gt_card_check) banks_checked(c);
    bankbuf_free();
    hbuf_free();
    DIAG(if (upt.bytes) printf("load split: card %.2f s, expert banks %.2f GB in %.2f s (read waits %.2f s, checks %.2f s, copies %.2f s), the rest %.2f s\n",
                               tick() - upt.t0, (double)upt.bytes / 1e9, upt.bank, upt.rd, upt.chk, upt.cp, tick() - upt.t0 - upt.bank));
    return c;
}

void df_card_free(df_card *c) {     /* card memory goes with the process */
    if (!c) return;
#ifdef DF_EXPERT_TIER
    wait_all();
#ifdef DF_TIER_PIPE
    if (c->tier_stream) {
        for (int i=0;i<3;i++) c->tier_drop_event(c->tier_ready[i]);
        c->tier_drop_stream(c->tier_stream);
    }
#endif
    for (int i=0;i<40;i++) pin_free(c->tier_host[i]);
#endif
    DIAG(free(c->trace_buf));
    free(c->ck_host); free(c->ck_pos);
    free(c->tok); free(c->rp); free(c->img); free(c);
    n_seen = n_q8 = n_qreg = 0;
}
float *df_card_logits(df_card *c) { return c->logits; }
#ifndef DF_INFERENCE
void df_card_trace(df_card *c, df_layer_fn fn, void *user) {
    if (fn && !c->trace_buf) c->trace_buf = (float *)xalloc((size_t)c->g.hc * (size_t)c->g.E, sizeof(float));
    c->trace = fn; c->trace_user = user;
}
void df_card_profile(df_card *c, int on) { c->profile = on; }
#endif
int df_card_options(int block, int block_wide, int block_deep, int f32_down, int par, int fuse) {
    if (block < 32 || block > 1024 || block % 32 || block_deep < 32 || block_deep > 1024 || block_deep % 32) return 1;
    if (block_wide < 32 || block_wide > 512 || block_wide % 32) return 1;     /* at 1024 the driver refuses the graph (701) */
    BXF = (unsigned)block; BXW = (unsigned)block_wide; BXD = (unsigned)block_deep; opt_f32_down = f32_down; opt_par = par; opt_fuse = fuse;
    return 0;
}
int df_card_slots(int n) {
    if (n < 1 || n > 1024) return 1;
    opt_slots = n; opt_last = 0;
    return 0;
}
int df_card_last_slots(int n) {
    if (n < 1 || n > 2048) return 1;
    opt_slots = n; opt_last = 1;
    return 0;
}
int df_card_place(int on) { opt_place = on != 0; return on != 0 && on != 1; }
int df_card_kv(int fmt) { opt_kv = fmt; return fmt != 0 && fmt != 16 && fmt != 8 && fmt != 3; }
int df_card_host_release(int on) { opt_host_release = on != 0; return on != 0 && on != 1; }
size_t df_card_host_released(void) { return host_released; }
#ifndef DF_INFERENCE
int df_card_regs(int n) { opt_regs = n; return n < 0 || n > 255; }
#endif
int df_card_tensor(int on) {
    if (on != 0 && on != 1) return 1;
    opt_tensor = on;
    return 0;
}
int df_card_mma_min(int n) { if (n < 1 || n > 4096) return 1; opt_mma_min = n; return 0; }
int df_card_short(int n) { if (n < 0 || n > 8) return 1; opt_short = n; return 0; }
int df_card_short_kinds(int bits) { if (bits < 0 || bits > 127) return 1; opt_short_kinds = bits; return 0; }
int df_card_attn(int bits) { if (bits < 0 || bits > 7) return 1; opt_attn = bits; return 0; }
#ifndef DF_INFERENCE
int df_card_tensor_on(const df_card *c, uint8_t sha[32]) {
    if (c->mma) memcpy(sha, c->sha80, 32);
    return c->mma;
}
void df_card_kernel_times(df_card *c, int on) { c->kprof = on; }
#endif
int df_card_graph(df_card *c, int on) {
    c->graph = 0;
    if (!on) return 0;
    if (graph_open()) return 1;
    c->graph = 1; DIAG(c->sms = dev_sm_count());
    return 0;
}
#ifndef DF_INFERENCE
int df_card_dry(df_card *c, const char *probe_ptx) {
#ifdef DF_EMU
    (void)c; (void)probe_ptx;
    return 1;
#else
    const char *only = getenv("DF_NOP");
    c->f_nop = function_in(load_module(probe_ptx), "p_nop");
    c->nop_arg = room(c, 64);
    c->dry = only && *only ? 2 : 1;
    c->nop_only = only;
    return 0;
#endif
}
#endif

/* ---- launches ---- */

static cu_ptr at(const df_card *c, cu_ptr p) { return p + c->so; }     /* an address of slot 0, in the first slot of the running launches */

#if !defined(DF_INFERENCE) && !defined(DF_EMU)
/* fn is one of the kernels DF_NOP names */
static int nop_named(const df_card *c, void *fn) {
    for (int k = 0; k < c->n_kn; k++) if (c->kn[k].fn == fn) {
        const size_t n = strlen(c->kn[k].name);
        for (const char *q = c->nop_only; (q = strstr(q, c->kn[k].name)); q += n)
            if ((q == c->nop_only || q[-1] == ',') && (q[n] == ',' || !q[n])) return 1;
    }
    return 0;
}
#endif
static void fire(df_card *c, void *fn, size_t threads, unsigned bx, void **p) {
    c->qx = 0;
#ifndef DF_INFERENCE
    c->launches++;
#ifndef DF_EMU
    const char *tag = c->tag;
    void *np[] = {&c->nop_arg};
    void *real = fn;
    if (c->dry == 1 || (c->dry == 2 && c->gmode == 1 && nop_named(c, fn))) { fn = c->f_nop; p = np; }
#endif
    c->tag = NULL;
#endif
    if (c->gmode == 1) {
        void *node = graph_add(c->gr, c->par ? c->gbase : c->gdep, c->par ? c->n_gbase : c->n_gdep, fn, (unsigned)((threads + bx - 1) / bx), bx, p);
        if (!c->par) { c->gdep[0] = node; c->n_gdep = 1; }
        else if (c->n_gnew < 8) c->gnew[c->n_gnew++] = node;
        else refuse("a group of more than 8 launches", 0);
        return;
    }
#ifndef DF_EMU
#ifndef DF_INFERENCE
    if (c->kprof) {
        int i = 0;
        wait_all();
        double t0 = now();
        go(fn, threads, bx, p);
        wait_all();
        double t = now() - t0;
        for (; i < c->n_kt; i++) if (c->kt[i].fn == real && c->kt[i].threads == threads && c->kt[i].tag == tag) break;
        if (i == 256) return;
        if (i == c->n_kt) { c->kt[i].fn = real; c->kt[i].threads = threads; c->kt[i].tag = tag; c->kt[i].tmin = t; c->n_kt++; }
        c->kt[i].n++; c->kt[i].t += t;
        if (t < c->kt[i].tmin) c->kt[i].tmin = t;
        return;
    }
#endif
#endif
    go(fn, threads, bx, p);
}
/* One launch of kernel k with the np arguments p: `threads` threads in a step; in a prefill pass
   the twin, `threads` (made whole warps) for each of the pass's positions. */
static void kick(df_card *c, kern k, size_t threads, void **p, int np) {
    void *a[12];
    int per = (int)((threads + 31) / 32 * 32);
    if (!c->nb) { fire(c, k.f, threads, *k.bx, p); return; }
    if ((threads + 31) / 32 * 32 * (size_t)c->nb > 0x7FFFFFFFu) refuse("a prefill launch of more than 2^31 threads", 0);
    memcpy(a, p, sizeof(void *) * (size_t)np);
    a[np] = &per; a[np + 1] = &c->nb; a[np + 2] = &c->slab;
    fire(c, k.b, (size_t)per * (size_t)c->nb, *k.bx < BXP ? BXP : *k.bx, a);
}
/* A short pass over rows with no pick: the _t form of k (_t4 for at most 4 positions), `threads`
   threads for all of the pass's positions (it reads each row once for them all), then their count
   and the slab. */
static int short_pass(const df_card *c, stage_t s, kern k) { return c->nb && c->nb <= opt_short && !s.deep && !s.picks && k.t && (opt_short_kinds & k.tk); }
static void kick_t(df_card *c, kern k, size_t threads, void **p, int np) {
    void *a[12];
    memcpy(a, p, sizeof(void *) * (size_t)np);
    a[np] = &c->nb; a[np + 1] = &c->slab;
    fire(c, c->nb <= 4 && k.t4 ? k.t4 : k.t, threads, *k.bx, a);
}
/* The tensor-core form of k in a prefill pass: for each of the `tiles` tiles a warp for every 32
   positions, in blocks of 8 warps that hold one tile (M_OPEN in df_fwd.cu). */
static void kick_m(df_card *c, kern k, int tiles, void **p, int np) {
    void *a[12];
    int per = tiles * 32;
    size_t threads = (size_t)tiles * (size_t)((c->nb + 255) / 256) * 256;
    cu_ptr qa0 = at(c, c->g.qa);
    if (threads > 0x7FFFFFFFu) refuse("a prefill launch of more than 2^31 threads", 0);
    memcpy(a, p, sizeof(void *) * (size_t)np);
    a[np] = &per; a[np + 1] = &c->nb; a[np + 2] = &c->slab; a[np + 3] = &qa0; a[np + 4] = &c->pq; a[np + 5] = &c->qcap;
    fire(c, k.m, threads, BXP, a);
}
/* A pass takes this stage's coded rows on the tensor cores. */
/* A pass's products with rows held as binary32 or BF16 (k_mvf_b): tiles of DF_FR rows, groups of DF_FP positions;
   its trees use shared memory laid out for blocks of 256 threads. p: jobs, their count, the position. */
static void kick_f(df_card *c, int tiles, void **p) {
    int per = tiles * 32, ng = (c->nb + DF_FP - 1) / DF_FP;
    void *a[] = {p[0], p[1], p[2], &per, &c->nb, &c->slab};
    if ((size_t)per * (size_t)ng > 0x7FFFFFFFu) refuse("a prefill launch of more than 2^31 threads", 0);
    fire(c, c->f_mvf_b, (size_t)per * (size_t)ng, 256, a);
}
static int mpass(const df_card *c) { return c->nb && c->nb >= opt_mma_min && c->mma && c->pq; }   /* a pass on the tensor cores */
static int on_m(const df_card *c, stage_t s) { return mpass(c) && s.m_ok; }
/* In a step the kernel that writes vector x of n elements can write its codes as well; in a pass off
   the tensor cores they can too, each position's in its slot (the few-row down, 2, up to DF_DW positions). made: where (0: no
   job reads them, or they are left to a launch of their own); wrote, after that launch: the next
   stage that reads the codes of x alone needs no launch for them. */
static cu_ptr made(const df_card *c, int which, cu_ptr x, int n) {
    if ((c->nb && (mpass(c) || ((which & 2) && c->nb > DF_DW))) || !(opt_fuse & which) || n % 32) return 0;
    for (int i = 0; i < n_qreg; i++) if (qreg[i].x == x && qreg[i].n == n) return at(c, qreg[i].q);
    return 0;
}
static void wrote(df_card *c, cu_ptr xq, cu_ptr x, int n) { c->qx = xq ? x : 0; c->qn = n; }
/* The L-5 codes of the inputs a stage's coded products read: one launch before the stage's own. */
static void codes(df_card *c, stage_t s) {
    cu_ptr jobs = at(c, s.jobs);
    void *a[] = {&jobs, &s.n};
    if (!s.qw) return;
    if (c->qx && s.qw == c->qn / 32) {
        const df_job *j = jobs_of(c, s);
        int k = 0;
        while (j[k].q0 < 0) k++;
        if (j[k].x == c->qx && j[k].n_in == c->qn) return;
    }
    DIAG(c->tag = "codes");
    if (mpass(c)) {     /* both layouts: a later stage may read either */
        int per = s.qw * 32;
        cu_ptr qa0 = at(c, c->g.qa);
        void *m[] = {&jobs, &s.n, &per, &c->nb, &c->slab, &qa0, &c->pq, &c->qcap};
#ifdef DF_PACKED_EXPERT
        /* Each packed warp encodes the same run in eight positions. */
        fire(c, c->k_act32.m, (size_t)per * (size_t)((c->nb + 7) / 8), BXW, m);
#else
        fire(c, c->k_act32.m, (size_t)per * (size_t)c->nb, BXW, m);
#endif
    } else kick(c, c->k_act32, (size_t)s.qw * 32, a, 2);
}
static void mv_only(df_card *c, stage_t s, int at_pos) {     /* at_pos: the outputs go to the caches at the position */
    const df_job *j = jobs_of(c, s);
    cu_ptr jobs = at(c, s.jobs), pp = at(c, c->step + 4 * (cu_ptr)(at_pos ? DF_ST_POS : DF_ST_ZERO)), xq = 0;
    void *a[] = {&jobs, &s.n, &pp, &xq, (void *)&j->n_out, &s.cnt};
    kern k = s.deep ? (s.fam == 8 ? c->k_mv_q8_deep : c->k_mv_deep) : s.fam == 8 ? c->k_mv_q8 : s.fam == 12 ? c->k_mv_qk : s.fam == 14 ? c->k_mv_q6 :
             s.fam == 23 ? c->k_mv_iq4 : s.fam == 1001 ? c->k_mv_gt : c->k_mv;
    DIAG(c->tag = s.tag);
    if (s.deep && (!c->nb || (c->nb <= DF_DW && !on_m(c, s)))) {     /* a few-row launch of a step or short pass: the codes of its first job's outputs too, if the next stage reads them */
        if (!at_pos) xq = made(c, 2, j->y, j->n_out);
        kick(c, k, (size_t)s.rows * 32, a, 6);
        wrote(c, xq, j->y, j->n_out);
        return;
    }
    if (on_m(c, s)) {
        kick_m(c, s.fam == 8 ? c->k_mv_q8 : s.fam == 12 ? c->k_mv_qk : s.fam == 23 ? c->k_mv_iq4 : c->k_mv, s.tiles, a, 3);
        if (s.riders) {
            cu_ptr rj = at(c, s.rjobs);
            void *r[] = {&rj, &s.riders, &pp};
            DIAG(c->tag = s.tag);
            kick_f(c, s.ftiles, r);
        }
        return;
    }
    if (c->nb && !s.deep && s.riders == s.n) kick_f(c, s.ftiles, a);     /* a pass, every row binary32 or BF16 */
    else if (short_pass(c, s, k)) kick_t(c, k, (size_t)s.rows * 32, a, 3);
    else kick(c, k, (size_t)s.rows * 32, a, s.deep ? 6 : 3);
}
static void mv(df_card *c, stage_t s, int at_pos) { codes(c, s); mv_only(c, s, at_pos); }
/* The launches of one stage read the same input and write different outputs. With --par a recorded
   step holds them as graph nodes that do not wait for each other. */
static void mvs(df_card *c, const stages_t *s, int at_pos) {
    int group = opt_par && c->gmode == 1 && s->n > 1;
    for (int i = 0; i < s->n; i++) codes(c, s->s[i]);      /* every launch of the stage may read any of its inputs' codes */
    if (group) { memcpy(c->gbase, c->gdep, sizeof c->gdep); c->n_gbase = c->n_gdep; c->n_gnew = 0; c->par = 1; }
    for (int i = 0; i < s->n; i++) mv_only(c, s->s[i], at_pos);
    if (group) { memcpy(c->gdep, c->gnew, sizeof c->gnew); c->n_gdep = c->n_gnew; c->par = 0; }
}
#ifndef DF_INFERENCE
static void mark(df_card *c, int what) {
    if (!c->profile) return;
    wait_all();
    double t = now();
    c->prof[what] += t - c->t_last; c->t_last = t;
}
#endif
/* xn for the mixer; its codes too, if the next stage reads them (made; a run of 32 lies in one stream). */
static void rms(df_card *c, cu_ptr wn) {
    const df_dev *g = &c->g;
    cu_ptr G = at(c, c->G), xq = g->E % 32 ? 0 : made(c, 1, g->xn, g->hc * g->E);
    int n = g->hc * g->E, W = xq ? g->E / 32 : DF_RMS_W;     /* with codes a run a warp: a run's coding is reductions one after the other */
    void *a[] = {&G, &wn, &xq, &n, &W};
    kick(c, c->k_rms, (size_t)g->hc * (size_t)W * 32, a, 5);
    wrote(c, xq, g->xn, n);
}
/* An attention block's output product (one job of E rows), added into the residual streams. */
static void out_res(df_card *c, stage_t s) {
    cu_ptr G = at(c, c->G), jobs = at(c, s.jobs);
    void *a[] = {&G, &jobs};
    if (s.n != 1 || s.rows != c->g.E) refuse("attention output stage is not one product of n_embd rows", 0);
    codes(c, s);
    DIAG(c->tag = s.tag);
    kern k = s.fam == 8 ? c->k_out_res_q8 : c->k_out_res;
    if (on_m(c, s)) kick_m(c, k, s.tiles, a, 2);
    else if (short_pass(c, s, k)) kick_t(c, k, (size_t)s.rows * 32, a, 2);
    else kick(c, k, (size_t)s.rows * 32, a, 2);
}
/* mixer: xn is ready; down, then up and mix in one launch (the codes of the mixed vector too, if the
   next stage reads them, except on the tensor cores) */
static void hc_mix(df_card *c, stage_t down, stage_t up) {
    const df_dev *g = &c->g;
    kern k = up.fam == 14 && g->lr <= 512 ? c->k_up_mix_q6 : c->k_up_mix;     /* k_up_mix_q6 takes rows of at most 16 runs */
    cu_ptr G = at(c, c->G), jobs = at(c, up.jobs), xq = 0;
    void *a[] = {&G, &jobs, &xq};
    mv(c, down, 0);
    codes(c, up);
    DIAG(c->tag = up.tag);
    if (mpass(c) && up.n == 1 && jobs_of(c, up)->xq) { kick_m(c, k, (g->E + 15) / 16, a, 2); mark(c, P_HC); return; }
    if (k.bar & (c->nb ? 2 : 1)) xq = made(c, 4, g->cur, g->E);
    if (xq) k.bx = &BX32W;
    kick(c, k, (size_t)g->E * 32, a, 3);
    wrote(c, xq, g->cur, g->E);
    mark(c, P_HC);
}

static void linear(df_card *c, clayer *L) {
    const df_dev *g = &c->g;
    cu_ptr G = at(c, c->G);
    void *a[] = {&G, &L->L};
    mvs(c, &L->attn_in, 0);
    kick(c, c->k_gdn_conv, (size_t)(2 * g->nk + g->nvh) * 32, a, 2);
    if (c->nb) {    /* a pass: the history moves once, after every position's conv; one launch takes each state row through the positions in order */
        cu_ptr sd = c->snap_on ? c->sd : 0;
        void *h[] = {&G, &L->L, &c->nb, &c->slab, &sd, &c->rec_n};
        fire(c, c->f_gdn_hist_b, (size_t)(2 * g->nk + g->nvh) * g->S, BXW, h);
        if (c->nb <= DF_GW && g->S <= 32 * DF_GQ) fire(c, c->f_gdn_ab_w, (size_t)g->nvh * g->S * 32, BXW, h);       /* a warp a state row */
        else fire(c, c->k_gdn_ab.b, (size_t)g->nvh * (size_t)((g->S + DF_GR - 1) / DF_GR) * 32, 256, h);     /* a warp takes DF_GR rows; shared memory is laid out for blocks of 256 threads */
    } else kick(c, c->k_gdn_ab, (size_t)g->nvh * g->S * 32, a, 2);
#ifdef DF_PACKED
    /* Only a step or a pass off the tensor cores, with a coded output product and whole 32-element runs per head. */
    const df_job *out = jobs_of(c, L->attn_out);
    const int vd = g->nvh * g->S;
    cu_ptr xq = (opt_fuse & 1) && !(c->nb && mpass(c)) && !(g->S % 32) && out->x == g->b && out->n_in == vd &&
                L->attn_out.qw == vd / 32 && out->q0 == 0 ? out->xq : 0;
    void *norm[] = {&G, &L->L, &xq};
    kick(c, c->k_gdn_norm, (size_t)(xq ? vd / 32 : g->nvh) * 32, norm, 3);
    wrote(c, xq, g->b, vd);
#else
    kick(c, c->k_gdn_norm, (size_t)g->nvh * 32, a, 2);
#endif
    out_res(c, L->attn_out);
    mark(c, P_LINEAR);
}

/* Position p: visible pools; whether it selects (more pools visible than are kept); kept cells. */
static int pools_of(const df_model *m, int p) { return (p + 1) / m->kpool; }
static int selects(const df_model *m, int p) { return pools_of(m, p) > m->idx_top_k / m->kpool; }
static int keep_of(const df_model *m, int p) { return selects(m, p) ? m->idx_top_k / m->kpool * m->kpool + (p + 1) % m->kpool : p + 1; }
/* The grids of a recorded step do not follow the position: the logit launch has the grid of a tier
   of kept cells (a step that selects: of the most cells any such step keeps, since those steps are
   keyed by visible pools alone), the selection launches that of a tier of visible pools (256, 512,
   ...), and the kernels stop at the step's own counts. */
static int tier_of(const df_card *c, int n_keep) {
    int t = 0;
    while (t < 3 && (256 << t) < n_keep) t++;
    return t == 3 ? c->g.max_sel : 256 << t;
}
static int pool_tier(int nv) {
    int t = 0;
    while ((256 << t) < nv) t++;
    return t;
}
static void sparse(df_card *c, clayer *L) {
    const df_model *m = c->m; const df_dev *g = &c->g;
    int n = c->nb ? c->nb : 1, p0 = c->pos, keep = 0;
    cu_ptr G = at(c, c->G);
    void *a[] = {&G, &L->L};
    mvs(c, &L->attn_in, 1);
    kick(c, c->k_qsa_norm, (size_t)(g->n_head_kv + g->n_head + g->idx_heads) * 32, a, 2);
    kick(c, c->k_qsa_pool, 32, a, 2);
    mark(c, P_SPARSE);
    if (selects(m, p0 + n - 1)) {       /* a position that sees more pools than it keeps: scores, then the L-7 pick, on the card */
        int nv = pools_of(m, p0 + n - 1);
        size_t grid = c->gmode ? (size_t)256 << pool_tier(nv) : (size_t)nv;
#ifdef DF_QSA_JOINT
        int scored=0;
#endif
#if defined(DF_QSA_RIGHTSIZE) && defined(DF_PACKED)
        /* The packed dot warp computes four heads by eight pools. Preserve
         * the logical stride used by the kernel to recover the slot number.
         * Record the full tier so that the last position also fits. */
        if (g->idx_heads==4 && g->idx_dim==128 && grid<=32768 &&
            (c->nb || DF_QSA_RIGHTSIZE==2)) {
            int logical=(int)grid*128;
            void *dot[]={&G,&L->L,&logical,&n,&c->slab};
#ifdef DF_QSA_JOINT
            fire(c,c->f_qsa_joint,((grid+7)/8)*32*n,BXP,dot);
            scored=1;
#else
            fire(c,c->k_qsa_dot.b,((grid+7)/8)*32*n,BXP,dot);
#endif
        } else
#endif
            kick(c, c->k_qsa_dot, (size_t)g->idx_heads * grid * 32, a, 2);
#ifdef DF_QSA_JOINT
        if (!scored)
#endif
            kick(c, c->k_qsa_score, grid, a, 1);
#ifdef DF_QSA_COMPACT
        /* Graph capture must use the entire pool tier, including its last step. */
        if (grid<=32768 && m->idx_top_k>0 && (c->nb || grid>4096))
            kick(c,c->k_qsa_keep,1024,a,1);
        else
#endif
        {
            if (c->nb || (256 << pool_tier(nv)) > 4096) kick(c, c->k_qsa_top, 1024, a, 1);
            else kick(c, c->k_qsa_rank, grid * 32, a, 1);
            kick(c, c->k_qsa_cells, grid * 32, a, 1);
        }
        mark(c, P_SELECT);
    }
    for (int b = 0; b < n; b++) if (keep_of(m, p0 + b) > keep) keep = keep_of(m, p0 + b);
    {
        cu_ptr lg = at(c, g->lg), aw = at(c, g->aw), np = at(c, c->step + 4 * (cu_ptr)DF_ST_KEEP);
        int nh = g->n_head, stride = g->max_sel;
        void *s[] = {&lg, &aw, &np, &nh, &stride};
        /* logits and values: in a pass a warp serves the query heads of its KV head; in a step a warp per head */
        int hw = c->nb ? g->n_head_kv : nh;
        if (c->nb) {    /* a pass: a warp takes 32 cells; its 4 KiB of shared memory are laid out for blocks of 256 threads */
            static const unsigned bx256 = 256;
            kern kl = c->k_qsa_logit;
            kl.bx = &bx256;
            /* recorded: the grid of the tier of the pass's last position (every pass with that key fits; the warps stop at their own counts) */
            int kg = c->gmode ? tier_of(c, selects(m, p0 + n - 1) ? m->idx_top_k / m->kpool * m->kpool + m->kpool - 1 : keep) : keep;
            kick(c, kl, (size_t)hw * (size_t)((kg + 31) / 32) * 32, a, 2);
        } else {
            int kg = c->gmode ? tier_of(c, selects(m, p0) ? keep - keep % m->kpool + m->kpool - 1 : keep) : keep;
            if ((opt_attn & 4) && nh / g->n_head_kv <= 8 && g->head_dim <= 256 && g->head_dim % 32 == 0)     /* the pass's form over one position */
                fire(c, c->f_qsa_logit_s, (size_t)g->n_head_kv * (size_t)((kg + 31) / 32) * 32, 256, a);
            else kick(c, c->k_qsa_logit, (size_t)hw * (size_t)kg * 32, a, 2);
        }
        static const unsigned bx_sm = 32 * DF_SMW;
        kern ksm = c->k_softmax;
        ksm.bx = &bx_sm;        /* a block a vector */
        if (!c->nb && !(opt_attn & 1)) fire(c, c->f_softmax1, (size_t)nh * 32, BXW, s);
        else kick(c, ksm, (size_t)nh * 32 * DF_SMW, s, 5);
        /* Elements per warp. A pass shares the reads across DF_VR heads. */
#ifdef DF_PACKED_QSA
        const int elements = c->nb ? 8 : 4;
#else
        const int elements = c->nb ? 32 : 1;
#endif
        size_t groups = c->nb ? (size_t)hw * ((nh / hw + DF_VR - 1) / DF_VR) : (size_t)nh;
        if (!c->nb && (opt_attn & 2) && (nh / g->n_head_kv) % DF_VH == 0 && g->head_dim % 32 == 0) {
            DIAG(c->tag = "qsa_valc");
            fire(c, c->f_qsa_valc, (size_t)(nh / DF_VH) * (size_t)(g->head_dim / 32) * 1024, 1024, a);     /* a block per (DF_VH heads, 32 elements) */
        } else kick(c, c->k_qsa_val, groups * (g->head_dim / elements) * 32, a, 2);
    }
    out_res(c, L->attn_out);
    mark(c, P_SPARSE);
}

#ifdef DF_PACKED_EXPERT
static void pack_group(df_card *c, cu_ptr G, cu_ptr jobs, int groups, int down, int gt) {
    void *a[] = {&G, &jobs, &c->perm, &c->grp, &groups, &c->slab, &c->group_codes, &down};
    const int width = down ? c->g.F : c->g.E;
    fire(c, gt ? c->f_ff_pack_gt : c->f_ff_pack, (size_t)groups * (size_t)width, BXP, a);
}
#endif

/* Edition 3, L-5b: y = (1/8) H_64 x on n elements (y may be x). y0: y's address in slot 0. In a step
   with --fuse 8 the launch writes y's codes too, if a stage reads them (made), and the next stage
   that reads y alone needs no launch for them; else that stage codes y again. A pass off the tensor
   cores does the same. */
static void fwht(df_card *c, cu_ptr x, cu_ptr y, cu_ptr y0, int n) {
    cu_ptr q = made(c, 8, y0, n);
    void *a[] = {&x, &y, &n, &q};
    DIAG(c->tag = "fwht64");
    kick(c, c->k_fwht64, (size_t)(n / 64) * 32, a, 4);
    wrote(c, q, y0, n);
}
/* In a step, or a pass off the tensor cores, with --fuse 8: L-5b's turn of the U picked experts' vectors (g, U F elements in place) and
   the codes of the down stage's inputs in one launch (k_act64r), where the stage's coded inputs are
   the U vectors g + a F (jobs 0 .. U - 1) and others, each a multiple of 64 elements from an even run. */
static int act64r(df_card *c, stage_t s) {
    const df_dev *g = &c->g;
    const df_job *j = jobs_of(c, s);
    int U = g->n_used, nj = s.n;
    if ((c->nb && mpass(c)) || !(opt_fuse & 8) || !s.qw || s.n < U || g->F % 64) return 0;
    for (int i = 0; i < s.n; i++) {
        if (i < U && (j[i].x != g->g + 4 * (cu_ptr)i * (cu_ptr)g->F || j[i].n_in != g->F || j[i].q0 < 0)) return 0;
        if (j[i].q0 >= 0 && (j[i].q0 % 2 || j[i].n_in % 64)) return 0;
    }
    cu_ptr jobs = at(c, s.jobs);
    void *a[] = {&jobs, &nj, &U};
    DIAG(c->tag = "act64r");
    kick(c, c->k_act64r, (size_t)(s.qw / 2) * 32, a, 3);
    wrote(c, 0, 0, 0);
    return 1;
}

#ifndef DF_INFERENCE
/* The converter's record of layer il for each position of the running launches (gtcal's layout):
   cur, then per routed expert its id, its weight (k_ffn_out's: the probability over the picks' sum,
   then expert_scale) and its SwiGLU output, before any H_64. */
static void ffn_tap(df_card *c, int il) {
    const df_model *m = c->m; const df_dev *g = &c->g;
    int E = g->E, U = g->n_used, F = g->F, n = c->nb ? c->nb : 1, nr = E + U * (2 + F), pick[32];
    float pw[32];
    wait_all();
    for (int b = 0; b < n; b++) {
        cu_ptr so = c->so + (cu_ptr)b * c->slab;
        float p[DF_STRIPES] = {0.0f}, ws, *rec = c->tap_buf;
        dtoh(rec, g->cur + so, 4 * (size_t)E);
        dtoh(pick, g->pick + so, 4 * (size_t)U);
        dtoh(pw, g->pw + so, 4 * (size_t)U);
        for (int a = 0; a < U; a++) p[a & 31] = p[a & 31] + pw[a];
        ws = df_tree32(p);
        if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
        for (int a = 0; a < U; a++) {
            float *r = rec + E + (size_t)a * (size_t)(2 + F), w = pw[a] / ws;
            if (m->expert_scale != 0.0f && m->expert_scale != 1.0f) w = w * m->expert_scale;
            r[0] = (float)pick[a]; r[1] = w;
            dtoh(r + 2, g->g + so + 4 * (cu_ptr)a * (cu_ptr)F, 4 * (size_t)F);
        }
        c->ffn_tap(c->ffn_tap_user, c->pos + b, il, rec, nr);
    }
}
#define TAPPED(c, L) ((c)->ffn_tap && (c)->tap_want[(L) - (c)->L])
#else
#define TAPPED(c, L) 0
#endif

static void ffn(df_card *c, clayer *L) {
    const df_dev *g = &c->g;
    cu_ptr G = at(c, c->G), lg = at(c, g->a), np = at(c, c->step + 4 * (cu_ptr)DF_ST_NEXP), jobs = at(c, L->ffn_down.jobs);
    void *r[] = {&G, &lg, &np}, *o[] = {&G, &jobs};
    mvs(c, &L->ffn_in, 0);
#ifdef DF_PACKED
    const int per_warp = c->nb ? 8 : 1;
#ifdef DF_TIER_ROUTE
    if (c->nb || L-c->L>=40)
#endif
        kick(c, c->k_route, (size_t)((g->n_expert + per_warp - 1) / per_warp) * 32, r, 3);
#else
    kick(c, c->k_route, (size_t)g->n_expert * 32, r, 3);
#endif
#ifdef DF_EXPERT_TIER
#ifdef DF_TIER_PIPE
    int pipe=L-c->L<40 && c->tier_stream && !c->gmode && mpass(c) && L->ffn_m &&
             !TAPPED(c,L) && L->ffn_exp.fam==1001 && L->down_gt;
    DIAG(if (c->dry || c->kprof) pipe=0);
#endif
    if (L-c->L<40) {
        cu_ptr meta=c->tier_data[L-c->L],pick=at(c,g->pick);
        int n=c->nb?c->nb:1;
        void *args[]={&meta,&pick,&c->slab,&n};
#ifdef DF_TIER_STEP
#ifdef DF_TIER_ROUTE
        if (!c->nb) {
            void *p[]={&meta,&G,&lg,&np};
            fire(c,c->tier_step,512,512,p);
        }
#else
        if (!c->nb) fire(c,c->tier_step,512,512,args);
#endif
        else
#endif
        {
            fire(c,c->tier_plan,256,256,args);
#ifdef DF_TIER_PIPE
            if (pipe) tier_start(c,args);
            else
#endif
                fire(c,c->tier_fill,128*256,256,args);
        }
    }
#endif
    if (mpass(c) && L->ffn_m && !TAPPED(c, L)) {     /* the pass's (position, pick) pairs expert by expert: a tile's weights serve up to 32 of them */
        int gmax = (c->nb * g->n_used + 31) / 32 + g->n_expert, perx = (g->F + 15) / 16 * 32, perd = (g->E + 15) / 16 * 32;
        cu_ptr xj = at(c, L->ffn_exp.jobs), qa0 = at(c, g->qa);
#ifdef DF_TIER_GROUP
        cu_ptr meta=L-c->L<40?c->tier_data[L-c->L]:0;
        void *n[] = {&G, &c->cnt, &c->perm, &c->grp, &c->nb, &c->slab, &gmax, &meta};
#else
        void *n[] = {&G, &c->cnt, &c->perm, &c->grp, &c->nb, &c->slab, &gmax};
#endif
        cu_ptr px = c->pq, pd = c->pq;
        int iq4 = L->ffn_exp.fam == 23, qk = L->down_qk8, gx = 0, gd = 0;     /* gx, gd: GT experts, packed */
        void *x[] = {&xj, &G, &c->perm, &c->grp, &perx, &gmax, &c->slab, &qa0, &px, &c->qcap};
        void *d[] = {&G, &jobs, &c->perm, &c->grp, &perd, &gmax, &c->slab, &qa0, &pd, &c->qcap};
        DIAG(c->tag = "ffn_grp");
        fire(c, c->f_ffn_cnt, (size_t)g->n_expert * 32, BXW, n);
        fire(c, c->f_ffn_grp, (size_t)g->n_expert * 32, BXW, n);
        if (L->rot_in) fwht(c, at(c, g->cur), at(c, c->xr), c->xr, g->E);       /* edition 3 (L-5b): as the path below */
        codes(c, L->ffn_exp);
#ifdef DF_PACKED_EXPERT
        iq4 = iq4 && g->E == 2048;
        gx = L->ffn_exp.fam == 1001 && g->E == 2048;
        gd = L->down_gt && g->F == 512;       /* ffn_down holds the shared expert too, so its family may be mixed */
        if (iq4 || gx) {
            pack_group(c, G, xj, gmax, 0, gx);
            px = c->group_codes;
        }
#endif
        DIAG(c->tag = L->ffn_exp.tag);
#ifdef DF_TIER_PIPE
        if (pipe) {
            if (!gx || !gd || perx%BXP) refuse("GT1 group shape",perx);
            fire(c,c->tier_hot,(size_t)perx*gmax,BXP,x);
            tier_join(c,1);
            fire(c,c->tier_late,(size_t)perx*gmax,BXP,x);
        } else
#endif
            fire(c, iq4 ? c->f_ffx_iq4 : gx ? c->f_ffx_gt : c->f_ffx, (size_t)perx * (size_t)gmax, BXP, x);
        if (L->rot_mid) fwht(c, at(c, g->g), at(c, g->g), g->g, g->n_used * g->F);
        codes(c, L->ffn_down);
#ifdef DF_PACKED_EXPERT
        qk = qk && g->F == 512;
        if (qk || gd) {
            pack_group(c, G, jobs, gmax, 1, gd);
            pd = c->group_codes;
        }
#endif
        DIAG(c->tag = L->ffn_down.tag);
#ifdef DF_TIER_PIPE
        if (pipe) tier_join(c,2);
#endif
        fire(c, qk ? c->f_ffd_qk : gd ? c->f_ffd_gt : c->f_ffd, (size_t)perd * (size_t)gmax, BXP, d);
        DIAG(c->tag = "ffn_mix");
        kick_m(c, L->down_qk8 || L->down_gt8 ? c->k_ffn_mix_q8 : c->k_ffn_mix, (g->E + 15) / 16, o, 2);     /* k_ffn_mix_q8: the shared expert in Q8_0 */
        mark(c, P_FFN);
        return;
    }
    if (L->rot_in) fwht(c, at(c, g->cur), at(c, c->xr), c->xr, g->E);
#ifdef DF_TIER_RESOLVE
    if (!c->nb && L-c->L<40) {
        codes(c,L->ffn_exp);
#ifdef DF_TIER_DIRECT
        cu_ptr meta=c->tier_data[L-c->L];
        int type=jobs_of(c,L->ffn_exp)->type;
        const df_job *j=jobs_of(c,L->ffn_exp);
        cu_ptr q=at(c,j->xq),y=at(c,j->y),gate=j->w,up=j->w2;
        void *args[]={&meta,&gate,&up,&q,&y};
        fire(c,c->tier_gate[type==DF_GT2_XS],(size_t)8*512*32,DF_TIER_DIRECT,args);
#else
        cu_ptr stage=at(c,L->ffn_exp.jobs), meta=c->tier_data[L-c->L];
        void *args[]={&stage,&meta};
        int type=jobs_of(c,L->ffn_exp)->type;
        fire(c,c->tier_gate[type==DF_GT2_XS],(size_t)8*512*32,256,args);
#endif
    } else
#endif
        mv(c, L->ffn_exp, 0);
#ifndef DF_INFERENCE
    if (TAPPED(c, L)) ffn_tap(c, (int)(L - c->L));
#endif
    if (!L->rot_mid) codes(c, L->ffn_down);
    else if (!act64r(c, L->ffn_down)) { fwht(c, at(c, g->g), at(c, g->g), g->g, g->n_used * g->F); codes(c, L->ffn_down); }
    DIAG(c->tag = L->ffn_down.tag);
    const int short_rows = g->F <= 512 && g->Fs <= 512;     /* k_ffn_out_qk8 and k_ffn_out_gt8 take rows of at most 16 runs */
#ifdef DF_TIER_STEP
    if (!c->nb && L-c->L<40 && L->down_gt8 && short_rows) {
#ifdef DF_TIER_RESOLVE
        cu_ptr meta=c->tier_data[L-c->L];
#ifdef DF_TIER_DIRECT
        const df_job *j=jobs_of(c,L->ffn_down);
        cu_ptr down=j->w,q=at(c,j->xq);
        void *args[]={&G,&jobs,&meta,&down,&q};
        fire(c,c->tier_mix,(size_t)g->E*32,DF_TIER_DIRECT,args);
#else
        void *args[]={&G,&jobs,&meta};
        fire(c,c->tier_mix,(size_t)g->E*32,256,args);
#endif
#else
        fire(c,c->tier_mix,(size_t)g->E*32,256,o);
#endif
    } else
#endif
    kick(c, short_rows && L->down_qk8 ? c->k_ffn_out_qk8 : short_rows && L->down_gt8 ? c->k_ffn_out_gt8 : c->k_ffn_out, (size_t)g->E * 32, o, 2);
    mark(c, P_FFN);
}

/* Layer il, for the position of a step or the positions of a prefill pass (il = n_layer: the MTP block's layer). */
static void one_layer(df_card *c, int il) {
    const df_model *m = c->m;
    int hcd = m->hc * m->n_embd;
    {
        clayer *L = &c->L[il];
        if (il == m->ple_layer) {
            cu_ptr G = at(c, c->G);
            void *q[] = {&G, &L->L};
            mv(c, L->ple_in, 0);
            kick(c, c->k_ple_gate, (size_t)m->hc * 32, q, 2);
            kick(c, c->k_ple_conv, (size_t)hcd, q, 2);
            if (c->nb) {    /* a pass: the conv's history moves once, after every position's conv */
                cu_ptr sd = c->snap_on ? c->sd : 0;
                void *h[] = {&G, &L->L, &c->nb, &c->slab, &sd, &c->rec_n};
                fire(c, c->f_ple_hist_b, (size_t)hcd, BXW, h);
            }
            mark(c, P_NGRAM);
        }
        rms(c, L->hc_norm[0]);
        hc_mix(c, L->down[0], L->up[0]);
        if (m->recr[il]) linear(c, L); else sparse(c, L);
        rms(c, L->hc_norm[1]);
        hc_mix(c, L->down[1], L->up[1]);
        ffn(c, L);
#ifndef DF_INFERENCE
        if (c->trace && il < m->n_layer) {
            int n = c->nb ? c->nb : 1;
            wait_all();
            for (int b = 0; b < n; b++) {
                dtoh(c->trace_buf, c->g.res + c->so + (cu_ptr)b * c->slab, 4 * (size_t)hcd);
                c->trace(c->trace_user, c->pos + b, il, c->trace_buf, hcd);
            }
            if (c->profile) c->t_last = now();
        }
#endif
    }
}
/* Every layer of the trunk. */
static void layers(df_card *c) {
    for (int il = 0; il < c->m->n_layer; il++) one_layer(c, il);
}
/* A head: its mixer, then the shared output product (the trunk's, or the MTP block's own mixer). */
static void head_with(df_card *c, cu_ptr norm, stage_t down, stage_t up) {
    rms(c, norm);
    hc_mix(c, down, up);
    mv(c, c->head_out, 0);
}
static void head(df_card *c) { head_with(c, c->head_norm, c->head_down, c->head_up); }

/* ---- MTP (GRAPH.md "MTP block") ---- */

/* y = x, n words. */
static void copy(df_card *c, cu_ptr y, cu_ptr x, size_t n) {
    int k = (int)n;
    void *a[] = {&y, &x, &k};
    DIAG(c->tag = "copy");
    fire(c, c->f_copy, n, BXW, a);
}
/* The recurrent state as it was after position b of the last pass that wrote snapshots. */
static void restore(df_card *c, int b) { copy(c, c->rec, c->rec + c->sd + (cu_ptr)b * c->rec_n, c->rec_n / 4); }

/* ---- step ---- */

/* The RoPE tables of cell p at its position c->rp[p] (and of its pool, at its first cell's, when p
   closes one) into rope[128]. Nonzero on refusal. */
static int rope_of(const df_card *c, int p, float *rope) {
    const df_model *m = c->m;
    int kp = m->kpool;
    const int32_t *q = c->rp + 3 * (size_t)p, *f = c->rp + 3 * (size_t)(p - kp + 1);
    if (df_rope_table3(m, q[0], q[1], q[2], rope, rope + 32)) return 1;
    return (p + 1) % kp == 0 && df_rope_table3(m, f[0], f[1], f[2], rope + 64, rope + 96);
}
/* The same kept in c->rope, by cell and positions: a step computes those of the next cell (as text)
   while the card works. */
static int rope_tables(df_card *c, int p) {
    int kp = c->m->kpool, q[6];
    memcpy(q, c->rp + 3 * (size_t)p, sizeof(int) * 3);
    if ((p + 1) % kp == 0) memcpy(q + 3, c->rp + 3 * (size_t)(p - kp + 1), sizeof(int) * 3); else q[3] = q[4] = q[5] = -1;
    if (c->rope_pos == p && !memcmp(q, c->rope_q, sizeof q)) return c->rope_bad;
    c->rope_pos = p; memcpy(c->rope_q, q, sizeof q);
    c->rope_bad = rope_of(c, p, c->rope);
    return c->rope_bad;
}
static void text_cells(df_card *c, int p, int n, int r) {    /* cells p .. p + n - 1 take text positions r .. */
    for (int t = 0; t < n; t++) { int32_t *q = c->rp + 3 * (size_t)(p + t); q[0] = q[1] = q[2] = r + t; }
}
/* The tail of a slot's n-gram input (in) for position p: the RoPE tables, the step integers.
   Nonzero on refusal. A step takes the tables from the card's cache (rope_tables); the positions of
   a pass are filled side by side by several threads, each with tables of its own. */
static int pos_in(df_card *c, int p, float *in, int pass) {
    const df_model *m = c->m;
    int E = m->n_embd;
    float rope[128] = {0.0f};
    int *st = (int *)(in + E + 128);
    if (pass) {
        if (rope_of(c, p, rope)) return 1;
        memcpy(in + E, rope, sizeof rope);
    } else {
        if (rope_tables(c, p)) return 1;
        memcpy(in + E, c->rope, sizeof c->rope);
    }
    memset(st, 0, sizeof(int) * DF_ST_N);
    st[DF_ST_POS] = p; st[DF_ST_KEEP] = keep_of(m, p); st[DF_ST_IDENT] = !selects(m, p); st[DF_ST_NEXP] = m->n_expert; st[DF_ST_NV] = pools_of(m, p);
    return 0;
}
/* The input row of cell p: the picture's row while df_card_feed_picture feeds it, else its token's. */
static void row_in(const df_card *c, int p, float *h) {
    const df_model *m = c->m;
    int E = m->n_embd;
    size_t rb = df_row_bytes(m->tok_embd->type, E);
    if (c->pic && p >= c->pic_p0 && p < c->pic_p0 + c->pic_n) memcpy(h, c->pic + (size_t)(p - c->pic_p0) * (size_t)E, sizeof(float) * (size_t)E);
    else df_row_decode(m->tok_embd->type, m->tok_embd->data + (size_t)c->tok[p] * rb, E, h);
}
/* The host part of position p (its token is in c->tok), into h: the token row in every stream, the
   n-gram rows, then pos_in. */
static int host_in(df_card *c, int p, float *h, int pass) {
    const df_model *m = c->m;
    int E = m->n_embd, hc = m->hc, hcd = hc * E;
    row_in(c, p, h);
    for (int s = 1; s < hc; s++) memcpy(h + s * E, h, sizeof(float) * (size_t)E);
    if (m->ple_layer >= 0) df_ple_rows(m, c->tok, p, h + hcd);
    return pos_in(c, p, h + hcd, pass);
}
/* The host part of MTP index i (its pair's token, the cell i + 1), into the layout of a slot's n-gram
   input: the token row (a picture cell's row) where the n-gram rows go (the block has none), then pos_in at i. */
static int host_mtp(df_card *c, int i, int32_t token, float *in) {
    const df_model *m = c->m;
    size_t rb = df_row_bytes(m->tok_embd->type, m->n_embd);
    if (c->pic && i + 1 >= c->pic_p0 && i + 1 < c->pic_p0 + c->pic_n) row_in(c, i + 1, in);
    else df_row_decode(m->tok_embd->type, m->tok_embd->data + (size_t)token * rb, m->n_embd, in);
    return pos_in(c, i, in, 1);
}
/* The MTP host parts of the c->nb positions of the running launches (a step: one), indices i0 ..
   with tokens tok[0] ..: into the slots' n-gram inputs. Nonzero on refusal. */
static int mtp_host(df_card *c, int i0, const int32_t *tok) {     /* the host parts, up to the card's stage */
    int nw = c->m->n_embd + 128 + DF_ST_N, n = c->nb ? c->nb : 1, bad = 0;
    for (int b = 0; b < n; b++) bad |= host_mtp(c, i0 + b, tok[b], c->host_all + (size_t)b * (size_t)nw);
    if (bad) return 1;
    htod(c->stage, c->host_all, 4 * (size_t)nw * (size_t)n);
    return 0;
}
static void mtp_move(df_card *c) {      /* the launch that moves them from the stage into the slots */
    int nw = c->m->n_embd + 128 + DF_ST_N, n = c->nb ? c->nb : 1;
    cu_ptr in = c->g.in;
    void *a[] = {&c->stage, &in, &nw, &n, &c->slab};
    fire(c, c->f_in_b, (size_t)nw * (size_t)n, BXW, a);
}
static int mtp_in(df_card *c, int i0, const int32_t *tok) {
    if (mtp_host(c, i0, tok)) return 1;
    mtp_move(c);
    return 0;
}
/* The MTP block at indices i0 .. on the c->nb positions of the running launches (a step: one; slot
   0 first), their token rows in place (mtp_in): each pair from the residual streams `back` slots
   before (mh for a slot before the first), eh_proj into the streams, then layer n_layer at those
   indices. keep >= 0: the trunk's streams of slot keep go to mh once the pairs have read it. */
static void mtp_block(df_card *c, int i0, int back, int keep) {
    const df_model *m = c->m;
    int W = DF_RMS_W, per = 32 * W, n = c->nb ? c->nb : 1, p0 = c->pos, hcd = m->hc * m->n_embd;
    cu_ptr mp = c->mp;
    void *a[] = {&c->G, &c->mtp_hnorm, &c->mtp_enorm, &c->mh, &mp, &back, &W, &per, &n, &c->slab};
    DIAG(c->tag = "mtp_pair");
    fire(c, c->f_mtp_pair, (size_t)per * (size_t)n, BXW, a);
    if (keep >= 0) copy(c, c->mh, c->g.res + (cu_ptr)keep * c->slab, (size_t)hcd);
    mv(c, c->mtp_eh, 0);
    c->pos = i0;
    one_layer(c, m->n_layer);
    c->pos = p0;
    { void *f[] = {&c->G}; kick(c, c->k_finite, (size_t)hcd, f, 1); }
}

/* ---- recorded launches ---- */
/* The key of the launches that serve position p last: a tier of kept cells (0 to 3) while every
   cell is kept, then 4 + the tier of visible pools. GTIERS or more: no recording. */
static int tier_key(const df_model *m, int p) {
    int t = 0;
    if (selects(m, p)) t = 4 + pool_tier(pools_of(m, p));
    else while (t < 3 && (256 << t) < p + 1) t++;
    return t;
}
/* Launches recorded once for the slot's key and replayed after (gmode 1, then 2): open before them,
   close after. NULL: queued one by one (no graphs, a traced, profiled or timed run, or no slot). */
static graph_slot *rec_open(df_card *c, graph_slot *slot) {
    int graph = c->graph;
#ifndef DF_INFERENCE
    c->l_rec = c->launches;
    if (c->trace || c->profile || c->kprof) graph = 0;
#endif
    if (!graph || !slot) return NULL;
    c->gmode = slot->exec ? 2 : 1;
    if (c->gmode == 1) { c->gr = graph_new(); c->n_gdep = 0; c->par = 0; }
    return slot;
}
static void rec_close(df_card *c, graph_slot *slot) {
    if (!slot) return;
    if (c->gmode == 1) {
        slot->exec = graph_exec(c->gr);
        DIAG(slot->launches = c->launches - c->l_rec);
    } else DIAG(c->launches += slot->launches);
    graph_run(slot->exec);
    c->gmode = 0;
}
static graph_slot *mslot(df_card *c, int kind, int i) { int t = tier_key(c->m, i); return t < GTIERS ? &c->mexec[5 * t + kind] : NULL; }

/* L-7 on the card: the greedy tokens of the logits of the n slots from slot 0 (am_tok[0 .. n - 1]);
   a value that is not finite sets the flag (L-1). */
static void pick_on_card(df_card *c, int n) {
    cu_ptr lg = c->g.logits, am = c->am, tok = c->am_tok, flag = c->g.flag;
    int V = c->m->n_vocab;
    uint64_t stride = c->last_only ? 0 : (uint64_t)c->slab;
    void *a[] = {&lg, &V, &stride, &am, &flag, &n}, *b[] = {&am, &n, &tok};
    DIAG(c->tag = "pick");
    fire(c, c->f_am_part, (size_t)DF_AM_W * 32 * (size_t)n, BXW, a);
    DIAG(c->tag = "pick");
    fire(c, c->f_am_pick, (size_t)32 * (size_t)n, BXW, b);
}

/* A step; logits: out, the head's logits (NULL: none); next: out, the greedy token the card picks
   from them (NULL: none; then only 4 bytes come back). */
static int step_core(df_card *c, int32_t token, float *logits, int32_t *next) {
    const df_model *m = c->m; const df_dev *g = &c->g;
    int E = m->n_embd, hcd = m->hc * E, p = c->pos, flag = 0, mode = next ? 2 : logits != NULL;
    if (c->bad || token < 0 || token >= m->n_vocab || p >= c->n_ctx) return c->bad = 1;
    DIAG(if (c->profile) c->t_last = now());
    c->tok[p] = token;
    text_cells(c, p, 1, c->rpos);
    c->gmode = 0;
    if (c->mtp_on && p > 0) {       /* the MTP block's caches at index p - 1: the pair (trunk streams at p - 1, this token); recorded by the tier of p - 1 */
        if (mtp_host(c, p - 1, &token)) return c->bad = 1;
        graph_slot *ms = rec_open(c, mslot(c, 0, p - 1));
        if (c->gmode != 2) { mtp_move(c); mtp_block(c, p - 1, 1, -1); }
        rec_close(c, ms);
    }
#ifndef DF_INFERENCE
    double ts = now(), tq = 0.0;
#endif
    if (host_in(c, p, c->host, 0)) return c->bad = 1;
    int t = tier_key(m, p);
    graph_slot *slot = rec_open(c, t < GTIERS ? &c->gexec[3 * t + mode] : NULL);
    htod(g->res, c->host, 4 * ((size_t)hcd + (size_t)E + 128 + DF_ST_N));
    mark(c, P_IO);
    DIAG(tq = now(); c->step_s[0] += tq - ts);

    if (c->gmode != 2) {
        layers(c);
        if (mode) head(c);
        if (next) pick_on_card(c, 1);
        if (m->mtp) copy(c, c->mh, g->res, (size_t)hcd);
        void *a[] = {&c->G};
        kick(c, c->k_finite, (size_t)hcd, a, 1);
    }
    if (slot) {
        rec_close(c, slot);
        if (p + 1 < c->n_ctx) { text_cells(c, p + 1, 1, c->rpos + 1); rope_tables(c, p + 1); }    /* the next cell's tables (as text), while the card works */
        DIAG(c->graphed++);
    }
    DIAG(ts = now(); c->step_s[1] += ts - tq);
    wait_all();
    mark(c, P_HEAD);
    int strict = 1;
    DIAG(strict = !c->dry);     /* --dry: empty kernels leave values that are not the model's; the step is timed, not checked */
    dtoh(&flag, g->flag, 4);
    if (flag && strict) return c->bad = 1;
    if (logits) { dtoh(logits, g->logits, 4 * (size_t)m->n_vocab); if (strict && df_nonfinite(logits, (size_t)m->n_vocab)) return c->bad = 1; }   /* L-1: the head's own weights */
    if (next) { dtoh(next, c->am_tok, 4); if (!strict && (*next < 0 || *next >= m->n_vocab)) *next = 0; }
    mark(c, P_IO);
    DIAG(c->step_s[2] += now() - ts);
    c->pos++; c->rpos++; DIAG(c->steps++);
    return 0;
}
int df_card_step(df_card *c, int32_t token, float *logits) { return step_core(c, token, logits, NULL); }
int df_card_step_id(df_card *c, int32_t token, int32_t *next) { return next ? step_core(c, token, NULL, next) : (c->bad = 1); }

/* ---- prefill ---- */

/* The selection dot product uses a warp per (position, index head, pool).
   Bound its launch by the last position of the proposed pass. */
static int pass_size(const df_model *m, int pos, int n) {
    if (selects(m, pos + n - 1)) {
        size_t warps = (size_t)m->idx_heads * (size_t)pools_of(m, pos + n - 1);
        if (warps) {
            size_t fit = (0x7FFFFFFFu / 32) / warps;
            if (fit < (size_t)n) return fit ? (int)fit : 1;
        }
    }
    return n;
}

/* T cells from c->pos, their tokens and RoPE positions already in c->tok and c->rp. */
static int prefill_core(df_card *c, int T, int from, df_logits_fn fn, void *user) {
    const df_model *m = c->m; const df_dev *g = &c->g;
    int E = m->n_embd, hcd = m->hc * E, flag = 0;
    for (int t0 = 0, n; t0 < T; t0 += n) {
        int w0;         /* the pass's first position whose logits are wanted */
#ifndef DF_INFERENCE
        long l0 = c->launches;
        if (c->profile) c->t_last = now();
#endif
        n = pass_size(m, c->pos, T - t0 < c->n_slot ? T - t0 : c->n_slot);
        w0 = !fn ? n : from > t0 ? from - t0 : 0;
        {   /* the positions' host parts side by side, one copy, then a launch that moves each into its slot */
            int nw = hcd + E + 128 + DF_ST_N, bad = 0, b;    /* b out here: MSVC's OpenMP takes no declaration in the loop */
            cu_ptr res = g->res;
            void *a[] = {&c->stage, &res, &nw, &n, &c->slab};
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(|:bad)
#endif
            for (b = 0; b < n; b++) bad |= host_in(c, c->pos + b, c->host_all + (size_t)b * (size_t)nw, 1);
            if (bad) return c->bad = 1;
            htod(c->stage, c->host_all, 4 * (size_t)nw * (size_t)n);
            fire(c, c->f_in_b, (size_t)nw * (size_t)n, BXW, a);
        }
        mark(c, P_IO);
        c->nb = n;
        layers(c);
        { void *a[] = {&c->G}; kick(c, c->k_finite, (size_t)hcd, a, 1); }
        if (w0 < n) { c->so = (cu_ptr)w0 * c->slab; c->nb = n - w0; head(c); }
        c->so = 0;
        if (m->mtp) {   /* the MTP block's caches at indices q - 1 for the pass's positions q: pairs (trunk streams at q - 1, token q); then mh */
            int back = c->pos > 0, k = n - !back;
            if (c->mtp_on && k > 0) {
                c->nb = k;
                if (mtp_in(c, c->pos - back, c->tok + c->pos + !back)) return c->bad = 1;
                mtp_block(c, c->pos - back, back, n - 1);
            } else copy(c, c->mh, g->res + (cu_ptr)(n - 1) * c->slab, (size_t)hcd);
        }
        c->nb = 0;
        wait_all();
        mark(c, P_HEAD);
        int strict = 1;
        DIAG(strict = !c->dry);     /* as in step_core */
        dtoh(&flag, g->flag, 4);
        if (flag && strict) return c->bad = 1;
        for (int b = w0; b < n; b++) {
            dtoh(c->logits, g->logits + (c->last_only ? 0 : (cu_ptr)b * c->slab), 4 * (size_t)m->n_vocab);
            if (strict && df_nonfinite(c->logits, (size_t)m->n_vocab)) return c->bad = 1;
            fn(user, c->pos + b, c->logits);
        }
        mark(c, P_IO);
        c->pos += n;
#ifndef DF_INFERENCE
        c->pre_n += n;
        c->pre_launches += c->launches - l0; c->launches = l0;
#endif
    }
    return 0;
}
int df_card_prefill(df_card *c, const int32_t *tok, int T, int from, df_logits_fn fn, void *user) {
    const df_model *m = c->m;
    if (c->bad || T < 0 || T > c->n_ctx - c->pos) return c->bad = 1;
    if (c->last_only && fn && T > 1 && from < T - 1) return c->bad = 1;
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= m->n_vocab) return c->bad = 1;
    memcpy(c->tok + c->pos, tok, sizeof(int32_t) * (size_t)T);
    text_cells(c, c->pos, T, c->rpos);
    if (prefill_core(c, T, from, fn, user)) return c->bad = 1;
    c->rpos += T;
    return 0;
}
/* df_feed_picture on the card: the cells' rows in place of token rows, their positions [t, y, x]. */
int df_card_feed_picture(df_card *c, const float *rows, int nx, int ny, df_logits_fn fn, void *user) {
    const df_model *m = c->m;
    int p0 = c->pos, r = c->rpos, T, bad;
    if (c->bad || !rows || nx < 1 || ny < 1 || nx > c->n_ctx || ny > c->n_ctx || (long)nx * ny > c->n_ctx - p0 ||
        r > (1 << 24) - (nx > ny ? nx : ny) - 1) return c->bad = 1;
    T = nx * ny;
    if (c->last_only && fn && T > 1) return c->bad = 1;
    if (df_nonfinite(rows, (size_t)T * (size_t)m->n_embd)) return c->bad = 1;
    for (int t = 0; t < T; t++) {
        int32_t *q = c->rp + 3 * (size_t)(p0 + t);
        c->tok[p0 + t] = (int32_t)m->ple_img;
        q[0] = r; q[1] = r + t / nx; q[2] = r + t % nx;
    }
    c->pic = rows; c->pic_p0 = p0; c->pic_n = T;
    bad = prefill_core(c, T, 0, fn, user);
    c->pic = NULL; c->pic_n = 0;
    if (bad) return c->bad = 1;
    c->rpos = r + (nx > ny ? nx : ny);
    return 0;
}

int df_card_pos(const df_card *c) { return c->pos; }
int df_card_rpos(const df_card *c) { return c->rpos; }
void df_card_reset(df_card *c) {
    if (c->rec_n) dev_zero(c->rec, (size_t)c->rec_n);
    dev_zero(c->g.flag, 4);                 /* a refused pass's mark goes with it */
    c->pos = 0; c->rpos = 0; c->bad = 0;
}

/* ---- checkpoints (df_ctx_keep): the recurrent region and the trunk's last residual streams ---- */

int df_card_keep(df_card *c, int n) {
    if (n < 1 || n > 4096 || c->ck_pos) return 1;
    if (!c->f_copy) c->f_copy = kget(c, "k_copy", &BXW, 0).f;
    c->ck_stride = ((size_t)c->rec_n + (c->mh ? 4 * (size_t)c->g.hc * (size_t)c->g.E : 0) + 255) & ~(size_t)255;
    c->ck_pos = (int *)xalloc((size_t)n * 2, sizeof(int));
    c->ck_rpos = c->ck_pos + n;
    for (int i = 0; i < n; i++) c->ck_pos[i] = -1;
    /* Save the state between turns. Leave room for graphs and the driver's
       working set. No weight, attention cache or live state moves off device. */
    size_t available, total, bytes = (size_t)n * c->ck_stride;
    dev_mem(&available, &total);
    if (total && c->m->gt && c->last_only && (bytes > available || available - bytes < ((size_t)256 << 20)))
        c->ck_host = (uint8_t *)xalloc((size_t)n, c->ck_stride);
    else c->ck = room(c, bytes);
    c->n_ck = n;
    return 0;
}
static void ck_copy(df_card *c, int slot, int out) {
    if (c->ck_host) {
        uint8_t *p = c->ck_host + (size_t)slot * c->ck_stride;
        size_t h = c->mh ? 4 * (size_t)c->g.hc * (size_t)c->g.E : 0;
        if (out) {
            if (c->rec_n) dtoh(p, c->rec, (size_t)c->rec_n);
            if (h) dtoh(p + c->rec_n, c->mh, h);
        } else {
            if (c->rec_n) htod(c->rec, p, (size_t)c->rec_n);
            if (h) htod(c->mh, p + c->rec_n, h);
        }
        return;
    }
    cu_ptr q = c->ck + (cu_ptr)slot * c->ck_stride;
    if (c->rec_n) { if (out) copy(c, q, c->rec, (size_t)c->rec_n / 4); else copy(c, c->rec, q, (size_t)c->rec_n / 4); }
    if (c->mh) { if (out) copy(c, q + c->rec_n, c->mh, (size_t)c->g.hc * (size_t)c->g.E); else copy(c, c->mh, q + c->rec_n, (size_t)c->g.hc * (size_t)c->g.E); }
}
int df_card_save(df_card *c, int slot) {
    if (c->bad || slot < 0 || slot >= c->n_ck) return 1;
    ck_copy(c, slot, 1);
    c->ck_pos[slot] = c->pos; c->ck_rpos[slot] = c->rpos;
    return 0;
}
int df_card_back(df_card *c, int slot) {
    if (slot < 0 || slot >= c->n_ck || c->ck_pos[slot] < 0) return 1;
    ck_copy(c, slot, 0);
    dev_zero(c->g.flag, 4);
    c->pos = c->ck_pos[slot]; c->rpos = c->ck_rpos[slot]; c->bad = 0;
    return 0;
}

/* ---- stash (df_run): a conversation set aside in host memory, as a checkpoint and the caches before it ---- */

static size_t stash_pools(const df_card *c, int pos) { return (size_t)(pos / c->m->kpool + 1); }
size_t df_card_stash_bytes(const df_card *c, int pos) {
    size_t n = c->ck_stride;
    for (int il = 0; il < c->m->n_layer; il++)        /* the trunk's: plain steps leave the MTP layer's unread */
        if (c->L[il].pc[0]) n += (size_t)pos * (c->pc_row[0] + c->pc_row[1] + c->pc_row[2] + c->pc_row[4] + c->pc_row[5] + c->pc_row[6]) + stash_pools(c, pos) * c->pc_row[3];
    return n + sizeof(int32_t) * (3 * (size_t)pos + 1);     /* then the cells' RoPE positions and the next text position */
}
/* The caches of positions [from, pos) (pools from from's on) between the card and h, laid out for pos. */
static uint8_t *stash_caches(df_card *c, uint8_t *h, int from, int pos, int out) {
    for (int il = 0; il < c->m->n_layer; il++) {
        const clayer *L = &c->L[il];
        if (!L->pc[0]) continue;
        for (int k = 0; k < 7; k++) {
            if (!c->pc_row[k]) continue;
            size_t row = c->pc_row[k], a = k != 3 ? (size_t)from : (size_t)(from / c->m->kpool), b = k != 3 ? (size_t)pos : stash_pools(c, pos);
            if (b > a) {
                if (out) dtoh(h + a * row, L->pc[k] + (cu_ptr)(a * row), (b - a) * row);
                else htod(L->pc[k] + (cu_ptr)(a * row), h + a * row, (b - a) * row);
            }
            h += b * row;
        }
    }
    return h;
}
int df_card_stash_out(df_card *c, int slot, void *host) {
    if (slot < 0 || slot >= c->n_ck || c->ck_pos[slot] < 0) return 1;
    wait_all();
    if (c->ck_host) memcpy(host, c->ck_host + (size_t)slot * c->ck_stride, c->ck_stride);
    else dtoh(host, c->ck + (cu_ptr)slot * c->ck_stride, c->ck_stride);
    int pos = c->ck_pos[slot];
    uint8_t *t = stash_caches(c, (uint8_t *)host + c->ck_stride, 0, pos, 1);
    memcpy(t, c->rp, sizeof(int32_t) * 3 * (size_t)pos);
    memcpy(t + sizeof(int32_t) * 3 * (size_t)pos, &c->ck_rpos[slot], sizeof(int32_t));
    return 0;
}
void df_card_bind(df_card *c) { (void)c; cu_bind(); }
int df_card_stash_in(df_card *c, const void *host, const int32_t *ids, int from, int pos) {
    const uint8_t *h = (const uint8_t *)host;
    if (pos < 1 || pos > c->n_ctx || from < 0 || from > pos || !c->ck_pos) return 1;
    wait_all();
    memcpy(c->tok + from, ids + from, sizeof(int32_t) * (size_t)(pos - from));    /* the n-gram rows read them */
    if (c->rec_n) htod(c->rec, h, (size_t)c->rec_n);
    if (c->mh) htod(c->mh, h + c->rec_n, 4 * (size_t)c->g.hc * (size_t)c->g.E);
    const uint8_t *t = stash_caches(c, (uint8_t *)h + c->ck_stride, from, pos, 0);
    memcpy(c->rp + 3 * (size_t)from, t + sizeof(int32_t) * 3 * (size_t)from, sizeof(int32_t) * 3 * (size_t)(pos - from));
    memcpy(&c->rpos, t + sizeof(int32_t) * 3 * (size_t)pos, sizeof(int32_t));
    dev_zero(c->g.flag, 4);
    c->pos = pos; c->bad = 0;
    return 0;
}
#ifndef DF_INFERENCE
void df_card_ffn_tap(df_card *c, const uint8_t *want, df_ffn_tap_fn fn, void *user) {
    const df_model *m = c->m;
    memcpy(c->tap_want, want, sizeof c->tap_want);
    c->ffn_tap = fn; c->ffn_tap_user = user;
    if (!c->tap_buf) c->tap_buf = (float *)xalloc((size_t)(m->n_embd + m->n_used * (2 + m->n_ff_exp)), sizeof(float));
}
#endif

/* ---- generation with MTP drafts ---- */

int df_card_mtp(df_card *c, int on) {
    if (!on) { c->mtp_on = 0; return 0; }
    if (!c->m->mtp || c->last_only) return 1;
    if (!c->sd) c->sd = room(c, (size_t)DF_MTP_MAX * (size_t)c->rec_n) - c->rec;     /* a snapshot per draft */
    c->mtp_on = 1;
    return 0;
}
#ifndef DF_INFERENCE
void df_card_draft(df_card *c, df_draft_fn fn, void *user) { c->draft = fn; c->draft_user = user; }
#endif

/* L-7: the largest value, the lower id on a tie. */
static int32_t argmax(const float *lg, int n) {
    int32_t best = 0;
    for (int j = 1; j < n; j++) if (lg[j] > lg[best]) best = j;
    return best;
}
/* The logits of slot b into lg; nonzero if one is not finite (L-1). */
static int logits_of(df_card *c, int b, float *lg) {
    size_t V = (size_t)c->m->n_vocab;
    dtoh(lg, c->g.logits + (cu_ptr)b * c->slab, 4 * V);
    return df_nonfinite(lg, V);
}
static int flagged(df_card *c) {
    int flag = 0;
    wait_all();
    dtoh(&flag, c->g.flag, 4);
    return flag;
}

/* df_generate on the card, the same bytes (df_model.c). A cycle at position p, y not yet fed: the
   block at index p - 1 on (mh, y) gives draft 1 and writes the block's caches there for good; each
   further draft is the block on its own streams and the draft before. Then one pass of the trunk on
   y and the drafts with a snapshot after each position but the last; the prefix the trunk itself
   picks is kept, and the state goes back to the snapshot after it. Last, the block's caches at the
   kept indices p .. p + a - 1, and mh = the trunk's streams at p + a. Cells the drafts wrote past
   those are written again before anything reads them, as in the CPU pass. */
/* The tokens the card picked for slots 0 .. n - 1 (pick_on_card), once its launches are done; nonzero
   on the flag. */
static int picks(df_card *c, int n, int32_t *out) {
    if (flagged(c)) return 1;
    dtoh(out, c->am_tok, 4 * (size_t)n);
    for (int b = 0; b < n; b++) if (out[b] < 0 || out[b] >= c->m->n_vocab) return 1;
    return 0;
}
/* df_card_generate (fn, logits to the host) and df_card_generate_ids (idf, the tokens the card picks). */
static int gen_core(df_card *c, int32_t y0, int n, int D, df_pick_fn fn, df_id_fn idf, void *user, int32_t *next, df_mtp_stats *st) {
    const df_model *m = c->m; const df_dev *g = &c->g;
    int E = m->n_embd, hcd = m->hc * E, V = m->n_vocab, nw = hcd + E + 128 + DF_ST_N, done = 0, ids = idf != NULL;
    if (c->bad || n < 0 || D < 0 || D > DF_MTP_MAX || y0 < 0 || y0 >= V || c->pos + n > c->n_ctx) return c->bad = 1;
    if (D > 0 && (!c->mtp_on || c->last_only || c->n_slot < D + 1)) return c->bad = 1;
    float *lg = ids ? NULL : (float *)xalloc((size_t)(D + 1) * (size_t)V, sizeof(float));
    int32_t y = y0, tok[DF_MTP_MAX + 1], vt[DF_MTP_MAX + 1];    /* vt: the trunk's picks at p .. p + Dc */
    for (int fed = 0; fed < n && !done && !c->bad;) {
        int p = c->pos, Dc = n - fed - 1 < D ? n - fed - 1 : D, a = 0;
#ifndef DF_INFERENCE
        double t0 = 0.0, t1 = 0.0, ts = 0.0; long l0 = 0, l1 = 0;
#endif
        if (p == 0 || pass_size(m, p, Dc + 1) < Dc + 1) Dc = 0;     /* no trunk state yet to seed a draft */
        tok[0] = y;
        text_cells(c, p, Dc + 1, c->rpos);     /* the drafts' cells; the trunk pass writes the same */
        if (!Dc) {
            if (ids ? step_core(c, y, NULL, vt) : df_card_step(c, y, lg)) break;
            if (!ids) vt[0] = argmax(lg, V);
        } else {
            DIAG(t0 = now(); l0 = c->launches);
            c->nb = 0; c->so = 0; c->gmode = 0;
            for (int d = 1; d <= Dc; d++) {
                DIAG(ts = now());
                if (mtp_host(c, p + d - 2, tok + d - 1)) { c->bad = 1; break; }
                DIAG(c->mtp_s[0][0] += now() - ts; ts = now());
                graph_slot *ds = rec_open(c, mslot(c, 1 + (d > 1) + 2 * ids, p + d - 2));
                if (c->gmode != 2) {
                    mtp_move(c);
                    mtp_block(c, p + d - 2, d == 1, -1);
                    head_with(c, c->mtp_head_norm, c->mtp_down, c->mtp_up);
                    if (ids) pick_on_card(c, 1);
                }
                rec_close(c, ds);
                DIAG(c->mtp_s[0][1] += now() - ts; ts = now());
                if (ids) {
                    if (picks(c, 1, tok + d)) { c->bad = 1; break; }
                    DIAG(c->mtp_s[0][2] += now() - ts);
#ifndef DF_INFERENCE
                    if (c->draft) tok[d] = c->draft(c->draft_user, p + d, tok[d], NULL);
                    if (tok[d] < 0 || tok[d] >= V) { c->bad = 1; break; }
#endif
                    continue;
                }
                if (flagged(c) || logits_of(c, 0, lg)) { c->bad = 1; break; }
                tok[d] = argmax(lg, V);
#ifndef DF_INFERENCE
                if (c->draft) tok[d] = c->draft(c->draft_user, p + d, tok[d], lg);
                if (tok[d] < 0 || tok[d] >= V) { c->bad = 1; break; }
#endif
            }
            if (c->bad) break;
            DIAG(t1 = now(); l1 = c->launches; c->mtp_t[0] += t1 - t0; c->mtp_l[0] += l1 - l0);
            int T = Dc + 1, bad = 0;
            cu_ptr res = g->res;
            void *in[] = {&c->stage, &res, &nw, &T, &c->slab}, *f[] = {&c->G};
            memcpy(c->tok + p, tok, sizeof(int32_t) * (size_t)T);
            for (int b = 0; b < T; b++) bad |= host_in(c, p + b, c->host_all + (size_t)b * (size_t)nw, 1);
            if (bad) { c->bad = 1; break; }
            htod(c->stage, c->host_all, 4 * (size_t)nw * (size_t)T);
            DIAG(ts = now(); c->mtp_s[1][0] += ts - t1);
            {
                int vk = tier_key(m, p + T - 1);
                graph_slot *vs = rec_open(c, vk < GTIERS ? &c->vexec[(2 * (T - 1) + ids) * GTIERS + vk] : NULL);     /* T is 2 .. DF_MTP_MAX + 1 */
                if (c->gmode != 2) {
                    fire(c, c->f_in_b, (size_t)nw * (size_t)T, BXW, in);
                    c->nb = T; c->snap_on = 1;
                    layers(c);
                    c->snap_on = 0;
                    kick(c, c->k_finite, (size_t)hcd, f, 1);
                    head(c);
                    c->nb = 0;
                    if (ids) pick_on_card(c, T);
                }
                rec_close(c, vs);
            }
            DIAG(c->mtp_s[1][1] += now() - ts; ts = now());
            if (ids) {
                if (picks(c, T, vt)) { c->bad = 1; break; }
            } else {
                if (flagged(c)) { c->bad = 1; break; }
                for (int t = 0; t < T && !bad; t++) bad = logits_of(c, t, lg + (size_t)t * (size_t)V);
                if (bad) { c->bad = 1; break; }
                for (int t = 0; t < T; t++) vt[t] = argmax(lg + (size_t)t * (size_t)V, V);
            }
            while (a < Dc && tok[a + 1] == vt[a]) a++;
            DIAG(t0 = now(); l0 = c->launches; c->mtp_t[1] += t0 - t1; c->mtp_l[1] += l0 - l1; c->mtp_s[1][2] += t0 - ts);
        }
        for (int t = 0; t <= a; t++)
            if (ids ? idf(user, p + t, vt[t]) : fn && fn(user, p + t, lg + (size_t)t * (size_t)V)) { a = t; done = 1; break; }
        if (Dc) {
            int back = a < Dc && c->rec_n, ck = tier_key(m, p + (a ? a - 1 : 0));
            if (a > 0) {
                c->nb = a;
                if (mtp_host(c, p, tok + 1)) { c->bad = 1; break; }
            }
            DIAG(ts = now(); c->mtp_s[2][0] += ts - t0);
            graph_slot *cs = rec_open(c, ck < GTIERS ? &c->cexec[(2 * a + back) * GTIERS + ck] : NULL);
            if (c->gmode != 2) {
                if (back) restore(c, a);
                if (a > 0) {
                    mtp_move(c);
                    mtp_block(c, p, 0, a);
                } else copy(c, c->mh, g->res, (size_t)hcd);
            }
            rec_close(c, cs);
            DIAG(c->mtp_s[2][1] += now() - ts; ts = now());
            c->nb = 0;
            if (flagged(c)) { c->bad = 1; break; }
            DIAG(c->mtp_s[2][2] += now() - ts);
            c->pos = p + a + 1; c->rpos += a + 1;
            DIAG(c->mtp_t[2] += now() - t0; c->mtp_l[2] += c->launches - l0; c->mtp_rounds++);
        }
        y = vt[a];
        fed += a + 1;
        if (st) { st->passes++; st->drafted += Dc; st->accepted += a; }
    }
    c->nb = 0; c->snap_on = 0;
    if (next) *next = y;
    free(lg);
    return c->bad;
}
int df_card_generate(df_card *c, int32_t y0, int n, int D, df_pick_fn fn, void *user, int32_t *next, df_mtp_stats *st) {
    return gen_core(c, y0, n, D, fn, NULL, user, next, st);
}
int df_card_generate_ids(df_card *c, int32_t y0, int n, int D, df_id_fn fn, void *user, int32_t *next, df_mtp_stats *st) {
    return fn ? gen_core(c, y0, n, D, NULL, fn, user, next, st) : (c->bad = 1);
}

#ifndef DF_INFERENCE
void df_card_report(const df_card *c, FILE *f) {
    size_t fr = 0, tot = 0;
    dev_mem(&fr, &tot);
    fprintf(f, "card memory: %.2f GiB held by this context", (double)c->bytes / 1073741824.0);
    if (tot) fprintf(f, ", %.2f of %.2f GiB free on the card", (double)fr / 1073741824.0, (double)tot / 1073741824.0);
    fprintf(f, "\nlaunches per step %.1f; %ld of %ld steps ran as one recorded graph\n", c->steps ? (double)c->launches / (double)c->steps : 0.0, c->graphed, c->steps);
    if (c->sms) fprintf(f, "multiprocessors on the card: %d; threads per block %u in the large products, %u in the few-row launches, %u in the others\n", c->sms, BXF, BXD, BXW);
    if (opt_fuse) fprintf(f, "--fuse %d; kernels the driver takes in blocks of 32 warps (1 in a step, 2 in a pass): k_up_mix %d, k_up_mix_q6 %d\n",
                          opt_fuse, c->k_up_mix.bar, c->k_up_mix_q6.bar);
    if (c->profile && c->steps + c->pre_n)
        for (int i = 0; i < P_N; i++) fprintf(f, "profile %-18s %9.3f ms per position\n", prof_name[i], 1e3 * c->prof[i] / (double)(c->steps + c->pre_n));
    if (c->pre_n) fprintf(f, "prefill: %ld positions, up to %d in a pass, %.1f launches per position\n", c->pre_n, c->n_slot, (double)c->pre_launches / (double)c->pre_n);
    if (c->steps)
        fprintf(f, "step split, ms per step as host inputs / queueing the launches / waiting for the card: %.3f / %.3f / %.3f\n",
                1e3 * c->step_s[0] / (double)c->steps, 1e3 * c->step_s[1] / (double)c->steps, 1e3 * c->step_s[2] / (double)c->steps);
    if (c->mtp_rounds) {
        double r = (double)c->mtp_rounds;
        fprintf(f, "mtp rounds with drafts: %ld; per round %.3f ms drafting (%.1f launches), %.3f ms trunk pass (%.1f), %.3f ms commit (%.1f)%s\n", c->mtp_rounds,
                1e3 * c->mtp_t[0] / r, (double)c->mtp_l[0] / r, 1e3 * c->mtp_t[1] / r, (double)c->mtp_l[1] / r, 1e3 * c->mtp_t[2] / r, (double)c->mtp_l[2] / r,
                c->draft ? "; drafting includes the draft callback" : "");
        fprintf(f, "mtp round split, ms per round as host inputs / queueing the recorded launches / waiting for the card:"
                " drafting %.3f / %.3f / %.3f, trunk pass %.3f / %.3f / %.3f, commit %.3f / %.3f / %.3f\n",
                1e3 * c->mtp_s[0][0] / r, 1e3 * c->mtp_s[0][1] / r, 1e3 * c->mtp_s[0][2] / r, 1e3 * c->mtp_s[1][0] / r, 1e3 * c->mtp_s[1][1] / r,
                1e3 * c->mtp_s[1][2] / r, 1e3 * c->mtp_s[2][0] / r, 1e3 * c->mtp_s[2][1] / r, 1e3 * c->mtp_s[2][2] / r);
    }
    if (c->kprof && c->steps + c->pre_n) {
        long units = c->steps + c->pre_n;
#ifndef DF_EMU
        fprintf(f, "registers per thread:");
        for (int k = 0; k < c->n_kn; k++) fprintf(f, " %s %d%s", c->kn[k].name, func_regs(c->kn[k].fn), k < c->n_kn - 1 ? "," : "\n");
#endif
        fprintf(f, "each launch waited for and timed alone (a wait is part of every figure):\n");
        for (int i = 0; i < c->n_kt; i++) {
            const char *n = "?";
            for (int k = 0; k < c->n_kn; k++) if (c->kn[k].fn == c->kt[i].fn) n = c->kn[k].name;
            fprintf(f, "kernel %-16s %-12s %10zu threads %7.1f per position  mean %8.1f us  least %8.1f us  %8.3f ms per position\n", n,
                    c->kt[i].tag ? c->kt[i].tag : "", c->kt[i].threads, (double)c->kt[i].n / (double)units,
                    1e6 * c->kt[i].t / (double)c->kt[i].n, 1e6 * c->kt[i].tmin, 1e3 * c->kt[i].t / (double)units);
        }
    }
}
#endif
