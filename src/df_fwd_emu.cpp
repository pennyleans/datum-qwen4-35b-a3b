/* Host emulation of the card forward kernels: df_fwd.cu compiled for the CPU. With -DDF_EMU the
   card path (df_card.c) runs on this, so the kernel source and the host driver are checked against
   the CPU pass without a card.
   A warp operation (the L-4 tree, a largest value, a value taken from another lane) needs all 32
   lanes at once. Here each lane of a warp is a context of its own: it runs until its next warp
   operation and parks; when all 32 are parked on the same operation the results are handed out and
   the lanes go on. Warps run one after another; at a block barrier a warp stays parked until every
   other warp of its block has reached the barrier or returned, so a block's lanes are all alive at once. */
#define DF_EMU
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>

enum { EMU_STACK = 1 << 18, EMU_BW = 32 };     /* EMU_BW: the most warps of a block */
static char *emu_stacks;
static int emu_cur, emu_w, emu_st[EMU_BW][32], emu_ops[EMU_BW][32], emu_src[32];    /* emu_w: the warp's place in its block; state: 0 can run, 1 parked, 2 returned */
#define emu_state emu_st[emu_w]
#define emu_op emu_ops[emu_w]
static float emu_val[32], emu_ret[32], emu_all[32];             /* emu_all: the 32 values of the last WALL */
static void (*emu_fn)(void **);
static void **emu_params;
static void emu_entry(void);

/* Switching between the launch loop and a lane. On x86-64 it is six pushes and a stack pointer
   (no system call); elsewhere, or with -DDF_EMU_UCONTEXT (sanitizer builds), ucontext. */
#if defined(__x86_64__) && !defined(DF_EMU_UCONTEXT)
extern "C" void df_emu_switch(void **save, void *load);
__asm__(".text\n.globl df_emu_switch\n.type df_emu_switch,@function\ndf_emu_switch:\n"
        "  pushq %rbp\n  pushq %rbx\n  pushq %r12\n  pushq %r13\n  pushq %r14\n  pushq %r15\n"
        "  movq %rsp,(%rdi)\n  movq %rsi,%rsp\n"
        "  popq %r15\n  popq %r14\n  popq %r13\n  popq %r12\n  popq %rbx\n  popq %rbp\n  ret\n"
        ".size df_emu_switch,.-df_emu_switch\n");
static void *emu_sps[EMU_BW][32], *emu_msp;
#define emu_sp emu_sps[emu_w]
static void lane_new(int l) {       /* the first switch returns into emu_entry on the lane's own stack */
    void **p = (void **)(emu_stacks + (size_t)(32 * emu_w + l + 1) * EMU_STACK);
    *--p = 0; *--p = (void *)emu_entry;
    for (int i = 0; i < 6; i++) *--p = 0;
    emu_sp[l] = p;
}
static void lane_run(int l) { df_emu_switch(&emu_msp, emu_sp[l]); }
static void lane_out(int l) { df_emu_switch(&emu_sp[l], emu_msp); }
#else
#include <ucontext.h>
static ucontext_t emu_main, emu_ctxs[EMU_BW][32];
#define emu_ctx emu_ctxs[emu_w]
static void lane_new(int l) {
    getcontext(&emu_ctx[l]);
    emu_ctx[l].uc_stack.ss_sp = emu_stacks + (size_t)(32 * emu_w + l) * EMU_STACK; emu_ctx[l].uc_stack.ss_size = EMU_STACK;
    emu_ctx[l].uc_link = &emu_main;
    makecontext(&emu_ctx[l], emu_entry, 0);
}
static void lane_run(int l) { swapcontext(&emu_main, &emu_ctx[l]); }
static void lane_out(int l) { swapcontext(&emu_ctx[l], &emu_main); }
#endif

#include "df_fwd.cu"
#include "df_vis.cu"     /* the vision tower's kernels (df_vis_card.c) */

static float emu_park(float v, int s, int op, int src) {
    int l = emu_cur;
    if (s != l) { fprintf(stderr, "df_fwd_emu: lane %d names itself %d\n", l, s); exit(3); }
    emu_val[l] = v; emu_op[l] = op; emu_src[l] = src; emu_state[l] = 1;
    lane_out(l);
    return emu_ret[l];
}
float df_emu_sync(float v, int s, int op) { return emu_park(v, s, op, 0); }
float df_emu_get(float v, int s, int src) { return emu_park(v, s, 2, src & 31); }
void df_emu_all(float v, int s, float *all) { emu_park(v, s, 3, 0); memcpy(all, emu_all, sizeof emu_all); }
/* mma.sync m16n8k32 on signed bytes: a lane parks with its words of A and B and leaves with its four
   sums. Lane 4 g + c holds A[g + 8 (reg mod 2)][4c + byte + 16 (reg / 2)], B[4c + byte + 16 reg][g]
   and D[g + 8 (reg / 2)][2c + reg mod 2] (the layout m3_probe derives from a card). */
static u32 emu_ma[32][4], emu_mb[32][2];
static int emu_md[32][4];
void df_emu_mma(int *d, const u32 *a, const u32 *b, int s) {
    memcpy(emu_ma[emu_cur], a, sizeof emu_ma[0]); memcpy(emu_mb[emu_cur], b, sizeof emu_mb[0]);
    emu_park(0.0f, s, 4, 0);
    memcpy(d, emu_md[emu_cur], sizeof emu_md[0]);
}
static void emu_mma_all(void) {
    static int A[16][32], B[32][8];
    for (int l = 0; l < 32; l++) {
        const int g = l >> 2, c = l & 3;
        for (int reg = 0; reg < 4; reg++) for (int by = 0; by < 4; by++) A[g + 8 * (reg & 1)][4 * c + by + 16 * (reg >> 1)] = (i8)(u8)(emu_ma[l][reg] >> (8 * by));
        for (int reg = 0; reg < 2; reg++) for (int by = 0; by < 4; by++) B[4 * c + by + 16 * reg][g] = (i8)(u8)(emu_mb[l][reg] >> (8 * by));
    }
    for (int l = 0; l < 32; l++) for (int reg = 0; reg < 4; reg++) {
        const int row = (l >> 2) + 8 * (reg >> 1), col = 2 * (l & 3) + (reg & 1);
        int t = 0;
        for (int i = 0; i < 32; i++) t += A[row][i] * B[i][col];
        emu_md[l][reg] = t;
    }
}
static void emu_entry(void) {
    emu_fn(emu_params);
    emu_state[emu_cur] = 2;
    lane_out(emu_cur);
    abort();                        /* a returned lane is never run again */
}

/* Warp w of the launch, at place wi of its block: from its start (fresh) or on from the block barrier
   it is parked at. Returns 1 when it parks at a block barrier (operation 6), 0 when it has returned. */
static int emu_warp(unsigned w, int wi, int fresh) {
    emu_w = df_emu_wib = wi;
    for (int l = 0; l < 32; l++) { if (fresh) lane_new(l); emu_state[l] = 0; }
    for (;;) {
        int parked = 0, done = 0;
        for (int l = 0; l < 32; l++) if (emu_state[l] == 0) {
            emu_cur = l; df_emu_tid = (int)(w * 32) + l;
            lane_run(l);
        }
        for (int l = 0; l < 32; l++) { parked += emu_state[l] == 1; done += emu_state[l] == 2; }
        if (done == 32) return 0;
        for (int l = 1; l < 32 && parked == 32; l++) if (emu_op[l] != emu_op[0]) parked = 0;
        if (parked != 32) { fprintf(stderr, "df_fwd_emu: lanes of a warp disagree\n"); exit(3); }
        if (emu_op[0] == 6) return 1;
        if (emu_op[0] == 0) { float t = tree32a(emu_val); for (int l = 0; l < 32; l++) emu_ret[l] = t; }
        else if (emu_op[0] == 1) { float m = emu_val[0]; for (int j = 1; j < 32; j++) if (emu_val[j] > m) m = emu_val[j]; for (int l = 0; l < 32; l++) emu_ret[l] = m; }
        else if (emu_op[0] == 2) for (int l = 0; l < 32; l++) emu_ret[l] = emu_val[emu_src[l]];
        else if (emu_op[0] == 4) emu_mma_all();
        else if (emu_op[0] == 5) { }    /* WSYNC: every lane has reached it */
        else memcpy(emu_all, emu_val, sizeof emu_val);
        for (int l = 0; l < 32; l++) emu_state[l] = 0;
    }
}
/* Blocks of bx threads, one after another. A block's warps run in order, each to its end or to a
   block barrier; the parked ones then go on, in order, to the next barrier or their end. */
extern "C" void df_fwd_emu_launch(void *fn, unsigned threads, unsigned bx, void **params) {
    const unsigned bw = bx / 32;
    if (bw < 1 || bw > EMU_BW) { fprintf(stderr, "df_fwd_emu: a block of %u threads\n", bx); exit(3); }
    if (!emu_stacks && !(emu_stacks = (char *)malloc((size_t)EMU_BW * 32 * EMU_STACK))) { fprintf(stderr, "df_fwd_emu: memory\n"); exit(3); }
    emu_fn = (void (*)(void **))fn; emu_params = params;
    for (unsigned b = 0, nw = threads / 32; b < nw; b += bw) {
        unsigned held = 0, e = b + bw < nw ? b + bw : nw;
        for (unsigned w = b; w < e; w++) held |= (unsigned)emu_warp(w, (int)(w - b), 1) << (w - b);
        while (held) {
            unsigned next = 0;
            for (unsigned w = b; w < e; w++) if (held >> (w - b) & 1) next |= (unsigned)emu_warp(w, (int)(w - b), 0) << (w - b);
            held = next;
        }
    }
}

template <class... A, size_t... I> static void call(void (*f)(A...), void **p, std::index_sequence<I...>) { f(*(A *)p[I]...); }
template <class... A> static void call(void (*f)(A...), void **p) { call(f, p, std::index_sequence_for<A...>{}); }
/* A recorded launch keeps its parameters' values as they were when it was added (cuGraphAddKernelNode
   copies them): a copy of each, and pointers to the copies. Never freed (a graph lives as long as its card). */
template <class... A, size_t... I> static void **snap(void (*)(A...), void **p, std::index_sequence<I...>) {
    auto *v = new std::tuple<A...>(*(A *)p[I]...);
    void **q = new void *[sizeof...(A) + 1];
    ((q[I] = (void *)&std::get<I>(*v)), ...);
    return q;
}
template <class... A> static void **snap(void (*f)(A...), void **p) { return snap(f, p, std::index_sequence_for<A...>{}); }
/* Every kernel has a prefill twin (name_b); k_gdn_hist_b, k_ple_hist_b, k_mvf_b, k_in_b and k_mtp_pair_b serve the prefill pass
   alone (a step runs k_mtp_pair_b as a pass of one), k_copy, k_am_part and k_am_pick both. */
#ifdef DF_PACKED_QSA
#define QSA_VALUE(X) X(k_qsa_val4)
#else
#define QSA_VALUE(X) X(k_qsa_val)
#endif
#ifdef DF_PACKED
#define NORM(X) X(k_gdn_norm_code)
#define ROUTE(X) X(k_route_group)
#else
#define NORM(X) X(k_gdn_norm)
#define ROUTE(X) X(k_route)
#endif
/* The cache format's entry of a kv module (DF_KV, the experiment --kv). */
#if DF_KV == 16
#define KVE(X) X(k_kv16)
#elif DF_KV == 8
#define KVE(X) X(k_kv8)
#elif DF_KV == 3
#define KVE(X) X(k_kv3)
#else
#define KVE(X)
#endif
#define TWINNED(X) X(k_mv) X(k_mv_q8) X(k_mv_qk) X(k_mv_q6) X(k_mv_iq4) X(k_mv_deep) X(k_mv_q8_deep) X(k_rms) X(k_out_res) X(k_out_res_q8) X(k_up_mix) X(k_up_mix_q6) X(k_ffn_out_qk8) X(k_finite) X(k_gdn_conv) X(k_gdn_ab) NORM(X) \
    X(k_softmax) ROUTE(X) X(k_ffn_out) X(k_qsa_norm) X(k_qsa_pool) X(k_qsa_dot) X(k_qsa_score) X(k_qsa_rank) X(k_qsa_top) X(k_qsa_cells) \
    X(k_qsa_logit) QSA_VALUE(X) X(k_ple_gate) X(k_ple_conv) X(k_act32) X(k_fwht64) X(k_act64r) X(k_mv_gt) X(k_ffn_out_gt8)
#define T(name) static void t_##name(void **p) { call(name, p); } static void **s_##name(void **p) { return snap(name, p); }
#define T2(name) T(name) T(name##_b)
/* The tensor-core kernels of a prefill pass (name_m). */
#ifdef DF_PACKED_EXPERT
#define ACT_M(X) X(k_act32_x8)
#define EXPERTS(X) X(k_ff_pack) X(k_ffx_iq4_packed) X(k_ffd_qk_packed) X(k_ff_pack_gt) X(k_ffx_gt_packed) X(k_ffd_gt_packed)
#else
#define ACT_M(X) X(k_act32)
#define EXPERTS(X) X(k_ffx_iq4) X(k_ffd_qk)
#endif
#define TENSOR(X) X(k_mv) X(k_mv_q8) X(k_mv_qk) X(k_mv_iq4) X(k_out_res) X(k_out_res_q8) ACT_M(X) \
    X(k_up_mix) X(k_up_mix_q6) X(k_ffn_cnt) X(k_ffn_grp) X(k_ffx) X(k_ffd) EXPERTS(X) X(k_ffn_mix) X(k_ffn_mix_q8)
#define TM(name) T(name##_m)
/* The short-pass kernels (name_t, name_t4). */
#define SHORT(X) X(k_mv) X(k_mv_q8) X(k_mv_qk) X(k_mv_q6) X(k_mv_iq4) X(k_out_res) X(k_out_res_q8)
#define TT(name) T(name##_t) T(name##_t4)
TWINNED(T2) TENSOR(TM) SHORT(TT) T(k_gdn_ab_w) T(k_qsa_valc) T(k_softmax1) T(k_qsa_logit_s) T(k_gdn_hist_b) T(k_ple_hist_b) T(k_mvf_b) T(k_in_b) T(k_copy) T(k_mtp_pair_b) T(k_am_part) T(k_am_pick) KVE(T)
#define VIS(X) X(k_vis_mm) X(k_vis_ln) X(k_vis_rope) X(k_vis_softmax) X(k_vis_gelu) X(k_vis_add) X(k_vis_embed)
VIS(T)
#define E(name) {#name, t_##name, s_##name},
#define E2(name) E(name) E(name##_b)
#define EM(name) E(name##_m)
#define ET(name) E(name##_t) E(name##_t4)
static const struct { const char *name; void (*fn)(void **); void **(*snap)(void **); } table[] = {TWINNED(E2) TENSOR(EM) SHORT(ET) E(k_gdn_ab_w) E(k_qsa_valc) E(k_softmax1) E(k_qsa_logit_s) E(k_gdn_hist_b) E(k_ple_hist_b) E(k_mvf_b) E(k_in_b) E(k_copy) E(k_mtp_pair_b) E(k_am_part) E(k_am_pick) KVE(E) VIS(E)};

extern "C" void *df_fwd_emu_lookup(const char *name) {
    for (unsigned i = 0; i < sizeof table / sizeof table[0]; i++)
        if (!strcmp(name, table[i].name)) return (void *)table[i].fn;
    return 0;
}
/* The parameters of a launch of fn, copied for a recorded graph (df_card.c graph_add). */
extern "C" void **df_fwd_emu_snap(void *fn, void **params) {
    for (unsigned i = 0; i < sizeof table / sizeof table[0]; i++)
        if ((void *)table[i].fn == fn) return table[i].snap(params);
    fprintf(stderr, "df_fwd_emu: no kernel at %p\n", fn);
    exit(3);
}
