/* Qwen4 (qwen4exp) forward pass under the arithmetic law. See df_model.h, GRAPH.md, LAW.md.
 * Every reduction here is one of: the L-4 reduction (32 stripes and a fixed tree: K->matvec,
 * K->dot, K->sum, K->sumsq, and the attention value sum), or an explicit left-to-right loop over
 * a small fixed count (hyper streams, conv taps, pooled keys, indexer heads, experts used).
 * Build with contraction off. */
#include "df_model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

/* ---------- load ---------- */

typedef struct { df_model *m; char *err; int cap; int bad; float **own; int n_own; } ld_t;

static void fail(ld_t *l, const char *fmt, const char *a) {
    if (!l->bad) snprintf(l->err, (size_t)l->cap, fmt, a);
    l->bad = 1;
}
static const df_tensor *opt(ld_t *l, const char *fmt, int il) {
    char name[96];
    snprintf(name, sizeof name, fmt, il);
    return df_gguf_tensor(l->m->g, name);
}
/* A matrix used through matvec: rows of n_in, n_out rows in all (higher dims folded into rows). */
static const df_tensor *mat(ld_t *l, const char *fmt, int il, int64_t n_in, int64_t n_out) {
    char name[96];
    snprintf(name, sizeof name, fmt, il);
    const df_tensor *t = df_gguf_tensor(l->m->g, name);
    if (!t) { fail(l, "missing tensor %s", name); return NULL; }
    if (t->ne[0] != n_in || t->ne[1] * t->ne[2] * t->ne[3] != n_out || !df_row_bytes(t->type, (int)n_in)) {
        fail(l, "tensor %s: shape or type outside the law", name); return NULL;
    }
    return t;
}
/* A small tensor decoded whole to binary32. */
static const float *vec(ld_t *l, const char *fmt, int il, int64_t n) {
    char name[96];
    snprintf(name, sizeof name, fmt, il);
    const df_tensor *t = df_gguf_tensor(l->m->g, name);
    if (!t) { fail(l, "missing tensor %s", name); return NULL; }
    int64_t tot = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    if (tot != n || !(t->type == DF_F32 || t->type == DF_F16 || t->type == DF_BF16)) {
        fail(l, "tensor %s: shape or type outside the law", name); return NULL;
    }
    float *w = (float *)malloc(sizeof(float) * (size_t)n);
    df_row_decode(t->type, t->data, (int)n, w);
    for (int64_t i = 0; i < n; i++) if (!(w[i] - w[i] == 0.0f)) { fail(l, "tensor %s: non-finite value", name); break; }
    df_model *m = l->m; (void)m;
    l->own = (float **)realloc(l->own, sizeof *l->own * (size_t)(l->n_own + 1));
    l->own[l->n_own++] = w;
    return w;
}
static uint64_t key_u(ld_t *l, const char *key, int required, uint64_t dflt) {
    uint64_t v;
    if (df_gguf_u64(l->m->g, key, &v)) { if (required) fail(l, "missing key %s", key); return dflt; }
    return v;
}

static int ends(const char *s, const char *t) { size_t a = strlen(s), b = strlen(t); return a >= b && !strcmp(s + a - b, t); }

/* Edition 3 (L-8b). DF_GT1_XS and DF_GT2_XS hold routed expert banks only, DF_GT1_E128, DF_GT2_E128 and
   DF_GT4_E128 the n-gram table only. Any such tensor needs datum.gt.law_edition 3 and the other datum.gt keys, data at a
   multiple of 4 bytes, and every block canonical (df_gt_check). Gate and up of a layer are both edition 3
   or neither, since they read one rotated input. */
static int opt_direct;     /* df_model_direct: 0, 1 or 2 */
void df_model_direct(int on) { opt_direct = on == 2 ? 2 : on != 0; }
/* Blocks [b0, b1) of t: the first that is not canonical (its rule in *rule), else b1 and *rule 0. */
static size_t gt_scan(const df_tensor *t, int bb, size_t b0, size_t b1, int *rule) {
    for (size_t b = b0; b < b1; b++) {
        int r = df_gt_check(t->type, t->data + b * (size_t)bb);
        if (r) { *rule = r; return b; }
    }
    *rule = 0;
    return b1;
}
/* The first block of t that is not canonical and its rule (*rule 0: none). Chunks of the tensor go on
   all cores at once where the build has a way (libdispatch on Apple, OpenMP); the lowest failing block
   wins, so the answer does not depend on the schedule. */
static size_t gt_first_bad(const df_tensor *t, int bb, int *rule) {
    const size_t nb = t->bytes / (size_t)bb, CH = (size_t)1 << 16, nc = (nb + CH - 1) / CH;
    size_t *fb = nc > 1 ? (size_t *)malloc(nc * sizeof(size_t)) : NULL;
    int *fr = fb ? (int *)malloc(nc * sizeof(int)) : NULL;
    if (!fr) { free(fb); return gt_scan(t, bb, 0, nb, rule); }
#if defined(__APPLE__)
    dispatch_apply(nc, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        fb[ci] = gt_scan(t, bb, ci * CH, ci * CH + CH < nb ? ci * CH + CH : nb, &fr[ci]);
    });
#else
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (long ci = 0; ci < (long)nc; ci++)
        fb[ci] = gt_scan(t, bb, (size_t)ci * CH, (size_t)ci * CH + CH < nb ? (size_t)ci * CH + CH : nb, &fr[ci]);
#endif
    size_t b = nb;
    *rule = 0;
    for (size_t ci = 0; ci < nc; ci++) if (fr[ci]) { b = fb[ci]; *rule = fr[ci]; break; }
    free(fb); free(fr);
    return b;
}

int df_model_gt_check(const df_tensor *t, const uint8_t *d, size_t b0, size_t k, char *msg, int cap) {
    int el, bb = df_type_block(t->type, &el);
    const size_t CH = (size_t)1 << 14, nc = (k + CH - 1) / CH;
    size_t bad = k; int rule = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (long ci = 0; ci < (long)nc; ci++) {
        const size_t e = (size_t)ci * CH + CH < k ? (size_t)ci * CH + CH : k;
        for (size_t b = (size_t)ci * CH; b < e; b++) {
            const int r = df_gt_check(t->type, d + b * (size_t)bb);
            if (!r) continue;
#ifdef _OPENMP
            #pragma omp critical(df_gt_first)
#endif
            if (b < bad) { bad = b; rule = r; }
            break;
        }
    }
    if (!rule) return 0;
    snprintf(msg, (size_t)cap, "tensor %s block %zu: %s (L-8b rule %d)", t->name, b0 + bad, df_gt_rule(rule), rule);
    return 1;
}

static void gt_load(ld_t *l, df_model *m) {
    char msg[192];
    const df_gguf *g = m->g;
    uint8_t *buf = NULL; size_t cap = 0;
    /* The n-gram table first, then the rest: the check reads every block once, and the routed experts,
       read last, are then still in the page cache when the card maps them (a file set larger than RAM). */
    for (int pass = 0; pass < 2; pass++)
    for (int i = 0; i < df_gguf_n_tensors(g) && !l->bad; i++) {
        const df_tensor *t = df_gguf_tensor_at(g, i);
        if (!DF_IS_GT(t->type) || (strcmp(t->name, "per_layer_token_embd.weight") == 0) == pass) continue;
        m->gt = 1;
        int xs = t->type == DF_GT1_XS || t->type == DF_GT2_XS;
        int routed = !strncmp(t->name, "blk.", 4) && (ends(t->name, ".ffn_gate_exps.weight") || ends(t->name, ".ffn_up_exps.weight")
                     || ends(t->name, ".ffn_gate_up_exps.weight") || ends(t->name, ".ffn_down_exps.weight"));
        if (xs ? !routed : strcmp(t->name, "per_layer_token_embd.weight")) { free(buf); fail(l, "tensor %s: an edition 3 type outside the routed experts and the n-gram table", t->name); return; }
        if ((uintptr_t)t->data % 4) { free(buf); fail(l, "tensor %s: edition 3 data does not start at a multiple of 4 bytes", t->name); return; }
        int el, bb = df_type_block(t->type, &el);
        /* the expert banks go to the card: their check reads past the page cache (direct). The n-gram table
           stays in host memory, read a row per position: its check reads the mapping, which leaves the
           table resident for those reads. */
        if (opt_direct == 2 && xs && !m->n_mod) { m->gt_card_check = 1; continue; }     /* the card checks them as it reads them; under mods (L-9) here, since a patched bank goes up from its copy */
        const int direct = opt_direct && xs;
        if (!direct) {     /* the mapping, all cores at once (gt_first_bad) */
            int r = 0;
            size_t b = gt_first_bad(t, bb, &r);
            if (r) {
                snprintf(msg, sizeof msg, "tensor %s block %zu: %s (L-8b rule %d)", t->name, b, df_gt_rule(r), r);
                free(buf); fail(l, "%s", msg); return;
            }
            continue;
        }
        const size_t nb = t->bytes / (size_t)bb, step = ((size_t)64 << 20) / (size_t)bb;
        for (size_t b0 = 0; b0 < nb; b0 += step) {     /* a span of blocks read past the page cache */
            const size_t k = nb - b0 < step ? nb - b0 : step;
            const uint8_t *d = df_gguf_read(g, t->data + b0 * (size_t)bb, k * (size_t)bb, &buf, &cap);
            if (!d) d = t->data + b0 * (size_t)bb;
            for (size_t b = 0; b < k; b++) {
                int r = df_gt_check(t->type, d + b * (size_t)bb);
                if (r) {
                    snprintf(msg, sizeof msg, "tensor %s block %zu: %s (L-8b rule %d)", t->name, b0 + b, df_gt_rule(r), r);
                    free(buf); fail(l, "%s", msg); return;
                }
            }
        }
    }
    free(buf);
    if (!m->gt) return;
    uint64_t ed = key_u(l, "datum.gt.law_edition", 1, 0), hb = key_u(l, "datum.gt.hadamard_block", 1, 0);
    uint64_t rr = key_u(l, "datum.gt.routed_hadamard", 1, 0), re = key_u(l, "datum.gt.engram_hadamard", 1, 0);
    const char *src; size_t sn;
    if (df_gguf_str(g, "datum.gt.source_sha256", &src, &sn)) fail(l, "missing key %s", "datum.gt.source_sha256");
    if (l->bad) return;
    if (ed != 3) { fail(l, "%s", "edition 3 tensors and datum.gt.law_edition is not 3"); return; }
    if (hb != 64 || m->n_embd % 64 || m->n_ff_exp % 64) { fail(l, "%s", "datum.gt.hadamard_block is not 64, or a width is not a multiple of 64"); return; }
    for (int il = 0; il < m->n_layer + m->mtp; il++) {
        df_layer *y = &m->L[il];
        int gu = y->gate_up_exps ? DF_IS_GT(y->gate_up_exps->type) : DF_IS_GT(y->gate_exps->type);
        if (!y->gate_up_exps && gu != DF_IS_GT(y->up_exps->type)) { fail(l, "%s", "gate and up of a layer: one is edition 3 and the other is not"); return; }
        y->rot_in = (uint8_t)(rr && gu);
        y->rot_mid = (uint8_t)(rr && DF_IS_GT(y->down_exps->type));
    }
    m->rot_engram = (uint8_t)(re && m->ple_table && DF_IS_GT(m->ple_table->type));
}

/* The tensors of layer il: trunk layers, and the MTP block at index n_layer (a QSA layer). */
static void load_layer(ld_t *l, df_model *m, int il) {
    static const char *blk[2] = {"attn", "ffn"};
    int E = m->n_embd, hc = m->hc, hcd = hc * E, lr = m->hc_lr;
    df_layer *y = &m->L[il];
    char f[96];
    for (int b = 0; b < 2; b++) {
        snprintf(f, sizeof f, "blk.%%d.hc_%s_norm.weight", blk[b]); y->hc_norm[b] = vec(l, f, il, hcd);
        snprintf(f, sizeof f, "blk.%%d.hc_%s_up.weight", blk[b]); y->hc_up[b] = mat(l, f, il, lr, hcd);
        snprintf(f, sizeof f, "blk.%%d.hc_%s_down_inject.weight", blk[b]);
        if (opt(l, f, il)) y->hc_down_inject[b] = mat(l, f, il, hcd, lr + hc);
        else {
            snprintf(f, sizeof f, "blk.%%d.hc_%s_down.weight", blk[b]); y->hc_down[b] = mat(l, f, il, hcd, lr);
            snprintf(f, sizeof f, "blk.%%d.hc_%s_inject.weight", blk[b]); y->hc_inject[b] = mat(l, f, il, hcd, hc);
        }
    }
    if (!m->recr[il]) {
        int hd = m->head_dim;
        y->wq = mat(l, "blk.%d.attn_q.weight", il, E, 2 * hd * m->n_head);
        y->wk = mat(l, "blk.%d.attn_k.weight", il, E, hd * m->n_head_kv);
        y->wv = mat(l, "blk.%d.attn_v.weight", il, E, hd * m->n_head_kv);
        y->wo = mat(l, "blk.%d.attn_output.weight", il, hd * m->n_head, E);
        y->q_norm = vec(l, "blk.%d.attn_q_norm.weight", il, hd);
        y->k_norm = vec(l, "blk.%d.attn_k_norm.weight", il, hd);
        y->idx_q = mat(l, "blk.%d.indexer.q_proj.weight", il, E, m->idx_heads * m->idx_dim);
        y->idx_k = mat(l, "blk.%d.indexer.k_proj.weight", il, E, m->idx_dim);
        y->idx_q_norm = vec(l, "blk.%d.indexer.q_norm.weight", il, m->idx_dim);
        y->idx_k_norm = vec(l, "blk.%d.indexer.k_norm.weight", il, m->idx_dim);
    } else {
        int S = m->ssm_state, kd = S * m->ssm_k_heads, vd = S * m->ssm_v_heads, cd = 2 * kd + vd;
        if (opt(l, "blk.%d.attn_qkv_gate.weight", il)) y->wqkv_z = mat(l, "blk.%d.attn_qkv_gate.weight", il, E, cd + vd);
        else {
            y->wqkv = mat(l, "blk.%d.attn_qkv.weight", il, E, cd);
            y->wqkv_gate = mat(l, "blk.%d.attn_gate.weight", il, E, vd);
        }
        if (opt(l, "blk.%d.ssm_beta_alpha.weight", il)) y->ssm_ba = mat(l, "blk.%d.ssm_beta_alpha.weight", il, E, 2 * m->ssm_v_heads);
        else {
            y->ssm_beta = mat(l, "blk.%d.ssm_beta.weight", il, E, m->ssm_v_heads);
            y->ssm_alpha = mat(l, "blk.%d.ssm_alpha.weight", il, E, m->ssm_v_heads);
        }
        y->ssm_conv = vec(l, "blk.%d.ssm_conv1d.weight", il, (int64_t)m->ssm_conv_k * cd);
        y->ssm_dt = vec(l, "blk.%d.ssm_dt.bias", il, m->ssm_v_heads);
        y->ssm_a = vec(l, "blk.%d.ssm_a", il, m->ssm_v_heads);
        y->ssm_norm = vec(l, "blk.%d.ssm_norm.weight", il, S);
        y->ssm_out = mat(l, "blk.%d.ssm_out.weight", il, vd, E);
    }
    if (il == m->ple_layer) {
        y->ple_key = mat(l, "blk.%d.ple_key.weight", il, E, hcd);
        y->ple_value = mat(l, "blk.%d.ple_value.weight", il, E, E);
        y->ple_norm_key = vec(l, "blk.%d.ple_norm_key.weight", il, hcd);
        y->ple_norm_query = vec(l, "blk.%d.ple_norm_query.weight", il, hcd);
        y->ple_norm_conv = vec(l, "blk.%d.ple_norm_conv.weight", il, hcd);
        y->ple_conv = vec(l, "blk.%d.ple_conv1d.weight", il, (int64_t)m->ple_kern * hcd);
    }
    y->gate_inp = mat(l, "blk.%d.ffn_gate_inp.weight", il, E, m->n_expert);
    y->down_exps = mat(l, "blk.%d.ffn_down_exps.weight", il, m->n_ff_exp, (int64_t)E * m->n_expert);
    if (opt(l, "blk.%d.ffn_gate_up_exps.weight", il)) y->gate_up_exps = mat(l, "blk.%d.ffn_gate_up_exps.weight", il, E, (int64_t)2 * m->n_ff_exp * m->n_expert);
    else {
        y->gate_exps = mat(l, "blk.%d.ffn_gate_exps.weight", il, E, (int64_t)m->n_ff_exp * m->n_expert);
        y->up_exps = mat(l, "blk.%d.ffn_up_exps.weight", il, E, (int64_t)m->n_ff_exp * m->n_expert);
    }
    y->gate_inp_shexp = mat(l, "blk.%d.ffn_gate_inp_shexp.weight", il, E, 1);
    y->gate_shexp = mat(l, "blk.%d.ffn_gate_shexp.weight", il, E, m->n_ff_shexp);
    y->up_shexp = mat(l, "blk.%d.ffn_up_shexp.weight", il, E, m->n_ff_shexp);
    y->down_shexp = mat(l, "blk.%d.ffn_down_shexp.weight", il, m->n_ff_shexp, E);
}

int df_mod_is(const df_gguf *g);
int df_mod_mount(df_model *m, int flags, char *err, int cap);

df_model *df_model_load(const char **paths, int n_paths, char *err, int cap) { return df_model_load_flags(paths, n_paths, 0, err, cap); }
df_model *df_model_load_flags(const char **paths, int n_paths, int flags, char *err, int cap) {
    df_gguf *g = NULL, *mod[DF_MAX_MOD];
    int n_mod = 0;
    for (int i = 0; i < n_paths; i++) {
        df_gguf *n = df_gguf_open(NULL, paths[i], err, cap);      /* L-9: a mod stays its own set */
        if (n && df_mod_is(n)) {
            if (!g && n_mod < DF_MAX_MOD) { mod[n_mod++] = n; continue; }
            df_gguf_close(n); n = NULL;
            if (g) snprintf(err, (size_t)cap, "%s: a mod comes before the model's files", paths[i]);
            else snprintf(err, (size_t)cap, "%s: more than %d mods", paths[i], DF_MAX_MOD);
        }
        if (n) { df_gguf_close(n); n = df_gguf_open(g, paths[i], err, cap); }
        if (!n) { df_gguf_close(g); while (n_mod) df_gguf_close(mod[--n_mod]); return NULL; }
        g = n;
    }
    if (!g) { snprintf(err, (size_t)cap, "%s", "no model file, only mods"); while (n_mod) df_gguf_close(mod[--n_mod]); return NULL; }
    df_model *m = (df_model *)calloc(1, sizeof *m);
    m->g = g;
    for (int i = 0; i < n_mod; i++) m->mod[i] = mod[i];
    m->n_mod = n_mod;
    ld_t l = {m, err, cap, 0, NULL, 0};
    const char *arch; size_t an;
    if (df_gguf_str(g, "general.architecture", &arch, &an) || an != 8 || memcmp(arch, "qwen4exp", 8) != 0)
        fail(&l, "%s: architecture is not qwen4exp", paths[0]);

    int n_all = (int)key_u(&l, "qwen4exp.block_count", 1, 0);
    int n_mtp = (int)key_u(&l, "qwen4exp.nextn_predict_layers", 0, 0);
    m->n_layer = n_all - n_mtp;
    m->n_embd = (int)key_u(&l, "qwen4exp.embedding_length", 1, 0);
    m->hc = (int)key_u(&l, "qwen4exp.hyper_connection.count", 1, 0);
    m->hc_lr = (int)key_u(&l, "qwen4exp.hyper_connection.low_rank", 1, 0);
    m->n_head = (int)key_u(&l, "qwen4exp.attention.head_count", 1, 0);
    m->n_head_kv = (int)key_u(&l, "qwen4exp.attention.head_count_kv", 1, 0);
    m->head_dim = (int)key_u(&l, "qwen4exp.attention.key_length", 1, 0);
    m->n_expert = (int)key_u(&l, "qwen4exp.expert_count", 1, 0);
    m->n_used = (int)key_u(&l, "qwen4exp.expert_used_count", 1, 0);
    m->n_ff_exp = (int)key_u(&l, "qwen4exp.expert_feed_forward_length", 1, 0);
    m->n_ff_shexp = (int)key_u(&l, "qwen4exp.expert_shared_feed_forward_length", 1, 0);
    m->idx_heads = (int)key_u(&l, "qwen4exp.attention.indexer.head_count", 1, 0);
    m->idx_dim = (int)key_u(&l, "qwen4exp.attention.indexer.key_length", 1, 0);
    m->idx_top_k = (int)key_u(&l, "qwen4exp.attention.indexer.top_k", 1, 0);
    m->ssm_conv_k = (int)key_u(&l, "qwen4exp.ssm.conv_kernel", 1, 0);
    m->ssm_state = (int)key_u(&l, "qwen4exp.ssm.state_size", 1, 0);
    m->ssm_k_heads = (int)key_u(&l, "qwen4exp.ssm.group_count", 1, 0);
    m->ssm_v_heads = (int)key_u(&l, "qwen4exp.ssm.time_step_rank", 1, 0);
    m->n_rot = (int)key_u(&l, "qwen4exp.rope.dimension_count", 1, 0);
    if (df_gguf_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", &m->eps)) fail(&l, "missing key %s", "layer_norm_rms_epsilon");
    m->expert_scale = 0.0f;
    df_gguf_f32(g, "qwen4exp.expert_weights_scale", &m->expert_scale);
    float att_scale = 0.0f;
    if (!df_gguf_f32(g, "qwen4exp.attention.scale", &att_scale) && att_scale != 0.0f) fail(&l, "%s is set: outside the law", "attention.scale");
    if (l.bad || m->n_layer <= 0 || m->n_layer > DF_MAX_LAYER) { fail(&l, "%s: bad header", paths[0]); goto out; }
    if (m->n_used < 1 || m->n_used > m->n_expert || m->n_used > 64) { fail(&l, "%s: expert_used_count outside 1 .. min(expert_count, 64)", paths[0]); goto out; }
    m->kq_scale = 1.0f / sqrtf((float)m->head_dim);

    /* RoPE: the frequency ratio is the correctly rounded value of freq_base^(-2/n_rot). One
     * pair of constants is pinned; any other file is refused until its value is pinned too. */
    {
        float fb = 0.0f;
        int et; uint64_t cnt; const uint8_t *p;
        df_gguf_f32(g, "qwen4exp.rope.freq_base", &fb);
        if (fb == 10000000.0f && m->n_rot == 64) m->theta_scale = 0x1.356656p-1f;
        else fail(&l, "%s: rope constants not pinned", paths[0]);
        /* text positions feed the t, y and x sections alike; the z section must be empty */
        if (df_gguf_arr(g, "qwen4exp.rope.dimension_sections", &et, &cnt, &p) || cnt < 4 ||
            df_gguf_arr_u64(et, p, 3) != 0 ||
            df_gguf_arr_u64(et, p, 0) + df_gguf_arr_u64(et, p, 1) + df_gguf_arr_u64(et, p, 2) != (uint64_t)m->n_rot / 2 ||
            3 * df_gguf_arr_u64(et, p, 0) < (uint64_t)m->n_rot / 2 || 3 * df_gguf_arr_u64(et, p, 1) < (uint64_t)m->n_rot / 2 - 1 ||
            3 * df_gguf_arr_u64(et, p, 2) < (uint64_t)m->n_rot / 2 - 2)
            fail(&l, "%s: rope sections outside the law", paths[0]);
        else for (int i = 0; i < 3; i++) m->rope_sec[i] = (int)df_gguf_arr_u64(et, p, (uint64_t)i);
    }
    /* layer kinds */
    {
        int et; uint64_t cnt; const uint8_t *p;
        if (!df_gguf_arr(g, "qwen4exp.attention.recurrent_layers", &et, &cnt, &p)) {
            for (int il = 0; il < m->n_layer; il++) m->recr[il] = (uint64_t)il < cnt && df_gguf_arr_u64(et, p, (uint64_t)il) != 0;
        } else {
            uint64_t iv = key_u(&l, "qwen4exp.full_attention_interval", 0, 4);
            if (!iv) { fail(&l, "%s: full_attention_interval is 0", paths[0]); goto out; }
            for (int il = 0; il < m->n_layer; il++) m->recr[il] = (uint64_t)(il + 1) % iv != 0;
        }
        m->kpool = 0;
        if (!df_gguf_arr(g, "qwen4exp.attention.compress_ratios", &et, &cnt, &p)) {
            for (int il = 0; il < m->n_layer && (uint64_t)il < cnt; il++) {
                int r = (int)df_gguf_arr_u64(et, p, (uint64_t)il);
                if (m->recr[il] ? r != 0 : (r < 2 || (m->kpool && r != m->kpool))) fail(&l, "%s: compress ratios outside the law", paths[0]);
                if (r) m->kpool = r;
            }
        }
        if (m->kpool < 2 || m->idx_top_k % m->kpool) fail(&l, "%s: compress ratio outside the law", paths[0]);
    }
    /* PLE */
    {
        int et; uint64_t cnt; const uint8_t *p;
        m->ple_layer = -1;
        if (!df_gguf_arr(g, "qwen4exp.ple.layers", &et, &cnt, &p) && cnt > 0) {
            if (cnt != 1) fail(&l, "%s: more than one PLE layer", paths[0]);
            m->ple_layer = (int)df_gguf_arr_u64(et, p, 0);
            m->ple_ngram = (int)key_u(&l, "qwen4exp.ple.ngram_size", 1, 0);
            m->ple_per_gram = (int)key_u(&l, "qwen4exp.ple.heads_per_ngram", 1, 0);
            m->ple_kern = (int)key_u(&l, "qwen4exp.ple.conv_kernel", 1, 0);
            m->ple_eos = (int64_t)key_u(&l, "qwen4exp.ple.eos_token_id", 1, 0);
            m->ple_img = (int64_t)key_u(&l, "qwen4exp.ple.image_token_id", 0, 0);
            if (m->ple_img == 0) m->ple_img = m->ple_eos;
            m->ple_head_dim = (int)key_u(&l, "qwen4exp.embedding_length_per_layer_input", 1, 0);
            m->ple_heads = (m->ple_ngram - 1) * m->ple_per_gram;
            if (m->ple_ngram < 2 || m->ple_ngram > 8 || m->ple_heads < 1 || m->ple_heads > DF_MAX_PLE_HEADS ||
                m->ple_heads * m->ple_head_dim != m->n_embd || m->ple_layer < 0 || m->ple_layer >= m->n_layer || !m->recr[m->ple_layer])
                fail(&l, "%s: PLE constants outside the law", paths[0]);
            else {
                if (df_gguf_arr(g, "qwen4exp.ple.layer_multipliers", &et, &cnt, &p) || cnt < (uint64_t)m->ple_ngram) fail(&l, "missing key %s", "ple.layer_multipliers");
                else for (int i = 0; i < m->ple_ngram; i++) m->ple_mult[i] = df_gguf_arr_u64(et, p, (uint64_t)i);
                if (df_gguf_arr(g, "qwen4exp.ple.head_offsets", &et, &cnt, &p) || cnt < (uint64_t)m->ple_heads) fail(&l, "missing key %s", "ple.head_offsets");
                else for (int i = 0; i < m->ple_heads; i++) m->ple_off[i] = (uint32_t)df_gguf_arr_u64(et, p, (uint64_t)i);
                if (df_gguf_arr(g, "qwen4exp.ple.head_vocab_sizes", &et, &cnt, &p) || cnt < (uint64_t)m->ple_heads) fail(&l, "missing key %s", "ple.head_vocab_sizes");
                else for (int i = 0; i < m->ple_heads; i++) m->ple_vocab[i] = (uint32_t)df_gguf_arr_u64(et, p, (uint64_t)i);
            }
        }
    }
    if (l.bad) goto out;

    int E = m->n_embd, hc = m->hc, hcd = hc * E, lr = m->hc_lr;
    m->tok_embd = opt(&l, "token_embd.weight", 0);
    if (!m->tok_embd || m->tok_embd->ne[0] != E || !df_row_bytes(m->tok_embd->type, E)) { fail(&l, "tensor %s outside the law", "token_embd.weight"); goto out; }
    m->n_vocab = (int)m->tok_embd->ne[1];
    m->output = opt(&l, "output.weight", 0);
    if (!m->output) m->output = m->tok_embd;
    else if (m->output->ne[0] != E || m->output->ne[1] != m->n_vocab || !df_row_bytes(m->output->type, E)) fail(&l, "tensor %s outside the law", "output.weight");
    m->head_norm = vec(&l, "output_hc_norm.weight", 0, hcd);
    m->head_down = mat(&l, "output_hc_down.weight", 0, hcd, lr);
    m->head_up = mat(&l, "output_hc_up.weight", 0, lr, hcd);
    if (m->ple_layer >= 0) {
        m->ple_table = opt(&l, "per_layer_token_embd.weight", 0);
        if (!m->ple_table || m->ple_table->ne[0] != m->ple_head_dim || !df_row_bytes(m->ple_table->type, m->ple_head_dim))
            fail(&l, "tensor %s missing or outside the law (pass the PLE table file)", "per_layer_token_embd.weight");
        else for (int h = 0; h < m->ple_heads; h++)
            if ((int64_t)m->ple_off[h] + m->ple_vocab[h] > m->ple_table->ne[1] || m->ple_vocab[h] == 0) fail(&l, "%s: PLE head range past the table", paths[0]);
        if (opt(&l, "per_layer_token_embd.scale", 0)) fail(&l, "%s: scaled PLE table is outside the law", paths[0]);
    }
    for (int il = 0; il < m->n_layer && !l.bad; il++) load_layer(&l, m, il);
    /* MTP (GRAPH.md "MTP block"): loaded when the set holds it; a file without it runs as before */
    if (!l.bad && n_mtp == 1 && opt(&l, "blk.%d.nextn.eh_proj.weight", m->n_layer)) {
        int il = m->n_layer;
        int et; uint64_t cnt; const uint8_t *p;
        if (il + 1 > DF_MAX_LAYER) fail(&l, "%s: no room for the MTP block", paths[0]);
        else if (!df_gguf_arr(g, "qwen4exp.attention.compress_ratios", &et, &cnt, &p) && (uint64_t)il < cnt && (int)df_gguf_arr_u64(et, p, (uint64_t)il) != m->kpool)
            fail(&l, "%s: compress ratio of the MTP block outside the law", paths[0]);
        else {
            m->mtp = 1; m->recr[il] = 0;
            load_layer(&l, m, il);
            m->mtp_eh = mat(&l, "blk.%d.nextn.eh_proj.weight", il, 2 * E, E);
            m->mtp_enorm = vec(&l, "blk.%d.nextn.enorm.weight", il, E);
            m->mtp_hnorm = vec(&l, "blk.%d.nextn.hnorm.weight", il, hcd);
            m->mtp_head_norm = vec(&l, "blk.%d.nextn.hc_head_norm.weight", il, hcd);
            m->mtp_head_down = mat(&l, "blk.%d.nextn.hc_head_down.weight", il, hcd, lr);
            m->mtp_head_up = mat(&l, "blk.%d.nextn.hc_head_up.weight", il, lr, hcd);
        }
    }
    if (!l.bad) gt_load(&l, m);
    if (!l.bad && m->n_mod && df_mod_mount(m, flags, err, cap)) l.bad = 1;
out:
    m->own = l.own; m->n_own = l.n_own;
    if (l.bad) { df_model_free(m); return NULL; }
    return m;
}

size_t df_model_release_host(const df_model *m) {
    const uint8_t *keep[2] = {m->tok_embd->data, m->ple_table ? m->ple_table->data : NULL};
    const size_t n[2] = {m->tok_embd->bytes, m->ple_table ? m->ple_table->bytes : 0};
    return df_gguf_release(m->g, keep, n, 2);
}
size_t df_model_release_span(const df_model *m, const uint8_t *p, size_t bytes) {
    const uint8_t *keep[2] = {m->tok_embd->data, m->ple_table ? m->ple_table->data : NULL};
    const size_t n[2] = {m->tok_embd->bytes, m->ple_table ? m->ple_table->bytes : 0};
    return df_gguf_release_span(m->g, p, bytes, keep, n, 2);
}
void df_model_free(df_model *m) {
    if (!m) return;
    for (int i = 0; i < m->n_own; i++) free(m->own[i]);
    free(m->own);
    df_gguf_close(m->g);
    for (int i = 0; i < m->n_mod; i++) df_gguf_close(m->mod[i]);
    for (int il = 0; il < DF_MAX_LAYER; il++) free((void *)m->L[il].scales);
    for (int i = 0; i < m->n_mod_copy; i++) { df_pages_free((void *)m->mod_copy[i]->data, m->mod_copy[i]->bytes); free(m->mod_copy[i]); }
    free(m);
}

/* ---------- context ---------- */

struct df_ctx {
    const df_model *m;
    const df_kernels *K;
    int n_ctx, pos, threads, bad;
    int rpos;                     /* the RoPE position of the next text token (pos until a picture) */
    int32_t *rp;                  /* [cell][3]: the RoPE position t, y, x each cell took */
#ifndef DF_INFERENCE
    int ed1;                      /* 1 = edition 1 of L-5 (float form on coded weights); not a law run */
    df_tap_fn tap; void *tap_user;
#endif
    int32_t *tok;                 /* tokens fed so far */
    float *res;                   /* [hc][n_embd] residual streams */
    float *kc[DF_MAX_LAYER];      /* QSA: K cache [cell][n_head_kv][head_dim] */
    float *vc[DF_MAX_LAYER];      /* QSA: V cache */
    float *ir[DF_MAX_LAYER];      /* QSA: raw indexer key [cell][idx_dim] */
    float *ip[DF_MAX_LAYER];      /* QSA: pooled indexer key [pool][idx_dim] */
    float *cs[DF_MAX_LAYER];      /* linear: conv history [ssm_conv_k - 1][conv_dim], oldest first */
    float *st[DF_MAX_LAYER];      /* linear: state [v_head][S][S] */
    float *ph;                    /* PLE conv history [(kern - 1) * ngram][hc_dim], oldest first */
    float *rc, *rs;               /* RoPE cos, sin for the current position [n_rot / 2] */
    float *t0, *t1, *t2, *t3;     /* scratch */
    float *sel_k, *sel_v, *att;   /* gathered rows and attention weights */
    float *vp;                    /* 32 stripes of the attention value sum [32][head_dim] */
    int32_t *cells, *pick;
    float *score;
    long mod_ent;                 /* L-9: steps in which a spliced expert entered */
    int mtp_on;                   /* MTP: the block's caches follow the trunk */
    float *mres, *mh, *mrot;      /* MTP: its residual streams [hc * n_embd]; h_norm [hc * n_embd] and the pair [2 n_embd]; RoPE */
    float *snap; size_t snap_n;   /* the trunk's recurrent state after each position of a pass: [DF_MTP_MAX][snap_n] */
    uint8_t *scx;                 /* L-9 scales: one expert part's rows with a mod's block scales */
    float *keep; int *keep_pos, *keep_rpos, n_keep; size_t keep_n;    /* checkpoints: [n_keep][keep_n], the position each holds (-1: none), its rpos */
#ifndef DF_INFERENCE
    df_draft_fn draft; void *draft_user;
#endif
};

static void *zalloc(size_t n, size_t sz) { void *p = calloc(n ? n : 1, sz); if (!p) { fprintf(stderr, "Datum: out of memory\n"); exit(3); } return p; }

df_ctx *df_ctx_new(const df_model *m, const df_kernels *k, int n_ctx, int threads) {
    df_ctx *c = (df_ctx *)zalloc(1, sizeof *c);
    int E = m->n_embd, hcd = m->hc * E, hd = m->head_dim;
    c->m = m; c->K = k; c->n_ctx = n_ctx; c->threads = threads;
    c->tok = (int32_t *)zalloc((size_t)n_ctx, sizeof(int32_t));
    c->rp = (int32_t *)zalloc((size_t)n_ctx * 3, sizeof(int32_t));
    c->res = (float *)zalloc((size_t)hcd, sizeof(float));
    int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads;
    for (int il = 0; il < m->n_layer; il++) {
        if (!m->recr[il]) {
            c->kc[il] = (float *)zalloc((size_t)n_ctx * (size_t)(m->n_head_kv * hd), sizeof(float));
            c->vc[il] = (float *)zalloc((size_t)n_ctx * (size_t)(m->n_head_kv * hd), sizeof(float));
            c->ir[il] = (float *)zalloc((size_t)n_ctx * (size_t)m->idx_dim, sizeof(float));
            c->ip[il] = (float *)zalloc((size_t)(n_ctx / m->kpool + 1) * (size_t)m->idx_dim, sizeof(float));
        } else {
            c->cs[il] = (float *)zalloc((size_t)(m->ssm_conv_k - 1) * (size_t)cd, sizeof(float));
            c->st[il] = (float *)zalloc((size_t)m->ssm_v_heads * (size_t)S * (size_t)S, sizeof(float));
        }
    }
    if (m->ple_layer >= 0) c->ph = (float *)zalloc((size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd, sizeof(float));
    c->rc = (float *)zalloc((size_t)m->n_rot / 2, sizeof(float));
    c->rs = (float *)zalloc((size_t)m->n_rot / 2, sizeof(float));
    /* scratch: every use is below the sum of the widest vectors of the step */
    size_t big = (size_t)hcd * 2 + (size_t)cd * 2 + (size_t)m->n_head * (size_t)hd * 2 + (size_t)(m->n_expert + m->k_sp_max) * 2
               + (size_t)(m->n_ff_exp + m->n_ff_shexp) * 4 + (size_t)(m->hc_lr + m->hc) + 4096;
    c->t0 = (float *)zalloc(big, sizeof(float)); c->t1 = (float *)zalloc(big, sizeof(float));
    c->t2 = (float *)zalloc(big, sizeof(float)); c->t3 = (float *)zalloc(big, sizeof(float));
    int max_sel = m->idx_top_k + m->kpool;
    c->sel_k = (float *)zalloc((size_t)max_sel * (size_t)hd, sizeof(float));
    c->sel_v = (float *)zalloc((size_t)max_sel * (size_t)hd, sizeof(float));
    c->att = (float *)zalloc((size_t)max_sel * 2, sizeof(float));
    c->vp = (float *)zalloc(32 * (size_t)hd, sizeof(float));
    c->cells = (int32_t *)zalloc((size_t)max_sel, sizeof(int32_t));
    c->pick = (int32_t *)zalloc((size_t)(m->idx_top_k / m->kpool + 1), sizeof(int32_t));
    c->score = (float *)zalloc((size_t)(n_ctx / m->kpool + 1), sizeof(float));
    if (m->n_scaled) c->scx = (uint8_t *)zalloc((size_t)m->n_embd * (size_t)m->n_ff_exp / DF_QK, DF_GT2_BYTES);
    return c;
}

void df_ctx_free(df_ctx *c) {
    if (!c) return;
    for (int il = 0; il < DF_MAX_LAYER; il++) { free(c->kc[il]); free(c->vc[il]); free(c->ir[il]); free(c->ip[il]); free(c->cs[il]); free(c->st[il]); }
    free(c->tok); free(c->rp); free(c->res); free(c->ph); free(c->rc); free(c->rs);
    free(c->t0); free(c->t1); free(c->t2); free(c->t3);
    free(c->sel_k); free(c->sel_v); free(c->att); free(c->vp); free(c->cells); free(c->pick); free(c->score);
    free(c->mres); free(c->mh); free(c->mrot); free(c->snap); free(c->scx); free(c->keep); free(c->keep_pos); free(c);
}
int df_ctx_pos(const df_ctx *c) { return c->pos; }
long df_ctx_mod_entries(const df_ctx *c) { return c->mod_ent; }
int df_ctx_rpos(const df_ctx *c) { return c->rpos; }
int df_ctx_size(const df_ctx *c) { return c->n_ctx; }

/* ---- checkpoints ---- */

/* A checkpoint holds what a later position reads and the next token does not rewrite: the recurrent
   state (every linear layer's state and conv history, the n-gram history) and the residual streams of
   the last fed position (the MTP block's input). The sparse layers' caches are kept by position, so the
   positions below the checkpoint's are already right and the tokens fed after it overwrite the rest. */
static size_t keep_floats(const df_model *m) {
    int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads, nr = 0;
    for (int il = 0; il < m->n_layer; il++) nr += m->recr[il];
    return (size_t)nr * ((size_t)m->ssm_v_heads * (size_t)S * (size_t)S + (size_t)(m->ssm_conv_k - 1) * (size_t)cd)
         + (m->ple_layer >= 0 ? (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)(m->hc * m->n_embd) : 0)
         + (size_t)(m->hc * m->n_embd);
}
int df_ctx_keep(df_ctx *c, int n) {
    if (n < 1 || n > 4096 || c->keep) return 1;
    c->keep_n = keep_floats(c->m);
    c->keep = (float *)calloc((size_t)n * c->keep_n, sizeof(float));
    c->keep_pos = (int *)malloc((size_t)n * 2 * sizeof(int));
    if (!c->keep || !c->keep_pos) { free(c->keep); free(c->keep_pos); c->keep = NULL; c->keep_pos = NULL; return 1; }
    c->keep_rpos = c->keep_pos + n;
    for (int i = 0; i < n; i++) c->keep_pos[i] = -1;
    c->n_keep = n;
    return 0;
}
static void keep_copy(df_ctx *c, float *q, int out) {
    const df_model *m = c->m;
    int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads, hcd = m->hc * m->n_embd;
    size_t nst = (size_t)m->ssm_v_heads * (size_t)S * (size_t)S, ncs = (size_t)(m->ssm_conv_k - 1) * (size_t)cd;
    size_t nph = m->ple_layer >= 0 ? (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd : 0;
#define KC(dst, src, n) (out ? memcpy(q + (dst), (src), sizeof(float) * (n)) : memcpy((src), q + (dst), sizeof(float) * (n)))
    size_t at = 0;
    for (int il = 0; il < m->n_layer; il++) if (m->recr[il]) { KC(at, c->st[il], nst); KC(at + nst, c->cs[il], ncs); at += nst + ncs; }
    if (nph) KC(at, c->ph, nph);
    KC(at + nph, c->res, (size_t)hcd);
#undef KC
}
int df_ctx_save(df_ctx *c, int slot) {
    if (c->bad || slot < 0 || slot >= c->n_keep) return 1;
    keep_copy(c, c->keep + (size_t)slot * c->keep_n, 1);
    c->keep_pos[slot] = c->pos; c->keep_rpos[slot] = c->rpos;
    return 0;
}
void df_ctx_reset(df_ctx *c) {
    const df_model *m = c->m;
    int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads, hcd = m->hc * m->n_embd;
    for (int il = 0; il < m->n_layer; il++) if (m->recr[il]) {
        memset(c->st[il], 0, sizeof(float) * (size_t)m->ssm_v_heads * (size_t)S * (size_t)S);
        memset(c->cs[il], 0, sizeof(float) * (size_t)(m->ssm_conv_k - 1) * (size_t)cd);
    }
    if (c->ph) memset(c->ph, 0, sizeof(float) * (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd);
    memset(c->res, 0, sizeof(float) * (size_t)hcd);
    c->pos = 0; c->rpos = 0; c->bad = 0;
}
int df_ctx_back(df_ctx *c, int slot) {
    if (slot < 0 || slot >= c->n_keep || c->keep_pos[slot] < 0) return 1;
    keep_copy(c, c->keep + (size_t)slot * c->keep_n, 0);
    c->pos = c->keep_pos[slot]; c->rpos = c->keep_rpos[slot]; c->bad = 0;
    return 0;
}

/* The stash: a checkpoint, then for each attention layer kc, vc, ir of positions [0, pos) and ip of the pools
   up to pos's, each laid out for pos; then the RoPE positions of cells [0, pos) and the next text position,
   as int32 in float slots. */
static size_t pools_of(const df_model *m, int pos) { return (size_t)(pos / m->kpool + 1); }
size_t df_ctx_stash_bytes(const df_ctx *c, int pos) {
    const df_model *m = c->m;
    size_t kv = (size_t)m->n_head_kv * (size_t)m->head_dim, id = (size_t)m->idx_dim, n = c->keep_n;
    for (int il = 0; il < m->n_layer; il++) if (!m->recr[il]) n += (size_t)pos * (2 * kv + id) + pools_of(m, pos) * id;
    return sizeof(float) * (n + 3 * (size_t)pos + 1);
}
static float *stash_caches(df_ctx *c, float *h, int from, int pos, int out) {
    const df_model *m = c->m;
    size_t kv = (size_t)m->n_head_kv * (size_t)m->head_dim, id = (size_t)m->idx_dim;
    for (int il = 0; il < m->n_layer; il++) {
        if (m->recr[il]) continue;
        float *arr[4] = {c->kc[il], c->vc[il], c->ir[il], c->ip[il]};
        for (int k = 0; k < 4; k++) {
            size_t row = k < 2 ? kv : id, a = k < 3 ? (size_t)from : (size_t)(from / m->kpool), b = k < 3 ? (size_t)pos : pools_of(m, pos);
            if (b > a) { if (out) memcpy(h + a * row, arr[k] + a * row, sizeof(float) * (b - a) * row); else memcpy(arr[k] + a * row, h + a * row, sizeof(float) * (b - a) * row); }
            h += b * row;
        }
    }
    return h;
}
int df_ctx_stash_out(df_ctx *c, int slot, void *host) {
    if (slot < 0 || slot >= c->n_keep || c->keep_pos[slot] < 0) return 1;
    memcpy(host, c->keep + (size_t)slot * c->keep_n, sizeof(float) * c->keep_n);
    int pos = c->keep_pos[slot];
    float *t = stash_caches(c, (float *)host + c->keep_n, 0, pos, 1);
    memcpy(t, c->rp, sizeof(int32_t) * 3 * (size_t)pos);
    memcpy(t + 3 * (size_t)pos, &c->keep_rpos[slot], sizeof(int32_t));
    return 0;
}
int df_ctx_stash_in(df_ctx *c, const void *host, const int32_t *ids, int from, int pos) {
    if (pos < 1 || pos > c->n_ctx || from < 0 || from > pos || !c->keep) return 1;
    memcpy(c->tok + from, ids + from, sizeof(int32_t) * (size_t)(pos - from));    /* the n-gram rows read them */
    keep_copy(c, (float *)host, 0);
    const float *t = stash_caches(c, (float *)host + c->keep_n, from, pos, 0);
    memcpy(c->rp + 3 * (size_t)from, t + 3 * (size_t)from, sizeof(int32_t) * 3 * (size_t)(pos - from));
    memcpy(&c->rpos, t + 3 * (size_t)pos, sizeof(int32_t));
    c->pos = pos; c->bad = 0;
    return 0;
}
#ifdef DF_INFERENCE
#define TAP(name, il, x, n) ((void)sizeof(il))
#else
void df_ctx_tap(df_ctx *c, df_tap_fn fn, void *user) { c->tap = fn; c->tap_user = user; }
void df_ctx_edition1(df_ctx *c, int on) { c->ed1 = on; }
void df_ctx_draft(df_ctx *c, df_draft_fn fn, void *user) { c->draft = fn; c->draft_user = user; }
#define TAP(name, il, x, n) do { if (c->tap) c->tap(c->tap_user, name, il, x, n); } while (0)
#endif

/* ---------- pieces ---------- */

/* y = W x, rows split across threads. Each output is its own reduction, so the split is free.
 * A coded tensor takes the exact form of L-5: codes once, then every row against them. */
static void mv_plain(const df_ctx *c, const df_tensor *w, size_t row0, int n_in, int n_out, const float *x, float *y);
static void mv(const df_ctx *c, const df_tensor *w, size_t row0, int n_in, int n_out, const float *x, float *y) {
    int coded = df_int_covers(w->type, n_in);
#ifndef DF_INFERENCE
    if (c->ed1) coded = 0;
#endif
    if (!coded) { mv_plain(c, w, row0, n_in, n_out, x, y); return; }
    df_act32 a; size_t rb = df_row_bytes(w->type, n_in); const uint8_t *base = w->data + row0 * rb;
    a.n = n_in;
    a.q = (int8_t *)zalloc((size_t)n_in, 1); a.d = (float *)zalloc((size_t)(n_in / 32), sizeof(float));
    a.sub = (int32_t *)zalloc((size_t)(n_in / 32), sizeof(int32_t));
    c->K->act32(x, &a);
    int nc = (n_out + 31) / 32, i;     /* index declared outside: MSVC's OpenMP 2.0 wants that form */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(c->threads) if (c->threads > 1 && (long)n_in * n_out >= 200000)
#endif
    for (i = 0; i < nc; i++) {
        int r0 = i * 32, nr = n_out - r0 < 32 ? n_out - r0 : 32;
        c->K->int_matvec(w->type, base + (size_t)r0 * rb, n_in, nr, &a, y + r0);
    }
    free(a.q); free(a.d); free(a.sub);
}
static void mv_plain(const df_ctx *c, const df_tensor *w, size_t row0, int n_in, int n_out, const float *x, float *y) {
    size_t rb = df_row_bytes(w->type, n_in);
    const uint8_t *base = w->data + row0 * rb;
    int chunk = 32;
#ifdef _OPENMP
    if (c->threads > 1 && (long)n_in * n_out >= 200000) {
        int nc = (n_out + chunk - 1) / chunk, i;   /* index declared outside: MSVC's OpenMP 2.0 wants that form */
        #pragma omp parallel for schedule(static) num_threads(c->threads)
        for (i = 0; i < nc; i++) {
            int r0 = i * chunk, nr = n_out - r0 < chunk ? n_out - r0 : chunk;
            c->K->matvec(w->type, base + (size_t)r0 * rb, n_in, nr, x, y + r0);
        }
        return;
    }
#endif
    (void)chunk;
    c->K->matvec(w->type, base, n_in, n_out, x, y);
}
static void mvf(const df_ctx *c, const float *w, int n_in, int n_out, const float *x, float *y) {
    c->K->matvec(DF_F32, w, n_in, n_out, x, y);
}


/* RoPE table for one position: a chain of binary32 products for the angle, then L-6 sin/cos. M-RoPE
 * (IMROPE, as stock's ggml_mrope_cache_init): one chain per section from its own position, all stepping
 * together; pair i reads section i % 3 while i < 3 * that section's count, else a fourth chain from 0. */
int df_rope_table3(const df_model *m, int t, int y, int x, float *rc, float *rs) {
    float th[4] = {(float)t, (float)y, (float)x, 0.0f};
    for (int i = 0; i < m->n_rot / 2; i++) {
        int s = i % 3;
        if (i >= 3 * m->rope_sec[s]) s = 3;
        if (df_sincos(th[s], &rs[i], &rc[i])) return 1;
        for (int k = 0; k < 4; k++) th[k] = th[k] * m->theta_scale;
    }
    return 0;
}
int df_rope_table(const df_model *m, int pos, float *rc, float *rs) { return df_rope_table3(m, pos, pos, pos, rc, rs); }
static int rope_cell(df_ctx *c, int cell) { const int32_t *q = c->rp + 3 * (size_t)cell; return df_rope_table3(c->m, q[0], q[1], q[2], c->rc, c->rs); }
static void rope(const df_ctx *c, float *v) {
    int h = c->m->n_rot / 2;
    for (int i = 0; i < h; i++) {
        float x0 = v[i], x1 = v[i + h];
        v[i] = x0 * c->rc[i] - x1 * c->rs[i];
        v[i + h] = x0 * c->rs[i] + x1 * c->rc[i];
    }
}

/* Hyper-connection mixer. Leaves the normalized streams in xn. */
static void hc_mix(df_ctx *c, const float *w_norm, const df_tensor *down_inject, const df_tensor *down,
                   const df_tensor *inj, const df_tensor *up, float *xn, float *mixed, float *inject, int il) {
    const df_model *m = c->m;
    int E = m->n_embd, hc = m->hc, hcd = hc * E, lr = m->hc_lr;
    float inv = 1.0f / (float)hc;
    float *lo = c->t0, *gate = c->t1;
    for (int s = 0; s < hc; s++) c->K->rmsnorm(c->res + s * E, w_norm + s * E, E, m->eps, xn + s * E);
    if (down_inject) {
        mv(c, down_inject, 0, hcd, lr + hc, xn, lo);
        for (int i = 0; i < lr + hc; i++) lo[i] = lo[i] * inv;
        if (inject) memcpy(inject, lo + lr, sizeof(float) * (size_t)hc);
    } else {
        mv(c, down, 0, hcd, lr, xn, lo);
        for (int i = 0; i < lr; i++) lo[i] = lo[i] * inv;
        if (inject && inj) { mv(c, inj, 0, hcd, hc, xn, inject); for (int s = 0; s < hc; s++) inject[s] = inject[s] * inv; }
    }
    for (int i = 0; i < lr; i++) lo[i] = df_silu1(lo[i]);
    mv(c, up, 0, lr, hcd, lo, gate);
    TAP("hc_gate", il, gate, hcd);
    for (int i = 0; i < E; i++) {
        float acc = xn[i] * df_sigmoid1(gate[i]);
        for (int s = 1; s < hc; s++) acc = acc + xn[s * E + i] * df_sigmoid1(gate[s * E + i]);
        mixed[i] = acc * inv;
    }
    TAP("hc_mixed", il, mixed, E);
}
static void hc_combine(df_ctx *c, const float *out, const float *inject, int il) {
    int E = c->m->n_embd, hc = c->m->hc;
    for (int s = 0; s < hc; s++) {
        float w = df_sigmoid1(inject[s]) * 2.0f;
        float *r = c->res + s * E;
        for (int i = 0; i < E; i++) r[i] = r[i] + out[i] * w;
    }
    TAP("hc_combine", il, c->res, hc * E);
}

/* The n-gram rows of position p (integer hashing of the token history), decoded into emb [n_embd]. */
void df_ple_rows(const df_model *m, const int32_t *tok, int p, float *emb) {
    int ng = m->ple_ngram;
    int64_t ctxt[8];
    ctxt[0] = tok[p];
    int cut = 0;
    for (int s = 1; s < ng; s++) {
        int64_t t = (cut || p - s < 0) ? -1 : tok[p - s];
        cut = cut || t < 0 || t == m->ple_eos;
        ctxt[s] = cut ? m->ple_eos : t;
    }
    size_t rb = df_row_bytes(m->ple_table->type, m->ple_head_dim);
    for (int n = 2; n <= ng; n++) {
        uint64_t mixed = (uint64_t)ctxt[0] * m->ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctxt[j] * m->ple_mult[j];
        for (int g = 0; g < m->ple_per_gram; g++) {
            int h = (n - 2) * m->ple_per_gram + g;
            uint64_t row = mixed % m->ple_vocab[h] + m->ple_off[h];
            df_row_decode(m->ple_table->type, m->ple_table->data + (size_t)row * rb, m->ple_head_dim, emb + h * m->ple_head_dim);
            if (m->rot_engram) df_fwht64_f32(emb + h * m->ple_head_dim, emb + h * m->ple_head_dim, m->ple_head_dim);
        }
    }
}

/* PLE: n-gram hash rows, gate against the residual, causal dilated conv. */
static int ple(df_ctx *c, int il) {
    const df_model *m = c->m; const df_layer *y = &m->L[il];
    int E = m->n_embd, hc = m->hc, hcd = hc * E, ng = m->ple_ngram;
    float *emb = c->t0, *key = c->t1, *val = c->t2, *q = c->t3;
    df_ple_rows(m, c->tok, c->pos, emb);
    TAP("ple_embd", il, emb, E);
    mv(c, y->ple_key, 0, E, hcd, emb, key);
    mv(c, y->ple_value, 0, E, E, emb, val);
    float isq = 1.0f / sqrtf((float)E);
    float *gated = (float *)zalloc((size_t)hcd * 2, sizeof(float)), *nrm = gated + hcd;
    for (int s = 0; s < hc; s++) {
        c->K->rmsnorm(key + s * E, y->ple_norm_key + s * E, E, m->eps, q);
        c->K->rmsnorm(c->res + s * E, y->ple_norm_query + s * E, E, m->eps, q + E);
        float sv = c->K->dot(q, q + E, E) * isq;
        if (df_nonfinite(&sv, 1)) { free(gated); return 1; }    /* L-1: the gate would turn it into a finite value */
        float gate = df_sigmoid1(df_signed_sqrt1(sv, 1e-6f));
        for (int i = 0; i < E; i++) gated[s * E + i] = val[i] * gate;
        c->K->rmsnorm(gated + s * E, y->ple_norm_conv + s * E, E, m->eps, nrm + s * E);
    }
    TAP("ple_gated_value", il, gated, hcd);
    /* out[ch] = sum_k w[k, ch] * x[ch, t - (K - 1 - k) * dil], left to right over k */
    int Kc = m->ple_kern, dil = ng, hist = (Kc - 1) * dil;
    for (int ch = 0; ch < hcd; ch++) {
        float acc = 0.0f;
        for (int k = 0; k < Kc; k++) {
            int back = (Kc - 1 - k) * dil;             /* columns before the current one */
            float x = back == 0 ? nrm[ch] : c->ph[(size_t)(hist - back) * (size_t)hcd + ch];
            acc = fmaf(y->ple_conv[k + Kc * ch], x, acc);
        }
        float co = df_silu1(acc);
        c->res[ch] = c->res[ch] + (gated[ch] + co);
    }
    if (hist > 0) {     /* a kernel of one tap keeps no history */
        memmove(c->ph, c->ph + hcd, sizeof(float) * (size_t)(hist - 1) * (size_t)hcd);
        memcpy(c->ph + (size_t)(hist - 1) * (size_t)hcd, nrm, sizeof(float) * (size_t)hcd);
    }
    free(gated);
    TAP("ple_out", il, c->res, hcd);
    return 0;
}

/* Sparse attention layer. cur in, cur out (n_embd). */
static int qsa(df_ctx *c, int il, float *cur) {
    const df_model *m = c->m; const df_layer *y = &m->L[il]; const df_kernels *K = c->K;
    int E = m->n_embd, hd = m->head_dim, nh = m->n_head, nkv = m->n_head_kv, id = m->idx_dim, kp = m->kpool, p = c->pos;
    float *kraw = c->ir[il] + (size_t)p * id;
    float *t = c->t0;

    /* indexer: raw key, pooled key of the block this token closes, query */
    mv(c, y->idx_k, 0, E, id, cur, kraw);
    if ((p + 1) % kp == 0) {
        int j = p / kp, first = p - kp + 1;
        float *pk = c->ip[il] + (size_t)j * id;
        const float *r0 = c->ir[il] + (size_t)first * id;
        float ik = 1.0f / (float)kp;
        for (int d = 0; d < id; d++) {
            float acc = r0[d];
            for (int i = 1; i < kp; i++) acc = acc + r0[(size_t)i * id + d];
            t[d] = acc * ik;
        }
        K->rmsnorm(t, y->idx_k_norm, id, m->eps, pk);
        /* rotated at the position of the block's first member */
        float *sc = c->rc, *ss = c->rs;
        float *tc = (float *)zalloc((size_t)m->n_rot, sizeof(float));
        c->rc = tc; c->rs = tc + m->n_rot / 2;
        int bad = rope_cell(c, first);     /* stock: [t, y, x] of the first member (its fourth section is empty) */
        if (!bad) rope(c, pk);
        c->rc = sc; c->rs = ss; free(tc);
        if (bad) return 1;
        TAP("indexer_pool_k", il, pk, id);
    }
    int nv = (p + 1) / kp, n_top = m->idx_top_k / kp, n_tail = (p + 1) % kp, n_keep = 0;
    if (nv > n_top) {
        float *qi = t;
        mv(c, y->idx_q, 0, E, m->idx_heads * id, cur, qi);
        float w = 1.0f / sqrtf((float)id);
        for (int h = 0; h < m->idx_heads; h++) { K->rmsnorm(qi + h * id, y->idx_q_norm, id, m->eps, qi + h * id); rope(c, qi + h * id); }
        for (int j = 0; j < nv; j++) c->score[j] = 0.0f;
        float *dq = c->t1;
        for (int h = 0; h < m->idx_heads; h++) {
            /* one product per head over all visible pools, then relu and the head weight */
            for (int j0 = 0; j0 < nv; j0 += 4096) {
                int nj = nv - j0 < 4096 ? nv - j0 : 4096;
                mvf(c, c->ip[il] + (size_t)j0 * id, id, nj, qi + h * id, dq);
                if (df_nonfinite(dq, (size_t)nj)) return 1;     /* L-1: the relu would turn a NaN into 0, and the pick sees only the scores */
                for (int j = 0; j < nj; j++) c->score[j0 + j] = fmaf(dq[j] > 0.0f ? dq[j] : 0.0f, w, c->score[j0 + j]);
            }
        }
        if (df_nonfinite(c->score, (size_t)nv)) return 1;
        TAP("indexer_score", il, c->score, nv);
        K->topk(c->score, nv, n_top, c->pick);
        /* ascending pool order, so cells ascend */
        for (int a = 1; a < n_top; a++) { int32_t v = c->pick[a]; int b = a; while (b > 0 && c->pick[b - 1] > v) { c->pick[b] = c->pick[b - 1]; b--; } c->pick[b] = v; }
        for (int a = 0; a < n_top; a++) for (int i = 0; i < kp; i++) c->cells[n_keep++] = c->pick[a] * kp + i;
    } else {
        for (int j = 0; j < nv * kp; j++) c->cells[n_keep++] = j;
    }
    for (int i = n_tail - 1; i >= 0; i--) c->cells[n_keep++] = p - i;

    /* q with its gate, k, v */
    float *qf = c->t1, *kv = c->t2;
    mv(c, y->wq, 0, E, 2 * hd * nh, cur, qf);
    float *kcur = c->kc[il] + (size_t)p * (size_t)(nkv * hd), *vcur = c->vc[il] + (size_t)p * (size_t)(nkv * hd);
    mv(c, y->wk, 0, E, hd * nkv, cur, kv);
    for (int g = 0; g < nkv; g++) { K->rmsnorm(kv + g * hd, y->k_norm, hd, m->eps, kcur + g * hd); rope(c, kcur + g * hd); }
    mv(c, y->wv, 0, E, hd * nkv, cur, vcur);
    TAP("Kcur", il, kcur, nkv * hd);
    TAP("Vcur", il, vcur, nkv * hd);

    float *out = c->t3, *qh = c->t0, *lg = c->att, *aw = c->att + n_keep;
    int per = nh / nkv;
    for (int g = 0; g < nkv; g++) {
        for (int a = 0; a < n_keep; a++) {
            memcpy(c->sel_k + (size_t)a * hd, c->kc[il] + (size_t)c->cells[a] * (size_t)(nkv * hd) + (size_t)g * hd, sizeof(float) * (size_t)hd);
            memcpy(c->sel_v + (size_t)a * hd, c->vc[il] + (size_t)c->cells[a] * (size_t)(nkv * hd) + (size_t)g * hd, sizeof(float) * (size_t)hd);
        }
        for (int h = g * per; h < (g + 1) * per; h++) {
            K->rmsnorm(qf + (size_t)h * 2 * hd, y->q_norm, hd, m->eps, qh);
            rope(c, qh);
            if (h == 0) TAP("Qcur0", il, qh, hd);
            mvf(c, c->sel_k, hd, n_keep, qh, lg);
            for (int a = 0; a < n_keep; a++) lg[a] = lg[a] * m->kq_scale;
            K->softmax(lg, n_keep, aw);
            float *o = out + (size_t)h * hd;
            /* o[d] = L-4 reduction over the kept cells a of aw[a] * v[a][d]: stripe a mod 32 */
            float *vp = c->vp;
            memset(vp, 0, sizeof(float) * 32 * (size_t)hd);
            for (int a = 0; a < n_keep; a++) {
                const float *v = c->sel_v + (size_t)a * hd; float w = aw[a], *ps = vp + (size_t)(a & 31) * hd;
                for (int d = 0; d < hd; d++) ps[d] = fmaf(w, v[d], ps[d]);
            }
            for (int hh = 16; hh >= 1; hh >>= 1)
                for (int j = 0; j < hh; j++) {
                    float *pa = vp + (size_t)j * hd; const float *pb = vp + (size_t)(j + hh) * hd;
                    for (int d = 0; d < hd; d++) pa[d] = pa[d] + pb[d];
                }
            memcpy(o, vp, sizeof(float) * (size_t)hd);
            const float *gt = qf + (size_t)h * 2 * hd + hd;
            for (int d = 0; d < hd; d++) o[d] = o[d] * df_sigmoid1(gt[d]);
        }
    }
    TAP("attn_gated", il, out, nh * hd);
    mv(c, y->wo, 0, hd * nh, E, out, cur);
    TAP("attn_output", il, cur, E);
    return 0;
}

/* Linear attention layer (Gated DeltaNet). cur in, cur out. */
static void gdn(df_ctx *c, int il, float *cur) {
    const df_model *m = c->m; const df_layer *y = &m->L[il]; const df_kernels *K = c->K;
    int E = m->n_embd, S = m->ssm_state, nk = m->ssm_k_heads, nvh = m->ssm_v_heads;
    int kd = S * nk, vd = S * nvh, cd = 2 * kd + vd, dc = m->ssm_conv_k;
    float *qkvz = c->t0, *ba = c->t1, *conv = c->t2, *out = c->t3;
    if (y->wqkv_z) mv(c, y->wqkv_z, 0, E, cd + vd, cur, qkvz);
    else { mv(c, y->wqkv, 0, E, cd, cur, qkvz); mv(c, y->wqkv_gate, 0, E, vd, cur, qkvz + cd); }
    if (y->ssm_ba) mv(c, y->ssm_ba, 0, E, 2 * nvh, cur, ba);
    else { mv(c, y->ssm_beta, 0, E, nvh, cur, ba); mv(c, y->ssm_alpha, 0, E, nvh, cur, ba + nvh); }
    /* causal depthwise conv over the last dc columns, then silu */
    float *hist = c->cs[il];
    for (int ch = 0; ch < cd; ch++) {
        float acc = 0.0f;
        for (int i = 0; i < dc - 1; i++) acc = fmaf(hist[(size_t)i * cd + ch], y->ssm_conv[i + dc * ch], acc);
        acc = fmaf(qkvz[ch], y->ssm_conv[dc - 1 + dc * ch], acc);
        conv[ch] = df_silu1(acc);
    }
    if (dc > 2) memmove(hist, hist + cd, sizeof(float) * (size_t)(dc - 2) * (size_t)cd);
    if (dc > 1) memcpy(hist + (size_t)(dc - 2) * (size_t)cd, qkvz, sizeof(float) * (size_t)cd);
    TAP("conv_output_silu", il, conv, cd);
    /* L2 norm of q and k per head: rms_norm(x, eps / n) * (1 / sqrt(n)) */
    float isn = 1.0f / sqrtf((float)S), epsn = m->eps / (float)S;
    for (int h = 0; h < 2 * nk; h++) {
        float *x = conv + h * S;
        float r = 1.0f / sqrtf(K->sumsq(x, S) / (float)S + epsn);
        for (int i = 0; i < S; i++) x[i] = (x[i] * r) * isn;
    }
    const float *q = conv, *k = conv + kd, *v = conv + 2 * kd;
    float *delta = ba + 2 * nvh, *sk = delta + S;
    for (int h = 0; h < nvh; h++) {
        float beta = df_sigmoid1(ba[h]);
        float g = df_softplus1(ba[nvh + h] + y->ssm_dt[h]) * y->ssm_a[h];
        float eg = df_exp1(g);
        float *M = c->st[il] + (size_t)h * (size_t)S * (size_t)S;
        const float *kh = k + (h % nk) * S, *qh = q + (h % nk) * S, *vh = v + h * S;
        for (int i = 0; i < S * S; i++) M[i] = M[i] * eg;
        mvf(c, M, S, S, kh, sk);
        for (int j = 0; j < S; j++) delta[j] = (vh[j] - sk[j]) * beta;
        for (int j = 0; j < S; j++) { float dj = delta[j]; float *row = M + (size_t)j * S; for (int i = 0; i < S; i++) row[i] = fmaf(kh[i], dj, row[i]); }
        mvf(c, M, S, S, qh, sk);
        float *o = out + h * S;
        for (int j = 0; j < S; j++) o[j] = sk[j] * isn;
    }
    TAP("gdn_out", il, out, vd);
    /* gated norm: rms_norm(out) * ssm_norm * sigmoid(z) */
    const float *z = qkvz + cd;
    for (int h = 0; h < nvh; h++) {
        float *o = out + h * S;
        K->rmsnorm(o, y->ssm_norm, S, m->eps, o);
        for (int i = 0; i < S; i++) o[i] = o[i] * df_sigmoid1(z[h * S + i]);
    }
    mv(c, y->ssm_out, 0, vd, E, out, cur);
    TAP("linear_attn_out", il, cur, E);
}

/* L-9 selection with splice mods. The mods' router rows give z (binary32, the L-4 dot) after the n_expert
   base logits in lg, and s_k = z_k - margin_k. When some s_k > lg[pick[n_used - 1]], the expert set is the
   n_used first of the base picks (key lg) and those mod experts (key s) in this order: larger key first;
   on a tie a base pick before a mod expert, base picks in pick order, mod experts by index. Their
   weights read pr, the softmax over all n_expert + k_sp logits (lg, then z). Otherwise nothing
   changes. Returns 1 when a mod expert entered. */
static int splice(df_ctx *c, const df_layer *y, const float *cur, float *lg, float *pr, int32_t *pick) {
    const df_model *m = c->m;
    int E = m->n_embd, NE = m->n_expert, U = m->n_used, n = 0, at = 0;
    float *z = lg + NE, zb = lg[pick[U - 1]], key[64 + 256];
    int32_t id[64 + 256], rank[64 + 256];
    for (int i = 0; i < y->n_sp; i++) { mvf(c, y->sp[i].router, E, y->sp[i].k, cur, z + at); at += y->sp[i].k; }
    for (int a = 0; a < U; a++) { id[n] = pick[a]; key[n] = lg[pick[a]]; rank[n++] = a; }
    at = 0;
    for (int i = 0; i < y->n_sp; i++)
        for (int k = 0; k < y->sp[i].k; k++, at++) {
            float sk = z[at] - y->sp[i].margin[k];
            if (sk > zb) { id[n] = NE + at; key[n] = sk; rank[n++] = U + at; }
        }
    if (n == U) return 0;
    for (int a = 0; a < U; a++) {          /* the n_used first under the order, by selection */
        int b = a;
        for (int j = a + 1; j < n; j++) if (key[j] > key[b] || (key[j] == key[b] && rank[j] < rank[b])) b = j;
        float tk = key[a]; key[a] = key[b]; key[b] = tk;
        int32_t ti = id[a]; id[a] = id[b]; id[b] = ti; ti = rank[a]; rank[a] = rank[b]; rank[b] = ti;
        pick[a] = id[a];
    }
    c->K->softmax(lg, NE + y->k_sp, pr);
    return 1;
}

/* MoE FFN with the shared expert. cur in, cur out. */
/* L-9 scales: rows row0 .. row0 + rows - 1 of t (n_in wide) copied into the context's scratch with a mod's
   records in place of each block's d and ls; the products then read the copy (row0 becomes 0). */
static const df_tensor *scaled(df_ctx *c, const df_tensor *t, size_t *row0, int n_in, int rows, const uint8_t *rec, df_tensor *tmp) {
    if (!rec) return t;
    size_t rb = df_row_bytes(t->type, n_in);
    memcpy(c->scx, t->data + *row0 * rb, (size_t)rows * rb);
    df_mod_scales_put(t->type, rec, c->scx, (size_t)rows * (size_t)(n_in / DF_QK));
    *tmp = *t; tmp->data = c->scx; *row0 = 0;
    return tmp;
}
static void ffn(df_ctx *c, int il, float *cur) {
    const df_model *m = c->m; const df_layer *y = &m->L[il]; const df_kernels *K = c->K;
    int E = m->n_embd, F = m->n_ff_exp, NE = m->n_expert, U = m->n_used, NX = NE + m->k_sp_max;
    float *lg = c->t0, *pr = c->t0 + NX, *g = c->t1, *u = c->t1 + 2 * F + 2 * m->n_ff_shexp, *ye = c->t2, *acc = c->t3;
    int32_t pick[64]; float w[64];
    mv(c, y->gate_inp, 0, E, NE, cur, lg);
    K->softmax(lg, NE, pr);
    K->topk(pr, NE, U, pick);
    int ent = y->k_sp && splice(c, y, cur, lg, pr, pick);
    c->mod_ent += ent;
    for (int a = 0; a < U; a++) w[a] = pr[pick[a]];
    float ws = K->sum(w, U);
    if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
    for (int a = 0; a < U; a++) {
        w[a] = w[a] / ws;
        if (m->expert_scale != 0.0f && m->expert_scale != 1.0f) w[a] = w[a] * m->expert_scale;
    }
    /* edition 3, L-5b: the routed experts read H_64 cur and H_64 h; the router and the shared expert read cur.
       L-9: a spliced expert always does (its tensors are edition 3 and its base has routed_hadamard). */
    float *xr = c->t0 + 2 * NX, *hr = xr + E;
    if (y->rot_in || ent) df_fwht64_f32(xr, cur, E);
    TAP("ffn_inp", il, cur, E);
    for (int a = 0; a < U; a++) {
        size_t e = (size_t)pick[a], rg = e * (size_t)F, ru = rg, rd = e * (size_t)E;
        const df_tensor *tg = y->gate_exps, *tu = y->up_exps, *td = y->down_exps;
        int ri = y->rot_in, rm = y->rot_mid;
        if (e >= (size_t)NE) {
            size_t k = e - (size_t)NE; const df_splice *sp = y->sp;
            while (k >= (size_t)sp->k) { k -= (size_t)sp->k; sp++; }
            tg = sp->gate; tu = sp->up; td = sp->down; rg = ru = k * (size_t)F; rd = k * (size_t)E; ri = rm = 1;
        } else if (y->gate_up_exps) { tg = tu = y->gate_up_exps; rg = e * 2 * (size_t)F; ru = rg + (size_t)F; }
        const uint8_t *const *sc = e < (size_t)NE && y->scales ? y->scales[e] : NULL;
        df_tensor tmp;
        const df_tensor *w1 = scaled(c, tg, &rg, E, F, sc ? sc[0] : NULL, &tmp);
        mv(c, w1, rg, E, F, ri ? xr : cur, g);
        w1 = scaled(c, tu, &ru, E, F, sc ? sc[1] : NULL, &tmp);
        mv(c, w1, ru, E, F, ri ? xr : cur, u);
        for (int i = 0; i < F; i++) g[i] = df_silu1(g[i]) * u[i];
        if (rm) df_fwht64_f32(hr, g, F);
#ifndef DF_INFERENCE
        if (c->tap) { float ew[2] = { (float)e, w[a] }; c->tap(c->tap_user, "ffn_pick", il, ew, 2); c->tap(c->tap_user, "ffn_swiglu", il, g, F); }
#endif
        w1 = scaled(c, td, &rd, F, E, sc ? sc[2] : NULL, &tmp);
        mv(c, w1, rd, F, E, rm ? hr : g, ye);
        if (a == 0) for (int i = 0; i < E; i++) acc[i] = ye[i] * w[a];
        else for (int i = 0; i < E; i++) acc[i] = acc[i] + ye[i] * w[a];
    }
    TAP("ffn_moe_out", il, acc, E);
    int Fs = m->n_ff_shexp;
    mv(c, y->gate_shexp, 0, E, Fs, cur, g);
    mv(c, y->up_shexp, 0, E, Fs, cur, u);
    for (int i = 0; i < Fs; i++) g[i] = df_silu1(g[i]) * u[i];
    mv(c, y->down_shexp, 0, Fs, E, g, ye);
    float sg;
    mv(c, y->gate_inp_shexp, 0, E, 1, cur, &sg);
    sg = df_sigmoid1(sg);
    for (int i = 0; i < E; i++) cur[i] = acc[i] + ye[i] * sg;
    TAP("ffn_out", il, cur, E);
}

/* One layer of the step at the current position: reads and writes c->res and the layer's caches. */
static int layer(df_ctx *c, int il, float *xn, float *cur) {
    const df_model *m = c->m; const df_layer *y = &m->L[il];
    float inject[16];
    if (il == m->ple_layer && ple(c, il)) return 1;
    hc_mix(c, y->hc_norm[0], y->hc_down_inject[0], y->hc_down[0], y->hc_inject[0], y->hc_up[0], xn, cur, inject, il);
    if (m->recr[il]) gdn(c, il, cur);
    else if (qsa(c, il, cur)) return 1;
    hc_combine(c, cur, inject, il);
    hc_mix(c, y->hc_norm[1], y->hc_down_inject[1], y->hc_down[1], y->hc_inject[1], y->hc_up[1], xn, cur, inject, il);
    TAP("ffn_res", il, c->res, m->hc * m->n_embd);      /* the residual and the inject the FFN's output joins */
    TAP("ffn_inject", il, inject, m->hc);
    ffn(c, il, cur);
    hc_combine(c, cur, inject, il);
    TAP("l_last", il, c->res, m->hc * m->n_embd);
    return 0;
}
/* The input row of a cell: the token's embedding, or a picture row (row != NULL). */
static void embed(df_ctx *c, int32_t token, const float *row, float *res) {
    const df_model *m = c->m;
    int E = m->n_embd;
    size_t rb = df_row_bytes(m->tok_embd->type, E);
    if (row) memcpy(res, row, sizeof(float) * (size_t)E);
    else df_row_decode(m->tok_embd->type, m->tok_embd->data + (size_t)token * rb, E, res);
    for (int s = 1; s < m->hc; s++) memcpy(res + s * E, res, sizeof(float) * (size_t)E);
}
int df_nonfinite(const float *x, size_t n) {
    uint32_t bad = 0;
    for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, x + i, 4); bad |= (uint32_t)((u & 0x7f800000u) == 0x7f800000u); }
    return (int)bad;
}
/* L-1: a non-finite value in a layer reaches the residual, except behind the two comparisons that
   would hide it (tested in place, in qsa and ple); refuse rather than emit it. Then the head, whose
   own weights the residual check does not see, so the logits are checked too. */
static int finish(df_ctx *c, float *xn, float *cur, float *logits) {
    const df_model *m = c->m;
    int E = m->n_embd, hcd = m->hc * E;
    for (int i = 0; i < hcd; i++) if (!(c->res[i] - c->res[i] == 0.0f)) return 1;
    if (logits) {
        hc_mix(c, m->head_norm, NULL, m->head_down, NULL, m->head_up, xn, cur, NULL, -1);
        TAP("result_norm", -1, cur, E);
        mv(c, m->output, 0, E, m->n_vocab, cur, logits);
        if (df_nonfinite(logits, (size_t)m->n_vocab)) return 1;
    }
    return 0;
}

/* MTP block at index i (GRAPH.md "MTP block"): h_norm = rms_norm(h over all streams) * hnorm,
 * e_norm = rms_norm(tok_embd[token]) * enorm, stream s = eh_proj . [e_norm ; h_norm_s], then layer
 * n_layer (a QSA layer, its caches at cell i), then its own head mixer and the shared output. h_out
 * (or NULL): the block's residual streams; logits (or NULL). Leaves the trunk's state as it was. */
static int mtp_block(df_ctx *c, int i, const float *h, int32_t token, const float *row, float *xn, float *cur, float *logits, float *h_out) {
    const df_model *m = c->m;
    int E = m->n_embd, hc = m->hc, hcd = hc * E, il = m->n_layer, bad;
    float *hn = c->mh, *pair = c->mh + hcd, *res0 = c->res, *rc0 = c->rc, *rs0 = c->rs;
    int pos0 = c->pos;
    c->K->rmsnorm(h, m->mtp_hnorm, hcd, m->eps, hn);
    size_t rb = df_row_bytes(m->tok_embd->type, E);
    if (row) memcpy(pair, row, sizeof(float) * (size_t)E);    /* a picture cell: its row stands for the token's embedding */
    else df_row_decode(m->tok_embd->type, m->tok_embd->data + (size_t)token * rb, E, pair);
    c->K->rmsnorm(pair, m->mtp_enorm, E, m->eps, pair);
    for (int s = 0; s < hc; s++) {
        memcpy(pair + E, hn + (size_t)s * E, sizeof(float) * (size_t)E);
        mv(c, m->mtp_eh, 0, 2 * E, E, pair, c->mres + (size_t)s * E);
    }
    TAP("mtp_eh_proj", il, c->mres, hcd);
    c->res = c->mres; c->pos = i; c->rc = c->mrot; c->rs = c->mrot + m->n_rot / 2;
    bad = rope_cell(c, i) || layer(c, il, xn, cur);
    for (int k = 0; k < hcd && !bad; k++) if (!(c->res[k] - c->res[k] == 0.0f)) bad = 1;
    if (!bad && h_out) memcpy(h_out, c->res, sizeof(float) * (size_t)hcd);
    if (!bad && logits) {
        hc_mix(c, m->mtp_head_norm, NULL, m->mtp_head_down, NULL, m->mtp_head_up, xn, cur, NULL, il);
        mv(c, m->output, 0, E, m->n_vocab, cur, logits);
        bad = df_nonfinite(logits, (size_t)m->n_vocab);
    }
    c->res = res0; c->pos = pos0; c->rc = rc0; c->rs = rs0;
    return bad;
}
int df_ctx_mtp(df_ctx *c, int on) {
    const df_model *m = c->m;
    if (!on) { c->mtp_on = 0; return 0; }
    if (!m->mtp) return 1;
    if (!c->mres) {
        int il = m->n_layer, E = m->n_embd, hcd = m->hc * E, hd = m->head_dim;
        int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads, nr = 0;
        c->kc[il] = (float *)zalloc((size_t)c->n_ctx * (size_t)(m->n_head_kv * hd), sizeof(float));
        c->vc[il] = (float *)zalloc((size_t)c->n_ctx * (size_t)(m->n_head_kv * hd), sizeof(float));
        c->ir[il] = (float *)zalloc((size_t)c->n_ctx * (size_t)m->idx_dim, sizeof(float));
        c->ip[il] = (float *)zalloc((size_t)(c->n_ctx / m->kpool + 1) * (size_t)m->idx_dim, sizeof(float));
        c->mres = (float *)zalloc((size_t)hcd, sizeof(float));
        c->mh = (float *)zalloc((size_t)hcd + 2 * (size_t)E, sizeof(float));
        c->mrot = (float *)zalloc((size_t)m->n_rot, sizeof(float));
        for (int k = 0; k < m->n_layer; k++) nr += m->recr[k];
        c->snap_n = (size_t)nr * ((size_t)m->ssm_v_heads * (size_t)S * (size_t)S + (size_t)(m->ssm_conv_k - 1) * (size_t)cd)
                  + (m->ple_layer >= 0 ? (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd : 0);
        c->snap = (float *)zalloc((size_t)DF_MTP_MAX * c->snap_n, sizeof(float));
    }
    c->mtp_on = 1;
    return 0;
}

int df_step(df_ctx *c, int32_t token, float *logits) {
    const df_model *m = c->m;
    int E = m->n_embd, hcd = m->hc * E;
    if (c->bad || token < 0 || token >= m->n_vocab || c->pos >= c->n_ctx) return c->bad = 1;
    c->tok[c->pos] = token;
    int32_t *q = c->rp + 3 * (size_t)c->pos;
    q[0] = q[1] = q[2] = c->rpos;
    if (rope_cell(c, c->pos)) return c->bad = 1;
    float *xn = (float *)zalloc((size_t)hcd + (size_t)E + 16, sizeof(float)), *cur = xn + hcd;
    int bad = c->mtp_on && c->pos > 0 ? mtp_block(c, c->pos - 1, c->res, token, NULL, xn, cur, NULL, NULL) : 0;
    embed(c, token, NULL, c->res);
    for (int il = 0; il < m->n_layer && !bad; il++) bad = layer(c, il, xn, cur);
    if (!bad) bad = finish(c, xn, cur, logits);
    free(xn);
    if (bad) return c->bad = 1;
    c->pos++; c->rpos++;
    return 0;
}

/* Layer-major: every position through layer 0, then every position through layer 1, and so on.
 * A layer's caches take the positions in ascending order, as in df_step, and no value of the law
 * depends on the schedule, so the bytes are those of T steps. Each layer's weights are read in
 * one pass, which is what a referee with little memory and a card with many positions want.
 * trunk: the T tokens at c->pos .. through every layer, R[t] the residual streams of position
 * c->pos + t; snap (or NULL): the recurrent state after each position but the last; then the MTP
 * feed. rows (or NULL): picture rows in place of the tokens' embeddings, nx across, from RoPE position
 * c->rpos (df_feed_picture); else text from c->rpos. Leaves c->pos, c->rpos, c->res and the RoPE table as
 * they were. */
static int trunk(df_ctx *c, const int32_t *tok, const float *rows, int nx, int T, float *R, float *rot, float *xn, float *cur, float *snap) {
    const df_model *m = c->m;
    int E = m->n_embd, hcd = m->hc * E, h = m->n_rot / 2, p0 = c->pos, bad = 0;
    int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads;
    size_t nst = (size_t)m->ssm_v_heads * (size_t)S * (size_t)S, ncs = (size_t)(m->ssm_conv_k - 1) * (size_t)cd;
    size_t nph = m->ple_layer >= 0 ? (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd : 0;
    float *res0 = c->res, *rc0 = c->rc, *rs0 = c->rs;
    for (int t = 0; t < T && !bad; t++) {
        const float *row = rows ? rows + (size_t)t * (size_t)E : NULL;
        int32_t *q = c->rp + 3 * (size_t)(p0 + t);
        c->tok[p0 + t] = row ? (int32_t)m->ple_img : tok[t];
        if (row) { q[0] = c->rpos; q[1] = c->rpos + t / nx; q[2] = c->rpos + t % nx; }
        else q[0] = q[1] = q[2] = c->rpos + t;
        embed(c, c->tok[p0 + t], row, R + (size_t)t * (size_t)hcd);
        bad = df_rope_table3(m, q[0], q[1], q[2], rot + (size_t)t * (size_t)(2 * h), rot + (size_t)t * (size_t)(2 * h) + h);
    }
    for (int il = 0, k = 0; il < m->n_layer && !bad; il++) {
        for (int t = 0; t < T && !bad; t++) {
            c->pos = p0 + t; c->res = R + (size_t)t * (size_t)hcd;
            c->rc = rot + (size_t)t * (size_t)(2 * h); c->rs = c->rc + h;
            bad = layer(c, il, xn, cur);
            if (snap && m->recr[il] && t < T - 1) {
                float *q = snap + (size_t)t * c->snap_n + (size_t)k * (nst + ncs);
                memcpy(q, c->st[il], sizeof(float) * nst); memcpy(q + nst, c->cs[il], sizeof(float) * ncs);
                if (il == m->ple_layer) memcpy(snap + (size_t)t * c->snap_n + c->snap_n - nph, c->ph, sizeof(float) * nph);
            }
        }
        k += m->recr[il];
    }
    c->res = res0; c->rc = rc0; c->rs = rs0; c->pos = p0;
    for (int t = 0; t < T && !bad && c->mtp_on; t++)
        if (p0 + t > 0) bad = mtp_block(c, p0 + t - 1, t ? R + (size_t)(t - 1) * (size_t)hcd : res0, c->tok[p0 + t],
                                        rows ? rows + (size_t)t * (size_t)E : NULL, xn, cur, NULL, NULL);
    return bad;
}
/* The recurrent state of snapshot q back in place. */
static void restore(df_ctx *c, const float *q) {
    const df_model *m = c->m;
    int S = m->ssm_state, cd = 2 * S * m->ssm_k_heads + S * m->ssm_v_heads;
    size_t nst = (size_t)m->ssm_v_heads * (size_t)S * (size_t)S, ncs = (size_t)(m->ssm_conv_k - 1) * (size_t)cd;
    size_t nph = m->ple_layer >= 0 ? (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)(m->hc * m->n_embd) : 0;
    for (int il = 0, k = 0; il < m->n_layer; il++) if (m->recr[il]) {
        memcpy(c->st[il], q + (size_t)k * (nst + ncs), sizeof(float) * nst);
        memcpy(c->cs[il], q + (size_t)k * (nst + ncs) + nst, sizeof(float) * ncs);
        k++;
    }
    if (nph) memcpy(c->ph, q + c->snap_n - nph, sizeof(float) * nph);
}
int df_prefill(df_ctx *c, const int32_t *tok, int T, int from, df_logits_fn fn, void *user) {
    const df_model *m = c->m;
    int E = m->n_embd, hcd = m->hc * E, h = m->n_rot / 2, p0 = c->pos, bad = 0;
    if (c->bad || T < 0 || p0 + T > c->n_ctx) return c->bad = 1;
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= m->n_vocab) return c->bad = 1;
    if (T == 0) return 0;
    float *R = (float *)zalloc((size_t)T * (size_t)hcd, sizeof(float));
    float *rot = (float *)zalloc((size_t)T * (size_t)(2 * h), sizeof(float));
    float *xn = (float *)zalloc((size_t)hcd + (size_t)E + 16, sizeof(float)), *cur = xn + hcd;
    float *lg = fn ? (float *)zalloc((size_t)m->n_vocab, sizeof(float)) : NULL;
    float *res0 = c->res;
    bad = trunk(c, tok, NULL, 0, T, R, rot, xn, cur, NULL);
    for (int t = 0; t < T && !bad; t++) {
        int want = fn && t >= from;
        c->pos = p0 + t; c->res = R + (size_t)t * (size_t)hcd;
        bad = finish(c, xn, cur, want ? lg : NULL);
        if (!bad && want) fn(user, p0 + t, lg);
    }
    if (!bad) memcpy(res0, R + (size_t)(T - 1) * (size_t)hcd, sizeof(float) * (size_t)hcd);
    c->res = res0;
    free(R); free(rot); free(xn); free(lg);
    if (bad) return c->bad = 1;
    c->pos = p0 + T; c->rpos += T;
    return 0;
}

int df_feed_picture(df_ctx *c, const float *rows, int nx, int ny, df_logits_fn fn, void *user) {
    const df_model *m = c->m;
    int E = m->n_embd, hcd = m->hc * E, h = m->n_rot / 2, p0 = c->pos, bad;
    if (c->bad || !rows || nx < 1 || ny < 1 || nx > c->n_ctx || ny > c->n_ctx || (long)nx * ny > c->n_ctx - p0 ||
        c->rpos > (1 << 24) - (nx > ny ? nx : ny) - 1) return c->bad = 1;    /* positions stay exact in binary32 */
    if (df_nonfinite(rows, (size_t)nx * (size_t)ny * (size_t)E)) return c->bad = 1;
    int T = nx * ny;
    float *R = (float *)zalloc((size_t)T * (size_t)hcd, sizeof(float));
    float *rot = (float *)zalloc((size_t)T * (size_t)(2 * h), sizeof(float));
    float *xn = (float *)zalloc((size_t)hcd + (size_t)E + 16, sizeof(float)), *cur = xn + hcd;
    float *res0 = c->res;
    bad = trunk(c, NULL, rows, nx, T, R, rot, xn, cur, NULL);
    float *lg = fn ? (float *)zalloc((size_t)m->n_vocab, sizeof(float)) : NULL;
    for (int t = 0; t < T && !bad; t++) {
        c->pos = p0 + t; c->res = R + (size_t)t * (size_t)hcd;
        bad = finish(c, xn, cur, lg);
        if (!bad && fn) fn(user, p0 + t, lg);
    }
    free(lg);
    if (!bad) memcpy(res0, R + (size_t)(T - 1) * (size_t)hcd, sizeof(float) * (size_t)hcd);
    c->res = res0; c->pos = p0;
    free(R); free(rot); free(xn);
    if (bad) return c->bad = 1;
    c->pos = p0 + T; c->rpos += nx > ny ? nx : ny;
    return 0;
}

/* Every pick is df_sample keyed on the position of the token it picks, so drafts change no token. */
int df_generate(df_ctx *c, int32_t y0, int n, int D, const df_sampler *s, df_pick_fn fn, void *user, int32_t *next, df_mtp_stats *st) {
    const df_model *m = c->m;
    int E = m->n_embd, hcd = m->hc * E, h = m->n_rot / 2, V = m->n_vocab, bad = 0, done = 0;
    if (c->bad || n < 0 || D < 0 || D > DF_MTP_MAX || (D > 0 && !c->mtp_on) || y0 < 0 || y0 >= V || c->pos + n > c->n_ctx) return c->bad = 1;
    int W = D + 1;
    float *R = (float *)zalloc((size_t)W * (size_t)hcd, sizeof(float));
    float *rot = (float *)zalloc((size_t)W * (size_t)(2 * h), sizeof(float));
    float *xn = (float *)zalloc((size_t)hcd + (size_t)E + 16, sizeof(float)), *cur = xn + hcd;
    float *lg = (float *)zalloc((size_t)W * (size_t)V, sizeof(float)), *dl = (float *)zalloc((size_t)V, sizeof(float));
    float *hd = (float *)zalloc(2 * (size_t)hcd, sizeof(float));
    float *res0 = c->res;
    int32_t y = y0, tok[DF_MTP_MAX + 1];
    for (int fed = 0; fed < n && !done && !bad;) {
        int p = c->pos, Dc = n - fed - 1 < D ? n - fed - 1 : D;
        if (p == 0) Dc = 0;                 /* no trunk state yet to seed a draft */
        tok[0] = y;
        for (int k = 0; k < Dc; k++) { int32_t *q = c->rp + 3 * (size_t)(p + k); q[0] = q[1] = q[2] = c->rpos + k; }   /* the drafts' cells (the trunk feed writes the same) */
        /* drafts: the block on (h, token), then on its own output; index p - 1 is the pair the trunk feed computes again */
        memcpy(hd, res0, sizeof(float) * (size_t)hcd);
        for (int d = 1; d <= Dc && !bad; d++) {
            float *hi = hd + (size_t)((d - 1) & 1) * (size_t)hcd, *ho = hd + (size_t)(d & 1) * (size_t)hcd;
            bad = mtp_block(c, p + d - 2, hi, tok[d - 1], NULL, xn, cur, dl, ho);
            tok[d] = df_sample(s, dl, V, p + d);
#ifndef DF_INFERENCE
            if (c->draft) tok[d] = c->draft(c->draft_user, p + d, tok[d], dl);
#endif
        }
        int T = Dc + 1;
        if (!bad) bad = trunk(c, tok, NULL, 0, T, R, rot, xn, cur, Dc ? c->snap : NULL);
        for (int t = 0; t < T && !bad; t++) {
            c->pos = p + t; c->res = R + (size_t)t * (size_t)hcd;
            bad = finish(c, xn, cur, lg + (size_t)t * (size_t)V);
        }
        c->res = res0; c->pos = p;
        if (bad) break;
        int a = 0;      /* drafts the trunk itself picks, in order */
        while (a < Dc && tok[a + 1] == df_sample(s, lg + (size_t)a * (size_t)V, V, p + a + 1)) a++;
        for (int t = 0; t <= a; t++)
            if (fn && fn(user, p + t, lg + (size_t)t * (size_t)V)) { a = t; done = 1; break; }
        if (a < T - 1) restore(c, c->snap + (size_t)a * c->snap_n);
        memcpy(res0, R + (size_t)a * (size_t)hcd, sizeof(float) * (size_t)hcd);
        c->pos = p + a + 1; c->rpos += a + 1;
        y = df_sample(s, lg + (size_t)a * (size_t)V, V, p + a + 1);
        fed += a + 1;
        if (st) { st->passes++; st->drafted += Dc; st->accepted += a; }
    }
    if (next) *next = y;
    free(R); free(rot); free(xn); free(lg); free(dl); free(hd);
    if (bad) return c->bad = 1;
    return 0;
}
