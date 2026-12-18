/* Mods (LAW.md L-9): small files mounted ahead of a pinned base. A patch mod replaces some experts of
 * a layer's bank in place (copy-on-write pages, the file does not change); a splice mod adds experts
 * after the bank, which enter the top n_used only past a margin (df_model.c, ffn). Everything about
 * the file is checked here, once, at load. The name lives in MOD_KEY and MOD_TENSOR here and in L-9.
 * A mod pins the set's first file that is not a mod (base_sha256) and may pin its second (engram_sha256);
 * a patch writes only into a file it pins. */
#include "df_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOD_KEY(k) "datum.mod." k
#define MOD_TENSOR "mod"            /* blk.L.mod.<part> */

typedef struct { char *err; int cap; int bad; } pf_t;
static void pfail(pf_t *f, const char *fmt, const char *a, const char *b) {
    if (!f->bad) snprintf(f->err, (size_t)f->cap, fmt, a, b);
    f->bad = 1;
}

int df_mod_is(const df_gguf *g) { uint64_t v; return !df_gguf_u64(g, MOD_KEY("version"), &v); }

static int is_hex64(const char *s, size_t n) {
    if (n != 64) return 0;
    for (size_t i = 0; i < n; i++) if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return 0;
    return 1;
}
/* finite, or +inf when inf_ok; never -0.0 (L-8b: one byte form per value) */
static int f32_ok(const float *x, int64_t n, int inf_ok, int nonneg) {
    for (int64_t i = 0; i < n; i++) {
        uint32_t b; memcpy(&b, x + i, 4);
        if (b == 0x80000000u) return 0;
        if ((b & 0x7f800000u) == 0x7f800000u) { if (!(inf_ok && b == 0x7f800000u)) return 0; continue; }
        if (nonneg && (b >> 31)) return 0;
    }
    return 1;
}

/* One mod tensor blk.L.mod.<part>: present, the shape [a, b, c] (c 0 = two dims), a type from types,
   data at a multiple of 64 bytes, and every edition 3 block canonical. */
static const df_tensor *part(pf_t *f, const df_gguf *p, const char *pn, int il, const char *nm, int64_t a, int64_t b, int64_t c, const int *types, int nt) {
    char name[96];
    snprintf(name, sizeof name, "blk.%d." MOD_TENSOR ".%s", il, nm);
    const df_tensor *t = df_gguf_tensor(p, name);
    if (!t) { pfail(f, "mod %s: missing tensor %s", pn, name); return NULL; }
    int ok = 0;
    for (int i = 0; i < nt; i++) ok |= t->type == types[i];
    if (!ok || t->n_dims != (c ? 3 : b ? 2 : 1) || t->ne[0] != a || (b && t->ne[1] != b) || (c && t->ne[2] != c)) { pfail(f, "mod %s: tensor %s: shape or type outside L-9", pn, name); return NULL; }
    if ((uintptr_t)t->data % 64) { pfail(f, "mod %s: tensor %s: data does not start at a multiple of 64 bytes", pn, name); return NULL; }
    if (DF_IS_GT(t->type)) {
        int el, bb = df_type_block(t->type, &el);
        for (size_t k = 0; k < t->bytes / (size_t)bb; k++) {
            int r = df_gt_check(t->type, t->data + k * (size_t)bb);
            if (r) {
                char why[96]; snprintf(why, sizeof why, "block %zu: %s (L-8b rule %d)", k, df_gt_rule(r), r);
                pfail(f, "mod tensor %s %s", name, why); return NULL;
            }
        }
    }
    return t;
}

/* The file of the set (0, 1, ...) whose mapping holds [p, p + n), or -1. */
static int file_of(const df_model *m, const uint8_t *p, size_t n) {
    const uint8_t *b; size_t bn;
    for (int i = 0; !df_gguf_map(m->g, i, &b, &bn); i++) if (p >= b && n <= bn && (size_t)(p - b) <= bn - n) return i;
    return -1;
}
/* Copy n bytes into the base by copy-on-write, only into a file the mod pins (pins: 1 the first file, 2 also the second). */
static void put(pf_t *f, const df_model *m, const char *pn, int pins, const uint8_t *dst, const uint8_t *src, size_t n) {
    int fi = f->bad ? 0 : file_of(m, dst, n);
    if (!f->bad && (fi < 0 || fi >= pins)) pfail(f, "mod %s: %s", pn, "a patch writes into a file the mod does not pin (base_sha256, engram_sha256)");
    if (!f->bad && df_gguf_write(m->g, dst, src, n)) pfail(f, "mod %s: %s", pn, "the base's pages cannot be patched on this system");
}
/* SHA-256 of file i of the set as 64 hex digits into hex (computed once); 1 if the set has no file i */
static int file_sha(const df_model *m, int i, char *hex) {
    if (hex[0]) return 0;
    const uint8_t *b; size_t bn; uint8_t h[32];
    if (df_gguf_map(m->g, i, &b, &bn)) return 1;
    df_sha256(b, bn, h); df_hex(h, 32, hex);
    return 0;
}

int df_mod_mount(df_model *m, int flags, char *err, int cap) {
    pf_t f = {err, cap, 0};
    static const int GT[2] = {DF_GT1_XS, DF_GT2_XS}, F32[1] = {DF_F32}, I32[1] = {DF_I32};
    int E = m->n_embd, F = m->n_ff_exp, NE = m->n_expert, NL = m->n_layer + m->mtp;
    char base_hex[65] = {0}, engram_hex[65] = {0};
    uint64_t rr = 0;
    if (m->gt) df_gguf_u64(m->g, "datum.gt.routed_hadamard", &rr);   /* checked by gt_load only when the base is edition 3 */
    uint8_t (*owner)[256] = (uint8_t (*)[256])calloc(DF_MAX_LAYER, 256);   /* patch: the mod (1-based) that took each base expert */
    if (!owner) { pfail(&f, "mod %s: %s", "?", "out of memory"); return 1; }
    for (int pi = 0; pi < m->n_mod && !f.bad; pi++) {
        const df_gguf *p = m->mod[pi];
        const char *s; size_t n; uint64_t v;
        char pn[72] = "?";
        char at[16]; snprintf(at, sizeof at, "%d", pi + 1);
        if (df_gguf_str(p, MOD_KEY("name"), &s, &n) || n == 0 || n >= sizeof pn) { pfail(&f, "mod %s of the set: %s missing, empty or longer than 71 bytes", at, MOD_KEY("name")); break; }
        size_t c = 0;
        while (c < n && s[c] >= 0x21 && s[c] <= 0x7e) c++;
        if (c < n) { pfail(&f, "mod %s of the set: %s", at, MOD_KEY("name") " is not printable ASCII without spaces"); break; }
        memcpy(pn, s, n); pn[n] = 0;
        if (df_gguf_u64(p, MOD_KEY("version"), &v) || v != 1) { pfail(&f, "mod %s: %s", pn, MOD_KEY("version") " is not 1"); break; }
        if (df_gguf_u64(p, "datum.gt.law_edition", &v) || v != 3) { pfail(&f, "mod %s: %s", pn, "datum.gt.law_edition is not 3"); break; }
        /* the base: the SHA-256 of the set's first file that is not a mod */
        if (df_gguf_str(p, MOD_KEY("base_sha256"), &s, &n) || !is_hex64(s, n)) { pfail(&f, "mod %s: %s", pn, MOD_KEY("base_sha256") " is not 64 lowercase hex digits"); break; }
        if (!(flags & DF_LOAD_ANY_BASE)) {
            if (file_sha(m, 0, base_hex)) { pfail(&f, "mod %s: %s", pn, "no base file"); break; }
            if (memcmp(s, base_hex, 64)) { pfail(&f, "mod %s: " MOD_KEY("base_sha256") " is not the base file's SHA-256 (%s)", pn, base_hex); break; }
        }
        /* optional: the set's second file (a release's n-gram table), checked when the set has one */
        int pins = 1;
        if (!df_gguf_str(p, MOD_KEY("engram_sha256"), &s, &n)) {
            if (!is_hex64(s, n)) { pfail(&f, "mod %s: %s", pn, MOD_KEY("engram_sha256") " is not 64 lowercase hex digits"); break; }
            const uint8_t *b; size_t bn;
            if (!df_gguf_map(m->g, 1, &b, &bn)) {
                pins = 2;
                if (!(flags & DF_LOAD_ANY_BASE) && (file_sha(m, 1, engram_hex), memcmp(s, engram_hex, 64))) {
                    pfail(&f, "mod %s: " MOD_KEY("engram_sha256") " is not the second file's SHA-256 (%s)", pn, engram_hex); break;
                }
            }
        }
        int splice;
        if (df_gguf_str(p, MOD_KEY("mode"), &s, &n)) n = 0;
        if (n == 5 && !memcmp(s, "patch", 5)) splice = 0;
        else if (n == 6 && !memcmp(s, "splice", 6)) splice = 1;
        else { pfail(&f, "mod %s: %s", pn, MOD_KEY("mode") " is not patch or splice"); break; }
        if (splice && !rr) { pfail(&f, "mod %s: %s", pn, "a splice mod needs an edition 3 base with datum.gt.routed_hadamard true"); break; }
        int et; uint64_t nl; const uint8_t *la;
        if (df_gguf_arr(p, MOD_KEY("layers"), &et, &nl, &la) || et != 4 || nl < 1 || nl > (uint64_t)NL) { pfail(&f, "mod %s: %s", pn, MOD_KEY("layers") " is not an array of 1 .. n_layer U32"); break; }
        for (uint64_t j = 0; j < nl && !f.bad; j++) {
            uint64_t il = df_gguf_arr_u64(et, la, j);
            if (il >= (uint64_t)NL || (j && il <= df_gguf_arr_u64(et, la, j - 1))) pfail(&f, "mod %s: %s", pn, MOD_KEY("layers") " is not strictly ascending in 0 .. n_layer - 1");
        }
        /* every tensor of the file is one of its layers' parts (a mod cannot carry anything else) */
        for (int i = 0; i < df_gguf_n_tensors(p) && !f.bad; i++) {
            const char *tn = df_gguf_tensor_at(p, i)->name, *pt; char *e = NULL;
            /* blk.L. with L in plain decimal (no sign, no leading zero), and each name once */
            long il = !strncmp(tn, "blk.", 4) && tn[4] >= '0' && tn[4] <= '9' && !(tn[4] == '0' && tn[5] != '.') ? strtol(tn + 4, &e, 10) : -1;
            if (df_gguf_tensor(p, tn) != df_gguf_tensor_at(p, i)) { pfail(&f, "mod %s: tensor %s appears twice", pn, tn); break; }
            int mine = 0;
            for (uint64_t j = 0; j < nl && il >= 0; j++) mine |= (uint64_t)il == df_gguf_arr_u64(et, la, j);
            pt = mine && !strncmp(e, "." MOD_TENSOR ".", sizeof MOD_TENSOR + 1) ? e + sizeof MOD_TENSOR + 1 : "";
            if (!(!strcmp(pt, "ffn_gate_exps.weight") || !strcmp(pt, "ffn_up_exps.weight") || !strcmp(pt, "ffn_down_exps.weight") ||
                  !strcmp(pt, "ffn_gate_inp.weight") || !strcmp(pt, splice ? "gate_margin" : "expert_ids")))
                pfail(&f, "mod %s: tensor %s is not a part of this mod's layers and mode", pn, tn);
        }
        for (uint64_t j = 0; j < nl && !f.bad; j++) {
            int il = (int)df_gguf_arr_u64(et, la, j);
            df_layer *y = &m->L[il];
            /* K from the down bank's last dimension; every part must agree */
            char dn[96]; snprintf(dn, sizeof dn, "blk.%d." MOD_TENSOR ".ffn_down_exps.weight", il);
            const df_tensor *d0 = df_gguf_tensor(p, dn);
            int K = d0 ? (int)d0->ne[2] : 0;
            if (K < 1 || K > (splice ? 256 : NE)) { pfail(&f, "mod %s: layer %s: K outside 1 .. 256 (patch: 1 .. n_expert)", pn, dn); break; }
            const df_tensor *g = part(&f, p, pn, il, "ffn_gate_exps.weight", E, F, K, GT, 2);
            const df_tensor *u = part(&f, p, pn, il, "ffn_up_exps.weight", E, F, K, GT, 2);
            const df_tensor *d = part(&f, p, pn, il, "ffn_down_exps.weight", F, E, K, GT, 2);
            if (f.bad) break;
            char rn[96]; snprintf(rn, sizeof rn, "blk.%d." MOD_TENSOR ".ffn_gate_inp.weight", il);
            const df_tensor *r = splice || df_gguf_tensor(p, rn) ? part(&f, p, pn, il, "ffn_gate_inp.weight", E, K, 0, F32, 1) : NULL;
            if (r && !f32_ok((const float *)r->data, (int64_t)E * K, 0, 0)) pfail(&f, "mod %s: tensor %s: a non-finite or -0.0 router weight", pn, rn);
            if (f.bad) break;
            if (splice) {
                const df_tensor *mg = part(&f, p, pn, il, "gate_margin", K, 0, 0, F32, 1);
                if (mg && !f32_ok((const float *)mg->data, K, 1, 1)) pfail(&f, "mod %s: layer %s: a margin is negative, NaN, -0.0 or -inf", pn, mg->name);
                if (f.bad) break;
                if (y->n_sp == DF_MAX_MOD || y->k_sp + K > 256) { pfail(&f, "mod %s: %s", pn, "more than 256 spliced experts in a layer"); break; }
                y->sp[y->n_sp++] = (df_splice){g, u, d, (const float *)r->data, (const float *)mg->data, K};
                y->k_sp += K; m->n_splice++;
                if (y->k_sp > m->k_sp_max) m->k_sp_max = y->k_sp;
                continue;
            }
            /* patch: ids strictly ascending in 0 .. n_expert - 1, each taken by one mod; the bank's own types */
            const df_tensor *id = part(&f, p, pn, il, "expert_ids", K, 0, 0, I32, 1);
            if (!id) break;
            if (NE > 256) { pfail(&f, "mod %s: %s", pn, "a patch mod needs n_expert at most 256"); break; }
            const df_tensor *bg = y->gate_up_exps ? y->gate_up_exps : y->gate_exps, *bu = y->gate_up_exps ? y->gate_up_exps : y->up_exps;
            if (g->type != bg->type || u->type != bu->type || d->type != y->down_exps->type) { pfail(&f, "mod %s: layer %s: a patch type differs from the base bank's", pn, dn); break; }
            if (r && y->gate_inp->type != DF_F32) { pfail(&f, "mod %s: layer %s: a router patch needs an F32 base router", pn, rn); break; }
            const int32_t *ids = (const int32_t *)id->data;
            for (int k = 0; k < K && !f.bad; k++) {
                if (ids[k] < 0 || ids[k] >= NE || (k && ids[k] <= ids[k - 1])) pfail(&f, "mod %s: %s", pn, "expert_ids are not strictly ascending in 0 .. n_expert - 1");
                else if (owner[il][ids[k]]) { char at[48]; snprintf(at, sizeof at, "expert %d of layer %d", ids[k], il); pfail(&f, "mod %s: %s is patched by two mods", pn, at); }
                else owner[il][ids[k]] = (uint8_t)(pi + 1);
            }
            size_t rg = df_row_bytes(g->type, E), rd = df_row_bytes(d->type, F);
            for (int k = 0; k < K && !f.bad; k++) {
                size_t e = (size_t)ids[k];
                if (y->gate_up_exps) {
                    put(&f, m, pn, pins, bg->data + e * 2 * (size_t)F * rg, g->data + (size_t)k * F * rg, (size_t)F * rg);
                    put(&f, m, pn, pins, bg->data + (e * 2 + 1) * (size_t)F * rg, u->data + (size_t)k * F * rg, (size_t)F * rg);
                } else {
                    put(&f, m, pn, pins, bg->data + e * (size_t)F * rg, g->data + (size_t)k * F * rg, (size_t)F * rg);
                    put(&f, m, pn, pins, bu->data + e * (size_t)F * rg, u->data + (size_t)k * F * rg, (size_t)F * rg);
                }
                put(&f, m, pn, pins, y->down_exps->data + e * (size_t)E * rd, d->data + (size_t)k * E * rd, (size_t)E * rd);
                if (r) put(&f, m, pn, pins, y->gate_inp->data + e * (size_t)E * 4, r->data + (size_t)k * E * 4, (size_t)E * 4);
            }
        }
    }
    free(owner);
    return f.bad;
}
