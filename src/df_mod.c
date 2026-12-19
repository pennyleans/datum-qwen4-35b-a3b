/* Mods (LAW.md L-9): small files mounted ahead of a pinned base. A patch mod replaces some experts of
 * a layer's bank: the layer reads a copy of the bank made at load (the base's pages are never written, so
 * every system and backend runs it alike); a splice mod adds experts
 * after the bank, which enter the top n_used only past a margin (df_model.c, ffn). Everything about
 * the file is checked here, once, at load. The name lives in MOD_KEY and MOD_TENSOR here and in L-9.
 * A mod pins the set's first file that is not a mod (base_sha256) and may pin its second (engram_sha256);
 * a patch writes only into a file it pins. A patch mod may also give new block scales (d and ls, 10 B a
 * block) for whole base experts; those are not written into the pages: the CPU puts them into a copy of
 * the expert's rows as it reads them (df_model.c, ffn) and the card into the bank it uploads (df_card.c). */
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
/* L-9 patch: the copy of the base tensor in *slot that this set's mods write, made at the first write and
   put in *slot (a layer's bank or router); NULL with the reason in f when there is no memory for it. */
static uint8_t *copy_of(pf_t *f, df_model *m, const char *pn, const df_tensor **slot) {
    for (int i = 0; i < m->n_mod_copy; i++) if (m->mod_copy[i] == *slot) return (uint8_t *)m->mod_copy[i]->data;
    df_tensor *t = m->n_mod_copy < 4 * DF_MAX_LAYER ? (df_tensor *)malloc(sizeof *t) : NULL;
    uint8_t *b = t ? (uint8_t *)df_pages((*slot)->bytes) : NULL;
    if (!b) { free(t); pfail(f, "mod %s: %s", pn, "no memory for the copy of a bank it patches"); return NULL; }
    *t = **slot; memcpy(b, (*slot)->data, (*slot)->bytes); t->data = b;
    m->mod_copy[m->n_mod_copy++] = t; *slot = t;
    return b;
}
/* The base's own tensor behind a layer's slot (itself, or the tensor its copy was made from). */
static const df_tensor *base_of(const df_model *m, const df_tensor *t) { return df_gguf_tensor(m->g, t->name); }
/* Write n bytes at offset off of the tensor in *slot, into this set's copy of it; only a tensor of a file the
   mod pins (pins: 1 the first file, 2 also the second) takes a patch. */
static void put(pf_t *f, df_model *m, const char *pn, int pins, const df_tensor **slot, size_t off, const uint8_t *src, size_t n) {
    if (f->bad) return;
    const df_tensor *o = base_of(m, *slot);
    int fi = o ? file_of(m, o->data, o->bytes) : -1;
    if (fi < 0 || fi >= pins) { pfail(f, "mod %s: %s", pn, "a patch writes into a file the mod does not pin (base_sha256, engram_sha256)"); return; }
    uint8_t *c = copy_of(f, m, pn, slot);
    if (c) memcpy(c + off, src, n);
}
/* SHA-256 of file i of the set as 64 hex digits into hex (computed once); 1 if the set has no file i.
   The file is read past the page cache 64 MiB at a time (df_gguf_read; the mapping where that read is
   refused), so checking a pin leaves none of a model's pages resident in host memory. Same digest. */
static int file_sha(const df_model *m, int i, char *hex) {
    if (hex[0]) return 0;
    const uint8_t *b; size_t bn; uint8_t h[32], *buf = NULL; size_t cap = 0;
    if (df_gguf_map(m->g, i, &b, &bn)) return 1;
    df_sha256_ctx c;
    df_sha256_init(&c);
    for (size_t o = 0; o < bn; ) {
        const size_t k = bn - o < ((size_t)64 << 20) ? bn - o : (size_t)64 << 20;
        const uint8_t *d = df_gguf_read(m->g, b + o, k, &buf, &cap);
        df_sha256_update(&c, d ? d : b + o, k);
        o += k;
    }
    free(buf);
    df_sha256_final(&c, h); df_hex(h, 32, hex);
    return 0;
}

/* L-9 scales: a record is the 10 bytes d (binary16) and ls[8] of one GT1_XS or GT2_XS block, in the
   order of the blocks of the expert's rows. These put records over the blocks of rows in place. */
void df_mod_scales_put(int type, const uint8_t *rec, uint8_t *rows, size_t n_blocks) {
    size_t bb = type == DF_GT1_XS ? DF_GT1_BYTES : DF_GT2_BYTES;
    for (size_t b = 0; b < n_blocks; b++) { memcpy(rows + b * bb, rec + 10 * b, 2); memcpy(rows + b * bb + 4, rec + 10 * b + 2, 8); }
}
/* A copy of bank t with the scale records of every base expert whose rows it holds, or NULL when none. */
uint8_t *df_mod_scaled_copy(const df_model *m, const df_tensor *t) {
    uint8_t *h = NULL;
    int E = m->n_embd, F = m->n_ff_exp;
    for (int il = 0; il < m->n_layer + m->mtp && m->n_scaled; il++) {
        const df_layer *y = &m->L[il];
        if (!y->scales || !(t == y->gate_exps || t == y->up_exps || t == y->gate_up_exps || t == y->down_exps)) continue;
        for (int e = 0; e < m->n_expert; e++) for (int j = 0; j < 3; j++) {
            const uint8_t *rec = y->scales[e][j];
            int n_in = j == 2 ? F : E, rows = j == 2 ? E : F;
            size_t row0 = j == 2 ? (size_t)e * E : y->gate_up_exps ? ((size_t)e * 2 + (size_t)j) * F : (size_t)e * F;
            const df_tensor *b = j == 2 ? y->down_exps : y->gate_up_exps ? y->gate_up_exps : j ? y->up_exps : y->gate_exps;
            if (!rec || b != t) continue;
            if (!h) {
                h = (uint8_t *)malloc(t->bytes);
                if (!h) { fprintf(stderr, "Datum: out of memory\n"); exit(3); }
                memcpy(h, t->data, t->bytes);
            }
            size_t rb = df_row_bytes(t->type, n_in);
            df_mod_scales_put(t->type, rec, h + row0 * rb, (size_t)rows * (size_t)(n_in / DF_QK));
        }
    }
    return h;
}

/* A patch mod's scales in layer il: scale_ids [S] (strictly ascending base experts, none patched whole or
   scaled by another mod) and ffn_{gate,up,down}_exps.scales, I8 [10 * n_in / 256, rows, S]; the banks
   GT1_XS or GT2_XS; each record a canonical d and ls (L-8b rules 1 and 3). */
static void scales(pf_t *f, df_model *m, const df_gguf *p, const char *pn, int il, int pi, int pins, uint8_t (*owner)[256]) {
    static const int I8[1] = {DF_I8}, I32[1] = {DF_I32};
    df_layer *y = &m->L[il];
    int E = m->n_embd, F = m->n_ff_exp, NE = m->n_expert;
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d." MOD_TENSOR ".scale_ids", il);
    const df_tensor *id = df_gguf_tensor(p, nm);
    int S = id ? (int)id->ne[0] : 0;
    if (NE > 256) { pfail(f, "mod %s: %s", pn, "a patch mod needs n_expert at most 256"); return; }
    if (S < 1 || S > NE) { pfail(f, "mod %s: layer %s: S outside 1 .. n_expert", pn, nm); return; }
    if (!(id = part(f, p, pn, il, "scale_ids", S, 0, 0, I32, 1))) return;
    const df_tensor *bank[3] = { y->gate_up_exps ? y->gate_up_exps : y->gate_exps, y->gate_up_exps ? y->gate_up_exps : y->up_exps, y->down_exps };
    for (int j = 0; j < 3; j++)
        if (bank[j]->type != DF_GT1_XS && bank[j]->type != DF_GT2_XS) { pfail(f, "mod %s: layer %s: scales need GT1_XS or GT2_XS banks", pn, nm); return; }
    if (E % DF_QK || F % DF_QK) { pfail(f, "mod %s: layer %s: scales need rows of whole blocks", pn, nm); return; }
    for (int j = 0; j < 3; j++) {      /* the records stand for a write: only into a bank of a pinned file */
        const df_tensor *o = base_of(m, bank[j]);
        int fi = o ? file_of(m, o->data, o->bytes) : -1;
        if (fi < 0 || fi >= pins) { pfail(f, "mod %s: %s", pn, "a patch writes into a file the mod does not pin (base_sha256, engram_sha256)"); return; }
    }
    static const char *const pt[3] = {"ffn_gate_exps.scales", "ffn_up_exps.scales", "ffn_down_exps.scales"};
    const df_tensor *s[3];
    for (int j = 0; j < 3; j++) if (!(s[j] = part(f, p, pn, il, pt[j], 10 * ((j == 2 ? F : E) / DF_QK), j == 2 ? E : F, S, I8, 1))) return;
    for (int j = 0; j < 3; j++) {
        uint8_t blk[DF_GT1_BYTES] = {0};
        for (size_t r = 0; r < s[j]->bytes / 10; r++) {
            memcpy(blk, s[j]->data + 10 * r, 2); memcpy(blk + 4, s[j]->data + 10 * r + 2, 8);
            int rule = df_gt_check(DF_GT1_XS, blk);
            if (rule) {
                char why[96]; snprintf(why, sizeof why, "record %zu: %s (L-8b rule %d)", r, df_gt_rule(rule), rule);
                pfail(f, "mod tensor %s %s", s[j]->name, why); return;
            }
        }
    }
    if (!y->scales && !(y->scales = (const uint8_t *(*)[3])calloc((size_t)NE, sizeof *y->scales))) { pfail(f, "mod %s: %s", pn, "out of memory"); return; }
    const int32_t *ids = (const int32_t *)id->data;
    for (int k = 0; k < S; k++) {
        char at[48]; snprintf(at, sizeof at, "expert %d of layer %d", ids[k], il);
        if (ids[k] < 0 || ids[k] >= NE || (k && ids[k] <= ids[k - 1])) { pfail(f, "mod %s: %s", pn, "scale_ids are not strictly ascending in 0 .. n_expert - 1"); return; }
        if (owner[il][ids[k]] == pi + 1) { pfail(f, "mod %s: %s is in both expert_ids and scale_ids", pn, at); return; }
        if (owner[il][ids[k]]) { pfail(f, "mod %s: %s is patched by two mods", pn, at); return; }
        owner[il][ids[k]] = (uint8_t)(pi + 1);
        for (int j = 0; j < 3; j++) y->scales[ids[k]][j] = s[j]->data + (size_t)k * (s[j]->bytes / (size_t)S);
        m->n_scaled++;
    }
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
                  !strcmp(pt, "ffn_gate_inp.weight") || !strcmp(pt, splice ? "gate_margin" : "expert_ids") ||
                  (!splice && (!strcmp(pt, "scale_ids") || !strcmp(pt, "ffn_gate_exps.scales") || !strcmp(pt, "ffn_up_exps.scales") ||
                               !strcmp(pt, "ffn_down_exps.scales")))))
                pfail(&f, "mod %s: tensor %s is not a part of this mod's layers and mode", pn, tn);
        }
        for (uint64_t j = 0; j < nl && !f.bad; j++) {
            int il = (int)df_gguf_arr_u64(et, la, j);
            df_layer *y = &m->L[il];
            /* K from the down bank's last dimension; every part must agree */
            char dn[96]; snprintf(dn, sizeof dn, "blk.%d." MOD_TENSOR ".ffn_down_exps.weight", il);
            const df_tensor *d0 = df_gguf_tensor(p, dn);
            char sn[96]; snprintf(sn, sizeof sn, "blk.%d." MOD_TENSOR ".scale_ids", il);
            int sc = !splice && df_gguf_tensor(p, sn), whole = d0 != NULL, rec = 0;
            static const char *const wp[4] = {"expert_ids", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_inp.weight"};
            static const char *const sp[3] = {"ffn_gate_exps.scales", "ffn_up_exps.scales", "ffn_down_exps.scales"};
            for (int q = 0; q < 4; q++) { char tn[96]; snprintf(tn, sizeof tn, "blk.%d." MOD_TENSOR ".%s", il, wp[q]); whole |= df_gguf_tensor(p, tn) != NULL; }
            for (int q = 0; q < 3; q++) { char tn[96]; snprintf(tn, sizeof tn, "blk.%d." MOD_TENSOR ".%s", il, sp[q]); rec |= df_gguf_tensor(p, tn) != NULL; }
            if (rec && !sc) { pfail(&f, "mod %s: layer %s: scales without scale_ids", pn, sn); break; }
            if (sc && !whole) { scales(&f, m, p, pn, il, pi, pins, owner); continue; }   /* scales only */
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
            const df_tensor **sg = y->gate_up_exps ? &y->gate_up_exps : &y->gate_exps, **su = y->gate_up_exps ? &y->gate_up_exps : &y->up_exps;
            for (int k = 0; k < K && !f.bad; k++) {
                size_t e = (size_t)ids[k];
                if (y->gate_up_exps) {
                    put(&f, m, pn, pins, sg, e * 2 * (size_t)F * rg, g->data + (size_t)k * F * rg, (size_t)F * rg);
                    put(&f, m, pn, pins, su, (e * 2 + 1) * (size_t)F * rg, u->data + (size_t)k * F * rg, (size_t)F * rg);
                } else {
                    put(&f, m, pn, pins, sg, e * (size_t)F * rg, g->data + (size_t)k * F * rg, (size_t)F * rg);
                    put(&f, m, pn, pins, su, e * (size_t)F * rg, u->data + (size_t)k * F * rg, (size_t)F * rg);
                }
                put(&f, m, pn, pins, &y->down_exps, e * (size_t)E * rd, d->data + (size_t)k * E * rd, (size_t)E * rd);
                if (r) put(&f, m, pn, pins, &y->gate_inp, e * (size_t)E * 4, r->data + (size_t)k * E * 4, (size_t)E * 4);
            }
            if (sc && !f.bad) scales(&f, m, p, pn, il, pi, pins, owner);
        }
    }
    free(owner);
    return f.bad;
}
