/* Converter helper for edition 3 (tools/quant_gt.py). Not a law run: it prints no digest.
 * usage: gtcal decode NAME FILE...        binary32 rows of one tensor of the set, on stdout
 *        gtcal tap LAYERS SEQ THREADS IDS FILE...
 *            runs the model token by token over IDS in sequences of SEQ tokens (a fresh context each),
 *            only through the last layer of LAYERS (comma list), and writes, per token and per listed
 *            layer: the FFN input cur [n_embd], then per routed expert its id and weight and the SwiGLU
 *            output h [n_ff_exp], all binary32. A text line comes first: GTCAL1 n_embd n_ff_exp n_used n L...
 *        gtcal tap-card LAYERS SEQ BATCH IDS PTX FILE...   (a build with -DDF_CUDA and src/df_card.c)
 *            the same records from the card, the sequences fed layer by layer in passes of up to BATCH
 *            positions (df_card_prefill); the same bytes as tap. LAYERS may instead name the MTP block
 *            (n_layer) alone: its record at index i is that of the pair (trunk at i, token i + 1), so a
 *            sequence gives SEQ - 1 of them.
 * The backend is AVX2 or NEON when the build has it, else the reference. */
#define _CRT_SECURE_NO_WARNINGS 1
#include "df_model.h"
#ifdef DF_CUDA
#include "df_card.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int want[DF_MAX_LAYER], n_want;
static FILE *out;
#ifdef DF_CUDA
/* a sequence's records from the card, token by token and layer by layer within a token */
static float *seq_buf;
static int rec_n, slot_of[DF_MAX_LAYER];
static void tap_card(void *user, int pos, int layer, const float *rec, int n) {
    (void)user;
    memcpy(seq_buf + ((size_t)pos * (size_t)n_want + (size_t)slot_of[layer]) * (size_t)rec_n, rec, sizeof(float) * (size_t)n);
}
#endif
static void tap(void *user, const char *name, int layer, const float *x, int n) {
    (void)user;
    if (layer < 0 || layer >= DF_MAX_LAYER || !want[layer]) return;
    if (!strcmp(name, "ffn_inp") || !strcmp(name, "ffn_pick") || !strcmp(name, "ffn_swiglu"))
        fwrite(x, 4, (size_t)n, out);
}

int main(int argc, char **argv) {
    char err[256];
    if (argc < 4) { fprintf(stderr, "usage: gtcal decode NAME FILE... | gtcal tap LAYERS SEQ THREADS IDS FILE...\n"); return 2; }
    out = stdout;
    setvbuf(out, NULL, _IOFBF, 1 << 22);
    if (!strcmp(argv[1], "decode")) {
        df_gguf *g = NULL;
        for (int i = 3; i < argc; i++) if (!(g = df_gguf_open(g, argv[i], err, sizeof err))) { fprintf(stderr, "refused: %s\n", err); return 3; }
        const df_tensor *t = df_gguf_tensor(g, argv[2]);
        if (!t) { fprintf(stderr, "refused: no tensor %s\n", argv[2]); return 3; }
        int n = (int)t->ne[0];
        size_t rb = df_row_bytes(t->type, n), rows = rb ? t->bytes / rb : 0;
        if (!rb || rows * rb != t->bytes) { fprintf(stderr, "refused: type %d of %s\n", t->type, argv[2]); return 3; }
        fprintf(stderr, "%s type %d ne %lld %lld %lld rows %zu\n", t->name, t->type, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], rows);
        float *w = (float *)malloc(sizeof(float) * (size_t)n);
        for (size_t r = 0; r < rows; r++) { df_row_decode(t->type, t->data + r * rb, n, w); fwrite(w, 4, (size_t)n, out); }
        free(w);
        return fclose(out) != 0;
    }
    int card = 0;
#ifdef DF_CUDA
    card = !strcmp(argv[1], "tap-card");
#endif
    if ((strcmp(argv[1], "tap") && !card) || argc < 7 + card) { fprintf(stderr, "refused: unknown mode %s\n", argv[1]); return 2; }
    int top = -1, seq = atoi(argv[3]), threads = atoi(argv[4]);
    for (char *s = argv[2]; *s; ) {
        int l = (int)strtol(s, &s, 10);
        if (l < 0 || l >= DF_MAX_LAYER) { fprintf(stderr, "refused: layer %d\n", l); return 3; }
        want[l] = 1; n_want++; if (l > top) top = l;
        if (*s == ',') s++; else if (*s) { fprintf(stderr, "refused: layers %s\n", argv[2]); return 3; }
    }
    if (top < 0 || seq < 1) return 2;
    FILE *f = fopen(argv[5], "r");     /* tap-card: argv[4] is BATCH, argv[6] the PTX */
    if (!f) { fprintf(stderr, "refused: cannot read %s\n", argv[5]); return 3; }
    int32_t *tok = NULL; int n_tok = 0, cap = 0; long v;
    while (fscanf(f, "%ld", &v) == 1) {
        if (n_tok == cap) { cap = cap ? 2 * cap : 1 << 16; tok = (int32_t *)realloc(tok, sizeof *tok * (size_t)cap); }
        tok[n_tok++] = (int32_t)v;
    }
    fclose(f);
    df_model *m = df_model_load((const char **)(argv + 6 + card), argc - 6 - card, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    int mtp = m->mtp && want[m->n_layer];     /* the MTP block alone: the whole trunk, and the block at each fed position's index - 1 */
    if (top > m->n_layer - !m->mtp || (mtp && n_want != 1)) { fprintf(stderr, "refused: layers 0 .. %d, or the MTP block %d alone\n", m->n_layer - 1, m->n_layer); return 3; }
    if (!mtp) { m->n_layer = top + 1; m->mtp = 0; }     /* later layers do not change the taps of these */
#ifdef DF_CUDA
    if (card) {
        int k = 0;
        rec_n = m->n_embd + m->n_used * (2 + m->n_ff_exp);
        for (int l = 0; l <= top; l++) if (want[l]) slot_of[l] = k++;
        seq_buf = (float *)calloc((size_t)seq * (size_t)n_want * (size_t)rec_n, sizeof(float));
        char name[128]; uint8_t sha[32], w8[DF_MAX_LAYER];
        if (!seq_buf || df_card_slots(threads)) { fprintf(stderr, "refused: BATCH takes 1 to 1024\n"); return 3; }
        df_card *c = df_card_new(m, seq, argv[6], name, (int)sizeof name, sha);
        for (int l = 0; l < DF_MAX_LAYER; l++) w8[l] = (uint8_t)want[l];
        df_card_ffn_tap(c, w8, tap_card, NULL);
        if (mtp && df_card_mtp(c, 1)) { fprintf(stderr, "refused: MTP\n"); return 3; }
        fprintf(out, "GTCAL1 %d %d %d %d", m->n_embd, m->n_ff_exp, m->n_used, n_want);
        for (int l = 0; l <= top; l++) if (want[l]) fprintf(out, " %d", l);
        fprintf(out, "\n");
        fprintf(stderr, "gtcal: card %s, %d tokens, sequences of %d, passes of up to %d, layers 0..%d%s\n", name, n_tok, seq, threads, top, mtp ? " (the MTP block)" : "");
        for (int s0 = 0; s0 + seq <= n_tok; s0 += seq) {
            df_card_reset(c);
            if (df_card_prefill(c, tok + s0, seq, seq, NULL, NULL)) { fprintf(stderr, "refused: prefill at %d\n", s0); return 3; }
            fwrite(seq_buf, sizeof(float) * (size_t)n_want * (size_t)rec_n, (size_t)(seq - mtp), out);
            fprintf(stderr, "gtcal: %d of %d tokens\n", s0 + seq, n_tok);
        }
        df_card_free(c); df_model_free(m); free(tok); free(seq_buf);
        return fclose(out) != 0;
    }
#endif
    const df_kernels *K = &df_ref;
#ifdef DF_AVX2
    K = &df_avx2;
#endif
#ifdef DF_NEON
    K = &df_neon;
#endif
    fprintf(out, "GTCAL1 %d %d %d %d", m->n_embd, m->n_ff_exp, m->n_used, n_want);
    for (int l = 0; l <= top; l++) if (want[l]) fprintf(out, " %d", l);
    fprintf(out, "\n");
    fprintf(stderr, "gtcal: backend %s, %d tokens, sequences of %d, layers 0..%d\n", K->name, n_tok, seq, top);
    for (int s0 = 0; s0 + seq <= n_tok; s0 += seq) {
        df_ctx *c = df_ctx_new(m, K, seq, threads);
        df_ctx_tap(c, tap, NULL);
        if (mtp && df_ctx_mtp(c, 1)) { fprintf(stderr, "refused: MTP\n"); return 3; }
        for (int i = 0; i < seq; i++)
            if (df_step(c, tok[s0 + i], NULL)) { fprintf(stderr, "refused: step %d\n", s0 + i); return 3; }
        df_ctx_free(c);
        fprintf(stderr, "gtcal: %d of %d tokens\n", s0 + seq, n_tok);
    }
    df_model_free(m); free(tok);
    return fclose(out) != 0;
}
