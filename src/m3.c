/* M3 harness: the forward pass on an NVIDIA card under the law, with the CPU pass as referee.
 * usage: m3 --ptx ptx/df_fwd.ptx --ids FILE [--ctx N] [--logits OUT] [--last] [--greedy N] [--stop ID] [--grid]
 *           [--check ref|avx2] [--threads N] [--profile] [--kernels] [--dry PROBE.ptx] [--no-graph]
 *           [--block N] [--block-wide N] [--block-deep N] [--f32-down] [--par] [--fuse N] [--prefill] [--batch N]
 *           [--tensor 0|1] [--place 0|1] [--step-first K] MODEL.gguf [MORE.gguf ...]
 * --stop     end the generation after a step that picks this token id (repeatable, up to 8)
 * --prefill  feed the prompt layer by layer (df_card_prefill), up to --batch positions in a pass
 *            (64 by default, up to 1536 for --last with packed edition 2).
 *            The same bytes for any batch.
 *            Up to 1024 positions, or 2048 with --last and a shared logits buffer.
 *            --step-first K feeds the first K prompt tokens token by token before it.
 * --tensor   1 (unless given): a prefill pass runs its coded products on the integer tensor cores
 *            when the card has them (sm_80 on; ptx/df_fwd80.ptx beside the --ptx file); 0: never.
 *            The same bytes either way.
 * --grid     one SHA-256 per (position, layer) of the residual streams (a cell), chained into
 *            "state digest"; "grid root" is the RFC 6962 Merkle tree hash over the cell digests,
 *            position by position and layer by layer within a position
 * --check    run the CPU pass beside the card and compare bytes: the logits of every position, and
 *            with --grid every (position, layer) state. Stops at the first difference and names it.
 * --profile  wait after every group of launches and print where the time goes
 * --kernels  wait after every launch and print a time per kind of launch
 * --dry      run an empty kernel (p_nop of ptx/probe.ptx) in place of every launch: the cost of
 *            the launches alone
 * --no-graph queue every launch; by default the launches of a step are recorded once as a graph
 *            and replayed (same kernels, same bytes), except traced and profiled steps
 * --block    threads per block of the large product launches (a multiple of 32 up to 1024; 64 unless given)
 * --block-wide the same for the other launches (up to 512; 256 unless given)
 * --block-deep the same for the few-row launches (hyper-connection down products)
 * --place N  1: the experts' gate and up tensors (IQ4_XS) lie on the card place by place, the order
 *            a pass's tile kernels read them in (1 unless given); 0: block by block; same bytes out
 * --regs N   a measurement: the driver's compiler gives a thread of the tensor-core kernels at most
 *            N registers and spills the rest (more warps fit a multiprocessor); same bytes out
 * --fuse N   in a step a kernel that writes a vector writes its L-5 codes too, in place of a launch
 *            for them: 1 the mixer's norm, 2 its down product, 4 its up product, or a sum (5 unless
 *            given: measured fastest on the 3090 Ti; 0 none); same bytes out
 * --par      in a recorded step the launches of one stage (one per weight format) do not
 *            wait for each other
 * --f32-down hold the hyper-connection down weights on the card as the binary32 values the
 *            decoder gives (more card memory, no decode in that product); same bytes out
 * Prints the same "logits digest" line as m2, so a card and a CPU compare by one line.
 * build: cc -std=c17 -O2 -ffp-contract=off -DDF_CUDA -Isrc src/m3.c src/df_card.c src/df_model.c src/df_gguf.c
 *           src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c -ldl -lm
 *        host emulation of the card: add -DDF_EMU and link df_fwd_emu.cpp and df_emu.cpp built with a C++ compiler */
#define _CRT_SECURE_NO_WARNINGS 1
#include "df_card.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

/* What the card gave, by position: a digest per (position, layer) cell, the logits digest, the top token. */
static uint8_t *cells, *lsha, d_cpu[DF_MAX_LAYER][32];
static int *top, n_layer, n_vocab;
static float *top_v;
static FILE *lo;
static void on_card(void *user, int pos, int layer, const float *res, int n) {
    (void)user;
    df_sha256(res, (size_t)n * 4, cells + 32 * ((size_t)pos * (size_t)n_layer + (size_t)layer));
}
static void on_cpu(void *user, const char *name, int layer, const float *x, int n) {
    (void)user;
    if (layer >= 0 && !strcmp(name, "l_last")) df_sha256(x, (size_t)n * 4, d_cpu[layer]);
}
static void on_logits(void *user, int pos, const float *lg) {
    int best = 0;
    (void)user;
    df_sha256(lg, (size_t)n_vocab * 4, lsha + 32 * (size_t)pos);
    for (int j = 1; j < n_vocab; j++) if (lg[j] > lg[best]) best = j;
    top[pos] = best; top_v[pos] = lg[best];
    if (lo) fwrite(lg, 4, (size_t)n_vocab, lo);
}

int main(int argc, char **argv) {
    const char *ptx = NULL, *ids = NULL, *lout = NULL, *check = NULL, *dry = NULL, *paths[8];
    int threads = 1, n_ctx = 0, last = 0, greedy = 0, np = 0, grid = 0, profile = 0, kernels = 0;
    int graph = DF_CARD_GRAPH, block = DF_CARD_BLOCK, block_wide = DF_CARD_WIDE, block_deep = DF_CARD_DEEP;
    int f32_down = DF_CARD_F32_DOWN, par = DF_CARD_PAR, fuse = DF_CARD_FUSE;
    int place = -1, prefill = 0, batch = 0, tensor = -1, first = 0, stop[8], n_stop = 0;
    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--ptx") || !strcmp(argv[i], "--metal")) && i + 1 < argc) ptx = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids = argv[++i];
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) lout = argv[++i];
        else if (!strcmp(argv[i], "--greedy") && i + 1 < argc) greedy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stop") && i + 1 < argc && n_stop < 8) stop[n_stop++] = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check") && i + 1 < argc) check = argv[++i];
        else if (!strcmp(argv[i], "--last")) last = 1;
        else if (!strcmp(argv[i], "--grid")) grid = 1;
        else if (!strcmp(argv[i], "--profile")) profile = 1;
        else if (!strcmp(argv[i], "--kernels")) kernels = 1;
        else if (!strcmp(argv[i], "--dry") && i + 1 < argc) dry = argv[++i];
        else if (!strcmp(argv[i], "--graph")) graph = 1;
        else if (!strcmp(argv[i], "--no-graph")) graph = 0;
        else if (!strcmp(argv[i], "--block") && i + 1 < argc) block = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--block-deep") && i + 1 < argc) block_deep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--f32-down")) f32_down = 1;
        else if (!strcmp(argv[i], "--par")) par = 1;
        else if (!strcmp(argv[i], "--fuse") && i + 1 < argc) fuse = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--block-wide") && i + 1 < argc) block_wide = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill")) prefill = 1;
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) tensor = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--place") && i + 1 < argc) place = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--regs") && i + 1 < argc) { if (df_card_regs(atoi(argv[++i]))) { fprintf(stderr, "refused: --regs takes 0 to 255\n"); return 2; } }
        else if (!strcmp(argv[i], "--step-first") && i + 1 < argc) first = atoi(argv[++i]);
        else if (np < 8) paths[np++] = argv[i];
    }
    if (!ptx || !ids || np == 0) {
        fprintf(stderr, "usage: m3 --ptx ptx/df_fwd.ptx --ids FILE [--ctx N] [--logits OUT] [--last] [--greedy N] [--stop ID] [--grid] [--check ref|avx2] [--threads N] [--profile] [--kernels] [--dry PROBE.ptx] [--no-graph] [--block N] [--block-wide N] [--block-deep N] [--f32-down] [--par] [--fuse N] [--prefill] [--batch N] [--tensor 0|1] [--step-first K] MODEL.gguf [MORE.gguf]\n");
        return 2;
    }
    const df_kernels *K = NULL;
    if (check) {
        if (!strcmp(check, "ref")) K = &df_ref;
#ifdef DF_AVX2
        if (!strcmp(check, "avx2")) K = &df_avx2;
#endif
#ifdef DF_NEON
        if (!strcmp(check, "neon")) K = &df_neon;
#endif
        if (!K) { fprintf(stderr, "refused: backend %s is not in this build\n", check); return 3; }
    }
    int32_t *tok = NULL; int n_tok = 0, cap = 0;
    FILE *f = fopen(ids, "r");
    if (!f) { fprintf(stderr, "refused: cannot read %s\n", ids); return 3; }
    long v;
    while (fscanf(f, "%ld", &v) == 1) {
        if (n_tok == cap) { cap = cap ? 2 * cap : 1024; tok = (int32_t *)realloc(tok, sizeof *tok * (size_t)cap); }
        if (v < 0 || v > 0x7fffffffL) { fprintf(stderr, "refused: token id %ld in %s is out of range\n", v, ids); return 3; }
        tok[n_tok++] = (int32_t)v;
    }
    /* the loop must have ended at the end of the file, not at a byte that is no number */
    if (!feof(f) || ferror(f)) { fprintf(stderr, "refused: %s holds something other than token ids and white space after id %d\n", ids, n_tok); return 3; }
    fclose(f);
    if (n_tok == 0) { fprintf(stderr, "refused: no token ids in %s\n", ids); return 3; }

    char err[256], name[128], hex[65];
    uint8_t sha[32];
    df_model *m = df_model_load(paths, np, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    if (n_ctx <= 0) n_ctx = n_tok + greedy;
    double t0 = now();
    if (df_card_options(block, block_wide, block_deep, f32_down, par, fuse)) { fprintf(stderr, "refused: --block and --block-deep take a multiple of 32 up to 1024, --block-wide up to 512\n"); return 2; }
    if (!batch) batch = last ? df_card_prompt_batch(n_tok) : DF_CARD_BATCH;
    if (prefill && (last ? df_card_last_slots(batch) : df_card_slots(batch))) {
        fprintf(stderr, "refused: --batch takes 1 to 1024, or up to 2048 with --last\n");
        return 2;
    }
    if (place >= 0 && df_card_place(place)) { fprintf(stderr, "refused: --place takes 0 or 1\n"); return 2; }
    if (tensor >= 0 && df_card_tensor(tensor)) { fprintf(stderr, "refused: --tensor takes 0 or 1\n"); return 2; }
    df_card *c = df_card_new(m, n_ctx, ptx, name, (int)sizeof name, sha);
    df_hex(sha, 32, hex);
    printf("device %s, ptx %s\n", name, hex);
    {
        uint8_t s80[32]; char h80[65];
        if (df_card_tensor_on(c, s80)) { df_hex(s80, 32, h80); printf("tensor-core kernels: ptx %s\n", h80); }
        else printf("tensor-core kernels: off\n");
    }
    printf("weights on the card in %.1f s\n", now() - t0);
    df_ctx *cpu = K ? df_ctx_new(m, K, n_ctx, threads) : NULL;
    if (grid) df_card_trace(c, on_card, NULL);
    if (cpu && grid) df_ctx_tap(cpu, on_cpu, NULL);
    df_card_profile(c, profile);
    df_card_kernel_times(c, kernels);
    if (dry) {
        FILE *pf = fopen(dry, "rb");
        if (!pf) { fprintf(stderr, "refused: cannot read %s\n", dry); return 3; }
        fseek(pf, 0, SEEK_END); long pn = ftell(pf); fseek(pf, 0, SEEK_SET);
        char *pt = (char *)calloc((size_t)pn + 1, 1);
        if (!pt || fread(pt, 1, (size_t)pn, pf) != (size_t)pn) { fprintf(stderr, "refused: cannot read %s\n", dry); return 3; }
        fclose(pf);
        if (df_card_dry(c, pt)) { fprintf(stderr, "refused: dry mode is not available in this build\n"); return 3; }
        printf("DRY RUN: every launch is an empty kernel. Times are launch cost. The digest and tokens below are not results.\n");
    }
    if (graph && df_card_graph(c, 1)) printf("graph: not available here; launches are queued one by one\n");
    float *lg = df_card_logits(c), *lg2 = cpu ? (float *)malloc(sizeof(float) * (size_t)m->n_vocab) : NULL;
    int total = n_tok + greedy, next = 0, checked = 0, stepped = 0;
    n_layer = m->n_layer; n_vocab = m->n_vocab;
    if (grid) cells = (uint8_t *)calloc((size_t)total * (size_t)n_layer, 32);
    lsha = (uint8_t *)calloc((size_t)total, 32);
    top = (int *)calloc((size_t)total, sizeof(int)); top_v = (float *)calloc((size_t)total, sizeof(float));
    if ((cpu && !lg2) || (grid && !cells) || !lsha || !top || !top_v) { fprintf(stderr, "refused: host memory\n"); return 3; }
    if (lout) lo = fopen(lout, "wb");
    if (lout && !lo) { fprintf(stderr, "refused: cannot write %s\n", lout); return 3; }
    printf("backend card, %d layers, n_embd %d, vocab %d, %d prompt tokens\n", m->n_layer, m->n_embd, m->n_vocab, n_tok);

    uint8_t chain[64] = {0}, state[64] = {0}, d[32], prompt[32] = {0};
    double card_s = 0.0, cpu_s = 0.0, pre_s = 0.0;
    if (first < 0 || first > n_tok || !prefill) first = prefill ? 0 : n_tok;
    for (int i = 0; i < total; i++) {
        int32_t t = i < n_tok ? tok[i] : next;
        int want = !last || i >= n_tok - 1;
        if (prefill && i == first && first < n_tok) {       /* the rest of the prompt in one call */
            t0 = now();
            if (df_card_prefill(c, tok + first, n_tok - first, last ? n_tok - 1 - first : 0, on_logits, NULL)) { fprintf(stderr, "refused: prefill of %d tokens\n", n_tok - first); return 3; }
            pre_s = now() - t0;
        }
        if (i < first || i >= n_tok) {
            t0 = now();
            if (df_card_step(c, t, want ? lg : NULL)) { fprintf(stderr, "refused: step %d (token %d)\n", i, (int)t); return 3; }
            card_s += now() - t0; stepped++;
            if (want) on_logits(NULL, i, lg);
        }
        if (grid) for (int il = 0; il < n_layer; il++) { memcpy(state + 32, cells + 32 * ((size_t)i * (size_t)n_layer + (size_t)il), 32); df_sha256(state, 64, state); }
        if (cpu) {
            t0 = now();
            if (df_step(cpu, t, want ? lg2 : NULL)) { fprintf(stderr, "refused: CPU step %d\n", i); return 3; }
            cpu_s += now() - t0;
            if (grid) for (int il = 0; il < n_layer; il++) if (memcmp(cells + 32 * ((size_t)i * (size_t)n_layer + (size_t)il), d_cpu[il], 32)) {
                printf("MISMATCH: position %d, layer %d: the card's state differs from the CPU's\n", i, il);
                return 1;
            }
            if (want) {
                df_sha256(lg2, (size_t)n_vocab * 4, d);
                if (memcmp(d, lsha + 32 * (size_t)i, 32)) { printf("MISMATCH: position %d: logits differ\n", i); return 1; }
            }
            checked++;
        }
        if (want) {
            memcpy(chain + 32, lsha + 32 * (size_t)i, 32);
            df_sha256(chain, 64, chain);
            if (last && i == n_tok - 1) memcpy(prompt, chain, sizeof prompt);
            next = top[i];
            if (i >= n_tok - 1) printf("pos %d token %d -> argmax %d (%.9g)\n", i, (int)t, top[i], (double)top_v[i]);
            if (i >= n_tok - 1) for (int j = 0; j < n_stop; j++) if (next == stop[j]) total = i + 1;
        }
    }
    if (last) {
        df_hex(prompt, 32, hex);
        printf("prompt digest %s\n", hex);
    }
    df_hex(chain, 32, hex);
    printf("logits digest %s\n", hex);
    if (grid) {
        df_hex(state, 32, hex); printf("state digest %s (%d positions x %d layers)\n", hex, total, n_layer);
        df_merkle_root(cells, (size_t)total * (size_t)n_layer, d);
        df_hex(d, 32, hex); printf("grid root %s (%d cells)\n", hex, total * n_layer);
    }
    if (cpu) printf("check: the card's bytes equal the CPU's (%s) at %d positions%s; CPU %.2f tok/s\n", K->name, checked,
                    grid ? ", every layer state and the logits" : ", logits", cpu_s > 0 ? checked / cpu_s : 0.0);
    if (prefill) printf("prefill %d tokens layer by layer, up to %d in a pass: %.2f s, %.2f tok/s\n", n_tok - first, batch, pre_s, pre_s > 0 ? (n_tok - first) / pre_s : 0.0);
    printf("card time %.2f s, %d steps, %.2f tok/s\n", card_s, stepped, card_s > 0 ? stepped / card_s : 0.0);
    df_card_report(c, stdout);
    if (cpu) df_ctx_free(cpu);
    df_card_free(c); df_model_free(m); free(lg2); free(tok); free(cells); free(lsha); free(top); free(top_v);
    if (lo) { int e = ferror(lo); if (fclose(lo) != 0 || e) { fprintf(stderr, "refused: the logits file was not written whole\n"); return 1; } }
    return 0;
}
