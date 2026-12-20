/* M3 harness: the forward pass on an NVIDIA card under the law, with the CPU pass as referee.
 * usage: m3 --ptx ptx/df_fwd.ptx --ids FILE [--ctx N] [--logits OUT] [--last] [--greedy N] [--stop ID] [--grid [--cells-out F] [--cells-ref F]]
 *           [--check ref|avx2] [--threads N] [--profile] [--kernels] [--dry PROBE.ptx] [--no-graph]
 *           [--block N] [--block-wide N] [--block-deep N] [--f32-down] [--par|--no-par] [--fuse N] [--prefill] [--batch N]
 *           [--tensor 0|1] [--place 0|1] [--host-release 0|1] [--step-first K] [--mtp D [--oracle FILE]] [--seqs]
 *           [--pos-digests FILE] MODEL.gguf [MORE.gguf ...]
 * --seqs     with --prefill: each line of the ids file is a text of its own, fed from position 0 on a
 *            fresh context (df_card_reset) with the weights loaded once; the logits rows go out text by
 *            text, and each text gets its own "logits digest" line, the one a run on that line alone
 *            prints. Not with --greedy, --mtp, --grid, --check, --last or --step-first
 * --stop     end the generation after a step that picks this token id (repeatable, up to 8)
 * --pos-digests FILE  one line per position with logits: "pos SHA-256 argmax" (the logits as
 *            float32 little-endian). Two runs' files differ first at the first position whose logits
 *            differ: rerun up to that position with --grid --check avx2 to name the layer.
 *            Not with --pick-card or --seqs
 * --mtp D    generate with D drafts of the MTP block per trunk pass (df_card_generate; D = 0: one
 *            token a pass); the block follows the prompt too. Same tokens, digest and grid as
 *            without it. With --check the CPU generates the same positions plainly (df_generate)
 * --oracle FILE  with --mtp: drafts from FILE (the greedy tokens after the prompt), every fifth one
 *            wrong on purpose, to test the commit and rollback of a trunk pass
 * --pick-card the generated tokens are picked on the card (df_card_step_id, df_card_generate_ids):
 *            4 bytes a token come back, not the logits, so the generated positions have no logits
 *            digest. Every run prints "ids digest" (SHA-256 of the picks from the last prompt
 *            position on, int32 little-endian), which a run without this flag must equal; with --mtp no
 *            draft digest (drafts have no logits here). CUDA only; not with --check, --logits or --seqs
 * --prefill  feed the prompt layer by layer (df_card_prefill), up to --batch positions in a pass
 *            (64 by default, up to 1536 for --last with packed edition 2).
 *            The same bytes for any batch.
 *            Up to 1024 positions, or 2048 with --last and a shared logits buffer.
 *            --step-first K feeds the first K prompt tokens token by token before it.
 * --tensor   1 (unless given): a prefill pass runs its coded products on the integer tensor cores
 *            when the card has them (sm_80 on; ptx/df_fwd80.ptx beside the --ptx file); 0: never.
 *            The same bytes either way.
 * --mma-min N a pass of fewer than N positions (an MTP trunk pass, a short prefill) runs each
 *            position's step bodies instead (9 unless given: on the 3090 Ti an MTP 3 trunk pass took
 *            14.5 ms this way against 47.7 on the tensor cores; 1: every pass on them; same bytes)
 * --short N  a pass of at most N positions off the tensor cores reads each row of a product with no
 *            pick once for all of them (8 unless given; 0: never). The same bytes.
 * --short-kinds N which products such a pass reads that way, bits (12 unless given; 127 all): rows of
 *            1 other types, 2 Q8_0, 4 Q4_K, 8 Q6_K (the head), 16 IQ4_XS; output products with the
 *            residual add, 32 of other types, 64 of Q8_0. On the 3090 Ti MTP 3 on p1 ran 190.4 tok/s
 *            with 12 against 182.8 with no short passes; with all of them 145.2 against 151.8.
 *            The same bytes.
 * --attn N   a step's attention kernels, bits (3 unless given): 1 the softmax a block a head,
 *            2 the value sums a block per (two heads, 32 elements), 4 the logits in a pass's form;
 *            a bit not set keeps the earlier warp-per-item form. The same bytes.
 * --grid     one SHA-256 per (position, layer) of the residual streams (a cell), chained into
 *            "state digest"; "grid root" is the RFC 6962 Merkle tree hash over the cell digests,
 *            position by position and layer by layer within a position
 * --cells-out FILE  with --grid: writes every (position, layer) cell digest, position by position, then
 *            every position's logits digest (zeros where none), 32 bytes each
 * --cells-ref FILE  with --grid: compare with such a file from another build (same ids and flags) and
 *            name the first position that differs and, within it, the first layer (or the logits).
 *            Two card builds compare at every layer of every position in one run, without a CPU referee
 * --check    run the CPU pass beside the card and compare bytes: the logits of every position, and
 *            with --grid every (position, layer) state. Stops at the first difference and names it.
 * --profile  wait after every group of launches and print where the time goes
 * --kernels  wait after every launch and print a time per kind of launch
 * --dry      run an empty kernel (p_nop of ptx/probe.ptx) in place of every launch: the cost of
 *            the launches alone; with DF_NOP=k_rms,k_act32 (a comma list) in the environment only in
 *            place of the kernels it names, and only in the steps recorded as graphs (a prefill runs
 *            whole): what they cost in a step
 * --no-graph queue every launch; by default the launches of a step are recorded once as a graph
 *            and replayed (same kernels, same bytes), except traced and profiled steps
 * --block    threads per block of the large product launches (a multiple of 32 up to 1024; 64 unless given)
 * --block-wide the same for the other launches (up to 512; 256 unless given)
 * --block-deep the same for the few-row launches (hyper-connection down products)
 * --place N  1: the experts' gate and up tensors (IQ4_XS) lie on the card place by place, the order
 *            a pass's tile kernels read them in (1 unless given); 0: block by block; same bytes out
 * --host-release N  1: each weight's host pages of the model files go back to the system right after
 *            its upload (1 unless given, with no --check); 0: all at once once the card holds them;
 *            2: as 1, and the card checks the edition 3 expert banks as it uploads them (datum's load)
 * --regs N   a measurement: the driver's compiler gives a thread of the tensor-core kernels at most
 *            N registers and spills the rest (more warps fit a multiprocessor); same bytes out
 * --fuse N   in a step a kernel that writes a vector writes its L-5 codes too, in place of a launch
 *            for them: 1 the mixer's norm, 2 its down product, 4 its up product, 8 the edition 3 turns
 *            (H_64 of the experts' input and of the picked experts' vectors), or a sum (15 unless given,
 *            13 with Metal: on the 3090 Ti with --par, 15 measured 164 tok/s against 159 for 13; the M4
 *            decodes faster with 13; 0 none); same bytes out.
 *            A pass off the tensor cores (an MTP trunk pass) takes them the same way, each position's in its slot (2 up to 8 positions)
 * --par      in a recorded step the launches of one stage (one per weight format) do not
 *            wait for each other (the default with CUDA; --no-par, the default with Metal: they do)
 * --f32-down hold the hyper-connection down weights on the card as the binary32 values the
 *            decoder gives (more card memory, no decode in that product); same bytes out
 * Prints the same "logits digest" line as m2, so a card and a CPU compare by one line.
 * build: cc -std=c17 -O2 -ffp-contract=off -DDF_CUDA -Isrc src/m3.c src/df_card.c src/df_model.c src/df_gguf.c
 *           src/df_math.c src/df_trig.c src/df_common.c src/df_ref.c src/sha256.c -ldl -lm
 *        host emulation of the card: add -DDF_EMU and link df_fwd_emu.cpp and df_emu.cpp built with a C++ compiler */
#define _CRT_SECURE_NO_WARNINGS 1
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L     /* clock_gettime: a -std=c17 build hides it otherwise */
#endif
#include "df_card.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Seconds on a clock that only moves forward (one step timed on the wall clock read -546 ms) */
static double now(void) {
    struct timespec t;
#if defined(_WIN32)
    timespec_get(&t, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);     /* the wall clock jumps when a WSL guest resyncs it with its host */
#endif
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static int cmp_d(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* The spread of the per-step times: a run whose steps are all slower differs from one with a few stalls. */
static void step_spread(double *ms, int n) {
    if (n < 2) return;
    double head = 0.0, rest = 0.0;
    const int h = n < 32 ? n / 2 : 16;
    for (int i = 0; i < n; i++) { if (i < h) head += ms[i]; else rest += ms[i]; }
    qsort(ms, (size_t)n, sizeof *ms, cmp_d);
    printf("step ms: min %.3f, median %.3f, p90 %.3f, max %.3f; mean of the first %d %.3f, of the rest %.3f\n",
           ms[0], ms[n / 2], ms[(9 * n) / 10], ms[n - 1], h, head / h, rest / (n - h));
}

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
/* --mtp: the picks of the card's generation and the CPU's (logits compared by digest), the oracle's drafts */
static uint8_t chain[64];
static int n_tok, *stops, n_stops, bad_pos = -1, picked;
static int32_t *oracle; static int n_oracle;
static double cb_s;     /* --mtp: time inside pick and draft (digests, argmax and printing on the host), which the generation's time holds */
#ifndef DF_METAL
/* --pick-card with --mtp: the card's pick at each fed position */
static int pick_id(void *user, int pos, int32_t id) {
    (void)user;
    double t = now();
    top[pos] = id; picked = pos + 1;
    printf("pos %d token %d -> argmax %d (card)\n", pos, (int)top[pos - 1], (int)id);
    cb_s += now() - t;
    for (int j = 0; j < n_stops; j++) if (id == stops[j]) return 1;
    return 0;
}
#endif
static void on_logits(void *user, int pos, const float *lg);
static int pick_body(int pos, const float *lg);
static int pick(void *user, int pos, const float *lg) {
    (void)user;
    double t = now();
    int r = pick_body(pos, lg);
    cb_s += now() - t;
    return r;
}
static int pick_body(int pos, const float *lg) {
    on_logits(NULL, pos, lg);
    picked = pos + 1;
    memcpy(chain + 32, lsha + 32 * (size_t)pos, 32);
    df_sha256(chain, 64, chain);
    printf("pos %d token %d -> argmax %d (%.9g)\n", pos, (int)top[pos - 1], top[pos], (double)top_v[pos]);
    for (int j = 0; j < n_stops; j++) if (top[pos] == stops[j]) return 1;
    return 0;
}
static int cpu_pick(void *user, int pos, const float *lg) {
    uint8_t d[32];
    (void)user;
    df_sha256(lg, (size_t)n_vocab * 4, d);
    if (bad_pos < 0 && memcmp(d, lsha + 32 * (size_t)pos, 32)) bad_pos = pos;
    return 0;
}
static uint8_t dchain[64];      /* every draft's logits, chained: "draft digest" */
static int32_t draft(void *user, int pos, int32_t pick, const float *lg) {
    (void)user;
    int i = pos - n_tok;
    double t = now();
    if (lg) {       /* --pick-card: the card's picks, no logits */
        df_sha256(lg, (size_t)n_vocab * 4, dchain + 32);
        df_sha256(dchain, 64, dchain);
    }
    cb_s += now() - t;
    if (!oracle || i < 0 || i >= n_oracle) return pick;
    return pos % 5 == 0 ? (oracle[i] + 1) % n_vocab : oracle[i];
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
    const char *ptx = NULL, *ids = NULL, *lout = NULL, *check = NULL, *dry = NULL, *pdout = NULL, *paths[8], *c_out = NULL, *c_ref = NULL;
    int threads = 1, kvf = 0, n_ctx = 0, last = 0, greedy = 0, np = 0, grid = 0, profile = 0, kernels = 0;
#ifdef DF_EMU
    int graph = 0;      /* host emulation records launches only with --graph */
#else
    int graph = DF_CARD_GRAPH;
#endif
    int block = DF_CARD_BLOCK, block_wide = DF_CARD_WIDE, block_deep = DF_CARD_DEEP;
    int f32_down = DF_CARD_F32_DOWN, par = DF_CARD_PAR, fuse = DF_CARD_FUSE;
    int place = -1, hrel = 1, prefill = 0, batch = 0, tensor = -1, first = 0, stop[8], n_stop = 0, mtp = -1, seqs = 0, pickc = 0;
    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--ptx") || !strcmp(argv[i], "--metal")) && i + 1 < argc) ptx = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids = argv[++i];
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) lout = argv[++i];
        else if (!strcmp(argv[i], "--pos-digests") && i + 1 < argc) pdout = argv[++i];
        else if (!strcmp(argv[i], "--greedy") && i + 1 < argc) greedy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stop") && i + 1 < argc && n_stop < 8) stop[n_stop++] = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check") && i + 1 < argc) check = argv[++i];
        else if (!strcmp(argv[i], "--last")) last = 1;
        else if (!strcmp(argv[i], "--grid")) grid = 1;
        else if (!strcmp(argv[i], "--cells-out") && i + 1 < argc) c_out = argv[++i];
        else if (!strcmp(argv[i], "--cells-ref") && i + 1 < argc) c_ref = argv[++i];
        else if (!strcmp(argv[i], "--profile")) profile = 1;
        else if (!strcmp(argv[i], "--kernels")) kernels = 1;
        else if (!strcmp(argv[i], "--dry") && i + 1 < argc) dry = argv[++i];
        else if (!strcmp(argv[i], "--graph")) graph = 1;
        else if (!strcmp(argv[i], "--no-graph")) graph = 0;
        else if (!strcmp(argv[i], "--block") && i + 1 < argc) block = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--block-deep") && i + 1 < argc) block_deep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--f32-down")) f32_down = 1;
        else if (!strcmp(argv[i], "--par")) par = 1;
        else if (!strcmp(argv[i], "--no-par")) par = 0;
        else if (!strcmp(argv[i], "--fuse") && i + 1 < argc) fuse = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--block-wide") && i + 1 < argc) block_wide = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill")) prefill = 1;
        else if (!strcmp(argv[i], "--seqs")) seqs = 1;
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) tensor = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--place") && i + 1 < argc) place = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host-release") && i + 1 < argc) hrel = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) { kvf = atoi(argv[++i]); if (df_card_kv(kvf)) { fprintf(stderr, "refused: --kv takes 0, 16, 8 or 3\n"); return 2; } }
        else if (!strcmp(argv[i], "--regs") && i + 1 < argc) { if (df_card_regs(atoi(argv[++i]))) { fprintf(stderr, "refused: --regs takes 0 to 255\n"); return 2; } }
        else if (!strcmp(argv[i], "--step-first") && i + 1 < argc) first = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) mtp = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pick-card")) pickc = 1;
        else if (!strcmp(argv[i], "--mma-min") && i + 1 < argc) {
#ifndef DF_METAL
            if (df_card_mma_min(atoi(argv[++i]))) { fprintf(stderr, "refused: --mma-min takes 1 to 4096\n"); return 2; }
#else
            ++i;
#endif
        }
        else if (!strcmp(argv[i], "--short") && i + 1 < argc) {
#ifndef DF_METAL
            if (df_card_short(atoi(argv[++i]))) { fprintf(stderr, "refused: --short takes 0 to 8\n"); return 2; }
#else
            ++i;
#endif
        }
        else if (!strcmp(argv[i], "--short-kinds") && i + 1 < argc) {
#ifndef DF_METAL
            if (df_card_short_kinds(atoi(argv[++i]))) { fprintf(stderr, "refused: --short-kinds takes 0 to 127\n"); return 2; }
#else
            ++i;
#endif
        }
        else if (!strcmp(argv[i], "--attn") && i + 1 < argc) {
#ifndef DF_METAL
            if (df_card_attn(atoi(argv[++i]))) { fprintf(stderr, "refused: --attn takes 0 to 7\n"); return 2; }
#else
            ++i;
#endif
        }
        else if (!strcmp(argv[i], "--oracle") && i + 1 < argc) {
            FILE *of = fopen(argv[++i], "r");
            long ov;
            if (!of) { fprintf(stderr, "refused: cannot read %s\n", argv[i]); return 3; }
            while (fscanf(of, "%ld", &ov) == 1) { oracle = (int32_t *)realloc(oracle, sizeof *oracle * (size_t)(n_oracle + 1)); oracle[n_oracle++] = (int32_t)ov; }
            fclose(of);
        }
        else if (np < 8) paths[np++] = argv[i];
        else { fprintf(stderr, "refused: more than 8 files\n"); return 2; }
    }
    if (!ptx || !ids || np == 0) {
        fprintf(stderr, "usage: m3 --ptx ptx/df_fwd.ptx --ids FILE [--ctx N] [--logits OUT] [--last] [--greedy N] [--stop ID] [--grid [--cells-out FILE] [--cells-ref FILE]] [--check ref|avx2] [--threads N] [--profile] [--kernels] [--dry PROBE.ptx] [--no-graph] [--block N] [--block-wide N] [--block-deep N] [--f32-down] [--par|--no-par] [--fuse N] [--prefill] [--batch N] [--tensor 0|1] [--step-first K] [--mtp D [--oracle FILE]] [--pos-digests FILE] MODEL.gguf [MORE.gguf]\n");
        return 2;
    }
    if (pickc && (check || lout || seqs || pdout)) { fprintf(stderr, "refused: --pick-card takes none of --check, --logits, --seqs, --pos-digests\n"); return 2; }
    if (seqs && pdout) { fprintf(stderr, "refused: --seqs takes no --pos-digests\n"); return 2; }
#ifdef DF_METAL
    if (pickc) { fprintf(stderr, "refused: --pick-card is not on Metal yet\n"); return 2; }
#endif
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
    int32_t *tok = NULL; int cap = 0;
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
    int *len = NULL, n_seq = 0, max_len = 0;      /* --seqs: the number of ids on each line that holds any */
    if (seqs) {
        if (!prefill || greedy || mtp >= 0 || grid || check || last || first) {
            fprintf(stderr, "refused: --seqs takes --prefill, and none of --greedy, --mtp, --grid, --check, --last, --step-first\n");
            return 2;
        }
        int ch, in = 0, k = 0, total_ids = 0;
        if (!(f = fopen(ids, "r"))) { fprintf(stderr, "refused: cannot read %s\n", ids); return 3; }
        len = (int *)calloc((size_t)n_tok, sizeof *len);
        if (!len) { fprintf(stderr, "refused: host memory\n"); return 3; }
        while ((ch = getc(f)) != EOF || k) {
            if (ch == EOF || ch == '\n') { if (k) { len[n_seq++] = k; total_ids += k; if (k > max_len) max_len = k; } k = 0; in = 0; if (ch == EOF) break; }
            else if (ch >= '0' && ch <= '9') { if (!in) k++; in = 1; }
            else in = 0;
        }
        fclose(f);
        if (total_ids != n_tok) { fprintf(stderr, "refused: %s: the lines hold %d ids, the file %d\n", ids, total_ids, n_tok); return 3; }
    }

    char err[256], name[128], hex[65];
    uint8_t sha[32];
#ifdef DF_CUDA
    df_model_direct(K ? 0 : hrel);     /* as df_card_host_release below */
#endif
    df_model *m = df_model_load(paths, np, err, sizeof err);
    if (!m) { fprintf(stderr, "refused: %s\n", err); return 3; }
    if (n_ctx <= 0) n_ctx = seqs ? max_len : n_tok + greedy;
    double t0 = now();
    if (df_card_options(block, block_wide, block_deep, f32_down, par, fuse)) { fprintf(stderr, "refused: --block and --block-deep take a multiple of 32 up to 1024, --block-wide up to 512\n"); return 2; }
    if (!batch) batch = last ? df_card_prompt_batch(n_tok) : DF_CARD_BATCH;
    if (prefill && (last ? df_card_last_slots(batch) : df_card_slots(batch))) {
        fprintf(stderr, "refused: --batch takes 1 to 1024, or up to 2048 with --last\n");
        return 2;
    }
    if (mtp >= 0 && (mtp > DF_MTP_MAX || last || (prefill && batch < mtp + 1))) {
        fprintf(stderr, "refused: --mtp takes 0 to %d, no --last, and with --prefill a --batch of at least D + 1\n", DF_MTP_MAX);
        return 2;
    }
    if (mtp > 0 && !prefill) df_card_slots(mtp + 1);
    if (place >= 0 && df_card_place(place)) { fprintf(stderr, "refused: --place takes 0 or 1\n"); return 2; }
    if (tensor >= 0 && df_card_tensor(tensor)) { fprintf(stderr, "refused: --tensor takes 0 or 1\n"); return 2; }
    if (hrel < 0 || hrel > 2) { fprintf(stderr, "refused: --host-release takes 0, 1 or 2\n"); return 2; }
#ifdef DF_CUDA
    df_card_host_release(hrel != 0 && !K);     /* on only when no CPU pass reads the weights */
#endif
    df_card *c = df_card_new(m, n_ctx, ptx, name, (int)sizeof name, sha);
    if (mtp >= 0 && df_card_mtp(c, 1)) { fprintf(stderr, "refused: --mtp needs a model with an MTP block\n"); return 3; }
    df_hex(sha, 32, hex);
    printf("device %s, ptx %s\n", name, hex);
    {
        uint8_t s80[32]; char h80[65];
        if (df_card_tensor_on(c, s80)) { df_hex(s80, 32, h80); printf("tensor-core kernels: ptx %s\n", h80); }
        else printf("tensor-core kernels: off\n");
    }
    printf("weights on the card in %.1f s\n", now() - t0);
    df_ctx *cpu = K ? df_ctx_new(m, K, n_ctx, threads) : NULL;
    if (cpu) df_ctx_kv(cpu, kvf);
    if (kvf) printf("kv cache format %d (experiment, not the law)\n", kvf);
#ifdef DF_CUDA
    if (!cpu) {
        const double up = (double)df_card_host_released() / 1073741824.0;     /* bytes advised: the sweep covers the files again */
        printf("host pages of the model files released: %.2f GiB as the weights went up, then a sweep of %.2f GiB\n", up, (double)df_model_release_host(m) / 1073741824.0);
    }
#endif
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

    uint8_t state[64] = {0}, d[32], prompt[32] = {0};
    double card_s = 0.0, cpu_s = 0.0, pre_s = 0.0, *step_ms = (double *)calloc((size_t)total, sizeof(double));
    int n_ms = 0;
    if (!step_ms) { fprintf(stderr, "refused: host memory\n"); return 3; }
    if (first < 0 || first > n_tok || !prefill) first = prefill ? 0 : n_tok;
    if (seqs) for (int q = 0, off = 0; q < n_seq; off += len[q++]) {     /* each text alone on a fresh context */
        df_card_reset(c);
        memset(chain, 0, sizeof chain);
        t0 = now();
        if (df_card_prefill(c, tok + off, len[q], 0, on_logits, NULL)) { fprintf(stderr, "refused: prefill of text %d (%d tokens)\n", q + 1, len[q]); return 3; }
        pre_s += now() - t0;
        for (int i = 0; i < len[q]; i++) { memcpy(chain + 32, lsha + 32 * (size_t)i, 32); df_sha256(chain, 64, chain); }
        df_hex(chain, 32, hex);
        printf("logits digest %s\n", hex);
    }
    else for (int i = 0; i < (mtp >= 0 && total > n_tok ? n_tok : total); i++) {    /* --mtp: the prompt here, the rest by df_card_generate */
        int32_t t = i < n_tok ? tok[i] : next;
        int want = !last || i >= n_tok - 1;
        if (prefill && i == first && first < n_tok) {       /* the rest of the prompt in one call */
            t0 = now();
            if (df_card_prefill(c, tok + first, n_tok - first, last ? n_tok - 1 - first : 0, on_logits, NULL)) { fprintf(stderr, "refused: prefill of %d tokens\n", n_tok - first); return 3; }
            pre_s = now() - t0;
        }
        if (pickc && i >= n_tok) {     /* the card picks */
#ifndef DF_METAL
            int32_t id = 0;
            t0 = now();
            if (df_card_step_id(c, t, &id)) { fprintf(stderr, "refused: step %d (token %d)\n", i, (int)t); return 3; }
            step_ms[n_ms] = 1e3 * (now() - t0); card_s += step_ms[n_ms++] / 1e3; stepped++;
            next = top[i] = id;
            printf("pos %d token %d -> argmax %d (card)\n", i, (int)t, (int)id);
            for (int j = 0; j < n_stop; j++) if (next == stop[j]) total = i + 1;
#endif
            continue;
        }
        if (i < first || i >= n_tok) {
            t0 = now();
            if (df_card_step(c, t, want ? lg : NULL)) { fprintf(stderr, "refused: step %d (token %d)\n", i, (int)t); return 3; }
            step_ms[n_ms] = 1e3 * (now() - t0); card_s += step_ms[n_ms++] / 1e3; stepped++;
            if (want) on_logits(NULL, i, lg);
        }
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
    if (mtp >= 0 && total > n_tok) {
        df_mtp_stats ms = {0, 0, 0};
        int32_t nx;
        stops = stop; n_stops = n_stop;
        df_card_draft(c, draft, NULL);
        if (oracle) printf("ORACLE DRAFTS: a test of commit and rollback\n");
        t0 = now();
#ifndef DF_METAL
        if (pickc ? df_card_generate_ids(c, next, total - n_tok, mtp, pick_id, NULL, &nx, &ms) :
#else
        if (
#endif
                    df_card_generate(c, next, total - n_tok, mtp, pick, NULL, &nx, &ms)) { fprintf(stderr, "refused: generation with --mtp %d\n", mtp); return 3; }
        const double gen_s = now() - t0;
        card_s += gen_s;
        printf("mtp %d: %ld trunk passes, %ld drafts, %ld accepted\n", mtp, ms.passes, ms.drafted, ms.accepted);
        printf("mtp %d: %d tokens in %.3f s, of it %.3f s in this harness's digests, argmax and printing on the host: %.2f tok/s without them\n",
               mtp, picked - n_tok, gen_s, cb_s, gen_s > cb_s ? (picked - n_tok) / (gen_s - cb_s) : 0.0);
        if (ms.drafted && !pickc) { df_hex(dchain, 32, hex); printf("draft digest %s\n", hex); }
        total = picked;
        stepped += total - n_tok;
        if (cpu) {
            t0 = now();
            if (df_generate(cpu, next, total - n_tok, 0, cpu_pick, NULL, &nx, NULL)) { fprintf(stderr, "refused: CPU generation\n"); return 3; }
            cpu_s += now() - t0;
            if (bad_pos >= 0) { printf("MISMATCH: position %d: logits differ\n", bad_pos); return 1; }
            checked += total - n_tok;
        }
    }
    if (grid) for (int i = 0; i < total; i++) for (int il = 0; il < n_layer; il++) {
        memcpy(state + 32, cells + 32 * ((size_t)i * (size_t)n_layer + (size_t)il), 32);
        df_sha256(state, 64, state);
    }
    if (last) {
        df_hex(prompt, 32, hex);
        printf("prompt digest %s\n", hex);
    }
    df_hex(chain, 32, hex);
    if (seqs) printf("%d texts\n", n_seq);
    else if (!pickc || total <= n_tok) printf("logits digest %s\n", hex);
    if (pdout) {        /* the positions the logits digest chains, one line each */
        FILE *pf = fopen(pdout, "w");
        if (!pf) { fprintf(stderr, "refused: cannot write %s\n", pdout); return 3; }
        for (int i = last ? n_tok - 1 : 0; i < total; i++) {
            char h[65];
            df_hex(lsha + 32 * (size_t)i, 32, h);
            fprintf(pf, "%d %s %d\n", i, h, top[i]);
        }
        if (fclose(pf)) { fprintf(stderr, "refused: cannot write %s\n", pdout); return 3; }
    }
    if (!seqs && total > n_tok) {       /* the picks from the last prompt position on */
        uint8_t *ib = (uint8_t *)malloc(4 * (size_t)(total - n_tok + 1));
        if (!ib) { fprintf(stderr, "refused: host memory\n"); return 3; }
        for (int i = n_tok - 1; i < total; i++) for (int k = 0; k < 4; k++) ib[4 * (size_t)(i - n_tok + 1) + (size_t)k] = (uint8_t)((uint32_t)top[i] >> (8 * k));
        df_sha256(ib, 4 * (size_t)(total - n_tok + 1), d);
        free(ib);
        df_hex(d, 32, hex); printf("ids digest %s (%d picks)\n", hex, total - n_tok + 1);
    }
    if (grid && (c_out || c_ref)) {
        const size_t nc = (size_t)total * (size_t)n_layer;
        if (c_out) {
            FILE *f = fopen(c_out, "wb");
            if (!f || fwrite(cells, 32, nc, f) != nc || fwrite(lsha, 32, (size_t)total, f) != (size_t)total || fclose(f)) {
                fprintf(stderr, "refused: cannot write %s\n", c_out); return 3;
            }
        }
        if (c_ref) {
            FILE *f = fopen(c_ref, "rb");
            uint8_t *rc = (uint8_t *)malloc(32 * (nc + (size_t)total + 1));
            if (!f || !rc) { fprintf(stderr, "refused: cannot read %s\n", c_ref); return 3; }
            const size_t got = fread(rc, 32, nc + (size_t)total + 1, f);
            fclose(f);
            if (got != nc + (size_t)total) { printf("cells: %s holds %zu digests, this run %zu (other ids or model)\n", c_ref, got, nc + (size_t)total); return 1; }
            int bad = 0;
            for (int i = 0; i < total && !bad; i++) {
                for (int il = 0; il < n_layer; il++) if (memcmp(rc + 32 * ((size_t)i * (size_t)n_layer + (size_t)il), cells + 32 * ((size_t)i * (size_t)n_layer + (size_t)il), 32)) {
                    printf("CELLS DIFFER: position %d, layer %d first (of %d positions x %d layers)\n", i, il, total, n_layer); bad = 1; break;
                }
                if (!bad && memcmp(rc + 32 * (nc + (size_t)i), lsha + 32 * (size_t)i, 32)) { printf("CELLS DIFFER: position %d, logits only (every layer equal)\n", i); bad = 1; }
            }
            free(rc);
            if (bad) return 1;
            printf("cells: equal to %s at %d positions x %d layers and the logits\n", c_ref, total, n_layer);
        }
    }
    if (grid) {
        df_hex(state, 32, hex); printf("state digest %s (%d positions x %d layers)\n", hex, total, n_layer);
        df_merkle_root(cells, (size_t)total * (size_t)n_layer, d);
        df_hex(d, 32, hex); printf("grid root %s (%d cells)\n", hex, total * n_layer);
    }
    if (cpu) printf("check: the card's bytes equal the CPU's (%s) at %d positions%s; CPU %.2f tok/s\n", K->name, checked,
                    grid ? ", every layer state and the logits" : ", logits", cpu_s > 0 ? checked / cpu_s : 0.0);
    if (prefill) printf("prefill %d tokens layer by layer, up to %d in a pass: %.2f s, %.2f tok/s\n", n_tok - first, batch, pre_s, pre_s > 0 ? (n_tok - first) / pre_s : 0.0);
    printf("card time %.2f s, %d steps, %.2f tok/s\n", card_s, stepped, card_s > 0 ? stepped / card_s : 0.0);
    step_spread(step_ms, n_ms);
    free(step_ms);
    df_card_report(c, stdout);
    if (cpu) df_ctx_free(cpu);
    df_card_free(c); df_model_free(m); free(lg2); free(tok); free(cells); free(lsha); free(top); free(top_v); free(len);
    if (lo) { int e = ferror(lo); if (fclose(lo) != 0 || e) { fprintf(stderr, "refused: the logits file was not written whole\n"); return 1; } }
    return 0;
}
