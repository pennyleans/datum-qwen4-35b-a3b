/* datum: the model loaded once, for a conversation (chat) or for other programs (serve).
 * usage: datum chat|serve|ids|feed [FLAGS] TARGET MODEL [TABLE]
 *        datum replay [FLAGS] TARGET RECEIPT MODEL [TABLE]
 *   (--target T in FLAGS stands for the TARGET argument)
 *   TARGET  the PTX file (CUDA build), the Metal source (Metal build) or the CPU thread count
 *   chat    a conversation in this terminal, each token shown as it comes
 *   serve   a local server with the OpenAI and Ollama APIs (datum_serve)
 *   ids     the prompt ids of one question (stdin), as ask.sh -p prints them; of a chat request when stdin
 *           is JSON ({"messages": ...} as the server takes it), or with --segments its protocol segments
 *   replay  an answer again from its receipt file (serve --receipts), id by id; exit 0 when all match
 *   feed    test: prompts of ids on stdin, one a line, answered on one context in turn, the answer ids of
 *           each on one line (ask's PROMPT_COUNT 0 output); the context keeps what the next prompt shares,
 *           and the stash what it set aside
 * FLAGS: --ctx N (positions), --keep N (checkpoints), --max N (answer ids), --effort xhigh|high|low|off,
 *   --think-max N (default 3000; 0: no limit), --kv 0|16|8|3 (experiment: the attention cache in integer codes), --temp T --top-k K --top-p P --seed S (L-7; temp 0 is greedy), --hide-think, --name NAME, --segments (ids),
 *   --host H --port P --receipts DIR --stash-mb N --store DIR --store-mb N --keep-alive S --api-key KEY --think-inline --cors-all (serve),
 *   --mmproj FILE (the vision tower: pictures in chat requests) --image-max-tokens N (rows a picture may take, 8 .. 4096). */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE     /* _SC_NPROCESSORS_ONLN: macOS hides it under _POSIX_C_SOURCE alone */
#endif
#include "datum.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

const char *datum_finish(int f) {
    return f == DF_FIN_STOP ? "stop" : f == DF_FIN_LENGTH ? "length" : f == DF_FIN_CANCEL ? "cancelled" : f == DF_FIN_DEAD ? "no token fits the schema" : "refused";
}

static long long file_bytes(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    long long n = -1;
#ifdef _WIN32
    if (!_fseeki64(f, 0, SEEK_END)) n = _ftelli64(f);
#else
    if (!fseeko(f, 0, SEEK_END)) n = (long long)ftello(f);
#endif
    fclose(f);
    return n;
}
static const char *base(const char *p) {
    const char *b = p;
    for (const char *q = p; *q; q++) if (*q == '/' || *q == '\\') b = q + 1;
    return b;
}

void datum_receipt(db *b, const datum_cfg *cfg, const char *device, const df_sampler *s, const char *effort, int think_max, const df_gen_out *g) {
    db_s(b, "{\"datum\":\"" DATUM_VERSION "\",\"files\":[");
    for (int i = 0; i < cfg->n_paths; i++) {
        db_s(b, i ? ",{\"name\":" : "{\"name\":");
        db_str(b, base(cfg->paths[i]), strlen(base(cfg->paths[i])));
        db_printf(b, ",\"bytes\":%lld}", file_bytes(cfg->paths[i]));
    }
    db_s(b, "],\"device\":"); db_str(b, device, strlen(device));
    db_s(b, ",\"effort\":"); db_str(b, effort, strlen(effort));
    if (think_max) db_printf(b, ",\"think_max\":%d", think_max);     /* the cap this answer ran under, if any */
    if (g->think_capped) db_s(b, ",\"think_capped\":true");          /* the cap ended the reasoning, not the model */
    db_printf(b, ",\"sampler\":{\"temp\":%.6f,\"top_k\":%d,\"top_p\":%.6f,\"seed\":%llu}", (double)s->temp, s->top_k,
              (double)s->top_p / 1e6, (unsigned long long)s->seed);
    db_printf(b, ",\"prompt_ids\":%d,\"prompt_sha256\":\"%s\",\"reused_ids\":%d,\"answer_ids\":%d,\"answer_sha256\":\"%s\",\"finish\":\"%s\"}",
              g->n_prompt, g->prompt_sha, g->n_prompt - g->fed, g->n, g->answer_sha, datum_finish(g->finish));
}

/* ---- ids and feed ---- */

static char *slurp(FILE *f, size_t *n) {
    size_t cap = 1 << 16, k = 0, got;
    char *b = (char *)malloc(cap + 1);
    while (b && (got = fread(b + k, 1, cap - k, f)) > 0) {
        k += got;
        if (k == cap) { char *nb = (char *)realloc(b, (cap *= 2) + 1); if (!nb) { free(b); return NULL; } b = nb; }
    }
    if (b) b[k] = 0;
    *n = k;
    return b;
}

#ifdef DF_CUDA
static int card_rows(void *c, const uint8_t *rgb, int W, int H, float *out) { return df_vis_card_encode((df_vis_card *)c, rgb, W, H, out); }
#endif
df_pics *datum_pics(const datum_cfg *cfg) {
    df_pics *p = cfg->vis ? df_pics_new(cfg->vis, cfg->vis_k, cfg->vis_threads, 8, cfg->image_max) : NULL;
#ifdef DF_CUDA
    if (p && cfg->vis_card) df_pics_encoder(p, card_rows, cfg->vis_card);
#endif
    return p;
}

static int cmd_ids(df_chat *c, const datum_cfg *cfg, int segments) {
    size_t n; char *q = slurp(stdin, &n), err[256];
    int32_t *ids = NULL;
    size_t w = 0;
    while (q && w < n && (q[w] == ' ' || q[w] == '\n' || q[w] == '\r' || q[w] == '\t')) w++;
    if (q && w < n && q[w] == '{') { int rc = datum_render(c, cfg, q, n, segments); free(q); return rc; }
    int k = q ? df_chat_render_text(c, q, cfg->effort, &ids, err, sizeof err) : -1;
    if (k < 0) { fprintf(stderr, "refused: %s\n", q ? err : "host memory"); free(q); return 3; }
    for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", ids[i]);
    printf("\n");
    free(ids); free(q);
    return 0;
}

typedef struct { int32_t stop1, stop2; } stops2;
static int end_on(void *u, int32_t id) { stops2 *s = (stops2 *)u; return id == s->stop1 || id == s->stop2; }

static int cmd_feed(df_run *r, const datum_cfg *cfg, int32_t stop1, int32_t stop2) {
    size_t n; char *t = slurp(stdin, &n);
    if (!t) return 3;
    int32_t *ids = (int32_t *)malloc((n / 2 + 2) * sizeof(int32_t));
    stops2 st = {stop1, stop2};
    df_gen_opts o = {cfg->s, cfg->max, end_on, &st, NULL, NULL, NULL, 0, 0, NULL, 0, NULL, NULL};
    int q = 0, bad = 0;
    for (char *line = strtok(t, "\n"); line && !bad; line = strtok(NULL, "\n"), q++) {
        int k = 0;
        for (char *w = line; *w;) {
            while (*w == ' ' || *w == '\r' || *w == '\t') w++;
            if (!*w) break;
            ids[k++] = (int32_t)strtol(w, &w, 10);
        }
        if (!k) { q--; continue; }
        int marks[2] = {k / 2, k}, nm = k / 2 > 0 ? 2 : 1;      /* a checkpoint inside the prompt and one at its end */
        df_gen_out g;
        o.s.seed = cfg->s.seed + (uint64_t)q;
        bad = df_gen(r, ids, k, nm == 2 ? marks : marks + 1, nm, &o, &g);
        for (int i = 0; i < g.n && !bad; i++) printf(i ? " %d" : "%d", g.ids[i]);
        printf("\n"); fflush(stdout);
        int n_st, restored; size_t st_b;
        df_run_stash_stats(r, &n_st, &st_b, &restored);
        fprintf(stderr, "prompt %d: %d ids, %d fed, %d answer ids%s\n", q + 1, k, g.fed, g.n,
                restored == 2 ? " (from the store)" : restored ? " (from the stash)" : "");
        df_gen_free(&g);
    }
    free(ids); free(t);
    if (bad) fprintf(stderr, "refused: forward pass failed\n");
    return bad ? 3 : 0;
}

/* The store, named by the model's files and the vision tower's (its rows are in the stored states). */
static int store_open(df_run *run, const datum_cfg *cfg) {
    const char *p[9];
    int n = 0;
    for (; n < cfg->n_paths; n++) p[n] = cfg->paths[n];
    if (cfg->mmproj) p[n++] = cfg->mmproj;
    return df_run_store(run, cfg->store, (size_t)cfg->store_mb << 20, p, n);
}

/* ---- main ---- */

static int number(const char *s, long lo, long hi, long *v) {
    char *e;
    long x = strtol(s, &e, 10);
    if (!*s || *e || x < lo || x > hi) return 1;
    *v = x;
    return 0;
}

int main(int argc, char **argv) {
    static const char usage[] =
        "usage: datum chat|serve|ids|feed [FLAGS] TARGET MODEL [TABLE]\n"
        "       datum replay [FLAGS] TARGET RECEIPT MODEL [TABLE]\n"
        "  TARGET: the PTX file (CUDA), the Metal source (Metal) or the CPU thread count; --target T also gives it\n"
        "  FLAGS: --ctx N --keep N --max N --effort xhigh|high|low|off --think-max N (3000; 0 none) --kv 0|16|8|3 (experiment: the attention cache in integer codes)\n"
        "         --temp T --top-k K --top-p P --seed S\n"
        "         --hide-think (chat) --segments (ids) --name NAME --host H --port P --api-key KEY --receipts DIR\n"
        "         --stash-mb N --store DIR --store-mb N --keep-alive S (300; 0 never) --think-inline --cors-all (serve) --mmproj FILE --image-max-tokens N\n";
    if (argc < 2) { fputs(usage, stderr); return 2; }
    const char *cmd = argv[1];
    datum_cfg cfg;
    memset(&cfg, 0, sizeof cfg);
    df_sampler s0 = DF_SAMPLER_INIT;
#ifndef _WIN32
    cfg.keep_alive = 300;       /* serve: the model leaves memory after 5 idle minutes, as Ollama's does */
#endif
    cfg.worker = -1; cfg.argv = argv;
    cfg.s = s0; cfg.ctx = 16384; cfg.keep = 8; cfg.effort = "high"; cfg.think = 1;
    cfg.think_max = 3000;       /* reasoning ids before </think> is forced (chat, serve); 0: no limit */
    cfg.host = "127.0.0.1"; cfg.port = 11434;
    cfg.image_max = 1024; cfg.image_pad = -1;
#ifdef DF_METAL
    cfg.stash_mb = 512;         /* the model shares this memory */
#else
    cfg.stash_mb = 2048;
#endif
    cfg.store_mb = 4096;        /* the store's bound on disk, when --store names one */
    int i = 2, r, segments = 0;
    long v;
    for (; i < argc && argv[i][0] == '-' && argv[i][1] == '-'; i++) {
        const char *f = argv[i], *x = i + 1 < argc ? argv[i + 1] : NULL;
        if ((r = df_sampler_flag(&cfg.s, f, x))) {
            if (r < 0) { fprintf(stderr, "refused: %s %s (--seed 0 .. 2^64 - 1, --temp 0 .. 16, --top-k 1 .. %d, --top-p above 0 up to 1)\n", f, x ? x : "", DF_TOP_K_MAX); return 2; }
            i++; continue;
        }
        if (!strcmp(f, "--hide-think")) { cfg.think = 0; continue; }
        if (!strcmp(f, "--segments")) { segments = 1; continue; }
        if (!strcmp(f, "--think-inline")) { cfg.think_inline = 1; continue; }
        if (!strcmp(f, "--cors-all")) { cfg.cors_all = 1; continue; }
        if (!x) { fprintf(stderr, "refused: %s needs a value\n", f); return 2; }
        i++;
        if (!strcmp(f, "--ctx")) { if (number(x, 16, 1 << 20, &v)) { fprintf(stderr, "refused: --ctx %s\n", x); return 2; } cfg.ctx = (int)v; }
        else if (!strcmp(f, "--keep")) { if (number(x, 1, 256, &v)) { fprintf(stderr, "refused: --keep %s\n", x); return 2; } cfg.keep = (int)v; }
        else if (!strcmp(f, "--max")) { if (number(x, 0, 1 << 20, &v)) { fprintf(stderr, "refused: --max %s\n", x); return 2; } cfg.max = (int)v; }
        else if (!strcmp(f, "--port")) { if (number(x, 1, 65535, &v)) { fprintf(stderr, "refused: --port %s\n", x); return 2; } cfg.port = (int)v; }
        else if (!strcmp(f, "--think-max")) { if (number(x, 0, 1 << 20, &v)) { fprintf(stderr, "refused: --think-max %s\n", x); return 2; } cfg.think_max = (int)v; }
        else if (!strcmp(f, "--keep-alive")) { if (number(x, 0, 1 << 30, &v)) { fprintf(stderr, "refused: --keep-alive %s\n", x); return 2; } cfg.keep_alive = (int)v; }
        else if (!strcmp(f, "--worker")) { if (number(x, 0, 1 << 20, &v)) { fprintf(stderr, "refused: --worker %s\n", x); return 2; } cfg.worker = (int)v; }   /* serve starts it */
        else if (!strcmp(f, "--kv")) { if (number(x, 0, 16, &v) || df_run_kv((int)v)) { fprintf(stderr, "refused: --kv takes 0, 16, 8 or 3\n"); return 2; } }
        else if (!strcmp(f, "--stash-mb")) { if (number(x, 0, 1 << 22, &v)) { fprintf(stderr, "refused: --stash-mb %s\n", x); return 2; } cfg.stash_mb = (int)v; }
        else if (!strcmp(f, "--store-mb")) { if (number(x, 0, 1 << 24, &v)) { fprintf(stderr, "refused: --store-mb %s\n", x); return 2; } cfg.store_mb = (int)v; }
        else if (!strcmp(f, "--store")) cfg.store = x;
        else if (!strcmp(f, "--effort")) {
            if (strcmp(x, "xhigh") && strcmp(x, "high") && strcmp(x, "low") && strcmp(x, "off")) { fprintf(stderr, "refused: --effort is xhigh, high, low or off\n"); return 2; }
            cfg.effort = x;
        }
        else if (!strcmp(f, "--host")) cfg.host = x;
        else if (!strcmp(f, "--target")) cfg.target = x;
        else if (!strcmp(f, "--name")) cfg.name = x;
        else if (!strcmp(f, "--receipts")) cfg.receipts = x;
        else if (!strcmp(f, "--api-key")) cfg.api_key = x;
        else if (!strcmp(f, "--mmproj")) cfg.mmproj = x;
        else if (!strcmp(f, "--image-max-tokens")) { if (number(x, 8, 4096, &v)) { fprintf(stderr, "refused: --image-max-tokens %s (8 .. 4096)\n", x); return 2; } cfg.image_max = (int)v; }
        else { fprintf(stderr, "refused: unknown flag %s\n%s", f, usage); return 2; }
    }
    if (!cfg.api_key && getenv("DATUM_API_KEY") && *getenv("DATUM_API_KEY")) cfg.api_key = getenv("DATUM_API_KEY");    /* off the command line */
    const char *receipt = NULL;
    if (!cfg.target && i < argc) cfg.target = argv[i++];
    if (!strcmp(cmd, "replay") && i < argc) receipt = argv[i++];
    if (!cfg.target || argc - i < 1 || argc - i > 8 || (!strcmp(cmd, "replay") && !receipt)) { fputs(usage, stderr); return 2; }
    for (; i < argc; i++) cfg.paths[cfg.n_paths++] = argv[i];
    for (int k = 0; k < cfg.n_paths && !cfg.model; k++) {
        size_t L = strlen(cfg.paths[k]);
        if (!(L > 9 && !strcmp(cfg.paths[k] + L - 9, ".mod.gguf"))) cfg.model = cfg.paths[k];
    }
    if (!cfg.model) { fputs(usage, stderr); return 2; }
#ifdef _WIN32
    if (cfg.store || cfg.worker >= 0 || cfg.keep_alive > 0) {
        fprintf(stderr, "refused: native Windows runs a resident server without --store or idle unload. Use WSL for these options.\n");
        return 2;
    }
#endif
    if (!cfg.name) {
        static char nm[256];
        snprintf(nm, sizeof nm, "%s", base(cfg.model));
        size_t L = strlen(nm);
        if (L > 5 && !strcmp(nm + L - 5, ".gguf")) nm[L - 5] = 0;
        else if (L > 4 && !strcmp(nm + L - 4, ".dpf")) nm[L - 4] = 0;
        cfg.name = nm;
    }

    char err[256];
    df_chat *c = df_chat_open(cfg.model, err, sizeof err);
    static df_vis vis;
    if (cfg.mmproj && c) {                     /* the tower: its file mapped, its kernels on the CPU */
        int32_t *t = NULL;
        int k = df_tok_encode(df_chat_tok(c), "<|image_pad|>", 13, 0, 1, &t);
        if (k == 1) cfg.image_pad = t[0];
        free(t);
        if (k != 1) { fprintf(stderr, "refused: the model's tokenizer has no <|image_pad|>\n"); df_chat_close(c); return 3; }
        if (df_vis_open(&vis, cfg.mmproj, err, sizeof err)) { fprintf(stderr, "refused: %s: %s\n", cfg.mmproj, err); df_chat_close(c); return 3; }
        cfg.vis = &vis;
#ifdef DF_AVX2
        cfg.vis_k = &df_avx2;
#elif defined(DF_NEON)
        cfg.vis_k = &df_neon;
#else
        cfg.vis_k = &df_ref;
#endif
        long nc = 1;
#ifndef _WIN32
        nc = sysconf(_SC_NPROCESSORS_ONLN);
#endif
        cfg.vis_threads = nc > 0 ? (int)nc : 1;
    }
    if (!strcmp(cmd, "ids")) {
        if (!c) { fprintf(stderr, "refused: %s\n", err); return 3; }
        int rc = cmd_ids(c, &cfg, segments);
        df_chat_close(c);
        return rc;
    }
    int32_t stop1 = -1, stop2 = -1;
    if (!strcmp(cmd, "feed")) { stop1 = 999999; stop2 = 999998; }   /* the test model has no chat tokens */
    else if (!c) { fprintf(stderr, "refused: %s\n", err); return 3; }
    else if (strcmp(cmd, "chat") && strcmp(cmd, "serve") && strcmp(cmd, "replay")) { fputs(usage, stderr); df_chat_close(c); return 2; }
    char *rtext = NULL; size_t rlen = 0;
    if (receipt) {
        FILE *rf = fopen(receipt, "rb");
        rtext = rf ? slurp(rf, &rlen) : NULL;
        if (rf) fclose(rf);
        if (!rtext) { fprintf(stderr, "refused: cannot read %s\n", receipt); df_chat_close(c); return 3; }
    }
    if (c && !strcmp(cmd, "feed")) { stop1 = df_chat_id(c, DF_IM_END); stop2 = df_chat_id(c, DF_EOT); }
    if (!strcmp(cmd, "feed") && cfg.max == 0) cfg.max = 256;

    if (!strcmp(cmd, "serve") && cfg.keep_alive > 0 && cfg.worker < 0) {      /* the front: it never holds the model */
        int rc = datum_serve(NULL, c, &cfg);
        df_chat_close(c);
        if (cfg.vis) df_vis_close(&vis);
        return rc;
    }
    if (!strcmp(cmd, "serve") && cfg.store) datum_serve_signals();
    df_run *run = df_run_open(cfg.target, cfg.paths, cfg.n_paths, cfg.ctx, cfg.keep, err, sizeof err);
    if (!run) { fprintf(stderr, "refused: %s\n", err); df_chat_close(c); return 3; }
    if (cfg.vis) {
        const df_model *m = df_run_model(run);
        const char *why = !df_run_has_pictures(run) ? "this build feeds no pictures yet (Metal)" :
                          cfg.vis->n_out != m->n_embd ? "the tower's rows are not the model's width" :
                          cfg.image_pad != (int32_t)m->ple_img ? "the model's image id is not the tokenizer's <|image_pad|>" : NULL;
        if (why) { fprintf(stderr, "refused: --mmproj: %s\n", why); df_run_close(run); df_chat_close(c); return 3; }
#ifdef DF_CUDA
        {   /* the tower on the card when ptx/df_vis.ptx sits beside the target's PTX; else on the CPU */
            char vp[4096];
            const char *sl = strrchr(cfg.target, '/');
            snprintf(vp, sizeof vp, "%.*sdf_vis.ptx", sl ? (int)(sl - cfg.target + 1) : 0, cfg.target);
            FILE *vf = fopen(vp, "rb");
            if (vf) {
                fclose(vf);
                if (!(cfg.vis_card = df_vis_card_new(&vis, vp, err, sizeof err))) fprintf(stderr, "vision tower on the CPU: %s\n", err);
            }
        }
#endif
    }
    if (!strcmp(cmd, "feed")) df_run_stash(run, (size_t)cfg.stash_mb << 20);
    if ((!strcmp(cmd, "feed") || !strcmp(cmd, "serve")) && cfg.store &&
        store_open(run, &cfg)) {
        fprintf(stderr, "refused: --store %s cannot be used\n", cfg.store); df_run_close(run); df_chat_close(c); return 3;
    }
    int rc;
    if (!strcmp(cmd, "feed")) rc = cmd_feed(run, &cfg, stop1, stop2);
    else if (!strcmp(cmd, "chat")) rc = datum_chat(run, c, &cfg);
    else if (!strcmp(cmd, "replay")) rc = datum_replay(run, c, &cfg, rtext, rlen);
    else rc = datum_serve(run, c, &cfg);
    df_run_close(run);
    df_chat_close(c);
#ifdef DF_CUDA
    df_vis_card_free((df_vis_card *)cfg.vis_card);
#endif
    if (cfg.vis) df_vis_close(&vis);
    free(rtext);
    return rc;
}
