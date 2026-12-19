/* vis: the vision tower alone, a picture in, its rows out.
 * usage: vis [--threads N] [--check ref|avx2|neon] [--min-tokens N] [--max-tokens N] [--out FILE] MMPROJ.gguf IMAGE
 * IMAGE is a PNG, a JPEG or a binary PPM (P6, maxval 255), decoded by df_img. The picture is resized
 * as stock does (smart_resize, bicubic), then encoded. OUT gets a text line "n_tokens n_embd" then the rows as binary32 (the layout of
 * tools/stock_vis.cpp). Prints the size, the rows and their SHA-256. --check runs a second kernel set
 * and compares bytes. --card FILE (a build with DF_CUDA: ptx/df_vis.ptx; with DF_METAL: src/df_vis.metal) runs the tower on the card too and compares
 * its rows with the CPU's; --card-only skips the CPU. Times are wall seconds. vis --pixels [--min-tokens N] [--max-tokens N] IMAGE stops after the resize (no tower). */
#include "df_vis.h"
#include "df_img.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint8_t *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 1 << 20, len = 0; uint8_t *b = malloc(cap), *t;
    for (size_t r; b && (r = fread(b + len, 1, cap - len, f)) > 0;) {
        len += r;
        if (len == cap) { if (cap >= (size_t)1 << 31 || !(t = realloc(b, cap * 2))) { free(b); b = NULL; break; } b = t; cap *= 2; }
    }
    fclose(f);
    *n = len;
    return b;
}

static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static const df_kernels *kernels(const char *name) {
    if (!strcmp(name, "ref")) return &df_ref;
#ifdef DF_AVX2
    if (!strcmp(name, "avx2")) return &df_avx2;
#endif
#ifdef DF_NEON
    if (!strcmp(name, "neon")) return &df_neon;
#endif
    return NULL;
}

int main(int argc, char **argv) {
    int threads = 1, min_tok = 8, max_tok = 1024, pixels = 0;
    const char *outp = NULL, *check = NULL, *card = NULL, *pos[2]; int np = 0, card_only = 0;
    const df_kernels *K = &df_ref;
#ifdef DF_AVX2
    K = &df_avx2;
#endif
#ifdef DF_NEON
    K = &df_neon;
#endif
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-tokens") && i + 1 < argc) min_tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(argv[i], "--check") && i + 1 < argc) check = argv[++i];
        else if (!strcmp(argv[i], "--pixels")) pixels = 1;
        else if (!strcmp(argv[i], "--card") && i + 1 < argc) card = argv[++i];
        else if (!strcmp(argv[i], "--card-only")) card_only = 1;
        else if (np < 2) pos[np++] = argv[i];
        else np = 3;
    }
#if !defined(DF_CUDA) && !defined(DF_METAL)
    if (card) { fprintf(stderr, "vis: --card needs a build with DF_CUDA or DF_METAL\n"); return 2; }
#endif
    if ((card_only && !card) || (card_only && check)) np = 3;
    if (np != 2 - pixels || threads < 1 || min_tok < 1 || max_tok < min_tok || max_tok > 16384) {
        fprintf(stderr, "usage: vis [--threads N] [--check ref|avx2|neon] [--card PTX|METAL [--card-only]] [--min-tokens N] [--max-tokens N] [--out FILE] MMPROJ.gguf IMAGE\n"
                        "       vis --pixels [--min-tokens N] [--max-tokens N] IMAGE\n");
        return 2;
    }
    const df_kernels *K2 = check ? kernels(check) : NULL;
    if (check && !K2) { fprintf(stderr, "vis: no kernel set %s in this build\n", check); return 2; }
    char err[256];
    const char *ip = pos[1 - pixels];
    size_t fn; int w, h;
    uint8_t *file = slurp(ip, &fn), *rgb;
    if (!file) { fprintf(stderr, "vis: cannot read %s\n", ip); return 1; }
    if (df_img_decode(file, fn, &rgb, &w, &h, err, sizeof err)) { fprintf(stderr, "vis: %s: %s\n", ip, err); return 1; }
    free(file);
    int W, H;
    df_vis_size(w, h, min_tok, max_tok, &W, &H);
    uint8_t *img = malloc((size_t)W * H * 3);
    if (!img) { fprintf(stderr, "vis: out of memory\n"); return 1; }
    df_vis_resize(rgb, w, h, img, W, H);
    uint8_t sh[32]; char hx[65];
    df_sha256(img, (size_t)W * H * 3, sh); df_hex(sh, 32, hx);
    printf("image %dx%d -> %dx%d (%d x %d rows), pixels %s\n", w, h, W, H, W / 32, H / 32, hx);
    if (pixels) { free(rgb); free(img); return 0; }
    df_vis v;
    if (df_vis_open(&v, pos[0], err, sizeof err)) { fprintf(stderr, "vis: %s\n", err); return 1; }
    int n = (W / 32) * (H / 32);
    float *out = malloc((size_t)n * v.n_out * sizeof *out);
    if (!out) { fprintf(stderr, "vis: out of memory\n"); return 1; }
    int rc = 0;
    double t0 = now();
    if (!card_only) {
        if (df_vis_encode(&v, K, threads, img, W, H, out)) { fprintf(stderr, "vis: encode refused\n"); return 1; }
        df_sha256(out, (size_t)n * v.n_out * sizeof *out, sh); df_hex(sh, 32, hx);
        printf("rows %d of %d, %s digest %s (%.2f s)\n", n, v.n_out, K->name, hx, now() - t0);
    }
#if defined(DF_CUDA) || defined(DF_METAL)
    if (card) {
        float *oc = malloc((size_t)n * v.n_out * sizeof *oc);
        t0 = now();
        df_vis_card *c = oc ? df_vis_card_new(&v, card, err, sizeof err) : NULL;
        if (!c) { fprintf(stderr, "vis: card: %s\n", oc ? err : "out of memory"); return 1; }
        const double t1 = now();
        if (df_vis_card_encode(c, img, W, H, oc)) { fprintf(stderr, "vis: card encode refused\n"); return 1; }
        df_sha256(oc, (size_t)n * v.n_out * sizeof *oc, sh); df_hex(sh, 32, hx);
        printf("rows %d of %d, card digest %s (%.2f s; upload %.2f s)\n", n, v.n_out, hx, now() - t1, t1 - t0);
        if (!card_only) {
            const int d = memcmp(out, oc, (size_t)n * v.n_out * sizeof *out) != 0;
            printf("card against %s: %s\n", K->name, d ? "DIFFER" : "same bytes");
            rc |= d;
        } else memcpy(out, oc, (size_t)n * v.n_out * sizeof *out);
        df_vis_card_free(c);
        free(oc);
    }
#endif
    if (K2) {
        float *o2 = malloc((size_t)n * v.n_out * sizeof *o2);
        if (!o2 || df_vis_encode(&v, K2, threads, img, W, H, o2)) { fprintf(stderr, "vis: encode refused\n"); return 1; }
        rc = memcmp(out, o2, (size_t)n * v.n_out * sizeof *out) != 0;
        printf("%s against %s: %s\n", K2->name, K->name, rc ? "DIFFER" : "same bytes");
        free(o2);
    }
    if (outp) {
        FILE *o = fopen(outp, "wb");
        if (!o) { fprintf(stderr, "vis: cannot write %s\n", outp); return 1; }
        fprintf(o, "%d %d\n", n, v.n_out);
        fwrite(out, sizeof *out, (size_t)n * v.n_out, o);
        fclose(o);
    }
    free(rgb); free(img); free(out);
    df_vis_close(&v);
    return rc;
}
