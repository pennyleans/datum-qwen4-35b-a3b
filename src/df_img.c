/* df_img: see df_img.h. stb_image v2.34 (public domain or MIT, THIRD-PARTY.md) is the one decoder. */
#include "df_img.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_MAX_DIMENSIONS DF_IMG_MAX_SIDE
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static long ppm_num(const uint8_t *b, size_t n, size_t *i) {
    long v = -1;
    while (*i < n) {
        uint8_t c = b[*i];
        if (c == '#' && v < 0) { while (*i < n && b[*i] != '\n') (*i)++; continue; }
        if (c >= '0' && c <= '9') { if (v > 1L << 20) return -1; v = (v < 0 ? 0 : v * 10) + (c - '0'); (*i)++; continue; }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { (*i)++; if (v >= 0) return v; continue; }
        return -1;
    }
    return -1;
}

int df_img_decode(const uint8_t *buf, size_t n, uint8_t **rgb, int *w, int *h, char *err, size_t errn) {
    *rgb = NULL;
    if (n >= 2 && buf[0] == 'P' && buf[1] == '6') {
        size_t i = 2;
        long W = ppm_num(buf, n, &i), H = ppm_num(buf, n, &i), M = ppm_num(buf, n, &i);
        if (W < 1 || H < 1 || W > DF_IMG_MAX_SIDE || H > DF_IMG_MAX_SIDE || M != 255) {
            snprintf(err, errn, "PPM: not P6 with maxval 255 and sides 1..%d", DF_IMG_MAX_SIDE); return -1;
        }
        size_t sz = (size_t)W * (size_t)H * 3;
        if (n - i < sz) { snprintf(err, errn, "PPM: %zu bytes of pixels, %zu needed", n - i, sz); return -1; }
        if (!(*rgb = malloc(sz))) { snprintf(err, errn, "out of memory"); return -1; }
        memcpy(*rgb, buf + i, sz);
        *w = (int)W; *h = (int)H;
        return 0;
    }
    int is_png = n >= 8 && !memcmp(buf, "\x89PNG\r\n\x1a\n", 8);
    int is_jpg = n >= 3 && buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF;
    if (!is_png && !is_jpg) { snprintf(err, errn, "not a PNG, JPEG or binary PPM"); return -1; }
    if (n > 0x7fffffff) { snprintf(err, errn, "file over 2 GiB"); return -1; }
    int c;
    uint8_t *p = stbi_load_from_memory(buf, (int)n, w, h, &c, 3);
    if (!p) { snprintf(err, errn, "%s: %s", is_png ? "PNG" : "JPEG", stbi_failure_reason()); return -1; }
    size_t sz = (size_t)*w * (size_t)*h * 3;
    if (!(*rgb = malloc(sz))) { stbi_image_free(p); snprintf(err, errn, "out of memory"); return -1; }
    memcpy(*rgb, p, sz);
    stbi_image_free(p);
    return 0;
}
