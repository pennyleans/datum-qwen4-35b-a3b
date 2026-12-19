/* df_pics.h: the pictures of one chat request. */
#include "df_pics.h"
#include "df_img.h"
#include "df_gen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t *rgb; int W, H; } pic;     /* resized, W x H x 3 */

struct df_pics {
    const df_vis *v; const df_kernels *K; int threads, min_tok, max_tok;
    pic *p; df_run_pic *at; int n, cap;
    float *rows; int made; double secs;
    int (*enc)(void *, const uint8_t *, int, int, float *); void *enc_user;     /* the tower elsewhere (the card), else df_vis_encode */
};

df_pics *df_pics_new(const df_vis *v, const df_kernels *K, int threads, int min_tok, int max_tok) {
    df_pics *p = (df_pics *)calloc(1, sizeof *p);
    if (!p) return NULL;
    p->v = v; p->K = K; p->threads = threads; p->min_tok = min_tok; p->max_tok = max_tok;
    return p;
}
void df_pics_encoder(df_pics *p, int (*enc)(void *, const uint8_t *, int, int, float *), void *user) { p->enc = enc; p->enc_user = user; }
void df_pics_free(df_pics *p) {
    if (!p) return;
    for (int i = 0; i < p->n; i++) free(p->p[i].rgb);
    free(p->p); free(p->at); free(p->rows); free(p);
}
int df_pics_count(const df_pics *p) { return p->n; }
const df_run_pic *df_pics_list(const df_pics *p) { return p->at; }
void df_pics_stats(const df_pics *p, int *rows, double *seconds) { *rows = p->made; *seconds = p->secs; }

/* RFC 4648 base64, padding optional, white space skipped. *out malloc'd. Nonzero on a bad character. */
static int unbase64(const char *s, size_t n, uint8_t **out, size_t *len) {
    uint8_t *o = (uint8_t *)malloc(n / 4 * 3 + 3);
    if (!o) return 1;
    uint32_t acc = 0; int bits = 0; size_t k = 0, i = 0;
    for (; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 :
                c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1;
        if (c == '=') break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (d < 0) { free(o); *out = NULL; return 1; }
        acc = acc << 6 | (uint32_t)d; bits += 6;
        if (bits >= 8) { bits -= 8; o[k++] = (uint8_t)(acc >> bits); }
    }
    for (; i < n; i++) if (s[i] != '=' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') { free(o); *out = NULL; return 1; }
    *out = o; *len = k;
    return 0;
}

int df_pics_part(void *user, const dj *part, char *err, int cap) {
    df_pics *p = (df_pics *)user;
    const char *s = NULL; size_t n = 0;
    const dj *x = part;
    if (x && x->t == DJ_OBJ) {                  /* {"type": "image_url", "image_url": {"url": ...} or "..."}, {"type": "image", "image": ...} */
        const dj *u = dj_get(x, "image_url");
        if (!u) u = dj_get(x, "image");
        if (u && u->t == DJ_OBJ) u = dj_get(u, "url");
        x = u;
    }
    if (!x || x->t != DJ_STR) { snprintf(err, (size_t)cap, "image: expected a data: URI or base64 text"); return -1; }
    s = x->s; n = x->n;
    if (n >= 5 && !strncmp(s, "data:", 5)) {
        const char *c = memchr(s, ',', n);
        if (!c) { snprintf(err, (size_t)cap, "image: a data: URI without a comma"); return -1; }
        size_t h = (size_t)(c - s);
        if (h < 7 || memcmp(c - 7, ";base64", 7)) { snprintf(err, (size_t)cap, "image: data: URIs must be base64"); return -1; }
        s = c + 1; n -= h + 1;
    } else if ((n >= 7 && !strncmp(s, "http://", 7)) || (n >= 8 && !strncmp(s, "https://", 8)) || (n >= 7 && !strncmp(s, "file://", 7))) {
        snprintf(err, (size_t)cap, "image: Datum fetches nothing; send the picture as a data: URI or base64");
        return -1;
    }
    uint8_t *file = NULL; size_t fn = 0;
    if (unbase64(s, n, &file, &fn) || !fn) { free(file); snprintf(err, (size_t)cap, "image: not valid base64 (or empty)"); return -1; }
    uint8_t *rgb; int w, h;
    char why[160];
    if (df_img_decode(file, fn, &rgb, &w, &h, why, sizeof why)) { free(file); snprintf(err, (size_t)cap, "image: %s", why); return -1; }
    int W, H;
    df_vis_size(w, h, p->min_tok, p->max_tok, &W, &H);
    uint8_t *img = (uint8_t *)malloc((size_t)W * (size_t)H * 3);
    if (p->n == p->cap) {
        int c2 = p->cap ? 2 * p->cap : 4;
        pic *a = (pic *)realloc(p->p, (size_t)c2 * sizeof *a);
        df_run_pic *b = a ? (df_run_pic *)realloc(p->at, (size_t)c2 * sizeof *b) : NULL;
        if (a) p->p = a;
        if (b) { p->at = b; p->cap = c2; }
    }
    if (!img || p->n == p->cap) { free(file); free(rgb); free(img); snprintf(err, (size_t)cap, "host memory"); return -1; }
    df_vis_resize(rgb, w, h, img, W, H);
    free(rgb);
    /* the key: the file's digest, then its size in pixels */
    uint8_t kb[40];
    df_sha256(file, fn, kb);
    free(file);
    for (int i = 0; i < 4; i++) { kb[32 + i] = (uint8_t)((uint32_t)W >> (8 * i)); kb[36 + i] = (uint8_t)((uint32_t)H >> (8 * i)); }
    df_run_pic *a = &p->at[p->n];
    memset(a, 0, sizeof *a);
    df_sha256(kb, sizeof kb, a->key);
    a->nx = W / 32; a->ny = H / 32; a->at = -1;
    p->p[p->n++] = (pic){img, W, H};
    return a->nx * a->ny;
}

int df_pics_place(df_pics *p, const int32_t *ids, int n, int32_t pad) {
    int k = 0;
    for (int i = 0; i < n;) {
        if (ids[i] != pad) { i++; continue; }
        int j = i;
        while (j < n && ids[j] == pad) j++;
        if (k == p->n || j - i != p->at[k].nx * p->at[k].ny) return 1;
        p->at[k++].at = i;
        i = j;
    }
    return k != p->n;
}

const float *df_pics_rows(void *user, int i) {
    df_pics *p = (df_pics *)user;
    if (i < 0 || i >= p->n) return NULL;
    size_t n = (size_t)p->at[i].nx * (size_t)p->at[i].ny * (size_t)p->v->n_out;
    free(p->rows);
    p->rows = (float *)malloc(n * sizeof(float));
    double t = df_now();
    if (!p->rows || (p->enc ? p->enc(p->enc_user, p->p[i].rgb, p->p[i].W, p->p[i].H, p->rows)
                            : df_vis_encode(p->v, p->K, p->threads, p->p[i].rgb, p->p[i].W, p->p[i].H, p->rows))) return NULL;
    p->secs += df_now() - t;
    p->made += p->at[i].nx * p->at[i].ny;
    return p->rows;
}
