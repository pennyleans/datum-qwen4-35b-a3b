/* Text to token ids and back.
 * usage: tok MODEL.gguf encode [--special|--data] [--add]   text on stdin, ids on stdout
 *        tok MODEL.gguf decode [--special]           ids on stdin, text on stdout
 *        tok MODEL.gguf cases FILE ADD SPECIAL       one line of ids per case (ADD, SPECIAL: 0 or 1)
 *        tok MODEL.gguf pieces SPECIAL               one line per token: its bytes in hex
 * --special  encode: control tokens written in the text become their ids; decode: control tokens print
 * --data     encode: no added token is matched (text like <think> stays bytes), as chat data is encoded
 * --add      put the begin and end tokens the model file asks for
 * A case file holds records: 32-bit little-endian length, then that many bytes.
 * The cases and pieces forms print what the stock harness prints (tools/stock_tok.cpp), so cmp compares them. */
#define _CRT_SECURE_NO_WARNINGS 1   /* MSVC: plain scanf is intended */
#include "df_tok.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static char *slurp(FILE *f, size_t *n) {
    size_t cap = 1 << 16, len = 0, got;
    char *b = (char *)malloc(cap);
    while (b && (got = fread(b + len, 1, cap - len, f)) > 0) {
        len += got;
        if (len == cap) { char *nb = (char *)realloc(b, cap *= 2); if (!nb) { free(b); return NULL; } b = nb; }
    }
    *n = len;
    return b;
}

int main(int argc, char **argv) {
    char err[256];
    if (argc < 3) { fprintf(stderr, "usage: tok MODEL.gguf encode|decode [--special] [--data] [--add] | cases FILE ADD SPECIAL | pieces SPECIAL\n"); return 2; }
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY);
#endif
    df_tok *t = df_tok_open(argv[1], err, sizeof err);
    if (!t) { fprintf(stderr, "%s\n", err); return 3; }
    const char *verb = argv[2];
    int special = 0, add = 0, rc = 0, cap = 1 << 16;
    for (int i = 3; i < argc; i++) { if (!strcmp(argv[i], "--special")) special = DF_TOK_SPECIAL; else if (!strcmp(argv[i], "--data")) special = DF_TOK_DATA; else if (!strcmp(argv[i], "--add")) add = 1; }
    char *b = (char *)malloc((size_t)cap);
    if (!b) return 4;
    if (!strcmp(verb, "encode")) {
        size_t n; char *s = slurp(stdin, &n);
        int32_t *ids = NULL;
        int k = s ? df_tok_encode(t, s, n, add, special, &ids) : -1;
        if (k < 0) rc = 4;
        for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", ids[i]);
        if (k >= 0) printf("\n");
        free(ids); free(s);
    } else if (!strcmp(verb, "decode")) {
        long id;
        while (scanf("%ld", &id) == 1) {
            int k = df_tok_piece(t, (int32_t)id, special, b, cap);
            if (id < 0 || id >= df_tok_n(t) || k < 0) { fprintf(stderr, "bad token id %ld\n", id); rc = 5; break; }
            fwrite(b, 1, (size_t)k, stdout);
        }
    } else if (!strcmp(verb, "pieces") && argc >= 4) {
        special = atoi(argv[3]) != 0;
        for (int i = 0; i < df_tok_n(t) && !rc; i++) {
            int k = df_tok_piece(t, i, special, b, cap);
            if (k < 0) { fprintf(stderr, "piece %d too long\n", i); rc = 4; break; }
            for (int j = 0; j < k; j++) printf("%02x", (unsigned char)b[j]);
            printf("\n");
        }
    } else if (!strcmp(verb, "cases") && argc >= 6) {
        add = atoi(argv[4]) != 0; special = atoi(argv[5]) != 0;
        FILE *f = fopen(argv[3], "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[3]); rc = 3; }
        while (f && !rc) {
            unsigned char h[4];
            if (fread(h, 1, 4, f) != 4) break;
            size_t n = h[0] | (size_t)h[1] << 8 | (size_t)h[2] << 16 | (size_t)h[3] << 24;
            char *s = (char *)malloc(n + 1);
            int32_t *ids = NULL;
            int k = s && (!n || fread(s, 1, n, f) == n) ? df_tok_encode(t, s, n, add, special, &ids) : -1;
            if (k < 0) rc = 4;
            for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", ids[i]);
            if (k >= 0) printf("\n");
            free(ids); free(s);
        }
        if (f) fclose(f);
    } else { fprintf(stderr, "unknown form\n"); rc = 2; }
    free(b);
    df_tok_close(t);
    return rc;
}
