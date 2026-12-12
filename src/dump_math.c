/* Feeds the pinned functions and decoders to the witness checks in tools/.
 * usage: dump_math sincos|log1p|softplus|sigmoid|silu     hex binary32 on stdin, hex results on stdout
 *        dump_math decode TYPE N IN OUT                   rows of N elements of GGUF type id TYPE as binary32 */
#include "df.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1], "decode")) {
        int type = atoi(argv[2]), n = atoi(argv[3]);
        size_t rb = df_row_bytes(type, n);
        if (!rb) return 2;
        uint8_t *row = (uint8_t *)malloc(rb); float *w = (float *)malloc(sizeof(float) * (size_t)n);
        FILE *in = fopen(argv[4], "rb"), *out = fopen(argv[5], "wb");
        if (!row || !w || !in || !out) return 2;
        while (fread(row, 1, rb, in) == rb) { df_row_decode(type, row, n, w); fwrite(w, 4, (size_t)n, out); }
        return fclose(out) != 0;
    }
    if (argc != 2) return 2;
    unsigned u;
    while (scanf("%x", &u) == 1) {
        float x, y = 0.0f, z = 0.0f; int r = 0; unsigned a, b;
        memcpy(&x, &u, 4);
        if (!strcmp(argv[1], "sincos")) r = df_sincos(x, &y, &z);
        else if (!strcmp(argv[1], "log1p")) y = df_log1p01(x);
        else if (!strcmp(argv[1], "softplus")) y = df_softplus1(x);
        else if (!strcmp(argv[1], "sigmoid")) y = df_sigmoid1(x);
        else if (!strcmp(argv[1], "silu")) y = df_silu1(x);
        else return 2;
        memcpy(&a, &y, 4); memcpy(&b, &z, 4);
        printf("%08x %d %08x %08x\n", u, r, a, b);
    }
    return 0;
}
