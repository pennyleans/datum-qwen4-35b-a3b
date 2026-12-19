/* dots: the kernel set's dots (many L-4 pairs at once, the vision tower's products) against dot of the
 * reference set on every pair, byte for byte: lengths across the tails, the short path and the chunks,
 * block edges in rows and vectors, strides wider than the rows. usage: dots   (check.sh step 1c) */
#include "df.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
#if defined(DF_AVX2)
    const df_kernels *K = &df_avx2;
#elif defined(DF_NEON)
    const df_kernels *K = &df_neon;
#else
    const df_kernels *K = &df_ref;
#endif
    unsigned s = 1; int bad = 0, cases = 0;
    int ns[] = {1, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 72, 100, 128, 129, 160, 200, 512, 520, 768, 1024, 1040, 1152, 4304};
    for (unsigned c = 0; c < sizeof ns / sizeof *ns; c++)
        for (int rows = 1; rows <= 19; rows += 6)
            for (int nv = 1; nv <= 8; nv += 3) {
                int n = ns[c], ldw = n + 5, ldx = n + 3, ldy = rows + 2;
                float *W = malloc(sizeof(float) * (size_t)rows * ldw), *X = malloc(sizeof(float) * (size_t)nv * ldx);
                float *Y = calloc((size_t)nv * ldy, sizeof(float));
                for (int i = 0; i < rows * ldw; i++) { s = s * 1664525u + 1013904223u; W[i] = ((int)(s >> 8) % 20001 - 10000) / 3333.7f; }
                for (int i = 0; i < nv * ldx; i++) { s = s * 1664525u + 1013904223u; X[i] = ((int)(s >> 8) % 20001 - 10000) / 777.3f; }
                K->dots(W, ldw, rows, X, ldx, nv, n, Y, ldy);
                for (int t = 0; t < nv; t++) for (int r = 0; r < rows; r++) {
                    float a = Y[t * ldy + r], b = df_ref.dot(W + r * ldw, X + t * ldx, n);
                    if (memcmp(&a, &b, 4)) { if (bad < 5) printf("DIFFER n %d rows %d nv %d (%d,%d): %a vs %a\n", n, rows, nv, t, r, a, b); bad++; }
                    cases++;
                }
                free(W); free(X); free(Y);
            }
    printf("%s dots: %d pairs, %d differ\n", K->name, cases, bad);
    return bad != 0;
}
