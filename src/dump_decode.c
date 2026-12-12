/* Write the binary32 decode of a quantized fixture, for the witness check in tools/check_decode.py.
   usage: dump_decode iq4_xs|q4_k IN OUT */
#include "df.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int iq = !strcmp(argv[1], "iq4_xs"), bytes = iq ? DF_IQ4XS_BYTES : DF_Q4K_BYTES;
    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    uint8_t blk[DF_Q4K_BYTES];
    float w[DF_QK];
    if (!in || !out) return 2;
    while (fread(blk, 1, (size_t)bytes, in) == (size_t)bytes) {
        if (iq) df_iq4xs_decode(blk, w); else df_q4k_decode(blk, w);
        fwrite(w, sizeof w, 1, out);
    }
    return fclose(out) != 0;
}
