/* Internal bit conversions, rounding and IQ4_XS scales. */
#ifndef DF_BITS_H
#define DF_BITS_H
#include <stdint.h>
#include <string.h>

static inline float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

/* Round to the nearest integer, ties to even, for |v| <= 2^22. Two adds. */
static inline float rne(float v) {
    float t = v + 12582912.0f;
    return t - 12582912.0f;
}

static inline int iq4xs_ls(const uint8_t *blk, int ib) {
    uint16_t sh = rd16(blk + 2);
    const uint8_t *sl = blk + 4;
    return (((sl[ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}

#endif
