/* L-6 sin and cos: the correctly rounded binary32 value (round to nearest, ties to even) of the
 * binary32 argument. Integer arithmetic only, so every machine gives the same bits and the result
 * can be checked against any multiple-precision library.
 * Domain: finite, |x| < 2^32. Outside it the call refuses (returns nonzero). */
#include "df.h"
#include <string.h>

#define NL 10                       /* 32-bit limbs, little-endian */
#define FR 9                        /* fraction limbs: value = sum l[i] * 2^(32 i - 288) */
typedef struct { uint32_t l[NL]; } big;

/* floor(2/pi * 2^384), 12 limbs */
static const uint32_t C2PI[12] = {
    0x09d1921cu, 0x06492eeau, 0x424dd2e0u, 0xb7246e3au, 0xdebbc561u, 0xfe5163abu,
    0x3c439041u, 0xdb629599u, 0xf534ddc0u, 0xfc2757d1u, 0x4e441529u, 0xa2f9836eu};
/* floor(pi/2 * 2^288) */
static const big HPI = {{0xa29410f3u, 0x76273644u, 0x04177d4cu, 0x14cf98e8u, 0x52049c11u,
                         0x01b839a2u, 0x898cc517u, 0x42d18469u, 0x921fb544u, 0x00000001u}};

/* r = floor(a * b / 2^288); a * b < 2^32 */
static void mul(const big *a, const big *b, big *r) {
    uint32_t t[2 * NL] = {0};
    for (int i = 0; i < NL; i++) {
        uint64_t c = 0;
        for (int j = 0; j < NL; j++) {
            uint64_t v = (uint64_t)a->l[i] * b->l[j] + t[i + j] + c;
            t[i + j] = (uint32_t)v; c = v >> 32;
        }
        t[i + NL] = (uint32_t)c;
    }
    for (int i = 0; i < NL; i++) r->l[i] = t[i + FR];
}
static void divs(big *a, uint32_t d) {
    uint64_t rem = 0;
    for (int i = NL - 1; i >= 0; i--) {
        uint64_t v = (rem << 32) | a->l[i];
        a->l[i] = (uint32_t)(v / d); rem = v % d;
    }
}
static void add(big *a, const big *b) {
    uint64_t c = 0;
    for (int i = 0; i < NL; i++) { uint64_t v = (uint64_t)a->l[i] + b->l[i] + c; a->l[i] = (uint32_t)v; c = v >> 32; }
}
static int sub(big *a, const big *b) {      /* a -= b; returns 1 when b > a */
    uint64_t bw = 0;
    for (int i = 0; i < NL; i++) {
        uint64_t v = (uint64_t)a->l[i] - b->l[i] - bw; a->l[i] = (uint32_t)v; bw = (v >> 32) & 1;
    }
    return (int)bw;
}
static int zero(const big *a) {
    uint32_t o = 0;
    for (int i = 0; i < NL; i++) o |= a->l[i];
    return o == 0;
}
static int bit(const big *a, int p) { return p < 0 ? 0 : (int)((a->l[p >> 5] >> (p & 31)) & 1); }

/* Round a positive value to binary32 bits, nearest, ties to even. */
static uint32_t rnd(const big *a) {
    int p = NL * 32 - 1;
    while (p >= 0 && !bit(a, p)) p--;
    if (p < 0) return 0;
    uint32_t m = 0;
    for (int k = 0; k < 24; k++) m = (m << 1) | (uint32_t)bit(a, p - k);
    int half = bit(a, p - 24), sticky = 0;
    for (int k = p - 25; k >= 0 && !sticky; k--) sticky = bit(a, k);
    if (half && (sticky || (m & 1))) m++;
    int e = p - 32 * FR;
    if (m >> 24) { m >>= 1; e++; }
    return ((uint32_t)(e + 127) << 23) | (m & 0x7FFFFFu);
}

/* Bits of the rounded value when value - eps and value + eps round alike, else refuse. */
static int settle(const big *v, uint32_t *out) {
    big eps, lo = *v, hi = *v;
    memset(&eps, 0, sizeof eps); eps.l[0] = 1u << 18;          /* 2^-270 */
    if (sub(&lo, &eps)) return 1;
    add(&hi, &eps);
    uint32_t a = rnd(&lo), b = rnd(&hi);
    if (a != b) return 1;
    *out = a; return 0;
}

int df_sincos(float x, float *s, float *c) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t sign = u & 0x80000000u, ex = (u >> 23) & 0xFF, man = u & 0x7FFFFFu;
    if (ex >= 127 + 32) return 1;                              /* non-finite or too large */
    if (ex < 127 - 40) { *s = x; *c = 1.0f; return 0; }        /* |x| < 2^-40: sin x = x, cos x = 1 */
    uint32_t m = man | 0x800000u;
    int e = (int)ex - 150;                                     /* x = m * 2^e, -63 <= e <= 8 */

    /* P = m * (2/pi) with 384 fraction bits, 13 limbs */
    uint32_t P[14] = {0};
    uint64_t cy = 0;
    for (int i = 0; i < 12; i++) { uint64_t v = (uint64_t)C2PI[i] * m + cy; P[i] = (uint32_t)v; cy = v >> 32; }
    P[12] = (uint32_t)cy;
    /* t = x * 2/pi with 288 fraction bits = P >> (96 - e) */
    int sh = 96 - e, ws = sh >> 5, bs = sh & 31;
    uint32_t Q[NL + 1];
    for (int i = 0; i <= NL; i++) {
        uint32_t lo = i + ws < 14 ? P[i + ws] : 0, hi = i + ws + 1 < 14 ? P[i + ws + 1] : 0;
        Q[i] = bs ? (lo >> bs) | (hi << (32 - bs)) : lo;
    }
    int quad = (int)(Q[FR] & 3);
    big f; memcpy(f.l, Q, FR * 4); f.l[FR] = 0;
    int swap = (int)(f.l[FR - 1] >> 31);                       /* f >= 1/2: use 1 - f */
    if (swap) {
        big one; memset(&one, 0, sizeof one); one.l[FR] = 1;
        sub(&one, &f); f = one;
    }
    big y, y2, term, sn, cs;
    mul(&f, &HPI, &y);                                         /* 0 <= y <= pi/4 */
    mul(&y, &y, &y2);
    sn = y; term = y;
    for (uint32_t i = 1; !zero(&term); i++) {
        mul(&term, &y2, &term); divs(&term, (2 * i) * (2 * i + 1));
        if (i & 1) sub(&sn, &term); else add(&sn, &term);
    }
    memset(&cs, 0, sizeof cs); cs.l[FR] = 1; term = cs;
    for (uint32_t i = 1; !zero(&term); i++) {
        mul(&term, &y2, &term); divs(&term, (2 * i - 1) * (2 * i));
        if (i & 1) sub(&cs, &term); else add(&cs, &term);
    }
    uint32_t bs_, bc_;
    if (settle(&sn, &bs_) || settle(&cs, &bc_)) return 1;
    if (swap) { uint32_t t = bs_; bs_ = bc_; bc_ = t; }
    /* quadrant: sin, cos of y + quad * pi/2 */
    uint32_t rs, rc;
    switch (quad) {
        case 0: rs = bs_; rc = bc_; break;
        case 1: rs = bc_; rc = bs_ ^ 0x80000000u; break;
        case 2: rs = bs_ ^ 0x80000000u; rc = bc_ ^ 0x80000000u; break;
        default: rs = bc_ ^ 0x80000000u; rc = bs_; break;
    }
    rs ^= sign;
    memcpy(s, &rs, 4); memcpy(c, &rc, 4);
    return 0;
}
