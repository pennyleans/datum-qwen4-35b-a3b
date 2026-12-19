/* SHA-256 (FIPS 180-4), for digests of kernel outputs. */
#include "df.h"
#include <string.h>

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void blocks_c(uint32_t h[8], const uint8_t *p, size_t nb) {
    for (; nb--; p += 64) {
        uint32_t w[64], a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = k + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    }
}

/* x86-64 with the SHA extensions: the same compression in the SHA instructions, for long inputs (a
   model file a mod pins). The CPU is asked each time, so a short digest never pays for the question. */
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
static int has_sha_ni(void) {
    int r[4];
    __cpuid(r, 1);
    if (!(r[2] >> 9 & 1) || !(r[2] >> 19 & 1)) return 0;         /* SSSE3, SSE4.1 */
    __cpuidex(r, 7, 0);
    return r[1] >> 29 & 1;                                          /* SHA */
}
#define NI_TARGET
#else
#include <cpuid.h>
static int has_sha_ni(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c >> 9 & 1) || !(c >> 19 & 1)) return 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b >> 29 & 1);
}
#define NI_TARGET __attribute__((target("sha,ssse3,sse4.1")))
#endif
NI_TARGET static void blocks_ni(uint32_t h[8], const uint8_t *p, size_t nb) {
    const __m128i swap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)h), 0xB1);          /* CDAB */
    __m128i s1 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(h + 4)), 0x1B);  /* EFGH */
    __m128i s0 = _mm_alignr_epi8(t, s1, 8);                                            /* ABEF */
    s1 = _mm_blend_epi16(s1, t, 0xF0);                                                 /* CDGH */
    for (; nb--; p += 64) {
        const __m128i abef = s0, cdgh = s1;
        __m128i w[4], m;
        for (int g = 0; g < 16; g++) {
            if (g < 4) w[g] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 16 * g)), swap);
            else w[g & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w[g & 3], w[(g + 1) & 3]),
                                                               _mm_alignr_epi8(w[(g + 3) & 3], w[(g + 2) & 3], 4)), w[(g + 3) & 3]);
            m = _mm_add_epi32(w[g & 3], _mm_loadu_si128((const __m128i *)(K + 4 * g)));
            s1 = _mm_sha256rnds2_epu32(s1, s0, m);
            s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_shuffle_epi32(m, 0x0E));
        }
        s0 = _mm_add_epi32(s0, abef); s1 = _mm_add_epi32(s1, cdgh);
    }
    t = _mm_shuffle_epi32(s0, 0x1B);                                                   /* FEBA */
    s1 = _mm_shuffle_epi32(s1, 0xB1);                                                  /* DCHG */
    _mm_storeu_si128((__m128i *)h, _mm_blend_epi16(t, s1, 0xF0));                       /* DCBA */
    _mm_storeu_si128((__m128i *)(h + 4), _mm_alignr_epi8(s1, t, 8));                    /* HGFE */
}
static void blocks(uint32_t h[8], const uint8_t *p, size_t nb) {
    if (nb >= 16384 && has_sha_ni()) blocks_ni(h, p, nb);       /* 1 MiB on */
    else blocks_c(h, p, nb);
}
#else
#define blocks blocks_c
#endif

void df_sha256_init(df_sha256_ctx *c) {
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c->h, h0, sizeof h0);
    c->n = 0;
}

void df_sha256_update(df_sha256_ctx *c, const void *data, size_t n) {
    const uint8_t *p = data;
    size_t k = (size_t)(c->n % 64);
    c->n += n;
    if (k) {                                    /* fill the partial block first */
        size_t t = 64 - k < n ? 64 - k : n;
        memcpy(c->buf + k, p, t); p += t; n -= t;
        if (k + t < 64) return;
        blocks(c->h, c->buf, 1);
    }
    blocks(c->h, p, n / 64);
    memcpy(c->buf, p + n / 64 * 64, n % 64);
}

void df_sha256_final(df_sha256_ctx *c, uint8_t out[32]) {
    uint8_t tail[128] = {0};
    size_t rem = (size_t)(c->n % 64), tl = rem < 56 ? 64 : 128;
    uint64_t bits = c->n * 8;
    memcpy(tail, c->buf, rem);
    tail[rem] = 0x80;
    for (int i = 0; i < 8; i++) tail[tl - 1 - i] = (uint8_t)(bits >> (8 * i));
    blocks_c(c->h, tail, tl / 64);
    for (int i = 0; i < 8; i++) {
        out[4 * i] = (uint8_t)(c->h[i] >> 24); out[4 * i + 1] = (uint8_t)(c->h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(c->h[i] >> 8); out[4 * i + 3] = (uint8_t)c->h[i];
    }
}

void df_sha256(const void *data, size_t n, uint8_t out[32]) {
    df_sha256_ctx c;
    df_sha256_init(&c);
    df_sha256_update(&c, data, n);
    df_sha256_final(&c, out);
}

/* The Merkle tree hash of RFC 6962, section 2.1, over n leaves of 32 bytes each: a leaf hashes as
 * SHA-256(00 || leaf), a node as SHA-256(01 || left || right), and n > 1 leaves split at the
 * largest power of two below n. A list that grows keeps every full subtree it had. */
void df_merkle_root(const uint8_t *leaves, size_t n, uint8_t out[32]) {
    uint8_t b[65];
    size_t k = 1;
    if (n == 0) { df_sha256("", 0, out); return; }
    if (n == 1) { b[0] = 0; memcpy(b + 1, leaves, 32); df_sha256(b, 33, out); return; }
    while (2 * k < n) k *= 2;
    b[0] = 1;
    df_merkle_root(leaves, k, b + 1);
    df_merkle_root(leaves + 32 * k, n - k, b + 33);
    df_sha256(b, 65, out);
}

void df_hex(const uint8_t *b, int n, char *s) {
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < n; i++) { s[2 * i] = d[b[i] >> 4]; s[2 * i + 1] = d[b[i] & 15]; }
    s[2 * n] = 0;
}
