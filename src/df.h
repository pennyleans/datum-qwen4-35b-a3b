/* Datum: kernels under the arithmetic law (LAW.md). C17, little-endian, binary32. */
#ifndef DF_H
#define DF_H
#include <stddef.h>
#include <stdint.h>

#define DF_QK 256            /* elements in one weight block and one activation block */
#define DF_IQ4XS_BYTES 136
#define DF_Q4K_BYTES 144
#define DF_Q5K_BYTES 176
#define DF_Q6K_BYTES 210
#define DF_GT1_BYTES 64      /* edition 3: 256 trits, d, ls[8] */
#define DF_GT2_BYTES 116     /* edition 3: 256 weights 3 t_hi + t_lo, d, ls[8] */
#define DF_GTE1_BYTES 32     /* edition 3: one 128-wide n-gram row, d, ls[4] */
#define DF_GTE2_BYTES 60     /* edition 3: the same, two planes */
#define DF_GTE4_BYTES 72     /* edition 3: the same, a nibble per weight */

/* Activations quantized by L-5: one scale per 256 elements. */
typedef struct {
    int n;                   /* elements, a multiple of 256 */
    int8_t *q;               /* n codes in [-127, 127] */
    float *d;                /* n/256 scales */
    int32_t *sub;            /* n/32 sums of q over each 32 elements */
} df_act;

/* L-5, edition 2: activations as 8-bit codes with one scale per 32 elements, and the exact integer
 * product of a coded tensor against them. */
typedef struct {
    int n;                   /* elements, a multiple of 32 */
    int8_t *q;               /* n codes in [-127, 127] */
    float *d;                /* n/32 scales */
    int32_t *sub;            /* n/32 sums of q over each 32 elements */
} df_act32;

/* Scalar reference products, edition 2. */
int df_int_block(int type, const uint8_t *blk, const int8_t *q, const int32_t *sub, int32_t s32[8], int32_t m32[8], float *d, float *dmin);
void df_int_matvec(int type, const uint8_t *w, int n_in, int n_out, const df_act32 *a, float *y);

/* One set of kernels. Every backend fills the same table and must give the same bytes. */
typedef struct {
    const char *name;
    void (*act_quant)(const float *x, df_act *a);
    void (*iq4xs_exact)(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y);
    void (*q4k_exact)(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y);
    void (*iq4xs_float)(const uint8_t *w, int n_in, int n_out, const float *x, float *y);
    void (*q4k_float)(const uint8_t *w, int n_in, int n_out, const float *x, float *y);
    void (*bf16_matvec)(const uint16_t *w, int n_in, int n_out, const float *x, float *y);
    void (*f32_matvec)(const float *w, int n_in, int n_out, const float *x, float *y);
    float (*sum)(const float *x, int n);
    float (*sumsq)(const float *x, int n);
    void (*rmsnorm)(const float *x, const float *g, int n, float eps, float *y);
    void (*exp)(const float *x, int n, float *y);
    void (*softmax)(const float *x, int n, float *y);
    void (*topk)(const float *x, int n, int k, int32_t *idx);
    /* y = W x for any storage type (GGUF type id), float form of L-5: rows of n_in, each the L-4 dot */
    void (*matvec)(int type, const void *w, int n_in, int n_out, const float *x, float *y);
    /* the L-4 reduction: 32 interleaved stripes folded with fma, then the fixed tree */
    float (*dot)(const float *a, const float *b, int n);
    /* L-5 edition 2: codes and scales per 32 elements; y = W x for a coded type in the exact form */
    void (*act32)(const float *x, df_act32 *a);
    void (*int_matvec)(int type, const uint8_t *w, int n_in, int n_out, const df_act32 *a, float *y);
    /* Y[t * ldy + r] = dot(W + r * ldw, X + t * ldx, n) for r < rows, t < nv: the bytes of dot for every pair (NULL: none) */
    void (*dots)(const float *W, int ldw, int rows, const float *X, int ldx, int nv, int n, float *Y, int ldy);
} df_kernels;

extern const df_kernels df_ref;
#ifdef DF_AVX2
extern const df_kernels df_avx2;
#endif
#ifdef DF_NEON
extern const df_kernels df_neon;
#endif
#ifdef DF_CUDA   /* df_cuda.c: PTX through the driver, or the CPU emulation with DF_EMU */
extern const df_kernels df_cuda;
int df_cuda_open(const char *ptx_path, char *name, int cap, uint8_t ptx_sha[32]);
void df_cuda_exp_bits(uint32_t base, int n, float *y);
#endif
#ifdef DF_METAL  /* df_metal.m: Apple Metal 32-lane simdgroup shaders (src/df_metal.metal) */
extern const df_kernels df_metal;
int df_metal_open(const char *metal_path, char *name, int cap, uint8_t metal_sha[32]);
void df_metal_exp_bits(uint32_t base, int n, float *y);
#endif

/* Shared codecs and arithmetic (df_common.c). */
void df_act32_quant(const float *x, df_act32 *a);
int df_int_covers(int type, int n_in);     /* the rows of this coded type are whole blocks */
void df_topk(const float *x, int n, int k, int32_t *idx);
/* L-7 sampling (edition 3.2, draft). temp 0 (or top_k 1) is the argmax. Else the top_k largest logits in L-7
   order, w = floor(exp((l - l_max) / temp) * 2^24) with df_exp1, the shortest prefix of them whose weight
   reaches top_p millionths of the whole, and one draw u = ((df_counter(seed, pos) >> 32) * kept) >> 32 from
   it: the first id whose running weight passes u. pos is the position of the token drawn, so a draw does not
   depend on how many tokens a pass feeds (MTP drafts keep the tokens of plain steps). */
#define DF_TOP_K_MAX 256
#define DF_TEMP_MAX 16000000    /* millionths: --temp at most 16 */
typedef struct { uint64_t seed; float temp; int top_k; uint32_t top_p; } df_sampler;
#define DF_SAMPLER_INIT {0, 0.0f, 20, 1000000}
uint64_t df_counter(uint64_t seed, uint64_t i);
int32_t df_sample(const df_sampler *s, const float *lg, int n, int64_t pos);
/* --seed N, --temp D[.DDDDDD], --top-k K, --top-p D[.DDDDDD]: 1 taken, 0 not a sampler flag, -1 refused value */
int df_sampler_flag(df_sampler *s, const char *flag, const char *value);
float df_half_to_f32(uint16_t h);
float df_exp1(float x);
#define DF_STRIPES 32
float df_tree32(float *p);      /* p[j] += p[j + h] for h = 16, 8, 4, 2, 1; returns p[0]; overwrites p */
void df_iq4xs_decode(const uint8_t *blk, float *w256);
void df_q4k_decode(const uint8_t *blk, float *w256);
void df_q4k_scales(const uint8_t *scales, int sc[8], int m[8]);
void df_q5k_decode(const uint8_t *blk, float *w256);
void df_q6k_decode(const uint8_t *blk, float *w256);
void df_q8_decode(const uint8_t *blk, float *w32);
void df_row_decode(int type, const uint8_t *row, int n, float *w);
size_t df_row_bytes(int type, int n);

/* Edition 3 (L-2b, L-5b, L-8b). */
int df_pt5_trit(uint8_t b, int slot);              /* trit `slot` (0..4) of a valid PT5 byte: -1, 0 or +1 */
void df_gt_decode(int type, const uint8_t *blk, float *w);   /* one block: 256 weights, or 128 for E128 */
void df_gt_unpack(int type, const uint8_t *blk, int8_t w[256]);  /* GT1_XS, GT2_XS: the integer weights t or 3 t_hi + t_lo */
/* 0 when the block is canonical, else the number of the L-8b rule it breaks (1..6). */
int df_gt_check(int type, const uint8_t *blk);
const char *df_gt_rule(int rule);
/* y = (1/8) H_64 x on each run of 64 (n a multiple of 64): stages s = 1, 2, 4, 8, 16, 32, binary32 add
   and subtract, then the exact * 0.125f. y may be x. */
void df_fwht64_f32(float *y, const float *x, int n);

/* df_math.c, df_trig.c: L-6 functions */
float df_sigmoid1(float x);
float df_silu1(float x);
float df_log1p01(float t);
float df_softplus1(float x);
float df_signed_sqrt1(float s, float floor_);
int df_sincos(float x, float *s, float *c);   /* nonzero = refused */
extern const int8_t df_kv_iq4nl[16];

/* sha256.c */
void df_sha256(const void *data, size_t n, uint8_t out[32]);
/* The same digest over bytes that come in pieces (a file read a span at a time). */
typedef struct { uint32_t h[8]; uint64_t n; uint8_t buf[64]; } df_sha256_ctx;
void df_sha256_init(df_sha256_ctx *c);
void df_sha256_update(df_sha256_ctx *c, const void *data, size_t n);
void df_sha256_final(df_sha256_ctx *c, uint8_t out[32]);
void df_merkle_root(const uint8_t *leaves, size_t n, uint8_t out[32]);
void df_hex(const uint8_t *b, int n, char *s);
#endif
