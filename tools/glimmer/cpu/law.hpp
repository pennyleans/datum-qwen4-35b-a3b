// Independent CPU implementation of the grouped A8 CUDA arithmetic.
#pragma once
#include "archive.hpp"
#include <deque>
extern "C" float df_tree32(float *);
extern "C" float df_exp1(float);
extern "C" float df_half_to_f32(u16);

static inline float half_value(u16 h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    return df_half_to_f32(h);
#endif
}

static inline u16 half_bits(float x) {
#ifdef __F16C__
    return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT);
#else
    // Same finite round-to-even conversion as gtcal.c.
    u32 b; memcpy(&b,&x,4);
    u16 sign=(b>>16)&0x8000;
    b&=0x7fffffff;
    if (b>=0x47800000u) return sign | (b>0x7f800000u ? 0x7e00 : 0x7c00);
    if (b<0x38800000u) return sign | u16(rintf(fabsf(x)*0x1p24f));
    return sign | u16((b+0xc8000fffu+((b>>13)&1))>>13);
#endif
}

static inline u16 bf_bits(float x) {
    u32 u; memcpy(&u,&x,4);
    return (u + 0x7fffu + ((u>>16)&1))>>16;
}
static inline float widen(u16 h) {
    u32 u=u32(h)<<16;
    float x; memcpy(&x,&u,4); return x;
}

constexpr int tile=8;
struct Activation {
    // For each group, 128 even columns followed by 128 odd columns.
    int8_t code[F];
    int sum[F/256];
    float scale;

    void encode(const float *x, int k) {
        float top=0.f;
        for (int i=0;i<k;i++) {
            if (!isfinite(x[i])) throw runtime_error("nonfinite A8 input");
            top=max(top,fabsf(x[i]));
        }
        scale=half_value(half_bits(max(top/127.f,0x1p-24f)));
        need(isfinite(scale),"nonfinite A8 scale");
        for (int g=0;g<k/256;g++) {
            int s=0;
            for (int i=0;i<256;i++) {
                int q=clamp(int(rintf(x[256*g+i]/scale)),-127,127);
                code[256*g+(i&1)*128+i/2]=int8_t(q);
                s+=q;
            }
            sum[g]=s;
        }
    }
};

static inline int scalar_dot(const u8 *p, const int8_t *x) {
    int s=0;
    for (int i=0;i<128;i++) s+=(p[i]&15)*x[i]+(p[i]>>4)*x[i+128];
    return s;
}

static inline int dot256(const u8 *p, const int8_t *x) {
#ifdef __AVX2__
    // Eight signed 16-bit subtotals per lane. 8*2*15*127 = 30480, so
    // neither vpmaddubsw nor the subsequent 16-bit additions saturate.
    auto sum=_mm256_setzero_si256();
    const auto mask=_mm256_set1_epi8(15);
    for (int i=0;i<128;i+=32) {
        auto w=_mm256_loadu_si256((const __m256i *)(p+i));
        auto lo=_mm256_and_si256(w,mask);
        auto hi=_mm256_and_si256(_mm256_srli_epi16(w,4),mask);
        auto even=_mm256_loadu_si256((const __m256i *)(x+i));
        auto odd=_mm256_loadu_si256((const __m256i *)(x+128+i));
        sum=_mm256_add_epi16(sum,_mm256_maddubs_epi16(lo,even));
        sum=_mm256_add_epi16(sum,_mm256_maddubs_epi16(hi,odd));
    }
    auto a=_mm256_madd_epi16(sum,_mm256_set1_epi16(1));
    auto b=_mm_add_epi32(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1));
    b=_mm_add_epi32(b,_mm_srli_si128(b,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(b,_mm_srli_si128(b,4)));
#else
    return scalar_dot(p,x);
#endif
}

static void project(Matrix w, const Activation *a, float *y, int b) {
    const int ng=w.k/256;
    #pragma omp parallel for schedule(static)
    for (int r=0;r<w.n;r++) {
        float lane[tile][4]={};
        for (int g=0;g<ng;g++) {
            const int index=r*ng+g;
            const float s=half_value(w.scale[index]),off=half_value(w.offset[index]);
            for (int t=0;t<b;t++) {
                const int d=dot256(w.codes+index*128, a[t].code+g*256);
                lane[t][g&3]+=(float(d)+float(a[t].sum[g])*off)*s;
            }
        }
        for (int t=0;t<b;t++) {
            const auto &p=lane[t];
            y[t*w.n+r]=((p[0]+p[2])+(p[1]+p[3]))*a[t].scale;
        }
    }
}

static void lookup(Matrix embed, int id, float *x) {
    for (int j=0;j<E;j++) {
        int i=id*E+j;
        float code=(embed.codes[i/2]>>((j&1)*4))&15;
        x[j]=widen(bf_bits((code+half_value(embed.offset[i/256]))*half_value(embed.scale[i/256])));
    }
}

// Each warp folds 32 lanes. A second warp folds the warp totals padded with +0.
static float block_sum(float *p, int count) {
    float warps[32]={};
    for (int i=0;i<count;i+=32) warps[i/32]=df_tree32(p+i);
    return df_tree32(warps);
}

static void norm(const float *x, float *y, const u16 *w, float eps,
                 bool centered, bool residual, int b) {
    for (int t=0;t<b;t++,x+=E,y+=E) {
        float p[256]={};
        for (int j=0;j<E;j++) p[j&255]=fmaf(x[j],x[j],p[j&255]);
        float inv=1.f/sqrtf(block_sum(p,256)/E+eps);
        need(isfinite(inv)&&inv>0,"nonfinite norm");
        for (int j=0;j<E;j++) {
            float v=x[j]*inv;
            if (w) v*=widen(w[j])+(centered?1.f:0.f);
            y[j]=residual?y[j]+v:v;
        }
    }
}

struct Angles {
    float s[64], c[64];
    void set(int pos) {
        static const float freq[64]={
#include "../freq.inc"
        };
        for (int j=0;j<64;j++)
            if (df_sincos(pos*freq[j],s+j,c+j)) throw runtime_error("rotary angle");
    }
    void rotate(float *x, int heads, float scale, bool local) const {
        for (int h=0;h<heads;h++,x+=D) {
            float p[D];
            for (int i=0;i<D;i++) p[i]=x[i]*x[i];
            float r=1.f/sqrtf(block_sum(p,D)/D+1e-5f);
            for (int i=0;i<D;i++) x[i]=x[i]*r*scale;
            if (local) for (int i=0;i<64;i++) {
                const float a=x[i],b=x[i+64];
                x[i]=a*c[i]+(-b)*s[i];
                x[i+64]=b*c[i]+a*s[i];
            }
        }
    }
};

static void gate(float *out, const float *g, int n, bool silu) {
    for (int i=0;i<n;i++) out[i]*=(silu?g[i]:1.f)/(1.f+df_exp1(-g[i]));
}

static void headcap(float *logits, int count) {
    for (int j=0;j<count;j++) {
        float x=logits[j]*float(0.19611613513818404)/20.f;
        if (!isfinite(x)) throw runtime_error("nonfinite logit");
        float e=df_exp1(-2.f*fabsf(x));
        float t=(1.f-e)/(1.f+e);
        logits[j]=20.f*(fabsf(x)<0x1p-12f?x:copysignf(t,x));
    }
}

struct Block4 {
    u16 scale,offset;
    u8 code[16];
    void encode(const float *x) {
        float lo=x[0],hi=x[0];
        for (int i=1;i<32;i++) {lo=fminf(lo,x[i]);hi=fmaxf(hi,x[i]);}
        float span=lo==hi?fabsf(hi):hi-lo;
        scale=half_bits(max(span/15.f,0x1p-24f));
        float s=half_value(scale);
        offset=half_bits(lo/s);
        float off=half_value(offset);
        if (!isfinite(s)||!isfinite(off)) throw runtime_error("nonfinite KV quantization");
        for (int i=0;i<16;i++) {
            int a=clamp(int(rintf(x[2*i]/s-off)),0,15);
            int b=clamp(int(rintf(x[2*i+1]/s-off)),0,15);
            code[i]=u8(a|(b<<4));
        }
    }
    float at(int j) const {
        int q=(code[j/2]>>((j&1)*4))&15;
        return (float(q)+half_value(offset))*half_value(scale);
    }
};
static_assert(sizeof(Block4)==20);

struct Cache {
    bool local;
    vector<array<u16,2*K>> ring;
    deque<array<Block4,16>> global;
    Cache(bool is_local, int ctx):local(is_local),ring(local?min(ctx,WINDOW):0) {}

    void store(int pos, const float *key, const float *value) {
        if (!local && size_t(pos)==global.size()) global.emplace_back();
        for (int j=0;j<2*K;j+=32) {
            const float *x=(j<K?key:value)+(j%K);
            for (int i=0;i<32;i++) if (!isfinite(x[i])) throw runtime_error("nonfinite KV");
            if (local) {
                auto &row=ring[pos%ring.size()];
                for (int i=0;i<32;i++) row[j+i]=bf_bits(x[i]);
            } else global[pos][j/32].encode(x);
        }
    }
    float at(int pos,int j) const {
        return local?widen(ring[pos%ring.size()][j]):global[pos][j/32].at(j%32);
    }
    void attend(int pos, const float *q, float *out, vector<float> &scores) const {
        const int first=local?max(0,pos-WINDOW+1):0;
        const int n=pos+1-first;
        scores.resize(n);
        for (int h=0;h<32;h++,q+=D,out+=D) {
            const int base=(h/16)*D;
            float best=-INFINITY;
            for (int i=0;i<n;i++) {
                float p[32]={};
                for (int j=0;j<D;j++) p[j&31]=fmaf(q[j],at(first+i,base+j),p[j&31]);
                scores[i]=df_tree32(p)*0x1.6a09e6p-4f;
                best=fmaxf(best,scores[i]);
            }
            float sums[256]={};
            for (int i=0;i<n;i++) {
                scores[i]=df_exp1(scores[i]-best);
                sums[i&255]+=scores[i];
            }
            float den=block_sum(sums,256);
            need(isfinite(den)&&den>=1,"invalid softmax");
            float stripe[8][D]={};
            for (int i=0;i<n;i++) {
                float w=scores[i]/den;
                auto &p=stripe[i&7];
                for (int j=0;j<D;j++) p[j]=fmaf(at(first+i,K+base+j),w,p[j]);
            }
            for (int j=0;j<D;j++) {
                auto &p=stripe;
                float a=(p[0][j]+p[4][j])+(p[2][j]+p[6][j]);
                float b=(p[1][j]+p[5][j])+(p[3][j]+p[7][j]);
                out[j]=a+b;
            }
        }
    }
};
