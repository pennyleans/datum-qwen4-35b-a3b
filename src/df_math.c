/* L-6 elementwise functions beyond exp: one algorithm each, binary32 only, fma only by name.
 * Build with -ffp-contract=off (or /fp:precise): every product and sum below rounds once. */
#include "df.h"
#include <math.h>

float df_sigmoid1(float x) { return 1.0f / (1.0f + df_exp1(-x)); }

/* x / (1 + exp(-x)), the form stock llama.cpp uses. */
float df_silu1(float x) { return x / (1.0f + df_exp1(-x)); }

/* log(1 + t) for 0 <= t <= 1. Small t by series; else log of u = fl(1 + t) by the fdlibm logf
 * kernel on [sqrt(1/2), sqrt(2)), plus the first-order term for the rounding of 1 + t. */
float df_log1p01(float t) {
    if (t < 0x1p-12f) return fmaf(-0.5f * t, t, t);
    float u = 1.0f + t;
    float c = t - (u - 1.0f);                      /* exact: what the sum dropped */
    float v = u;
    int k = 0;
    if (v > 0x1.6a09e6p+0f) { v = v * 0.5f; k = 1; }
    float f = v - 1.0f;
    float s = f / (2.0f + f);
    float z = s * s, w = z * z;
    float t1 = w * (0x1.999c26p-2f + w * 0x1.f13c4cp-3f);
    float t2 = z * (0x1.555554p-1f + w * 0x1.23d3dcp-2f);
    float r = t2 + t1;
    float hfsq = (0.5f * f) * f;
    float lo = (float)k * 0x1.2fefa2p-17f + c / u;
    float hi = (float)k * 0x1.62e3p-1f;
    return hi - ((hfsq - (s * (hfsq + r) + lo)) - f);
}

/* log(1 + exp(x)) = max(x, 0) + log(1 + exp(-|x|)). */
float df_softplus1(float x) {
    float a = x < 0.0f ? -x : x;
    float l = df_log1p01(df_exp1(-a));
    return x > 0.0f ? x + l : l;
}

/* sgn(s) * sqrt(max(|s|, floor)): the PLE gate argument. sqrtf is the IEEE operation. */
float df_signed_sqrt1(float s, float floor_) {
    float a = s < 0.0f ? -s : s;
    float r = sqrtf(a > floor_ ? a : floor_);
    return s < 0.0f ? -r : (s > 0.0f ? r : 0.0f);
}
