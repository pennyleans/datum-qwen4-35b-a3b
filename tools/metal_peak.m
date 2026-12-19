/* Phase 0 of the M4 prefill plan: the GPU's measured matrix and scalar peaks.
   Build: clang -O2 -fobjc-arc tools/metal_peak.m -framework Foundation -framework Metal -o /tmp/metal_peak
   Each kernel runs independent chains in a loop and writes one value so nothing is dropped; the rate is
   the command buffer's GPU time. Prints TFLOPS (an FMA counts 2). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

static const char *SRC_F =
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void k_mma_f(device float *out [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"  simdgroup_float8x8 a = simdgroup_float8x8(1.0f + 0.001f * tg), b = simdgroup_float8x8(0.5f);\n"
"  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;\n"
"  for (int i = 0; i < n; i++) {\n"
"    simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1);\n"
"    simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);\n"
"    simdgroup_multiply_accumulate(c4, a, b, c4); simdgroup_multiply_accumulate(c5, a, b, c5);\n"
"    simdgroup_multiply_accumulate(c6, a, b, c6); simdgroup_multiply_accumulate(c7, a, b, c7);\n"
"  }\n"
"  simdgroup_multiply_accumulate(c0, c0, c1, c2); simdgroup_multiply_accumulate(c3, c3, c4, c5); simdgroup_multiply_accumulate(c6, c6, c7, c0);\n"
"  simdgroup_multiply_accumulate(c6, c6, c3, c0);\n"
"  simdgroup_store(c6, out + 64 * (tg * 4 + sg), 8);\n"
"}\n";

static const char *SRC_H =
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void k_mma_h(device float *out [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"  simdgroup_half8x8 a = simdgroup_half8x8((half)(1.0f + 0.001f * tg)), b = simdgroup_half8x8((half)0.5f);\n"
"  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;\n"
"  for (int i = 0; i < n; i++) {\n"
"    simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1);\n"
"    simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3);\n"
"    simdgroup_multiply_accumulate(c4, a, b, c4); simdgroup_multiply_accumulate(c5, a, b, c5);\n"
"    simdgroup_multiply_accumulate(c6, a, b, c6); simdgroup_multiply_accumulate(c7, a, b, c7);\n"
"  }\n"
"  device float *o = out + 64 * (tg * 4 + sg);\n"
"  simdgroup_store(c0, o, 8); simdgroup_store(c1, o, 8); simdgroup_store(c2, o, 8); simdgroup_store(c3, o, 8);\n"
"  simdgroup_store(c4, o, 8); simdgroup_store(c5, o, 8); simdgroup_store(c6, o, 8); simdgroup_store(c7, o, 8);\n"
"}\n";

/* Half inputs and a half accumulator. Each chain is c = c * B + A with B filled with 1/16, so a value
   stays near A and never overflows half. */
static const char *SRC_HH =
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void k_mma_hh(device half *out [[buffer(0)]], constant int &n [[buffer(1)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
"  simdgroup_half8x8 a = simdgroup_half8x8((half)(1.0f + 0.001f * tg)), b = simdgroup_half8x8((half)0.0625f);\n"
"  simdgroup_half8x8 c0 = a, c1 = a, c2 = a, c3 = a, c4 = a, c5 = a, c6 = a, c7 = a;\n"
"  for (int i = 0; i < n; i++) {\n"
"    simdgroup_multiply_accumulate(c0, c0, b, a); simdgroup_multiply_accumulate(c1, c1, b, a);\n"
"    simdgroup_multiply_accumulate(c2, c2, b, a); simdgroup_multiply_accumulate(c3, c3, b, a);\n"
"    simdgroup_multiply_accumulate(c4, c4, b, a); simdgroup_multiply_accumulate(c5, c5, b, a);\n"
"    simdgroup_multiply_accumulate(c6, c6, b, a); simdgroup_multiply_accumulate(c7, c7, b, a);\n"
"  }\n"
"  device half *o = out + 64 * (tg * 4 + sg);\n"
"  simdgroup_store(c0, o, 8); simdgroup_store(c1, o, 8); simdgroup_store(c2, o, 8); simdgroup_store(c3, o, 8);\n"
"  simdgroup_store(c4, o, 8); simdgroup_store(c5, o, 8); simdgroup_store(c6, o, 8); simdgroup_store(c7, o, 8);\n"
"}\n"
"kernel void k_fma_h2(device half2 *out [[buffer(0)]], constant int &n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
"  half2 a = half2(1.0h + (half)(1e-4f * (gid & 255))), b = half2(0.999h), c[8];\n"
"  for (int k = 0; k < 8; k++) c[k] = half2((half)k);\n"
"  for (int i = 0; i < n; i++) {\n"
"    for (int k = 0; k < 8; k++) c[k] = fma(c[k], b, a);\n"
"  }\n"
"  out[gid] = c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];\n"
"}\n";

static const char *SRC_S =
"#include <metal_stdlib>\n using namespace metal;\n"
"kernel void k_fma(device float *out [[buffer(0)]], constant int &n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
"  float a = 1.0f + 1e-7f * gid, b = 0.999f, c[8] = {0, 1, 2, 3, 4, 5, 6, 7};\n"
"  for (int i = 0; i < n; i++) {\n"
"    for (int k = 0; k < 8; k++) c[k] = fma(c[k], b, a);\n"
"  }\n"
"  out[gid] = c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];\n"
"}\n"
"kernel void k_imad(device int *out [[buffer(0)]], constant int &n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
"  int a = (int)gid | 1, b = 3, c[8] = {0, 1, 2, 3, 4, 5, 6, 7};\n"
"  for (int i = 0; i < n; i++) {\n"
"    for (int k = 0; k < 8; k++) c[k] = c[k] * b + a;\n"
"  }\n"
"  out[gid] = c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];\n"
"}\n";

static double run(id<MTLDevice> dev, id<MTLCommandQueue> q, const char *src, const char *name,
                  NSUInteger groups, NSUInteger bx, int n, id<MTLBuffer> out) {
    NSError *err = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:o error:&err];
    if (!lib) { printf("%s: compile failed: %s\n", name, err.localizedDescription.UTF8String); return -1; }
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { printf("%s: pipeline failed: %s\n", name, err.localizedDescription.UTF8String); return -1; }
    double best = 1e30;
    for (int rep = 0; rep < 4; rep++) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:&n length:sizeof n atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(bx, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double t = cb.GPUEndTime - cb.GPUStartTime;
        if (rep && t < best) best = t;   /* the first run warms the clocks */
    }
    return best;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const NSUInteger groups = 4096, bx = 128;
        id<MTLBuffer> out = [dev newBufferWithLength:groups * 4 * 256 * sizeof(float) options:MTLResourceStorageModeShared];
        printf("device %s\n", dev.name.UTF8String);
        const int n = 2048;
        /* a simdgroup MMA is 8 x 8 x 8 = 512 FMA; 8 a loop pass; 4 simdgroups a group */
        double t = run(dev, q, SRC_F, "k_mma_f", groups, bx, n, out);
        if (t > 0) printf("simdgroup MMA float x float -> float: %.3f ms, %.2f TFLOPS\n", t * 1e3, 2.0 * 512 * 8 * n * 4.0 * groups / t / 1e12);
        t = run(dev, q, SRC_H, "k_mma_h", groups, bx, n, out);
        if (t > 0) printf("simdgroup MMA half x half -> float: %.3f ms, %.2f TFLOPS\n", t * 1e3, 2.0 * 512 * 8 * n * 4.0 * groups / t / 1e12);
        t = run(dev, q, SRC_HH, "k_mma_hh", groups, bx, n, out);
        if (t > 0) printf("simdgroup MMA half x half -> half: %.3f ms, %.2f TFLOPS\n", t * 1e3, 2.0 * 512 * 8 * n * 4.0 * groups / t / 1e12);
        t = run(dev, q, SRC_S, "k_fma", groups * 4, 256, n, out);
        if (t > 0) printf("scalar fma float: %.3f ms, %.2f TFLOPS\n", t * 1e3, 2.0 * 8 * n * 256.0 * groups * 4 / t / 1e12);
        t = run(dev, q, SRC_HH, "k_fma_h2", groups * 4, 256, n, out);
        if (t > 0) printf("scalar fma half2: %.3f ms, %.2f TFLOPS (2 lanes)\n", t * 1e3, 2.0 * 2 * 8 * n * 256.0 * groups * 4 / t / 1e12);
        t = run(dev, q, SRC_S, "k_imad", groups * 4, 256, n, out);
        if (t > 0) printf("scalar int32 multiply-add: %.3f ms, %.2f Tops (a mad counts 2)\n", t * 1e3, 2.0 * 8 * n * 256.0 * groups * 4 / t / 1e12);
    }
    return 0;
}
