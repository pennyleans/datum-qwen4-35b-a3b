/* Datum Apple Metal backend & zero-copy unified-memory forward pass (src/df_metal.metal).
 * Implements both the M1 standalone kernel table (df_metal, for m1) and the M3 full-model
 * card interface (df_card, for m3 and ask) on Apple Silicon 32-lane simdgroups under LAW.md.
 *
 * Unified Memory & 24 GB Mac mini Zero-Copy Architecture:
 * - GGUF tensors (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32, F16) are mapped directly from the
 *   read-only mmap via page-aligned MTLStorageModeShared newBufferWithBytesNoCopy (zero copy,
 *   zero block-relay duplication) and pinned in a permanent MTLResidencySet on the command queue.
 * - On <= 24 GB unified-memory Macs where the 19.1 GiB model exceeds Metal's per-command-buffer
 *   wired limit (~17.76 GiB), layers up to the safe permanent wire cap stay 100% zero-copy wired
 *   while any remaining spillover layers stage only their active routed experts (8 of 256 in
 *   decode = 13 MiB/layer) from mmap into a single permanently-wired expert staging buffer.
 * - The 20+ GiB Q8_0 Engram table remains pure CPU demand-paged mmap (never wired by IOGPU). */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/vm_page_size.h>
#include <sys/mman.h>
#include <libgen.h>
#include <unistd.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "df.h"
#include "df_card.h"
#include "df_fwd.h"

typedef unsigned long long cu_ptr;

static void refuse(const char *what, int rc) {
    fprintf(stderr, "df_metal: refused: %s (%d)\n", what, rc);
    exit(3);
}

static void *xalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) refuse("host memory", 0);
    return p;
}

/* ---- Metal Device, Library, Residency & Command Stream ---- */

typedef struct {
    id<MTLComputePipelineState> pso;
    int n_args;
    uint8_t arg_sz[12];
    unsigned max_tg;
} mtl_fn;

typedef struct {
    uint64_t gpu;
    uint8_t *cpu;
    size_t len;
    __unsafe_unretained id<MTLBuffer> buf;
    int deferred;   /* registered while g_defer: wired only once something asks for it (the MTP block) */
} mtl_reg;

#define MAX_REGS 4096
#define MAX_FNS  256

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLResidencySet> g_rset;
static int g_rset_dirty;
static size_t g_wired_bytes;
static size_t g_wire_cap;

static id<MTLCommandBuffer> g_cb;
static id<MTLComputeCommandEncoder> g_enc;
static int g_enc_concurrent;
static int g_need_barrier;
static int g_in_par_group;

static NSMutableArray<id<MTLBuffer>> *g_keep_bufs;
static mtl_reg g_regs[MAX_REGS];
static int g_nregs;

static mtl_fn g_fns[MAX_FNS];
static int g_nfns;

/* Sub-allocation arena for small buffers/vectors so we don't allocate hundreds of tiny MTLBuffers. */
static id<MTLBuffer> g_arena_buf;
static uint8_t *g_arena_cpu;
static uint64_t g_arena_gpu;
static size_t g_arena_used, g_arena_cap;

/* The MTP block's tensors stay out of the residency set until MTP is turned on (df_card_mtp): a plain
   run wires ~1/41 less of the model. */
static int g_defer, g_ndef;
static size_t g_def_bytes;
static __unsafe_unretained id<MTLBuffer> g_def[1024];
static void mtl_register_buf(id<MTLBuffer> b, uint8_t *cpu, uint64_t gpu, size_t len, int wire) {
    if (!b) refuse("MTLBuffer nil", 0);
    if (!g_keep_bufs) g_keep_bufs = [[NSMutableArray alloc] initWithCapacity:1024];
    [g_keep_bufs addObject:b];
    if (g_nregs == MAX_REGS) refuse("buffer registry full", 0);
    g_regs[g_nregs].gpu = gpu;
    g_regs[g_nregs].cpu = cpu;
    g_regs[g_nregs].len = len;
    g_regs[g_nregs].buf = b;
    g_regs[g_nregs].deferred = wire == 2 && g_rset && g_defer && g_ndef < 1024;   /* 2: a zero-copy tensor */
    g_nregs++;
    if (g_regs[g_nregs - 1].deferred) { g_def[g_ndef++] = b; g_def_bytes += len; }
    else if (wire && g_rset) {
        [g_rset addAllocation:b];
        g_rset_dirty = 1;
        g_wired_bytes += len;
    }
}

static uint8_t *mtl_host_ptr(cu_ptr d, size_t n) {
    for (int i = g_nregs - 1; i >= 0; i--) {
        if (d >= g_regs[i].gpu && d + n <= g_regs[i].gpu + g_regs[i].len) {
            return g_regs[i].cpu + (size_t)(d - g_regs[i].gpu);
        }
    }
    refuse("invalid device pointer", 0);
    return NULL;
}

static void mtl_commit_residency(void) {
    if (g_rset && g_rset_dirty) {
        [g_rset commit];
        [g_rset requestResidency];
        g_rset_dirty = 0;
    }
}
static void mtl_wire_deferred(void) {
    if (!g_ndef || !g_rset) return;
    for (int i = 0; i < g_ndef; i++) [g_rset addAllocation:g_def[i]];
    for (int i = 0; i < g_nregs; i++) g_regs[i].deferred = 0;
    g_wired_bytes += g_def_bytes;
    g_ndef = 0; g_def_bytes = 0; g_rset_dirty = 1;
    mtl_commit_residency();
}

static double g_gpu_s;     /* GPU seconds of the command buffers waited for: each one's GPUEndTime - GPUStartTime */
/* A step's command buffer encoded ahead (df_card_step): while the GPU runs step p, the host encodes step
   p + 1, whose kernels read the token only through the input buffer host_in fills before the commit.
   Encoding is a function of the position and the logits request alone, so the buffer stands for exactly
   the launches a later encode would make. Any other entry point drops it. */
static id<MTLCommandBuffer> g_pre_cb;
static const void *g_pre_c;
static int g_pre_pos = -1, g_pre_lg, g_pre_encoding, opt_pre = -1;
static void pre_drop(void) { g_pre_cb = nil; g_pre_c = NULL; g_pre_pos = -1; }

static int g_committed;   /* g_cb was committed by cu_commit and is not yet waited for */
/* Commit the encoded work without waiting (the host works meanwhile; nothing is encoded until cu_wait). */
static void cu_commit(void) {
    if (g_enc) { [g_enc endEncoding]; g_enc = nil; }
    if (g_cb && !g_committed) { [g_cb commit]; g_committed = 1; }
}
static void cu_wait(void) {
    if (g_pre_encoding && (g_enc || g_cb)) refuse("a wait inside a step encoded ahead", 0);
    if (g_enc) {
        [g_enc endEncoding];
        g_enc = nil;
    }
    if (g_cb) {
        if (!g_committed) [g_cb commit];
        g_committed = 0;
        [g_cb waitUntilCompleted];
        if (g_cb.status != MTLCommandBufferStatusCompleted) {
            const char *msg = g_cb.error ? [[g_cb.error localizedDescription] UTF8String] : "command buffer failed";
            refuse(msg, (int)g_cb.status);
        }
        g_gpu_s += g_cb.GPUEndTime - g_cb.GPUStartTime;
        g_cb = nil;
    }
    g_need_barrier = 0;
}

static cu_ptr dev_alloc(size_t n) {
    size_t sz = n ? ((n + 255) & ~(size_t)255) : 256;
    if (sz <= (4ull << 20)) {
        if (!g_arena_buf || g_arena_used + sz > g_arena_cap) {
            g_arena_cap = 32ull << 20;
            g_arena_buf = [g_dev newBufferWithLength:g_arena_cap options:MTLResourceStorageModeShared];
            if (!g_arena_buf) refuse("newBuffer arena", 0);
            g_arena_cpu = (uint8_t *)g_arena_buf.contents;
            g_arena_gpu = g_arena_buf.gpuAddress;
            g_arena_used = 0;
            memset(g_arena_cpu, 0, g_arena_cap);
            mtl_register_buf(g_arena_buf, g_arena_cpu, g_arena_gpu, g_arena_cap, 1);
        }
        cu_ptr p = g_arena_gpu + g_arena_used;
        g_arena_used += sz;
        return p;
    }
    id<MTLBuffer> b = [g_dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!b) refuse("newBufferWithLength", 0);
    memset(b.contents, 0, sz);
    mtl_register_buf(b, (uint8_t *)b.contents, b.gpuAddress, sz, 1);
    return (cu_ptr)b.gpuAddress;
}

#ifndef DF_M1_ONLY
/* Zero-copy page-aligned MTLStorageModeShared wrapper over read-only mmap'd GGUF bytes. */
static cu_ptr dev_zerocopy_ro(const void *host_ptr, size_t bytes) {
    if (!bytes) return dev_alloc(256);
    size_t psz = (size_t)vm_page_size;
    if (!psz) psz = 16384;
    uintptr_t addr = (uintptr_t)host_ptr;
    uintptr_t base = addr & ~(uintptr_t)(psz - 1);
    uintptr_t end = (addr + bytes + psz - 1) & ~(uintptr_t)(psz - 1);
    size_t len = (size_t)(end - base);

    /* Reuse if already covered by an existing registered zero-copy buffer. */
    for (int i = g_nregs - 1; i >= 0; i--) {
        uintptr_t r0 = (uintptr_t)g_regs[i].cpu;
        uintptr_t r1 = r0 + g_regs[i].len;
        if (addr >= r0 && addr + bytes <= r1 && (g_defer || !g_regs[i].deferred)) {
            return (cu_ptr)(g_regs[i].gpu + (addr - r0));
        }
    }

    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base
                                               length:len
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (b) {
        mtl_register_buf(b, (uint8_t *)base, b.gpuAddress, len, 2);
        return (cu_ptr)(b.gpuAddress + (addr - base));
    }
    /* Fallback copy if host_ptr is not mmap-compatible. */
    cu_ptr p = dev_alloc(bytes);
    memcpy(mtl_host_ptr(p, bytes), host_ptr, bytes);
    return p;
}

static void dev_zero(cu_ptr d, size_t n) {
    if (g_enc) cu_wait();
    if (n) memset(mtl_host_ptr(d, n), 0, n);
}

static void *host_alloc(size_t n) {
    return xalloc(n ? n : 1, 1);
}

static inline void dev_mem(size_t *fr, size_t *tot) {
    *tot = (size_t)[g_dev recommendedMaxWorkingSetSize];
    size_t cur = (size_t)[g_dev currentAllocatedSize];
    *fr = *tot > cur ? (*tot - cur) : 0;
}
#endif /* !DF_M1_ONLY */

static void htod(cu_ptr d, const void *h, size_t n) {
    if (g_enc) cu_wait();
    if (n) memcpy(mtl_host_ptr(d, n), h, n);
}

static void dtoh(void *h, cu_ptr d, size_t n) {
    if (g_enc || g_cb) cu_wait();
    if (n) memcpy(h, mtl_host_ptr(d, n), n);
}

static void open_driver(char *name, int cap) {
    if (!g_dev) {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) refuse("Metal device unavailable", 0);
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) refuse("Metal command queue failed", 0);
        if (@available(macOS 15.0, *)) {
            NSError *err = nil;
            MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor alloc] init];
            rd.initialCapacity = 1024;
            g_rset = [g_dev newResidencySetWithDescriptor:rd error:&err];
            if (!g_rset) refuse("MTLResidencySet creation failed", 0);
            [g_queue addResidencySet:g_rset];
        } else {
            refuse("macOS 15.0+ required for Metal 3.1 GPU virtual addresses", 0);
        }
        size_t rec = (size_t)[g_dev recommendedMaxWorkingSetSize];
        size_t margin = 640ull << 20; /* 640 MiB headroom below IOGPU wired limit */
        g_wire_cap = rec > margin ? (rec - margin) : rec;
    }
    if (name && cap > 0) {
        snprintf(name, (size_t)cap, "%s", [[g_dev name] UTF8String]);
    }
}

/* Resolve shader path: use explicit .metal path if given, or src/df_metal.metal next to ptx_path / cwd. */
static char *read_metal_source(const char *given_path, size_t *out_len) {
    char cand[1024];
    const char *try_paths[4];
    int nt = 0;
    if (given_path && given_path[0]) {
        size_t l = strlen(given_path);
        if (l > 6 && !strcmp(given_path + l - 6, ".metal")) {
            try_paths[nt++] = given_path;
        } else {
            /* If caller passed ptx/df_fwd.ptx or ptx/df_kern.ptx, locate sibling ../src/df_metal.metal */
            char tmp[1024];
            snprintf(tmp, sizeof tmp, "%s", given_path);
            char *dir = dirname(tmp);
            snprintf(cand, sizeof cand, "%s/../src/df_metal.metal", dir);
            try_paths[nt++] = cand;
            try_paths[nt++] = given_path;
        }
    }
    try_paths[nt++] = "src/df_metal.metal";

    FILE *f = NULL;
    const char *used = NULL;
    for (int i = 0; i < nt; i++) {
        f = fopen(try_paths[i], "rb");
        if (f) { used = try_paths[i]; break; }
    }
    if (!f) refuse(given_path ? given_path : "src/df_metal.metal", 0);
    (void)used;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); refuse("empty Metal source", 0); }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); refuse("read Metal source", 0); }
    buf[sz] = 0;
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static id<MTLLibrary> load_metal_library(const char *src) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "df_metal compile error:\n%s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        refuse("newLibraryWithSource", 0);
    }
    return lib;
}

static void *function_in(id<MTLLibrary> lib, const char *name) {
    if (g_nfns == MAX_FNS) refuse("Metal function table full", 0);
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) refuse(name, 0);
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = NO;
    MTLAutoreleasedComputePipelineReflection refl = nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithDescriptor:desc
                                                                           options:MTLPipelineOptionBufferTypeInfo
                                                                        reflection:&refl
                                                                             error:&err];
    if (!pso) {
        fprintf(stderr, "df_metal pipeline error (%s): %s\n", name, err ? [[err localizedDescription] UTF8String] : "");
        refuse(name, 0);
    }
    mtl_fn *f = &g_fns[g_nfns++];
    f->pso = pso;
    f->max_tg = (unsigned)pso.maxTotalThreadsPerThreadgroup;
    f->n_args = 0;
    memset(f->arg_sz, 0, sizeof f->arg_sz);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    for (MTLArgument *arg in refl.arguments) {
        if (arg.type == MTLArgumentTypeBuffer) {
            int idx = (int)arg.index;
            if (idx >= 0 && idx < 12) {
                f->arg_sz[idx] = (uint8_t)arg.bufferDataSize;
                if (idx + 1 > f->n_args) f->n_args = idx + 1;
            }
        }
    }
#pragma clang diagnostic pop
    return f;
}

static int g_want_concurrent = 1;

static void ensure_encoder(void) {
    mtl_commit_residency();
    if (!g_cb) {
        g_cb = [g_queue commandBuffer];
        if (!g_cb) refuse("MTLCommandBuffer nil", 0);
    }
    if (!g_enc) {
        g_enc_concurrent = g_want_concurrent;
        g_enc = g_enc_concurrent ? [g_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                 : [g_cb computeCommandEncoder];
        if (!g_enc) refuse("MTLComputeCommandEncoder nil", 0);
        g_need_barrier = 0;
    }
}

static void launch_q(void *fn_ptr, unsigned gx, unsigned bx, void **params) {
    if (!gx || !bx) return;
    mtl_fn *f = (mtl_fn *)fn_ptr;
    ensure_encoder();
    if (g_enc_concurrent && g_need_barrier && !g_in_par_group) {
        [g_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        g_need_barrier = 0;
    }
    unsigned total = gx * bx;
    unsigned tpb = bx;
    if (tpb > f->max_tg) {
        tpb = f->max_tg & ~31u;
        if (!tpb) tpb = f->max_tg;
        gx = (total + tpb - 1) / tpb;
    }
    [g_enc setComputePipelineState:f->pso];
    for (int i = 0; i < f->n_args; i++) {
        if (f->arg_sz[i]) [g_enc setBytes:params[i] length:f->arg_sz[i] atIndex:(NSUInteger)i];
    }
    [g_enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpb, 1, 1)];
    if (g_enc_concurrent && !g_in_par_group) g_need_barrier = 1;
}

static inline void launch(void *fn, unsigned gx, unsigned bx, void **params) {
    launch_q(fn, gx, bx, params);
    cu_wait();
}

#ifndef DF_M1_ONLY
static int fits(void *fn_ptr, int threads) {
    mtl_fn *f = (mtl_fn *)fn_ptr;
    return f && f->max_tg >= (unsigned)threads;
}

static inline int func_regs(void *fn_ptr) {
    mtl_fn *f = (mtl_fn *)fn_ptr;
    return f ? (int)f->max_tg : -1;
}
#endif

/* ============================================================================
 * PART 1: M1 Standalone Kernel Table (df_metal)
 * ============================================================================ */

#ifndef DF_INFERENCE
enum { M1_BX = 128, M1_NSCRATCH = 6, M1_NWEIGHTS = 16 };
static struct { cu_ptr p; size_t cap; } m1_scratch[M1_NSCRATCH];
static struct { const void *host; size_t bytes; cu_ptr p; } m1_weights[M1_NWEIGHTS];
static id<MTLLibrary> m1_lib;

static void *mf_act_quant, *mf_iq4xs_exact, *mf_q4k_exact, *mf_iq4xs_float, *mf_q4k_float, *mf_bf16, *mf_f32,
            *mf_stripes, *mf_tree, *mf_rmsnorm, *mf_exp, *mf_max, *mf_exp_sub, *mf_div, *mf_exp_bits;

static cu_ptr m1_buf(int i, size_t bytes) {
    if (bytes > m1_scratch[i].cap) { m1_scratch[i].p = dev_alloc(bytes); m1_scratch[i].cap = bytes; }
    return m1_scratch[i].p;
}
static cu_ptr m1_up(int i, const void *host, size_t bytes) { cu_ptr p = m1_buf(i, bytes); htod(p, host, bytes); return p; }
static cu_ptr m1_weight(const void *host, size_t bytes) {
    int i = 0;
    for (; i < M1_NWEIGHTS && m1_weights[i].host; i++)
        if (m1_weights[i].host == host && m1_weights[i].bytes == bytes) return m1_weights[i].p;
    if (i == M1_NWEIGHTS) refuse("weight table full", 0);
    m1_weights[i].host = host; m1_weights[i].bytes = bytes; m1_weights[i].p = dev_alloc(bytes);
    htod(m1_weights[i].p, host, bytes);
    return m1_weights[i].p;
}
static void m1_run(void *fn, int threads, void **params) { launch(fn, (unsigned)(threads + M1_BX - 1) / M1_BX, M1_BX, params); }

int df_metal_open(const char *metal_path, char *name, int cap, uint8_t metal_sha[32]) {
    @autoreleasepool {
        size_t n = 0;
        char *src = read_metal_source(metal_path, &n);
        if (metal_sha) df_sha256(src, n, metal_sha);
        open_driver(name, cap);
        m1_lib = load_metal_library(src);
        free(src);
        mf_act_quant = function_in(m1_lib, "k_act_quant");
        mf_iq4xs_exact = function_in(m1_lib, "k_iq4xs_exact");
        mf_q4k_exact = function_in(m1_lib, "k_q4k_exact");
        mf_iq4xs_float = function_in(m1_lib, "k_iq4xs_float");
        mf_q4k_float = function_in(m1_lib, "k_q4k_float");
        mf_bf16 = function_in(m1_lib, "k_bf16_matvec");
        mf_f32 = function_in(m1_lib, "k_f32_matvec");
        mf_stripes = function_in(m1_lib, "k_stripes");
        mf_tree = function_in(m1_lib, "k_tree");
        mf_rmsnorm = function_in(m1_lib, "k_rmsnorm");
        mf_exp = function_in(m1_lib, "k_exp");
        mf_max = function_in(m1_lib, "k_max");
        mf_exp_sub = function_in(m1_lib, "k_exp_sub");
        mf_div = function_in(m1_lib, "k_div");
        mf_exp_bits = function_in(m1_lib, "k_exp_bits");
    }
    return 0;
}

static void mtl_act_quant(const float *x, df_act *a) {
    int nb = a->n / DF_QK;
    cu_ptr X = m1_up(0, x, 4 * (size_t)a->n), Q = m1_buf(1, (size_t)a->n), D = m1_buf(2, 4 * (size_t)nb), S = m1_buf(3, 32 * (size_t)nb);
    void *p[] = {&X, &Q, &D, &S, &nb};
    m1_run(mf_act_quant, nb, p);
    dtoh(a->q, Q, (size_t)a->n); dtoh(a->d, D, 4 * (size_t)nb); dtoh(a->sub, S, 32 * (size_t)nb);
}

static void mtl_iq4xs_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    cu_ptr W = m1_weight(w, (size_t)n_out * nb * DF_IQ4XS_BYTES), Q = m1_up(1, a->q, (size_t)n_in), D = m1_up(2, a->d, 4 * (size_t)nb), Y = m1_buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &Q, &D, &Y, &nb, &n_out};
    m1_run(mf_iq4xs_exact, n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}

static void mtl_q4k_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    cu_ptr W = m1_weight(w, (size_t)n_out * nb * DF_Q4K_BYTES), Q = m1_up(1, a->q, (size_t)n_in), D = m1_up(2, a->d, 4 * (size_t)nb),
           S = m1_up(3, a->sub, 32 * (size_t)nb), Y = m1_buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &Q, &D, &S, &Y, &nb, &n_out};
    m1_run(mf_q4k_exact, n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}

static void mtl_quant_float(void *fn, const uint8_t *w, int bytes, int n_in, int n_out, const float *x, float *y) {
    int nb = n_in / DF_QK;
    cu_ptr W = m1_weight(w, (size_t)n_out * nb * bytes), X = m1_up(0, x, 4 * (size_t)n_in), Y = m1_buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &X, &Y, &nb, &n_out};
    m1_run(fn, 32 * n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}
static void mtl_iq4xs_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { mtl_quant_float(mf_iq4xs_float, w, DF_IQ4XS_BYTES, n_in, n_out, x, y); }
static void mtl_q4k_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { mtl_quant_float(mf_q4k_float, w, DF_Q4K_BYTES, n_in, n_out, x, y); }

static void mtl_matvec(void *fn, const void *w, int elem, int n_in, int n_out, const float *x, float *y) {
    cu_ptr W = m1_weight(w, (size_t)n_out * n_in * elem), X = m1_up(0, x, 4 * (size_t)n_in), Y = m1_buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &X, &Y, &n_in, &n_out};
    m1_run(fn, 32 * n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}
static void mtl_bf16_matvec(const uint16_t *w, int n_in, int n_out, const float *x, float *y) { mtl_matvec(mf_bf16, w, 2, n_in, n_out, x, y); }
static void mtl_f32_matvec(const float *w, int n_in, int n_out, const float *x, float *y) { mtl_matvec(mf_f32, w, 4, n_in, n_out, x, y); }

static float mtl_stripes_tree(const float *x, int n, int sq) {
    float out;
    cu_ptr X = m1_up(0, x, 4 * (size_t)n), S = m1_buf(5, 128), O = m1_buf(4, 4);
    void *p[] = {&X, &S, &n, &sq};
    void *t[] = {&S, &O};
    ensure_encoder();
    launch_q(mf_stripes, 1, M1_BX, p);
    launch_q(mf_tree, 1, M1_BX, t);
    cu_wait();
    dtoh(&out, O, 4);
    return out;
}
static float mtl_sum(const float *x, int n) { return mtl_stripes_tree(x, n, 0); }
static float mtl_sumsq(const float *x, int n) { return mtl_stripes_tree(x, n, 1); }

static void mtl_rmsnorm(const float *x, const float *g, int n, float eps, float *y) {
    int sq = 1;
    cu_ptr X = m1_up(0, x, 4 * (size_t)n), G = m1_up(1, g, 4 * (size_t)n), S = m1_buf(5, 128), Y = m1_buf(4, 4 * (size_t)n);
    void *p[] = {&X, &S, &n, &sq}, *q[] = {&X, &G, &S, &Y, &n, &eps};
    ensure_encoder();
    launch_q(mf_stripes, 1, M1_BX, p);
    launch_q(mf_rmsnorm, (unsigned)(n + M1_BX - 1) / M1_BX, M1_BX, q);
    cu_wait();
    dtoh(y, Y, 4 * (size_t)n);
}

static void mtl_expv(const float *x, int n, float *y) {
    cu_ptr X = m1_up(0, x, 4 * (size_t)n), Y = m1_buf(4, 4 * (size_t)n);
    void *p[] = {&X, &Y, &n};
    m1_run(mf_exp, n, p);
    dtoh(y, Y, 4 * (size_t)n);
}

static void mtl_softmax(const float *x, int n, float *y) {
    int sq = 0;
    cu_ptr X = m1_up(0, x, 4 * (size_t)n), M = m1_buf(2, 4), S = m1_buf(5, 128), Y = m1_buf(4, 4 * (size_t)n);
    void *a[] = {&X, &M, &n}, *b[] = {&X, &M, &Y, &n}, *c[] = {&Y, &S, &n, &sq}, *d[] = {&Y, &S, &n};
    unsigned gn = (unsigned)(n + M1_BX - 1) / M1_BX;
    ensure_encoder();
    launch_q(mf_max, 1, M1_BX, a);
    launch_q(mf_exp_sub, gn, M1_BX, b);
    launch_q(mf_stripes, 1, M1_BX, c);
    launch_q(mf_div, gn, M1_BX, d);
    cu_wait();
    dtoh(y, Y, 4 * (size_t)n);
}

void df_metal_exp_bits(uint32_t base, int n, float *y) {
    cu_ptr Y = m1_buf(4, 4 * (size_t)n);
    void *p[] = {&Y, &base, &n};
    m1_run(mf_exp_bits, n, p);
    dtoh(y, Y, 4 * (size_t)n);
}

static float mtl_dot_host(const float *a, const float *b, int n) { return df_ref.dot(a, b, n); }
static void mtl_matvec_any(int type, const void *w, int n_in, int n_out, const float *x, float *y) {
    df_ref.matvec(type, w, n_in, n_out, x, y);
}

const df_kernels df_metal = {
    "metal", mtl_act_quant, mtl_iq4xs_exact, mtl_q4k_exact, mtl_iq4xs_float, mtl_q4k_float,
    mtl_bf16_matvec, mtl_f32_matvec, mtl_sum, mtl_sumsq, mtl_rmsnorm, mtl_expv, mtl_softmax,
    df_topk, mtl_matvec_any, mtl_dot_host, df_act32_quant, df_int_matvec, NULL
};
#endif /* !DF_INFERENCE */

/* ============================================================================
 * PART 2: M3 Full-Model Card Forward Pass (df_card on Apple Metal)
 * ============================================================================ */
#ifndef DF_M1_ONLY

static unsigned BXF = 64;
static unsigned BXW = 256;
static unsigned BXD = 256;
enum { BXP = 256 };
static int opt_f32_down;
static int opt_kv;      /* the attention cache's cell format (df_card_kv): "#define DF_KV n" goes in front of the source */
static int opt_par;
static int opt_place = 0; /* Default 0 on Metal: 100% zero-copy mmap of IQ4_XS blocks! */
#ifndef DF_INFERENCE
static int opt_regs;
#endif
static int opt_fuse;
static int opt_last;
static int opt_slots = 1;
static int opt_tensor = 0;
static int opt_dec = -1;    /* v0.3.2 step kernels, DF_DEC bits (default 31): 1 k_mv_q8_split, 2 k_mv_gt1/gt2, 4 two rows a simdgroup (k_mv2_*) on stages of 2048 rows or more,
                               8 k_ffn_out2, 16 k_out_res2_q8 (two rows a simdgroup) */
static int opt_tile = -1;   /* v0.3.2 tiled pass products, DF_TILE bits (default 15): 1 dense stages, 2 experts, 4 hyper-connection up, 8 attention output */

static id<MTLLibrary> fwd_mod;
static void *kfn(const char *n) { return function_in(fwd_mod, n); }
static void go(void *fn, size_t threads, unsigned bx, void **p) { launch_q(fn, (unsigned)((threads + bx - 1) / bx), bx, p); }
static void wait_all(void) { cu_wait(); }

typedef struct { void *f, *b; const unsigned *bx; int bar; } kern;
static const unsigned BX32W = 1024;

typedef struct {
    cu_ptr jobs;
    int n, rows, deep, fam, qw, riders, ftiles;
    int ty, split;   /* ty: the one type of the stage's coded jobs, else -1; split: a deep Q8_0 stage k_mv_q8_split can take */
    int tile, jm, rtiles, rtiles2, atiles;   /* tiled pass: every coded job takes the tile kernel of jm stripes a chain; row tiles of 32, of 64 (32 for SWIGLU jobs) and of DF_FR over all jobs */
#ifndef DF_INFERENCE
    const char *tag;
#endif
} stage_t;

typedef struct { stage_t s[5]; int n; } stages_t;

typedef struct {
    stage_t down[2], up[2], attn_out, ffn_exp, ffn_down, ple_in, ffn_shd;
    int ffn_t;   /* the pass takes the experts' pairs expert by expert through the tile kernels (ffn_shd: the shared expert's down into dn row U) */
    stages_t attn_in, ffn_in;
    int down_qk8;
    int rot_in, rot_mid; /* edition 3, L-5b: the routed experts read H_64 cur (xr) and H_64 h (in place) */
    int spill; /* 1 when routed experts spill into the permanently-wired staging buffer on 24 GB Macs */
    uint8_t *spill_tg, *spill_tu, *spill_dn; /* anonymous RAM cache so XNU never evicts spillover experts to external SSD */
    cu_ptr pc[7];               /* attention layers, for the stash: kc, vc, ir (a row a position), ip (a row a pool), ks, vs, is (--kv: a row a position; else 0) */
    cu_ptr L, hc_norm[2];
} clayer;

#ifdef DF_INFERENCE
#define DIAG(stmt) ((void)0)
#define mark(c, what) ((void)0)
#else
#define DIAG(stmt) do { stmt; } while (0)
enum { P_IO, P_HC, P_LINEAR, P_SPARSE, P_SELECT, P_FFN, P_NGRAM, P_HEAD, P_N };
static const char *const prof_name[P_N] = {"copy in and out", "hyper-connection", "linear attention", "sparse attention",
                                           "sparse selection", "FFN", "n-gram layer", "head"};
static double now_s(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
#endif

struct df_card {
    const df_model *m;
    int n_ctx, pos, bad;
    int32_t *tok;
    int rpos;                          /* the RoPE position of the next text token (pos until a picture) */
    int32_t *rp;                       /* [cell][3]: the RoPE position t, y, x each cell took (df_model.c) */
    const float *pic; int pic_p0, pic_n;   /* df_card_feed_picture: the rows of cells pic_p0 .. pic_p0 + pic_n - 1 */
    float *host, *logits;
    float *host_all, *host_nx; cu_ptr stage;   /* host_nx: the next pass's host parts, formed while the GPU runs this pass */
    float rope[128]; int rope_pos, rope_bad, rope_q[6];     /* RoPE tables of cell rope_pos (-1: none) at positions rope_q (the cell's, its pool's first cell's) */
    df_dev g;
    cu_ptr G, head_norm;
    cu_ptr slab0, slab;
    int n_slot, n_jobs, job_cap, last_only;
    uint8_t *img;
    size_t head;
    int nb;
    cu_ptr qx; int qn;
    cu_ptr so;
    clayer L[DF_MAX_LAYER];
    stage_t head_down, head_up, head_out;

    /* Spillover routed-expert staging buffer for <= 24 GB unified-memory Macs */
    int n_spill;
    cu_ptr exp_tg_gpu, exp_tu_gpu, exp_dn_gpu;
    uint8_t *exp_tg_cpu, *exp_tu_cpu, *exp_dn_cpu;

#ifndef DF_INFERENCE
    long pre_n, pre_launches;
    size_t bytes;
    float *trace_buf;
    df_layer_fn trace; void *trace_user;
    double prof[P_N], t_last;
    double gpu_pre, gpu_step, gpu_gen;     /* GPU seconds in df_card_prefill, df_card_step, df_card_generate */
    long launches, steps;
    int profile, kprof, dry, n_kt;
    struct { void *fn; const char *tag; size_t threads; int nb; long n; double t, tmin; } kt[512];   /* nb: positions in the launch's pass (0: a step) */
    const char *tag;
    void *f_nop;
    cu_ptr nop_arg;
    struct { void *fn; char name[28]; } kn[128];
    int n_kn;
#endif

    kern k_act32, k_mv, k_mv_q8, k_mv_qk, k_mv_q6, k_mv_iq4, k_mv_deep, k_mv_q8_deep, k_mv_gt1, k_mv_gt2,
         k_rms, k_out_res, k_out_res_q8, k_up_mix, k_up_mix_q6,
         k_finite, k_gdn_conv, k_gdn_ab, k_gdn_norm, k_softmax, k_route,
         k_ffn_out, k_ffn_out_qk8, k_qsa_norm, k_qsa_pool, k_qsa_dot,
         k_qsa_score, k_qsa_rank, k_qsa_cells, k_qsa_logit, k_qsa_val, k_ple_gate, k_ple_conv, k_fwht64;
    cu_ptr xr; /* edition 3: [E] H_64 cur, the routed experts' input, a slot buffer (0 without edition 3 tensors) */
    void *f_gdn_hist_b, *f_ple_hist_b, *f_mvf_b, *f_in_b, *f_mv_split, *f_mv2[5], *f_ffn_out2[2], *f_out_res2;
    void *f_mvc[2], *f_ffx_c, *f_ffd_c;   /* passes of 2 and of 3 or 4 positions (MTP verify): dense rows, picked experts */
    void *f_mvt[4], *f_ffx_t, *f_ffd_t, *f_ffn_cnt_t, *f_ffn_grp_t, *f_ffn_mix_t, *f_up_mix_t, *f_res_t;   /* v0.3.2 tiled pass products */
    cu_ptr cnt, perm, grp, pr; int tile;   /* pr: [hcd] a pass's tiled up or output product, a slot buffer (0 with one slot) */
    /* The recurrent state of every layer (GDN st and cs, the n-gram history ph) in one region, so a
       snapshot of it is one block and goes back in one copy. */
    cu_ptr rec, rec_n;          /* the region; its bytes */
    cu_ptr ck; size_t ck_stride; int *ck_pos, *ck_rpos, n_ck;    /* checkpoints (df_card_keep): the region and each one's position (-1: none) */
    size_t pc_row[7];           /* bytes of a row of kc, vc, ir, ip, ks, vs and is (clayer pc) */
    /* MTP (GRAPH.md "MTP block"; m->mtp): the block is layer n_layer of L */
    int mtp_on, snap_on;        /* the block's caches follow the trunk; the running pass writes snapshots */
    cu_ptr sd;                  /* snapshot b of live address x is at x + sd + b rec_n (df_card_mtp; 0: none) */
    cu_ptr mp;                  /* [hc][2 E] the block's pairs, the input of eh_proj, a slot buffer */
    cu_ptr mh;                  /* [hc][E] the trunk's residual streams at the last fed position */
    cu_ptr mtp_hnorm, mtp_enorm, mtp_head_norm;
    stage_t mtp_eh, mtp_down, mtp_up;
    void *f_copy, *f_mtp_pair;
#ifndef DF_INFERENCE
    df_draft_fn draft; void *draft_user;
#endif
};

#define HEAD_G ((sizeof(df_dev) + 15) & ~(size_t)15)

static cu_ptr room(df_card *c, size_t bytes) {
    (void)c;
    bytes = bytes ? (bytes + 255) & ~(size_t)255 : 256;
    cu_ptr p = dev_alloc(bytes);
    dev_zero(p, bytes);
    DIAG(c->bytes += bytes);
    return p;
}
static cu_ptr floats(df_card *c, size_t n) { return room(c, 4 * n); }
static cu_ptr put(df_card *c, const void *host, size_t bytes) {
    (void)c;
    cu_ptr p = dev_alloc(bytes ? bytes : 1);
    htod(p, host, bytes);
    DIAG(c->bytes += bytes);
    return p;
}
static cu_ptr fvec(df_card *c, const float *v, size_t n) { return v ? put(c, v, 4 * n) : 0; }
/* The next n floats of the recurrent state's region (c->rec), rounded up to 256 bytes as room gives them. */
static cu_ptr carve(df_card *c, size_t *off, size_t n) { cu_ptr p = c->rec + *off; *off += (4 * n + 255) & ~(size_t)255; return p; }

static void place_row(int pl, const uint8_t *in, uint8_t *out) {
    for (int b = 0; b < pl; b++) {
        memcpy(out + 8 * (size_t)b, in + 136 * (size_t)b, 8);
        for (int j = 0; j < 8; j++)
            memcpy(out + 8 * (size_t)pl + 16 * ((size_t)pl * j + b), in + 136 * (size_t)b + 8 + 16 * j, 16);
    }
}

static struct { const df_tensor *t; cu_ptr p; int pl; } seen[2048];
static int n_seen;

static cu_ptr tensor(df_card *c, const df_tensor *t, int pl) {
    for (int i = 0; i < n_seen; i++) if (seen[i].t == t) {
        if (seen[i].pl != pl) refuse("a tensor asked for in two layouts", 0);
        return seen[i].p;
    }
    if (n_seen == 2048) refuse("tensor table full", 0);
    seen[n_seen].t = t; seen[n_seen].pl = pl;
    if (pl) {
        size_t rb = 136 * (size_t)pl;
        long long rows = (long long)(t->bytes / rb), r;
        uint8_t *h = (uint8_t *)xalloc((size_t)rows, rb);
        for (r = 0; r < rows; r++) place_row(pl, t->data + (size_t)r * rb, h + (size_t)r * rb);
        seen[n_seen].p = put(c, h, (size_t)rows * rb);
        free(h);
    } else {
        /* Zero-copy unified memory mapping directly over the GGUF mmap! */
        seen[n_seen].p = dev_zerocopy_ro(t->data, t->bytes);
        DIAG(c->bytes += t->bytes);
    }
    return seen[n_seen++].p;
}

static struct { cu_ptr x, q; int n; } qreg[64];
static int n_qreg;
static size_t qa_used, qa_cap;
static cu_ptr codes_of(df_card *c, cu_ptr x, int n) {
    for (int i = 0; i < n_qreg; i++) if (qreg[i].x == x && qreg[i].n == n) return qreg[i].q;
    size_t need = ((size_t)n + 8 * (size_t)(n / 32) + 255) & ~(size_t)255;
    if (n_qreg == 64 || qa_used + need > qa_cap) refuse("code arena of a slot full", 0);
    qreg[n_qreg].x = x; qreg[n_qreg].n = n; qreg[n_qreg].q = c->g.qa + qa_used;
    qa_used += need;
    return qreg[n_qreg++].q;
}

static int fam(int type) { return type == 13 ? 12 : type == 8 || type == 12 || type == 14 || type == 23 ? type : -1; }
static df_job JB[64];
static int nJ, rowsJ, decode_next, place_next;
static struct { cu_ptr x; int n; } qseen[64];
static int n_qseen, q_carry, q_group;

/* Build a job against either a GGUF tensor or an explicit pre-allocated device address (custom_w != 0). */
static df_job *job_at(df_card *c, const df_tensor *t, cu_ptr custom_w, size_t first_row, int n_in, int n_out, cu_ptr x, cu_ptr y, int post) {
    if (nJ == 64) refuse("job table full", 0);
    df_job *j = &JB[nJ++];
    size_t rb = df_row_bytes(t->type, n_in);
    memset(j, 0, sizeof *j);
    j->x = x; j->y = y;
    if (DF_IS_GT(t->type) && !df_int_covers(t->type, n_in) && !decode_next) refuse("an edition 3 product this backend has no kernel for (GT1_XS and GT2_XS rows of whole blocks only)", 0);   /* L-8 */
    if (!custom_w && t->type != 0 && !df_int_covers(t->type, n_in) && (decode_next || fam(t->type) >= 0)) {
        float *h = (float *)xalloc((size_t)n_out * (size_t)n_in, sizeof(float));
        for (int r = 0; r < n_out; r++) df_row_decode(t->type, t->data + (first_row + (size_t)r) * rb, n_in, h + (size_t)r * (size_t)n_in);
        j->w = put(c, h, 4 * (size_t)n_out * (size_t)n_in);
        free(h);
        j->type = 0; j->rb = 4 * n_in;
    } else {
        j->pl = (!custom_w && place_next && t->type == 23) ? (dptr)(n_in / 256) : 0;
        j->w = (custom_w ? custom_w : tensor(c, t, (int)j->pl)) + first_row * rb;
        j->ws = 0;
        j->type = t->type; j->rb = (int)rb;
    }
    decode_next = place_next = 0;
    j->q0 = -1;
    if (df_int_covers(j->type, n_in)) j->xq = codes_of(c, x, n_in);
    j->n_in = n_in; j->n_out = n_out; j->row0 = rowsJ; j->post = post;
    j->c = c->g.inv_hc;
    rowsJ += n_out;
    return j;
}

static df_job *job(df_card *c, const df_tensor *t, size_t first_row, int n_in, int n_out, cu_ptr x, cu_ptr y, int post) {
    return job_at(c, t, 0, first_row, n_in, n_out, x, y, post);
}

static void second_at(df_card *c, df_job *j, const df_tensor *t, cu_ptr custom_w2, size_t first_row) {
    if (t->type != j->type) refuse("gate and up weights of different storage types", 0);
    j->w2 = (custom_w2 ? custom_w2 : tensor(c, t, (int)j->pl)) + first_row * (size_t)j->rb;
    j->ws2 = 0;
}

static int tile_type(int t) { return t == 8 || t == 12 || t == 13 || t == 14 || t == 23 || t == 1001 || t == 1002; }
static const df_job *jobs_of(const df_card *c, stage_t s) { return (const df_job *)(c->img + (s.jobs - c->slab0)); }
static int fl32(const df_job *j) { return (j->type == 0 || j->type == 30) && !j->pick; }

static stage_t stage(df_card *c, const char *tag, int deep) {
    size_t off = HEAD_G + sizeof(df_job) * (size_t)c->n_jobs;
    stage_t s = {0};
    s.jobs = c->slab0 + off; s.n = nJ; s.rows = rowsJ; s.deep = deep; s.fam = -2; s.ty = -2; s.split = deep && nJ > 0;
    (void)tag;
    DIAG(s.tag = tag);
    if (c->n_jobs + nJ > c->job_cap) refuse("job tables of a slot full", 0);
    if (!q_carry && !q_group) n_qseen = 0;
    q_carry = 0;
    for (int i = 0; i < nJ; i++) {
        int k = 0;
        JB[i].q0 = -1;
        if (!JB[i].xq) continue;
        while (k < n_qseen && !(qseen[k].x == JB[i].x && qseen[k].n == JB[i].n_in)) k++;
        if (k < n_qseen) continue;
        if (n_qseen == 64) refuse("code table of a stage full", 0);
        qseen[n_qseen].x = JB[i].x; qseen[n_qseen].n = JB[i].n_in; n_qseen++;
        JB[i].q0 = s.qw; s.qw += JB[i].n_in / 32;
    }
    memcpy(c->img + off, JB, sizeof(df_job) * (size_t)nJ);
    c->n_jobs += nJ;
    for (int i = 0; i < nJ; i++) {
        if (JB[i].type == 0 && !deep) continue;
        int f = fam(JB[i].type);
        s.fam = s.fam == -2 || s.fam == f ? f : -1;
        s.ty = s.ty == -2 || s.ty == JB[i].type ? JB[i].type : -1;
    }
    if (s.fam == -2) s.fam = -1;
    if (s.ty == -2) s.ty = -1;
    for (int i = 0; i < nJ; i++)
        if (JB[i].type != 8 || JB[i].pick || !JB[i].xq || JB[i].w2 || JB[i].post == DF_POST_SWIGLU || JB[i].n_in % 32 || JB[i].n_in > 8192) s.split = 0;
    for (int i = 0; i < nJ; i++) {
        if (fl32(JB + i)) { s.riders++; s.ftiles += (JB[i].n_out + DF_FR - 1) / DF_FR; }
    }
    s.tile = 1; s.jm = 1;
    for (int i = 0; i < nJ; i++) {
        s.rtiles += (JB[i].n_out + 31) / 32; s.rtiles2 += JB[i].post == DF_POST_SWIGLU ? (JB[i].n_out + 31) / 32 : (JB[i].n_out + 63) / 64;
        s.atiles += (JB[i].n_out + DF_FR - 1) / DF_FR;
        if (fl32(JB + i)) { if (deep) s.tile = 0; continue; }
        int nt = JB[i].n_in / 32;
        if (JB[i].pick || !JB[i].xq || JB[i].n_in % 32 || nt > 256 || !tile_type(JB[i].type)) s.tile = 0;
        while (32 * s.jm < nt) s.jm *= 2;
    }
    if (s.riders == nJ) s.tile = 0;
    nJ = rowsJ = 0;
    return s;
}

static stages_t stages(df_card *c, const char *tag) {
    static df_job all[64];
    stages_t r;
    int n = nJ, used[64] = {0}, key[64], f0 = -1;
    memcpy(all, JB, sizeof(df_job) * (size_t)n);
    r.n = 0;
    if (!q_carry) n_qseen = 0;
    q_carry = 0; q_group = 1;
    for (int i = 0; i < n; i++) if (f0 < 0 && all[i].type != 0) f0 = fam(all[i].type);
    for (int i = 0; i < n; i++) key[i] = all[i].type == 0 ? f0 : fam(all[i].type);
    for (int i = 0; i < n; i++) if (!used[i]) {
        nJ = rowsJ = 0;
        for (int k = i; k < n; k++) if (!used[k] && key[k] == key[i]) {
            used[k] = 1; JB[nJ] = all[k]; JB[nJ].row0 = rowsJ; rowsJ += all[k].n_out; nJ++;
        }
        r.s[r.n++] = stage(c, tag, 0);
    }
    q_group = 0;
    return r;
}

static void *lookup(df_card *c, const char *name, int variant) {
    char symbol[28];
    snprintf(symbol, sizeof symbol, "%s%s", name, variant ? "_b" : "");
    void *fn = kfn(symbol);
#ifndef DF_INFERENCE
    if (c->n_kn == 128) refuse("kernel table full", 0);
    snprintf(c->kn[c->n_kn].name, sizeof c->kn[0].name, "%s", symbol);
    c->kn[c->n_kn++].fn = fn;
#endif
    return fn;
}

static kern kget(df_card *c, const char *name, const unsigned *bx, int twin) {
    kern k = {NULL, NULL, bx, 0};
    k.f = lookup(c, name, 0);
    if (twin >= 1) k.b = lookup(c, name, 1);
    return k;
}

static void slots_up(df_card *c) {
    size_t used = HEAD_G + sizeof(df_job) * (size_t)c->n_jobs, nd = offsetof(df_dev, E) / sizeof(dptr), nj = offsetof(df_job, type) / sizeof(dptr);
    if (getenv("DF_SLAB")) fprintf(stderr, "slab jobs used %d of %d (%zu of %zu bytes)\n", c->n_jobs, c->job_cap, used, (size_t)c->head);
    uint8_t *im = (uint8_t *)xalloc(used, 1);
    for (int b = 0; b < c->n_slot; b++) {
        memcpy(im, c->img, used);
        for (size_t k = 0; k < nd + (size_t)c->n_jobs * nj; k++) {
            uint8_t *q = k < nd ? im + k * sizeof(dptr) : im + HEAD_G + (k - nd) / nj * sizeof(df_job) + (k - nd) % nj * sizeof(dptr);
            dptr v;
            memcpy(&v, q, sizeof v);
            if (v >= c->slab0 && v < c->slab0 + c->slab) { v += (dptr)b * c->slab; memcpy(q, &v, sizeof v); }
        }
        htod(c->slab0 + (cu_ptr)b * c->slab, im, used);
    }
    free(im);
}

df_card *df_card_new(const df_model *m, int n_ctx, const char *ptx_path, char *name, int cap, uint8_t ptx_sha[32]) {
    @autoreleasepool {
        df_card *c = (df_card *)xalloc(1, sizeof *c);
        size_t sn = 0;
        char *src = read_metal_source(ptx_path, &sn);
        (void)sn; (void)ptx_sha;
        if (opt_kv) {
            char *kv = (char *)xalloc(sn + 32, 1);
            snprintf(kv, sn + 32, "#define DF_KV %d\n%s", opt_kv, src);
            free(src); src = kv; sn = strlen(src);
        }
        DIAG(if (ptx_sha) df_sha256(src, sn, ptx_sha));
        open_driver(name, cap);
#ifndef DF_INFERENCE
        if (getenv("DF_TTX")) {   /* DF_TTX bits for the tiles (df_metal.metal): 1, 2, 4, 8, measurements only
                                     (wrong values). The metal_fwd pin is of the file, not of the text with the define */
            char *s2 = (char *)xalloc(sn + 64, 1);
            snprintf(s2, sn + 64, "#define DF_TTX %d\n%s", atoi(getenv("DF_TTX")), src);
            free(src); src = s2;
        }
#endif
        fwd_mod = load_metal_library(src);
        free(src);

        if (m->n_rot != 64 || m->head_dim < 64 || m->head_dim % 32 || m->head_dim > 256 || m->n_head > 8 * m->n_head_kv ||
            m->idx_dim < 64 || m->n_used > 32 || m->n_expert > 256 || m->ssm_state > 32 * DF_GQ || m->ssm_conv_k > 4 ||
            m->kpool > 32 || m->n_head_kv < 1 || m->n_head % m->n_head_kv || m->n_head / m->n_head_kv > DF_QR)
            refuse("model shape outside the card kernels", 0);

        int E = m->n_embd, hc = m->hc, hcd = hc * E, lr = m->hc_lr, hd = m->head_dim, nh = m->n_head, nkv = m->n_head_kv;
        int S = m->ssm_state, kd = S * m->ssm_k_heads, vd = S * m->ssm_v_heads, cd = 2 * kd + vd, U = m->n_used, F = m->n_ff_exp, Fs = m->n_ff_shexp;
        int id = m->idx_dim, ih = m->idx_heads, max_sel = m->idx_top_k + m->kpool, n_pool = n_ctx / m->kpool + 1;
        size_t na = (size_t)cd + vd;
        if (na < (size_t)hcd) na = (size_t)hcd;
        if (na < (size_t)m->n_expert) na = (size_t)m->n_expert;
        c->last_only = opt_last;
        c->m = m; c->n_ctx = n_ctx; c->rope_pos = -1;
        c->tok = (int32_t *)xalloc((size_t)n_ctx, sizeof(int32_t));
        c->rp = (int32_t *)xalloc((size_t)n_ctx * 3, sizeof(int32_t));
        c->host = (float *)host_alloc(sizeof(float) * ((size_t)hcd + (size_t)E + 128 + DF_ST_N));
        c->logits = (float *)host_alloc(sizeof(float) * (size_t)m->n_vocab);

        df_dev *g = &c->g;
#define SLOT_BUFS(X) \
    X(res, (size_t)hcd + (size_t)E + 128 + DF_ST_N) X(xn, hcd) X(lo, lr) X(inj, hc) X(cur, E) X(a, na) X(b, vd > E ? vd : E) X(c, cd) \
    X(g, (size_t)U * F + Fs) X(pick, U) X(pw, U) X(sg, 1) X(qf, (size_t)2 * hd * nh) X(kv, (size_t)hd * nkv * (opt_kv ? 2 : 1) + (opt_kv ? (size_t)id : 0)) X(qh, (size_t)hd * nh) \
    X(qi, (size_t)ih * id) X(att, (size_t)hd * nh) X(cells, max_sel) X(lg, (size_t)nh * max_sel) X(aw, 0) \
    X(sd, (size_t)ih * n_pool) X(score, n_pool) X(beta, m->ssm_v_heads) X(eg, m->ssm_v_heads) X(gated, hcd) X(nrm, hcd) \
    X(logits, c->last_only ? 0 : m->n_vocab) X(injw, hc) X(sel, n_pool) X(qa, qa_floats) X(dn, dn_alias ? 0 : opt_slots > 1 ? (size_t)(U + 1) * E : 1)
        /* dn (a pass's expert down rows) lives only inside the FFN and lg only inside sparse attention, so
           a slot's dn can take lg's bytes when they fit */
        const int dn_alias = opt_slots > 1 && (size_t)(U + 1) * E <= (size_t)nh * max_sel;
        size_t qa_floats = ((size_t)hcd + (size_t)lr + (m->gt ? 3 : 2) * (size_t)E + (size_t)hd * nh + (size_t)cd + (size_t)vd + (size_t)U * F + (size_t)Fs
                            + (m->mtp ? 2 * (size_t)hcd : 0)) / 2 + 64 * ((size_t)U + 24 + (m->mtp ? (size_t)hc : 0));
        n_qreg = 0; qa_used = 0; qa_cap = 4 * qa_floats;
        c->n_slot = opt_slots; c->job_cap = (m->n_layer + m->mtp) * 36 + 8 + (m->mtp ? hc + 2 : 0);
        c->host_all = (float *)host_alloc(sizeof(float) * ((size_t)hcd + (size_t)E + 128 + DF_ST_N) * (size_t)c->n_slot);
        c->host_nx = c->n_slot > 1 ? (float *)host_alloc(sizeof(float) * ((size_t)hcd + (size_t)E + 128 + DF_ST_N) * (size_t)c->n_slot) : NULL;
        c->stage = floats(c, ((size_t)hcd + (size_t)E + 128 + DF_ST_N) * (size_t)c->n_slot);
        c->head = HEAD_G + sizeof(df_job) * (size_t)c->job_cap;
        c->img = (uint8_t *)xalloc(c->head, 1);
        {
            size_t off = (c->head + 255) & ~(size_t)255;
#define X(f, n) g->f = off; off += (4 * (size_t)(n) + 255) & ~(size_t)255;
            SLOT_BUFS(X)
#undef X
            c->xr = m->gt ? off : 0; off += m->gt ? (4 * (size_t)E + 255) & ~(size_t)255 : 0;
            c->mp = m->mtp ? off : 0; off += m->mtp ? (8 * (size_t)hcd + 255) & ~(size_t)255 : 0;
            c->pr = opt_slots > 1 ? off : 0; off += opt_slots > 1 ? (4 * (size_t)hcd + 255) & ~(size_t)255 : 0;
            c->slab = (off + 4095) & ~(size_t)4095;
            if (getenv("DF_SLAB")) {   /* the per-slot bytes, buffer by buffer (a pass holds n_slot of them) */
#define X(f, n) fprintf(stderr, "slab %-8s %10zu\n", #f, 4 * (size_t)(n));
                SLOT_BUFS(X)
#undef X
                fprintf(stderr, "slab jobs+dev %10zu\nslab total %10zu (n_ctx %d, slots %d)\n", (size_t)c->head, (size_t)c->slab, n_ctx, c->n_slot);
            }
            c->slab0 = dev_alloc((size_t)c->n_slot * c->slab);
            dev_zero(c->slab0, (size_t)c->n_slot * c->slab);
            DIAG(c->bytes += (size_t)c->n_slot * c->slab);
#define X(f, n) g->f += c->slab0;
            SLOT_BUFS(X)
#undef X
            g->aw = g->lg;   /* the softmax reads each logit before it writes that weight, lane by lane: in place */
            if (dn_alias) g->dn = g->lg;
            if (m->gt) c->xr += c->slab0;
            if (m->mtp) c->mp += c->slab0;
            if (opt_slots > 1) c->pr += c->slab0;
        }
        g->in = g->res + 4 * (cu_ptr)hcd;
        cu_ptr step_ptr = g->in + 4 * (cu_ptr)(E + 128);
        (void)step_ptr;
        if (c->last_only) g->logits = floats(c, (size_t)m->n_vocab);
        g->flag = room(c, 4);
        g->E = E; g->hc = hc; g->lr = lr; g->n_head = nh; g->n_head_kv = nkv; g->head_dim = hd;
        g->n_expert = m->n_expert; g->n_used = U; g->F = F; g->Fs = Fs;
        g->idx_heads = ih; g->idx_dim = id; g->kpool = m->kpool; g->max_sel = max_sel; g->n_pool = n_pool;
        g->S = S; g->nk = m->ssm_k_heads; g->nvh = m->ssm_v_heads; g->dc = m->ssm_conv_k;
        g->ple_kern = m->ple_kern; g->ple_ngram = m->ple_ngram;
        g->eps = m->eps; g->kq_scale = m->kq_scale; g->expert_scale = m->expert_scale;
        g->inv_hc = 1.0f / (float)hc; g->isn = 1.0f / sqrtf((float)S); g->epsn = m->eps / (float)S;
        g->idx_w = 1.0f / sqrtf((float)id); g->ik = 1.0f / (float)m->kpool; g->isq = 1.0f / sqrtf((float)E);
        c->G = c->slab0;
        {   /* the recurrent state's region: each part rounded up to 256 bytes, as room gives them */
            size_t n = 0;
            for (int il = 0; il < m->n_layer + m->mtp; il++) if (m->recr[il])
                n += ((4 * (size_t)(m->ssm_conv_k - 1) * cd + 255) & ~(size_t)255) + ((4 * (size_t)m->ssm_v_heads * S * S + 255) & ~(size_t)255);
            if (m->ple_layer >= 0) n += (4 * (size_t)((m->ple_kern - 1) * m->ple_ngram) * hcd + 255) & ~(size_t)255;
            c->rec_n = n;
            c->rec = room(c, n);
        }
        size_t rec_off = 0;
        int NL = m->n_layer + m->mtp;   /* the layers on the card: the trunk's, then the MTP block's */

        /* Compute exact backward non-routed-expert reserve per layer so g_wired_bytes stays
         * strictly within g_wire_cap regardless of page rounding or context size. */
        size_t rem_non_exp[DF_MAX_LAYER + 1] = {0};
        size_t head_reserve = m->output->bytes + (m->head_down ? m->head_down->bytes : 0)
                            + (m->head_up ? m->head_up->bytes : 0) + (96ull << 20);
        if (m->mtp) head_reserve += m->mtp_eh->bytes + m->mtp_head_down->bytes + m->mtp_head_up->bytes;
        if (NL > DF_MAX_LAYER) refuse("more layers than DF_MAX_LAYER", 0);
        rem_non_exp[NL] = head_reserve;
        size_t one_exp_layer = 0, all_exp_bytes = 0;
        for (int il = NL - 1; il >= 0; il--) {
            const df_layer *y = &m->L[il];
            size_t lnon = 32768;
            if (!m->recr[il]) lnon += 8ull * (size_t)n_ctx * (size_t)(nkv * hd) + 4ull * (size_t)(n_ctx + n_pool) * (size_t)id;
            else lnon += 4ull * (size_t)m->ssm_v_heads * (size_t)(S * S) + 16ull * (size_t)cd;
            const df_tensor *non_exp[] = {
                y->hc_down_inject[0], y->hc_down[0], y->hc_inject[0], y->hc_up[0],
                y->hc_down_inject[1], y->hc_down[1], y->hc_inject[1], y->hc_up[1],
                y->wq, y->wk, y->wv, y->wo, y->idx_q, y->idx_k,
                y->wqkv_z, y->wqkv, y->wqkv_gate, y->ssm_ba, y->ssm_beta, y->ssm_alpha, y->ssm_out,
                y->ple_key, y->ple_value,
                y->gate_inp, y->gate_shexp, y->up_shexp, y->down_shexp, y->gate_inp_shexp
            };
            for (size_t k = 0; k < sizeof non_exp / sizeof non_exp[0]; k++)
                if (non_exp[k]) lnon += non_exp[k]->bytes + 16384;
            rem_non_exp[il] = rem_non_exp[il + 1] + lnon;

            size_t lexp = (y->gate_up_exps ? y->gate_up_exps->bytes : (y->gate_exps ? y->gate_exps->bytes + y->up_exps->bytes : 0))
                        + (y->down_exps ? y->down_exps->bytes : 0);
            if (lexp > one_exp_layer) one_exp_layer = lexp;
            all_exp_bytes += lexp + 49152;
        }

        int need_spill = (U > 0 && one_exp_layer > 0 && (g_wired_bytes + rem_non_exp[0] + all_exp_bytes > g_wire_cap));
        if (need_spill && m->n_layer > 0) {     /* staging for the largest layer: the MTP block's experts may have other types than the trunk's */
            size_t tg_bytes = 0, tu_bytes = 0, dn_bytes = 0;
            for (int il = 0; il < NL; il++) {
                const df_layer *y = &m->L[il];
                const df_tensor *tg = y->gate_up_exps ? y->gate_up_exps : y->gate_exps;
                if (!tg || !y->down_exps) continue;
                size_t gu = (size_t)m->n_expert * (size_t)F * df_row_bytes(tg->type, E) * (y->gate_up_exps ? 2 : 1);
                size_t up = y->gate_up_exps ? 0 : (size_t)m->n_expert * (size_t)F * df_row_bytes(y->up_exps->type, E);
                size_t dn = (size_t)m->n_expert * (size_t)E * df_row_bytes(y->down_exps->type, F);
                if (gu > tg_bytes) tg_bytes = gu;
                if (up > tu_bytes) tu_bytes = up;
                if (dn > dn_bytes) dn_bytes = dn;
            }
            c->exp_tg_gpu = room(c, tg_bytes);
            c->exp_tg_cpu = mtl_host_ptr(c->exp_tg_gpu, tg_bytes);
            if (tu_bytes) {
                c->exp_tu_gpu = room(c, tu_bytes);
                c->exp_tu_cpu = mtl_host_ptr(c->exp_tu_gpu, tu_bytes);
            }
            c->exp_dn_gpu = room(c, dn_bytes);
            c->exp_dn_cpu = mtl_host_ptr(c->exp_dn_gpu, dn_bytes);
        }

        for (int il = 0; il < NL; il++) {
            const df_layer *y = &m->L[il];
            clayer *L = &c->L[il];
            df_dlayer d;
            g_defer = il == m->n_layer;   /* the MTP block */
            df_job *j;
            memset(&d, 0, sizeof d);
            for (int b = 0; b < 2; b++) {
                L->hc_norm[b] = d.hc_norm[b] = fvec(c, y->hc_norm[b], (size_t)hcd);
                if (y->hc_down_inject[b]) {
                    decode_next = opt_f32_down; job(c, y->hc_down_inject[b], 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
                    decode_next = opt_f32_down; job(c, y->hc_down_inject[b], (size_t)lr, hcd, hc, g->xn, g->inj, DF_POST_SCALE);
                } else {
                    decode_next = opt_f32_down; job(c, y->hc_down[b], 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
                    decode_next = opt_f32_down; job(c, y->hc_inject[b], 0, hcd, hc, g->xn, g->inj, DF_POST_SCALE);
                }
                L->down[b] = stage(c, "down", 1);
                j = job(c, y->hc_up[b], 0, lr, hcd, g->lo, c->pr, DF_POST_GATE); j->aux = g->xn;    /* y: a pass's tiled product (the step's k_up_mix writes none) */
                L->up[b] = stage(c, "up", 0);
            }
            if (!m->recr[il]) {
                d.q_norm = fvec(c, y->q_norm, (size_t)hd); d.k_norm = fvec(c, y->k_norm, (size_t)hd);
                d.idx_q_norm = fvec(c, y->idx_q_norm, (size_t)id); d.idx_k_norm = fvec(c, y->idx_k_norm, (size_t)id);
                const size_t ncv = (size_t)n_ctx * (size_t)(nkv * hd);    /* values of the K cache, and of the V cache */
                if (!opt_kv) { d.kc = floats(c, ncv); d.vc = floats(c, ncv); }
                else {      /* --kv: integer codes (2 bytes a value for 16, else 1) and an exponent byte a run of 32 */
                    d.kc = room(c, (opt_kv == 16 ? 2 : 1) * ncv); d.vc = room(c, (opt_kv == 16 ? 2 : 1) * ncv);
                    d.ks = room(c, ncv / 32); d.vs = room(c, ncv / 32);
                }
                const size_t cb = !opt_kv ? 4 : opt_kv == 16 ? 2 : 1;      /* bytes of a cached value */
                if (!opt_kv) d.ir = floats(c, (size_t)n_ctx * (size_t)id);
                else { d.ir = room(c, cb * (size_t)n_ctx * (size_t)id); d.is = room(c, (size_t)n_ctx * (size_t)id / 32); }
                d.ip = floats(c, (size_t)n_pool * (size_t)id);
                L->pc[0] = d.kc; L->pc[1] = d.vc; L->pc[2] = d.ir; L->pc[3] = d.ip; L->pc[4] = d.ks; L->pc[5] = d.vs; L->pc[6] = d.is;
                c->pc_row[0] = c->pc_row[1] = cb * (size_t)(nkv * hd); c->pc_row[2] = cb * (size_t)id; c->pc_row[3] = 4 * (size_t)id;
                c->pc_row[4] = c->pc_row[5] = opt_kv ? (size_t)(nkv * hd) / 32 : 0; c->pc_row[6] = opt_kv ? (size_t)id / 32 : 0;
                if (opt_kv) { decode_next = 1; job(c, y->idx_k, 0, E, id, g->cur, g->kv + 8 * (cu_ptr)(hd * nkv), DF_POST_NONE); }   /* k_qsa_norm stores it */
                else { decode_next = 1; j = job(c, y->idx_k, 0, E, id, g->cur, d.ir, DF_POST_NONE); j->y_step = id; }
                job(c, y->wq, 0, E, 2 * hd * nh, g->cur, g->qf, DF_POST_NONE);
                job(c, y->wk, 0, E, hd * nkv, g->cur, g->kv, DF_POST_NONE);
                if (opt_kv) job(c, y->wv, 0, E, hd * nkv, g->cur, g->kv + 4 * (cu_ptr)(hd * nkv), DF_POST_NONE);    /* k_qsa_norm stores it */
                else { j = job(c, y->wv, 0, E, hd * nkv, g->cur, d.vc, DF_POST_NONE); j->y_step = nkv * hd; }
                decode_next = 1; job(c, y->idx_q, 0, E, ih * id, g->cur, g->qi, DF_POST_NONE);
                L->attn_in = stages(c, "attn_in");
                job(c, y->wo, 0, hd * nh, E, g->att, c->pr, DF_POST_NONE);     /* y: a pass's tiled product (k_out_res writes none) */
                L->attn_out = stage(c, "attn_out", 0);
            } else {
                int nvh = m->ssm_v_heads;
                cu_ptr dt = fvec(c, y->ssm_dt, (size_t)nvh), sa = fvec(c, y->ssm_a, (size_t)nvh);
                d.ssm_conv = fvec(c, y->ssm_conv, (size_t)m->ssm_conv_k * cd); d.ssm_norm = fvec(c, y->ssm_norm, (size_t)S);
                d.cs = carve(c, &rec_off, (size_t)(m->ssm_conv_k - 1) * (size_t)cd); d.st = carve(c, &rec_off, (size_t)nvh * S * S);
                if (y->wqkv_z) job(c, y->wqkv_z, 0, E, cd + vd, g->cur, g->a, DF_POST_NONE);
                else {
                    job(c, y->wqkv, 0, E, cd, g->cur, g->a, DF_POST_NONE);
                    job(c, y->wqkv_gate, 0, E, vd, g->cur, g->a + 4 * (cu_ptr)cd, DF_POST_NONE);
                }
                const df_tensor *tb = y->ssm_ba ? y->ssm_ba : y->ssm_beta, *ta = y->ssm_ba ? y->ssm_ba : y->ssm_alpha;
                decode_next = 1; job(c, tb, 0, E, nvh, g->cur, g->beta, DF_POST_SIGMOID);
                decode_next = 1; j = job(c, ta, y->ssm_ba ? (size_t)nvh : 0, E, nvh, g->cur, g->eg, DF_POST_DECAY); j->aux = dt; j->aux2 = sa;
                L->attn_in = stages(c, "attn_in");
                job(c, y->ssm_out, 0, vd, E, g->b, c->pr, DF_POST_NONE);
                L->attn_out = stage(c, "attn_out", 0);
            }
            if (il == m->ple_layer) {
                d.ple_norm_key = fvec(c, y->ple_norm_key, (size_t)hcd); d.ple_norm_query = fvec(c, y->ple_norm_query, (size_t)hcd);
                d.ple_norm_conv = fvec(c, y->ple_norm_conv, (size_t)hcd); d.ple_conv = fvec(c, y->ple_conv, (size_t)m->ple_kern * hcd);
                d.ph = carve(c, &rec_off, (size_t)((m->ple_kern - 1) * m->ple_ngram) * (size_t)hcd);
                job(c, y->ple_key, 0, E, hcd, g->in, g->a, DF_POST_NONE);
                job(c, y->ple_value, 0, E, E, g->in, g->b, DF_POST_NONE);
                L->ple_in = stage(c, "ple_in", 0);
            }

            decode_next = 1; job(c, y->gate_inp, 0, E, m->n_expert, g->cur, g->a, DF_POST_NONE);
            j = job(c, y->gate_shexp, 0, E, Fs, g->cur, g->g + 4 * (cu_ptr)(U * F), DF_POST_SWIGLU);
            second_at(c, j, y->up_shexp, 0, 0);
            decode_next = 1; job(c, y->gate_inp_shexp, 0, E, 1, g->cur, g->sg, DF_POST_SIGMOID);
            L->ffn_in = stages(c, "ffn_in");

            size_t lexp = (y->gate_up_exps ? y->gate_up_exps->bytes : (y->gate_exps ? y->gate_exps->bytes + y->up_exps->bytes : 0))
                        + (y->down_exps ? y->down_exps->bytes : 0) + 49152;
            int spill = need_spill && (g_wired_bytes + lexp + rem_non_exp[il + 1] > g_wire_cap);
            L->spill = spill;
            if (spill) {
                c->n_spill++;
                if (y->gate_up_exps) {
                    L->spill_tg = (uint8_t *)xalloc(y->gate_up_exps->bytes, 1);
                    memcpy(L->spill_tg, y->gate_up_exps->data, y->gate_up_exps->bytes);
                    madvise((void *)y->gate_up_exps->data, y->gate_up_exps->bytes, MADV_DONTNEED);
                } else {
                    L->spill_tg = (uint8_t *)xalloc(y->gate_exps->bytes, 1);
                    memcpy(L->spill_tg, y->gate_exps->data, y->gate_exps->bytes);
                    madvise((void *)y->gate_exps->data, y->gate_exps->bytes, MADV_DONTNEED);
                    L->spill_tu = (uint8_t *)xalloc(y->up_exps->bytes, 1);
                    memcpy(L->spill_tu, y->up_exps->data, y->up_exps->bytes);
                    madvise((void *)y->up_exps->data, y->up_exps->bytes, MADV_DONTNEED);
                }
                L->spill_dn = (uint8_t *)xalloc(y->down_exps->bytes, 1);
                memcpy(L->spill_dn, y->down_exps->data, y->down_exps->bytes);
                madvise((void *)y->down_exps->data, y->down_exps->bytes, MADV_DONTNEED);
            }

            for (int a = 0; a < U; a++) {
                const df_tensor *tg = y->gate_up_exps ? y->gate_up_exps : y->gate_exps;
                const df_tensor *tu = y->gate_up_exps ? y->gate_up_exps : y->up_exps;
                int per = y->gate_up_exps ? 2 * F : F;
                place_next = spill ? 0 : opt_place;
                j = job_at(c, tg, spill ? c->exp_tg_gpu : 0, 0, E, F, y->rot_in ? c->xr : g->cur, g->g + 4 * (cu_ptr)(a * F), DF_POST_SWIGLU);
                j->pick = g->pick; j->pick_i = a; j->pick_rows = per;
                second_at(c, j, tu, spill ? (y->gate_up_exps ? c->exp_tg_gpu : c->exp_tu_gpu) : 0, y->gate_up_exps ? (size_t)F : 0);
            }
            q_carry = !y->rot_in;   /* the stage before (ffn_in) read cur, and nothing writes it in between; H_64 cur has codes of its own */
            L->ffn_exp = stage(c, "ffn_exp", 0);
            L->rot_in = y->rot_in; L->rot_mid = y->rot_mid;
            for (int a = 0; a < U; a++) {
                j = job_at(c, y->down_exps, spill ? c->exp_dn_gpu : 0, 0, F, E, g->g + 4 * (cu_ptr)(a * F), 0, DF_POST_NONE);
                j->pick = g->pick; j->pick_i = a; j->pick_rows = E;
            }
            job(c, y->down_shexp, 0, Fs, E, g->g + 4 * (cu_ptr)(U * F), 0, DF_POST_NONE);
            L->down_qk8 = fam(y->down_exps->type) == 12 && y->down_shexp->type == 8;
            L->ffn_down = stage(c, "ffn_down", 0);
            if (opt_slots > 1) {    /* a pass: the shared expert's down product alone, into dn row U (the tiled FFN) */
                q_carry = 1;
                job(c, y->down_shexp, 0, Fs, E, g->g + 4 * (cu_ptr)(U * F), g->dn + 4 * (cu_ptr)U * (cu_ptr)E, DF_POST_NONE);
                L->ffn_shd = stage(c, "ffn_shd", 0);
                const df_job *xj = jobs_of(c, L->ffn_exp), *dj = jobs_of(c, L->ffn_down);
                L->ffn_t = !spill && L->ffn_shd.tile && E % 32 == 0 && F % 32 == 0 && E <= 2048 && F <= 1024 &&
                           tile_type(xj->type) && xj->pick && xj->w2 && tile_type(dj->type) && dj->pick;
            }
            L->L = put(c, &d, sizeof d);
        }

        g_defer = 0;
        c->head_norm = fvec(c, m->head_norm, (size_t)hcd);
        decode_next = opt_f32_down; job(c, m->head_down, 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
        c->head_down = stage(c, "head_down", 1);
        { df_job *j = job(c, m->head_up, 0, lr, hcd, g->lo, c->pr, DF_POST_GATE); j->aux = g->xn; }
        c->head_up = stage(c, "head_up", 0);
        job(c, m->output, 0, E, m->n_vocab, g->cur, g->logits, DF_POST_NONE);
        c->head_out = stage(c, "head_out", 0);
        if (m->mtp) {   /* the MTP block's own products: eh_proj stream by stream, its head mixer; the output is the trunk's */
            g_defer = 1;
            c->mtp_hnorm = fvec(c, m->mtp_hnorm, (size_t)hcd); c->mtp_enorm = fvec(c, m->mtp_enorm, (size_t)E);
            c->mtp_head_norm = fvec(c, m->mtp_head_norm, (size_t)hcd);
            for (int s = 0; s < hc; s++) job(c, m->mtp_eh, 0, 2 * E, E, c->mp + 8 * (cu_ptr)E * (cu_ptr)s, g->res + 4 * (cu_ptr)E * (cu_ptr)s, DF_POST_NONE);
            c->mtp_eh = stage(c, "mtp_eh", 0);
            decode_next = opt_f32_down; job(c, m->mtp_head_down, 0, hcd, lr, g->xn, g->lo, DF_POST_SCALE_SILU);
            c->mtp_down = stage(c, "mtp_head_down", 1);
            { df_job *j = job(c, m->mtp_head_up, 0, lr, hcd, g->lo, c->pr, DF_POST_GATE); j->aux = g->xn; }
            c->mtp_up = stage(c, "mtp_head_up", 0);
            c->mh = floats(c, (size_t)hcd);
            g_defer = 0;
        }

#define K(nm, bx) c->nm = kget(c, #nm, &bx, 1)
        K(k_act32, BXW);
        K(k_mv, BXF); K(k_mv_q8, BXF); K(k_mv_qk, BXF); K(k_mv_q6, BXW); K(k_mv_iq4, BXF);
        K(k_mv_deep, BXD); K(k_mv_q8_deep, BXD); K(k_mv_gt1, BXF); K(k_mv_gt2, BXF);
        if (opt_dec < 0) { const char *e = getenv("DF_DEC"); opt_dec = e && *e ? atoi(e) & 31 : 31; }
        c->f_out_res2 = kget(c, "k_out_res2_q8", &BXF, 0).f;
        c->f_ffn_out2[0] = kget(c, "k_ffn_out2", &BXF, 0).f; c->f_ffn_out2[1] = kget(c, "k_ffn_out2_qk8", &BXF, 0).f;
        {
            static const char *const mv2[5] = {"k_mv2_q8", "k_mv2_qk", "k_mv2_q6", "k_mv2_gt1", "k_mv2_gt2"};
            for (int i = 0; i < 5; i++) c->f_mv2[i] = kget(c, mv2[i], &BXF, 0).f;
        }
        c->f_mv_split = kget(c, "k_mv_q8_split", &BXW, 0).f;
        if (!fits(c->f_mv_split, 256)) opt_dec &= ~1;
        K(k_out_res, BXF); K(k_out_res_q8, BXF); K(k_ffn_out, BXF); K(k_ffn_out_qk8, BXF);
        K(k_rms, BXW); K(k_up_mix, BXW); K(k_up_mix_q6, BXW); K(k_finite, BXW);
        K(k_gdn_conv, BXW); K(k_gdn_ab, BXW);
        c->k_gdn_norm = kget(c, "k_gdn_norm_code", &BXW, 1);
        c->k_route = kget(c, "k_route_group", &BXW, 1);
        K(k_softmax, BXW); K(k_qsa_norm, BXW); K(k_qsa_pool, BXW); K(k_qsa_dot, BXW);
        K(k_qsa_score, BXW); K(k_qsa_rank, BXW); K(k_qsa_cells, BXW);
        K(k_qsa_logit, BXW);
        c->k_qsa_val = kget(c, "k_qsa_val4", &BXW, 1);
        K(k_ple_gate, BXW);
        if (m->gt) K(k_fwht64, BXW);
        c->k_ple_conv = kget(c, "k_ple_conv", &BXW, 1);
#undef K
        c->f_ple_hist_b = kget(c, "k_ple_hist_b", &BXW, 0).f;
        c->f_in_b = kget(c, "k_in_b", &BXW, 0).f;
        c->f_gdn_hist_b = kget(c, "k_gdn_hist_b", &BXW, 0).f;
        c->f_mvf_b = kget(c, "k_mvf_b", &BXW, 0).f;
        if (opt_tile < 0) { const char *e = getenv("DF_TILE"); opt_tile = e && *e ? atoi(e) & 15 : 15; }
        if (opt_tile && c->n_slot > 1) {
            static const char *const mvt[4] = {"k_mvt1", "k_mvt2", "k_mvt4", "k_mvt8"};
            int ok = 1;
            for (int i = 0; i < 4; i++) { c->f_mvt[i] = kget(c, mvt[i], &BXW, 0).f; ok &= fits(c->f_mvt[i], 128); }
            c->f_mvc[0] = kget(c, "k_mvc2", &BXW, 0).f; c->f_mvc[1] = kget(c, "k_mvc4", &BXW, 0).f;
            c->f_ffx_c = kget(c, "k_ffx_c", &BXW, 0).f; c->f_ffd_c = kget(c, "k_ffd_c", &BXW, 0).f;
            c->f_ffx_t = kget(c, "k_ffx_t2", &BXW, 0).f; c->f_ffd_t = kget(c, "k_ffd_t1", &BXW, 0).f;
            ok &= fits(c->f_ffx_t, 128) && fits(c->f_ffd_t, 128);
            c->f_ffn_cnt_t = kget(c, "k_ffn_cnt_t", &BXW, 0).f; c->f_ffn_grp_t = kget(c, "k_ffn_grp_t", &BXW, 0).f;
            c->f_ffn_mix_t = kget(c, "k_ffn_mix_t", &BXW, 0).f;
            c->f_up_mix_t = kget(c, "k_up_mix_t", &BXW, 0).f; c->f_res_t = kget(c, "k_res_t", &BXW, 0).f;
            c->tile = ok ? opt_tile : 0;
            if (ok && U > 0) {
                size_t groups = ((size_t)c->n_slot * (size_t)U + 31) / 32 + (size_t)m->n_expert;
                c->cnt = room(c, 4 * 33 * (size_t)m->n_expert); c->perm = room(c, 4 * (size_t)c->n_slot * (size_t)U);
                c->grp = room(c, 12 * groups);
            }
        }
        if (m->mtp) { c->f_copy = kget(c, "k_copy", &BXW, 0).f; c->f_mtp_pair = kget(c, "k_mtp_pair_b", &BXW, 0).f; }

        memcpy(c->img, g, sizeof *g);
        slots_up(c);
        mtl_commit_residency();
        wait_all();
        c->k_mv_deep.bar = fits(c->k_mv_deep.f, BX32W);
        c->k_mv_q8_deep.bar = fits(c->k_mv_q8_deep.f, BX32W);
        c->k_up_mix.bar = fits(c->k_up_mix.f, BX32W);
        c->k_up_mix_q6.bar = fits(c->k_up_mix_q6.f, BX32W);
        return c;
    }
}

void df_card_free(df_card *c) {
    if (!c) return;
    pre_drop();
    wait_all();
    DIAG(free(c->trace_buf));
    if (c->m) {
        for (int il = 0; il < c->m->n_layer + c->m->mtp; il++) {
            free(c->L[il].spill_tg);
            free(c->L[il].spill_tu);
            free(c->L[il].spill_dn);
        }
    }
    free(c->tok); free(c->rp); free(c->img); free(c->host); free(c->logits); free(c->host_all); free(c->host_nx); free(c);
    n_seen = n_qreg = 0;
}

float *df_card_logits(df_card *c) { return c->logits; }

#ifndef DF_INFERENCE
void df_card_trace(df_card *c, df_layer_fn fn, void *user) {
    if (fn && !c->trace_buf) c->trace_buf = (float *)xalloc((size_t)c->g.hc * (size_t)c->g.E, sizeof(float));
    c->trace = fn; c->trace_user = user;
}
void df_card_profile(df_card *c, int on) { c->profile = on; }
int df_card_regs(int n) { opt_regs = n; return n < 0 || n > 255; }
int df_card_tensor_on(const df_card *c, uint8_t sha[32]) { (void)c; (void)sha; return 0; }
void df_card_kernel_times(df_card *c, int on) { c->kprof = on; }
int df_card_dry(df_card *c, const char *probe_ptx) {
    (void)probe_ptx;
    c->f_nop = kfn("p_nop");
    c->nop_arg = room(c, 64);
    c->dry = 1;
    return 0;
}
#endif

int df_card_options(int block, int block_wide, int block_deep, int f32_down, int par, int fuse) {
    if (block < 32 || block > 1024 || block % 32 || block_deep < 32 || block_deep > 1024 || block_deep % 32) return 1;
    if (block_wide < 32 || block_wide > 512 || block_wide % 32) return 1;
    BXF = (unsigned)block; BXW = (unsigned)block_wide; BXD = (unsigned)block_deep;
    opt_f32_down = f32_down; opt_par = 1; (void)par; opt_fuse = fuse;
    g_want_concurrent = 1;
    return 0;
}
int df_card_slots(int n) {
    if (n < 1 || n > 1024) return 1;
    opt_slots = n; opt_last = 0;
    return 0;
}
int df_card_last_slots(int n) {
    if (n < 1 || n > 2048) return 1;
    opt_slots = n; opt_last = 1;
    return 0;
}
int df_card_kv(int fmt) { opt_kv = fmt; return fmt != 0 && fmt != 16 && fmt != 8 && fmt != 3; }
int df_card_place(int on) { opt_place = on != 0; return on != 0 && on != 1; }
int df_card_tensor(int on) { if (on != 0 && on != 1) return 1; opt_tensor = on; return 0; }
/* Metal batches all launches of a step into a single MTLComputeCommandEncoder automatically. */
int df_card_graph(df_card *c, int on) { (void)c; (void)on; return 0; }

/* ---- Launch Schedule ---- */

static cu_ptr at(const df_card *c, cu_ptr p) { return p + c->so; }

static void fire(df_card *c, void *fn, size_t threads, unsigned bx, void **p) {
    c->qx = 0;
#ifndef DF_INFERENCE
    c->launches++;
    const char *tag = c->tag;
    void *np[] = {&c->nop_arg};
    void *real = fn;
    if (c->dry) { fn = c->f_nop; p = np; }
    c->tag = NULL;
    if (c->kprof) {
        int i = 0;
        wait_all();
        double t0 = g_gpu_s;   /* the launch alone in a command buffer: its GPU time, not the host's wait */
        go(fn, threads, bx, p);
        wait_all();
        double t = g_gpu_s - t0;
        for (; i < c->n_kt; i++) if (c->kt[i].fn == real && c->kt[i].threads == threads && c->kt[i].tag == tag && c->kt[i].nb == c->nb) break;
        if (i == 512) return;
        if (i == c->n_kt) { c->kt[i].fn = real; c->kt[i].threads = threads; c->kt[i].tag = tag; c->kt[i].nb = c->nb; c->kt[i].tmin = t; c->n_kt++; }
        c->kt[i].n++; c->kt[i].t += t;
        if (t < c->kt[i].tmin) c->kt[i].tmin = t;
        return;
    }
#endif
    go(fn, threads, bx, p);
}

static void kick(df_card *c, kern k, size_t threads, void **p, int np) {
    void *a[12];
    int per = (int)((threads + 31) / 32 * 32);
    if (!c->nb) { fire(c, k.f, threads, *k.bx, p); return; }
    if ((threads + 31) / 32 * 32 * (size_t)c->nb > 0x7FFFFFFFu) refuse("a prefill launch of more than 2^31 threads", 0);
    memcpy(a, p, sizeof(void *) * (size_t)np);
    a[np] = &per; a[np + 1] = &c->nb; a[np + 2] = &c->slab;
    fire(c, k.b, (size_t)per * (size_t)c->nb, *k.bx < BXP ? BXP : *k.bx, a);
}

static void kick_f(df_card *c, int tiles, void **p) {
    int per = tiles * 32, ng = (c->nb + DF_FP - 1) / DF_FP;
    void *a[] = {p[0], p[1], p[2], &per, &c->nb, &c->slab};
    if ((size_t)per * (size_t)ng > 0x7FFFFFFFu) refuse("a prefill launch of more than 2^31 threads", 0);
    fire(c, c->f_mvf_b, (size_t)per * (size_t)ng, 256, a);
}

static cu_ptr made(const df_card *c, int which, cu_ptr x, int n) {
    if (c->nb || !(opt_fuse & which) || n % 32) return 0;
    for (int i = 0; i < n_qreg; i++) if (qreg[i].x == x && qreg[i].n == n) return at(c, qreg[i].q);
    return 0;
}
static void wrote(df_card *c, cu_ptr xq, cu_ptr x, int n) { c->qx = xq ? x : 0; c->qn = n; }

static void codes(df_card *c, stage_t s) {
    cu_ptr jobs = at(c, s.jobs);
    void *a[] = {&jobs, &s.n};
    if (!s.qw) return;
    if (c->qx && s.qw == c->qn / 32) {
        const df_job *j = jobs_of(c, s);
        int k = 0;
        while (j[k].q0 < 0) k++;
        if (j[k].x == c->qx && j[k].n_in == c->qn) return;
    }
    DIAG(c->tag = "codes");
    kick(c, c->k_act32, (size_t)s.qw * 32, a, 2);
}

/* DF_MVC (default 3): bit 1 dense products of passes of at most 4 positions by k_mvc2/k_mvc4, bit 2 their
   picked experts by k_ffx_c/k_ffd_c; 0 = tiles for small passes too. On the M4 a D 2 verify pass is ~3.2
   plain steps: these kernels are latency-bound per position, like the step's. */
static int mvc_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DF_MVC"); v = e && *e ? atoi(e) : 3; }
    return v;
}

/* A pass: the stage's coded jobs through the tile kernel (64 rows for k_mvt2 and k_mvt4, else 32, by 32 slots a threadgroup), its
   binary32 rows through k_mvf_b over every job's tiles (it leaves the coded ones). */
static void mv_tiled(df_card *c, stage_t s, cu_ptr jobs, cu_ptr pp) {
    int nct = (c->nb + 31) / 32, k = s.jm <= 1 ? 0 : s.jm == 2 ? 1 : s.jm == 4 ? 2 : 3;
    void *a[] = {&jobs, &s.n, &pp, &c->nb, &c->slab};
    DIAG(c->tag = s.tag);
    if (c->nb <= 4 && (mvc_on() & 1)) fire(c, c->f_mvc[c->nb > 2], (size_t)s.rows * 32, 64, a);
    else fire(c, c->f_mvt[k], (size_t)(k == 1 || k == 2 ? s.rtiles2 : s.rtiles) * (size_t)nct * 128, 128, a);
    if (s.riders) { void *f[] = {&jobs, &s.n, &pp}; kick_f(c, s.atiles, f); }
}

static void mv_only(df_card *c, stage_t s, int at_pos) {
    const df_job *j = jobs_of(c, s);
    cu_ptr step_base = c->g.in + 4 * (cu_ptr)(c->g.E + 128);
    cu_ptr jobs = at(c, s.jobs), pp = at(c, step_base + 4 * (cu_ptr)(at_pos ? DF_ST_POS : DF_ST_ZERO)), xq = 0;
    void *a[] = {&jobs, &s.n, &pp, &xq, (void *)&j->n_out};
    if (c->nb && (c->tile & 1) && s.tile) { mv_tiled(c, s, jobs, pp); return; }
    kern k = s.deep ? (s.fam == 8 ? c->k_mv_q8_deep : c->k_mv_deep)
                    : s.fam == 8 ? c->k_mv_q8 : s.fam == 12 ? c->k_mv_qk : s.fam == 14 ? c->k_mv_q6 : s.fam == 23 ? c->k_mv_iq4 : c->k_mv;
    DIAG(c->tag = s.tag);
    if (!s.deep && (opt_dec & 2) && (s.ty == 1001 || s.ty == 1002)) k = s.ty == 1001 ? c->k_mv_gt1 : c->k_mv_gt2;
    if (!s.deep && !c->nb && (opt_dec & 4) && s.rows >= 2048) {
        const int t = s.ty == 1001 ? 3 : s.ty == 1002 ? 4 : s.fam == 8 ? 0 : s.fam == 12 ? 1 : s.fam == 14 ? 2 : -1;
        if (t >= 0) {
            void *b[] = {&jobs, &s.n, &pp};
            fire(c, c->f_mv2[t], (size_t)(s.rows + 1) / 2 * 32, *k.bx, b);
            return;
        }
    }
    if (s.deep && !c->nb) {
        if (k.bar && !at_pos) xq = made(c, 2, j->y, j->n_out);
        if (!xq && s.split && (opt_dec & 1)) {
            void *b[] = {&jobs, &s.n, &pp};
            fire(c, c->f_mv_split, (size_t)s.rows * 256, 256, b);
            wrote(c, 0, j->y, j->n_out);
            return;
        }
        if (xq) k.bx = &BX32W;
        kick(c, k, (size_t)s.rows * 32, a, 5);
        wrote(c, xq, j->y, j->n_out);
        return;
    }
    if (c->nb && !s.deep && s.riders == s.n) kick_f(c, s.ftiles, a);
    else kick(c, k, (size_t)s.rows * 32, a, s.deep ? 5 : 3);
}

static void mv(df_card *c, stage_t s, int at_pos) { codes(c, s); mv_only(c, s, at_pos); }

static void mvs(df_card *c, const stages_t *s, int at_pos) {
    int group = opt_par && s->n > 1;
    for (int i = 0; i < s->n; i++) codes(c, s->s[i]);
    if (group) {
        ensure_encoder();
        if (g_need_barrier) { [g_enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; g_need_barrier = 0; }
        g_in_par_group = 1;
    }
    for (int i = 0; i < s->n; i++) mv_only(c, s->s[i], at_pos);
    if (group) {
        g_in_par_group = 0;
        g_need_barrier = 1;
    }
}

#ifndef DF_INFERENCE
static void mark(df_card *c, int what) {
    if (!c->profile) return;
    wait_all();
    double t = now_s();
    c->prof[what] += t - c->t_last; c->t_last = t;
}
#endif

static void rms(df_card *c, cu_ptr wn) {
    const df_dev *g = &c->g;
    cu_ptr G = at(c, c->G), xq = g->E % 32 ? 0 : made(c, 1, g->xn, g->hc * g->E);
    int n = g->hc * g->E, W = xq ? g->E / 32 : DF_RMS_W;
    void *a[] = {&G, &wn, &xq, &n, &W};
    kick(c, c->k_rms, (size_t)g->hc * (size_t)W * 32, a, 5);
    wrote(c, xq, g->xn, n);
}

static void out_res(df_card *c, stage_t s) {
    cu_ptr G = at(c, c->G), jobs = at(c, s.jobs);
    void *a[] = {&G, &jobs};
    if (s.n != 1 || s.rows != c->g.E) refuse("attention output stage is not one product of n_embd rows", 0);
    codes(c, s);
    if (c->nb && (c->tile & 8) && s.tile && jobs_of(c, s)->y) {    /* a pass: the product into pr by tiles, then each slot's streams */
        cu_ptr P = at(c, c->pr);
        void *r[] = {&G, &c->nb, &c->slab, &P};
        mv_only(c, s, 0);
        DIAG(c->tag = "res_t");
        fire(c, c->f_res_t, (size_t)c->nb * (size_t)c->g.E, BXW, r);
        return;
    }
    DIAG(c->tag = s.tag);
    if (!c->nb && s.fam == 8 && (opt_dec & 16)) fire(c, c->f_out_res2, (size_t)(s.rows + 1) / 2 * 32, BXF, a);
    else kick(c, s.fam == 8 ? c->k_out_res_q8 : c->k_out_res, (size_t)s.rows * 32, a, 2);
}

static void hc_mix(df_card *c, stage_t down, stage_t up) {
    const df_dev *g = &c->g;
    kern k = up.fam == 14 && g->lr <= 512 ? c->k_up_mix_q6 : c->k_up_mix;
    cu_ptr G = at(c, c->G), jobs = at(c, up.jobs), xq = 0;
    void *a[] = {&G, &jobs, &xq};
    mv(c, down, 0);
    codes(c, up);
    if (c->nb && (c->tile & 4) && up.tile && up.n == 1 && jobs_of(c, up)->y) {    /* a pass: the gated product into pr by tiles, then each slot's mix */
        cu_ptr P = at(c, c->pr);
        void *u[] = {&G, &c->nb, &c->slab, &P};
        mv_only(c, up, 0);
        DIAG(c->tag = "up_mix_t");
        fire(c, c->f_up_mix_t, (size_t)c->nb * (size_t)g->E, BXW, u);
        mark(c, P_HC);
        return;
    }
    DIAG(c->tag = up.tag);
    if (k.bar) xq = made(c, 4, g->cur, g->E);
    if (xq) k.bx = &BX32W;
    kick(c, k, (size_t)g->E * 32, a, 3);
    wrote(c, xq, g->cur, g->E);
    mark(c, P_HC);
}

static void linear(df_card *c, clayer *L) {
    const df_dev *g = &c->g;
    cu_ptr G = at(c, c->G);
    void *a[] = {&G, &L->L};
    mvs(c, &L->attn_in, 0);
    kick(c, c->k_gdn_conv, (size_t)(2 * g->nk + g->nvh) * 32, a, 2);
    if (c->nb) {    /* a pass: the history moves once, after every position's conv; one launch takes each state row through the positions in order */
        cu_ptr sd = c->snap_on ? c->sd : 0;
        void *h[] = {&G, &L->L, &c->nb, &c->slab, &sd, &c->rec_n};
        fire(c, c->f_gdn_hist_b, (size_t)(2 * g->nk + g->nvh) * g->S, BXW, h);
        fire(c, c->k_gdn_ab.b, (size_t)g->nvh * (size_t)((g->S + DF_GR - 1) / DF_GR) * 32, 256, h);
    } else kick(c, c->k_gdn_ab, (size_t)g->nvh * g->S * 32, a, 2);

    const df_job *out = jobs_of(c, L->attn_out);
    const int vd = g->nvh * g->S;
    cu_ptr xq = (opt_fuse & 1) && !(g->S % 32) && out->x == g->b && out->n_in == vd &&
                L->attn_out.qw == vd / 32 && out->q0 == 0 ? out->xq : 0;
    void *norm[] = {&G, &L->L, &xq};
    kick(c, c->k_gdn_norm, (size_t)(xq ? vd / 32 : g->nvh) * 32, norm, 3);
    wrote(c, xq, g->b, vd);
    out_res(c, L->attn_out);
    mark(c, P_LINEAR);
}

static int pools_of(const df_model *m, int p) { return (p + 1) / m->kpool; }
static int selects(const df_model *m, int p) { return pools_of(m, p) > m->idx_top_k / m->kpool; }
static int keep_of(const df_model *m, int p) { return selects(m, p) ? m->idx_top_k / m->kpool * m->kpool + (p + 1) % m->kpool : p + 1; }

static void sparse(df_card *c, clayer *L) {
    const df_model *m = c->m; const df_dev *g = &c->g;
    int n = c->nb ? c->nb : 1, p0 = c->pos, keep = 0;
    cu_ptr G = at(c, c->G), step_base = g->in + 4 * (cu_ptr)(g->E + 128);
    void *a[] = {&G, &L->L};
    mvs(c, &L->attn_in, 1);
    kick(c, c->k_qsa_norm, (size_t)(g->n_head_kv + g->n_head + g->idx_heads) * 32, a, 2);
    kick(c, c->k_qsa_pool, 32, a, 2);
    mark(c, P_SPARSE);
    if (selects(m, p0 + n - 1)) {
        size_t grid = (size_t)pools_of(m, p0 + n - 1);
        kick(c, c->k_qsa_dot, (size_t)g->idx_heads * grid * 32, a, 2);
        kick(c, c->k_qsa_score, grid, a, 1);
        kick(c, c->k_qsa_rank, grid * 32, a, 1);
        kick(c, c->k_qsa_cells, grid * 32, a, 1);
        mark(c, P_SELECT);
    }
    for (int b = 0; b < n; b++) if (keep_of(m, p0 + b) > keep) keep = keep_of(m, p0 + b);
    {
        cu_ptr lg = at(c, g->lg), aw = at(c, g->aw), np = at(c, step_base + 4 * (cu_ptr)DF_ST_KEEP);
        int nh = g->n_head, stride = g->max_sel;
        void *s[] = {&lg, &aw, &np, &nh, &stride};
        int hw = c->nb ? g->n_head_kv : nh;
        if (c->nb) {
            static const unsigned bx256 = 256;
            kern kl = c->k_qsa_logit;
            kl.bx = &bx256;
            kick(c, kl, (size_t)hw * (size_t)((keep + 31) / 32) * 32, a, 2);
        } else {
            kick(c, c->k_qsa_logit, (size_t)hw * (size_t)keep * 32, a, 2);
        }
        kick(c, c->k_softmax, (size_t)nh * 32, s, 5);
        const int elements = c->nb ? 8 : 4;
        size_t groups = c->nb ? (size_t)hw * ((nh / hw + DF_VR - 1) / DF_VR) : (size_t)nh;
        kick(c, c->k_qsa_val, groups * (g->head_dim / elements) * 32, a, 2);
    }
    out_res(c, L->attn_out);
    mark(c, P_SPARSE);
}

/* Stage only the active routed experts (8 in decode; unique union in prefill) from mmap into the
 * permanently-wired GPU staging buffer for spillover layers on <= 24 GB unified-memory Macs. */
static void stage_spill_experts(df_card *c, int il) {
    const df_model *m = c->m;
    const clayer *L = &c->L[il];
    const df_dev *g = &c->g;
    int n = c->nb ? c->nb : 1, U = g->n_used, F = g->F, E = g->E;
    uint8_t used[256] = {0};
    wait_all();
    for (int b = 0; b < n; b++) {
        const int32_t *pk = (const int32_t *)mtl_host_ptr(at(c, g->pick) + (cu_ptr)b * c->slab, 4 * (size_t)U);
        for (int a = 0; a < U; a++) {
            int e = pk[a];
            if (e >= 0 && e < m->n_expert) used[e] = 1;
        }
    }
    const df_layer *y = &m->L[il];     /* this layer's own types: the MTP block's may differ from the trunk's */
    int fused = y->gate_up_exps != NULL;
    size_t gu_sz = (size_t)F * df_row_bytes((fused ? y->gate_up_exps : y->gate_exps)->type, E);
    size_t up_sz = fused ? 0 : (size_t)F * df_row_bytes(y->up_exps->type, E);
    size_t dn_sz = (size_t)E * df_row_bytes(y->down_exps->type, F);
    for (int e = 0; e < m->n_expert; e++) {
        if (!used[e]) continue;
        if (fused) {
            memcpy(c->exp_tg_cpu + (size_t)e * 2 * gu_sz, L->spill_tg + (size_t)e * 2 * gu_sz, 2 * gu_sz);
        } else {
            memcpy(c->exp_tg_cpu + (size_t)e * gu_sz, L->spill_tg + (size_t)e * gu_sz, gu_sz);
            memcpy(c->exp_tu_cpu + (size_t)e * up_sz, L->spill_tu + (size_t)e * up_sz, up_sz);
        }
        memcpy(c->exp_dn_cpu + (size_t)e * dn_sz, L->spill_dn + (size_t)e * dn_sz, dn_sz);
    }
}

/* Edition 3, L-5b: y = (1/8) H_64 x on n elements (y may be x). The launch writes no codes, and
   the next stage that reads y codes it again. */
static void fwht(df_card *c, cu_ptr x, cu_ptr y, int n) {
    void *a[] = {&x, &y, &n};
    DIAG(c->tag = "fwht64");
    kick(c, c->k_fwht64, (size_t)(n / 64) * 32, a, 3);
    wrote(c, 0, 0, 0);
}

static void ffn(df_card *c, clayer *L, int il) {
    const df_dev *g = &c->g;
    cu_ptr step_base = g->in + 4 * (cu_ptr)(g->E + 128);
    cu_ptr G = at(c, c->G), lg = at(c, g->a), np = at(c, step_base + 4 * (cu_ptr)DF_ST_NEXP), jobs = at(c, L->ffn_down.jobs);
    void *r[] = {&G, &lg, &np}, *o[] = {&G, &jobs};
    mvs(c, &L->ffn_in, 0);
    const int per_warp = c->nb ? 8 : 1;
    kick(c, c->k_route, (size_t)((g->n_expert + per_warp - 1) / per_warp) * 32, r, 3);
    if (c->nb && (c->tile & 2) && L->ffn_t) {     /* a pass: the (position, pick) pairs expert by expert, a tile of an expert's rows for up to 32 of them */
        int gmax = (c->nb * g->n_used + 31) / 32 + g->n_expert;
        cu_ptr xj = at(c, L->ffn_exp.jobs);
        void *n1[] = {&G, &c->cnt, &c->nb, &c->slab};
        void *n2[] = {&G, &c->cnt, &c->perm, &c->grp, &c->nb, &c->slab, &gmax};
        void *x[] = {&xj, &G, &c->perm, &c->grp, &gmax, &c->slab};
        void *d[] = {&jobs, &G, &c->perm, &c->grp, &gmax, &c->slab};
        void *mx[] = {&G, &c->nb, &c->slab};
        DIAG(c->tag = "ffn_grp");
        fire(c, c->f_ffn_cnt_t, (size_t)g->n_expert * 32, BXW, n1);
        fire(c, c->f_ffn_grp_t, (size_t)g->n_expert * 32, BXW, n2);
        if (L->rot_in) fwht(c, at(c, g->cur), at(c, c->xr), g->E);
        codes(c, L->ffn_exp);
        DIAG(c->tag = L->ffn_exp.tag);
        const int small = c->nb <= 4 && (mvc_on() & 2), gs = c->nb * g->n_used < gmax ? c->nb * g->n_used : gmax;   /* small: at most nb U groups (a pair each at worst), within the gmax records k_ffn_grp_t writes */
        void *xs[] = {&xj, &G, &c->perm, &c->grp, (void *)&gs, &c->slab}, *ds[] = {&jobs, &G, &c->perm, &c->grp, (void *)&gs, &c->slab};
        if (small) fire(c, c->f_ffx_c, (size_t)gs * (size_t)g->F * 32, 64, xs);
        else fire(c, c->f_ffx_t, (size_t)gmax * (size_t)((g->F + 31) / 32) * 128, 128, x);
        if (L->rot_mid) fwht(c, at(c, g->g), at(c, g->g), g->n_used * g->F);
        codes(c, L->ffn_down);
        DIAG(c->tag = L->ffn_down.tag);
        if (small) fire(c, c->f_ffd_c, (size_t)gs * (size_t)g->E * 32, 64, ds);
        else fire(c, c->f_ffd_t, (size_t)gmax * (size_t)((g->E + 31) / 32) * 128, 128, d);
        mv_only(c, L->ffn_shd, 0);
        DIAG(c->tag = "ffn_mix");
        fire(c, c->f_ffn_mix_t, (size_t)c->nb * (size_t)g->E, BXW, mx);
        mark(c, P_FFN);
        return;
    }
    if (L->spill) stage_spill_experts(c, il);
    if (L->rot_in) fwht(c, at(c, g->cur), at(c, c->xr), g->E);
    mv(c, L->ffn_exp, 0);
    if (L->rot_mid) fwht(c, at(c, g->g), at(c, g->g), g->n_used * g->F);
    codes(c, L->ffn_down);
    DIAG(c->tag = L->ffn_down.tag);
    const int qk8 = L->down_qk8 && g->F <= 512 && g->Fs <= 512;
    if (!c->nb && (opt_dec & 8)) fire(c, c->f_ffn_out2[qk8], (size_t)(g->E + 1) / 2 * 32, BXF, o);
    else kick(c, qk8 ? c->k_ffn_out_qk8 : c->k_ffn_out, (size_t)g->E * 32, o, 2);
    mark(c, P_FFN);
}

/* Layer il, for the position of a step or the positions of a prefill pass (il = n_layer: the MTP block's layer). */
static void one_layer(df_card *c, int il) {
    const df_model *m = c->m;
    int hcd = m->hc * m->n_embd;
    {
        clayer *L = &c->L[il];
        if (il == m->ple_layer) {
            cu_ptr G = at(c, c->G);
            void *q[] = {&G, &L->L};
            mv(c, L->ple_in, 0);
            kick(c, c->k_ple_gate, (size_t)m->hc * 32, q, 2);
            kick(c, c->k_ple_conv, (size_t)hcd, q, 2);
            if (c->nb) {    /* a pass: the conv's history moves once, after every position's conv */
                cu_ptr sd = c->snap_on ? c->sd : 0;
                void *h[] = {&G, &L->L, &c->nb, &c->slab, &sd, &c->rec_n};
                fire(c, c->f_ple_hist_b, (size_t)hcd, BXW, h);
            }
            mark(c, P_NGRAM);
        }
        rms(c, L->hc_norm[0]);
        hc_mix(c, L->down[0], L->up[0]);
        if (m->recr[il]) linear(c, L); else sparse(c, L);
        rms(c, L->hc_norm[1]);
        hc_mix(c, L->down[1], L->up[1]);
        ffn(c, L, il);
#ifndef DF_INFERENCE
        if (c->trace && il < m->n_layer) {
            int n = c->nb ? c->nb : 1;
            wait_all();
            for (int b = 0; b < n; b++) {
                dtoh(c->trace_buf, c->g.res + c->so + (cu_ptr)b * c->slab, 4 * (size_t)hcd);
                c->trace(c->trace_user, c->pos + b, il, c->trace_buf, hcd);
            }
            if (c->profile) c->t_last = now_s();
        }
#endif
    }
}
/* Every layer of the trunk. */
static void layers(df_card *c) {
    for (int il = 0; il < c->m->n_layer; il++) one_layer(c, il);
}
/* A head: its mixer, then the shared output product (the trunk's, or the MTP block's own mixer). */
static void head_with(df_card *c, cu_ptr norm, stage_t down, stage_t up) {
    rms(c, norm);
    hc_mix(c, down, up);
    mv(c, c->head_out, 0);
}
static void head(df_card *c) { head_with(c, c->head_norm, c->head_down, c->head_up); }

/* ---- MTP (GRAPH.md "MTP block") ---- */

/* y = x, n words. */
static void copy(df_card *c, cu_ptr y, cu_ptr x, size_t n) {
    int k = (int)n;
    void *a[] = {&y, &x, &k};
    DIAG(c->tag = "copy");
    fire(c, c->f_copy, n, BXW, a);
}
/* The recurrent state as it was after position b of the last pass that wrote snapshots. */
static void restore(df_card *c, int b) { copy(c, c->rec, c->rec + c->sd + (cu_ptr)b * c->rec_n, c->rec_n / 4); }

/* The RoPE tables of cell p at its position c->rp[p] (and of its pool, at its first cell's, when p
   closes one) into rope[128]. Nonzero on refusal. */
static int rope_of(const df_card *c, int p, float *rope) {
    const df_model *m = c->m;
    int kp = m->kpool;
    const int32_t *q = c->rp + 3 * (size_t)p, *f = c->rp + 3 * (size_t)(p - kp + 1);
    if (df_rope_table3(m, q[0], q[1], q[2], rope, rope + 32)) return 1;
    return (p + 1) % kp == 0 && df_rope_table3(m, f[0], f[1], f[2], rope + 64, rope + 96);
}
/* The same kept in c->rope, by cell and positions: a step computes those of the next cell (as text)
   while the GPU works. */
static int rope_tables(df_card *c, int p) {
    int kp = c->m->kpool, q[6];
    memcpy(q, c->rp + 3 * (size_t)p, sizeof(int) * 3);
    if ((p + 1) % kp == 0) memcpy(q + 3, c->rp + 3 * (size_t)(p - kp + 1), sizeof(int) * 3); else q[3] = q[4] = q[5] = -1;
    if (c->rope_pos == p && !memcmp(q, c->rope_q, sizeof q)) return c->rope_bad;
    c->rope_pos = p; memcpy(c->rope_q, q, sizeof q);
    c->rope_bad = rope_of(c, p, c->rope);
    return c->rope_bad;
}
static void text_cells(df_card *c, int p, int n, int r) {    /* cells p .. p + n - 1 take text positions r .. */
    for (int t = 0; t < n; t++) { int32_t *q = c->rp + 3 * (size_t)(p + t); q[0] = q[1] = q[2] = r + t; }
}

/* The tail of a slot's n-gram input (in) for position p: the RoPE tables, the step integers.
   Nonzero on refusal. A step takes the tables from the card's cache (rope_tables); the positions of
   a pass compute their own. */
static int pos_in(df_card *c, int p, float *in, int pass) {
    const df_model *m = c->m;
    int E = m->n_embd;
    float rope[128] = {0.0f};
    int *st = (int *)(in + E + 128);
    if (pass) {
        if (rope_of(c, p, rope)) return 1;
        memcpy(in + E, rope, sizeof rope);
    } else {
        if (rope_tables(c, p)) return 1;
        memcpy(in + E, c->rope, sizeof c->rope);
    }
    memset(st, 0, sizeof(int) * DF_ST_N);
    st[DF_ST_POS] = p; st[DF_ST_KEEP] = keep_of(m, p); st[DF_ST_IDENT] = !selects(m, p); st[DF_ST_NEXP] = m->n_expert; st[DF_ST_NV] = pools_of(m, p);
    return 0;
}
/* A step's n-gram rows (df_ple_rows' addresses) read once on all cores first: the table is mapped, not
   wired, so a cold row is a page fault on the model's disk; the faults then overlap instead of running in
   turn. Only a prefetch: df_ple_rows forms the values. DF_PLE_TOUCH=0 = off. */
static void ple_touch(const df_model *m, const int32_t *tok, int p) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DF_PLE_TOUCH"); on = e && *e ? atoi(e) : 1; }
    if (!on || m->ple_layer < 0) return;
    const int ng = m->ple_ngram, pg = m->ple_per_gram, nh = (ng - 1) * pg;
    if (nh < 2 || nh > DF_MAX_PLE_HEADS) return;
    int64_t ctxt[8];
    ctxt[0] = tok[p];
    for (int s = 1, cut = 0; s < ng; s++) {
        int64_t t = (cut || p - s < 0) ? -1 : tok[p - s];
        cut = cut || t < 0 || t == m->ple_eos;
        ctxt[s] = cut ? m->ple_eos : t;
    }
    const size_t rb = df_row_bytes(m->ple_table->type, m->ple_head_dim);
    const uint8_t *rows[DF_MAX_PLE_HEADS], **rp = rows;
    for (int n = 2; n <= ng; n++) {
        uint64_t mixed = (uint64_t)ctxt[0] * m->ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctxt[j] * m->ple_mult[j];
        for (int g = 0; g < pg; g++) {
            const int h = (n - 2) * pg + g;
            rows[h] = m->ple_table->data + (size_t)(mixed % m->ple_vocab[h] + m->ple_off[h]) * rb;
        }
    }
    dispatch_apply((size_t)nh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h) {
        volatile const uint8_t *r = rp[h];
        (void)r[0]; (void)r[rb - 1];
    });
}
/* The input row of cell p: the picture's row while df_card_feed_picture feeds it, else its token's. */
static void row_in(const df_card *c, int p, float *h) {
    const df_model *m = c->m;
    int E = m->n_embd;
    size_t rb = df_row_bytes(m->tok_embd->type, E);
    if (c->pic && p >= c->pic_p0 && p < c->pic_p0 + c->pic_n) memcpy(h, c->pic + (size_t)(p - c->pic_p0) * (size_t)E, sizeof(float) * (size_t)E);
    else df_row_decode(m->tok_embd->type, m->tok_embd->data + (size_t)c->tok[p] * rb, E, h);
}
/* The host part of position p (its token is in c->tok), into h: the token row in every stream, the
   n-gram rows, then pos_in. */
static int host_in(df_card *c, int p, float *h, int pass) {
    const df_model *m = c->m;
    int E = m->n_embd, hc = m->hc, hcd = hc * E;
    if (!pass) ple_touch(m, c->tok, p);
    row_in(c, p, h);
    for (int s = 1; s < hc; s++) memcpy(h + s * E, h, sizeof(float) * (size_t)E);
    if (m->ple_layer >= 0) df_ple_rows(m, c->tok, p, h + hcd);
    return pos_in(c, p, h + hcd, pass);
}
/* The host part of MTP index i (its pair's token, the cell i + 1), into the layout of a slot's n-gram
   input: the token row (a picture cell's row) where the n-gram rows go (the block has none), then pos_in at i. */
static int host_mtp(df_card *c, int i, int32_t token, float *in) {
    const df_model *m = c->m;
    size_t rb = df_row_bytes(m->tok_embd->type, m->n_embd);
    if (c->pic && i + 1 >= c->pic_p0 && i + 1 < c->pic_p0 + c->pic_n) row_in(c, i + 1, in);
    else df_row_decode(m->tok_embd->type, m->tok_embd->data + (size_t)token * rb, m->n_embd, in);
    return pos_in(c, i, in, 1);
}
/* The host parts of n slots into host_all (nw floats each), the slots on the cores at once (each
   slot's part reads only the model and the tokens). tok: 0 for pass positions c->pos + b (host_in),
   else the MTP pairs, slot b at index i0 + b with token tok[b] (host_mtp). Nonzero on refusal. */
static int host_all_at(df_card *c, int n, int nw, int i0, const int32_t *tok, int p0, float *h) {
    __block int bad = 0;
    void (^part)(size_t) = ^(size_t b) {
        float *o = h + b * (size_t)nw;
        int r = tok ? host_mtp(c, i0 + (int)b, tok[b], o) : host_in(c, p0 + (int)b, o, 1);
        if (r) __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
    };
    if (n < 4) for (int b = 0; b < n; b++) part((size_t)b);
    else dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), part);
    return bad;
}
static int host_all_in(df_card *c, int n, int nw, int i0, const int32_t *tok) { return host_all_at(c, n, nw, i0, tok, c->pos, c->host_all); }
/* The MTP host parts of the c->nb positions of the running launches (a step: one), indices i0 ..
   with tokens tok[0] ..: into the slots' n-gram inputs. Nonzero on refusal. */
static int mtp_in(df_card *c, int i0, const int32_t *tok) {
    int nw = c->m->n_embd + 128 + DF_ST_N, n = c->nb ? c->nb : 1, bad = 0;
    cu_ptr in = c->g.in;
    void *a[] = {&c->stage, &in, &nw, &n, &c->slab};
    (void)bad;
    if (host_all_in(c, n, nw, i0, tok)) return 1;
    htod(c->stage, c->host_all, 4 * (size_t)nw * (size_t)n);
    fire(c, c->f_in_b, (size_t)nw * (size_t)n, BXW, a);
    return 0;
}
/* The MTP block at indices i0 .. on the c->nb positions of the running launches (a step: one; slot
   0 first), their token rows in place (mtp_in): each pair from the residual streams `back` slots
   before (mh for a slot before the first), eh_proj into the streams, then layer n_layer at those
   indices. keep >= 0: the trunk's streams of slot keep go to mh once the pairs have read it. */
static void mtp_block(df_card *c, int i0, int back, int keep) {
    const df_model *m = c->m;
    int W = DF_RMS_W, per = 32 * W, n = c->nb ? c->nb : 1, p0 = c->pos, hcd = m->hc * m->n_embd;
    cu_ptr mp = c->mp;
    void *a[] = {&c->G, &c->mtp_hnorm, &c->mtp_enorm, &c->mh, &mp, &back, &W, &per, &n, &c->slab};
    DIAG(c->tag = "mtp_pair");
    fire(c, c->f_mtp_pair, (size_t)per * (size_t)n, BXW, a);
    if (keep >= 0) copy(c, c->mh, c->g.res + (cu_ptr)keep * c->slab, (size_t)hcd);
    mv(c, c->mtp_eh, 0);
    c->pos = i0;
    one_layer(c, m->n_layer);
    c->pos = p0;
    { void *f[] = {&c->G}; kick(c, c->k_finite, (size_t)hcd, f, 1); }
}

/* The launches of one step at c->pos, after host_in. */
static void step_encode(df_card *c, int logits) {
    const df_dev *g = &c->g;
    layers(c);
    if (logits) head(c);
    if (c->m->mtp) copy(c, c->mh, g->res, (size_t)c->m->hc * (size_t)c->m->n_embd);
    { void *a[] = {&c->G}; kick(c, c->k_finite, (size_t)c->m->hc * (size_t)c->m->n_embd, a, 1); }
}
/* A step may be encoded ahead: no MTP block, no host work between launches (profile, kernel times, a dry
   run, a trace, experts staged on the host), one position, DF_PRE not 0. */
static int pre_ok(const df_card *c) {
    if (opt_pre < 0) { const char *e = getenv("DF_PRE"); opt_pre = !(e && *e && atoi(e) == 0); }
    if (!opt_pre || c->mtp_on || c->nb || c->bad) return 0;
#ifndef DF_INFERENCE
    if (c->profile || c->kprof || c->dry || c->trace) return 0;
#endif
    for (int il = 0; il < c->m->n_layer + c->m->mtp; il++) if (c->L[il].spill) return 0;
    return 1;
}

#ifndef DF_INFERENCE
/* DF_STEP_T: a step's mean host times (input, logits out, the caller between steps), printed every 64 steps.
   m3's caller time is its own logits digests (sha256 of every step's logits), which its tok/s leaves out. */
static void step_t(int what, double t) {   /* what: 0 host input (counts the step), 1 logits out, 2 the caller's time since the last step returned */
    static int on = -1; static double sum[3]; static long n;
    if (on < 0) on = getenv("DF_STEP_T") != NULL;
    if (!on) return;
    sum[what] += t;
    if (!what && ++n % 64 == 0)
        fprintf(stderr, "steps %ld: host input %.3f ms, logits out %.3f ms, caller %.3f ms a step\n", n,
                1e3 * sum[0] / (double)n, 1e3 * sum[1] / (double)n, 1e3 * sum[2] / (double)n);
}
static double g_step_ret;   /* when the last step returned */
#endif
/* A step's logits to the caller, copied and checked in parts on all cores. Nonzero if any is not finite. */
static int logits_out(float *dst, cu_ptr src, size_t n) {
    if (g_enc || g_cb) cu_wait();
    const float *sp = (const float *)mtl_host_ptr(src, 4 * n);
    __block int bad = 0;
    const size_t parts = 8, per = (n + parts - 1) / parts;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t a = i * per, b = a + per < n ? a + per : n;
        if (a < b) {
            memcpy(dst + a, sp + a, sizeof(float) * (b - a));
            if (df_nonfinite(dst + a, b - a)) __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
        }
    });
    return bad;
}

int df_card_step(df_card *c, int32_t token, float *logits) {
    @autoreleasepool {
        const df_model *m = c->m; const df_dev *g = &c->g;
        int E = m->n_embd, hcd = m->hc * E, p = c->pos, flag = 0;
        const double g0 = g_gpu_s; (void)g0;
        if (c->bad || token < 0 || token >= m->n_vocab || p >= c->n_ctx) return c->bad = 1;
        DIAG(if (c->profile) c->t_last = now_s());
        c->tok[p] = token;
        text_cells(c, p, 1, c->rpos);
        if (c->mtp_on && p > 0) {       /* the MTP block's caches at index p - 1: the pair (trunk streams at p - 1, this token) */
            if (mtp_in(c, p - 1, &token)) return c->bad = 1;
            mtp_block(c, p - 1, 1, -1);
        }
        const int ahead = g_pre_cb && g_pre_c == c && g_pre_pos == p && g_pre_lg == (logits != NULL) && !g_enc && !g_cb;
        id<MTLCommandBuffer> pre = ahead ? g_pre_cb : nil;
        pre_drop();
#ifndef DF_INFERENCE
        const double th0 = now_s();
        if (g_step_ret > 0.0) step_t(2, th0 - g_step_ret);
#endif
        if (host_in(c, p, c->host, 0)) return c->bad = 1;
        DIAG(step_t(0, now_s() - th0));
        htod(g->res, c->host, 4 * ((size_t)hcd + (size_t)E + 128 + DF_ST_N));
        mark(c, P_IO);

        if (pre) g_cb = pre;
        else step_encode(c, logits != NULL);

        /* Commit; while the GPU runs it, the next position's RoPE tables and (when allowed) its encode. */
        if (g_enc) { [g_enc endEncoding]; g_enc = nil; }
        if (g_cb) {
            id<MTLCommandBuffer> cur = g_cb;
            [cur commit];
            g_cb = nil;
            if (p + 1 < c->n_ctx) { text_cells(c, p + 1, 1, c->rpos + 1); rope_tables(c, p + 1); }    /* the next cell's tables (as text) */
            if (p + 1 < c->n_ctx && pre_ok(c)) {
                c->pos = p + 1;
                g_pre_encoding = 1;
                step_encode(c, logits != NULL);
                g_pre_encoding = 0;
                c->pos = p;
                if (g_enc) { [g_enc endEncoding]; g_enc = nil; }
                g_pre_cb = g_cb; g_pre_c = c; g_pre_pos = p + 1; g_pre_lg = logits != NULL;
                g_cb = nil;
            }
            [cur waitUntilCompleted];
            if (cur.status != MTLCommandBufferStatusCompleted) {
                const char *msg = cur.error ? [[cur.error localizedDescription] UTF8String] : "command buffer failed";
                refuse(msg, (int)cur.status);
            }
            g_gpu_s += cur.GPUEndTime - cur.GPUStartTime;
        }
        g_need_barrier = 0;
        mark(c, P_HEAD);

        dtoh(&flag, g->flag, 4);
        if (flag) return c->bad = 1;
        if (logits) {
#ifndef DF_INFERENCE
            const double tl0 = now_s();
#endif
            if (logits_out(logits, g->logits, (size_t)m->n_vocab)) return c->bad = 1;
            DIAG(step_t(1, now_s() - tl0));
        }
        mark(c, P_IO);
        c->pos++; c->rpos++; DIAG(c->steps++); DIAG(c->gpu_step += g_gpu_s - g0);
        DIAG(g_step_ret = now_s());
        return 0;
    }
}

static int pass_size(const df_model *m, int pos, int n) {
    if (selects(m, pos + n - 1)) {
        size_t warps = (size_t)m->idx_heads * (size_t)pools_of(m, pos + n - 1);
        if (warps) {
            size_t fit = (0x7FFFFFFFu / 32) / warps;
            if (fit < (size_t)n) return fit ? (int)fit : 1;
        }
    }
    return n;
}

/* DF_NX (default 1): form the next pass's host parts while the GPU runs the current pass; 0 = in turn. */
static int opt_nx(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DF_NX"); v = e && *e ? atoi(e) : 1; }
    return v;
}

/* T cells from c->pos, their tokens and RoPE positions already in c->tok and c->rp (and picture rows
   in c->pic), so the next pass's host parts formed during a pass (host_nx) read them too. */
static int prefill_core(df_card *c, int T, int from, df_logits_fn fn, void *user) {
    pre_drop();
    @autoreleasepool {
        const df_model *m = c->m; const df_dev *g = &c->g;
        int E = m->n_embd, hcd = m->hc * E, flag = 0;
        const double g0 = g_gpu_s; (void)g0;
        int nx_n = 0, nx_pos = -1;
        for (int t0 = 0, n; t0 < T; t0 += n) {
            int w0;
#ifndef DF_INFERENCE
            long l0 = c->launches;
            if (c->profile) c->t_last = now_s();
            static int pass_t = -1;
            if (pass_t < 0) pass_t = getenv("DF_PASS_T") != NULL;   /* per pass: host input, encode + run, GPU, logits (wall ms) */
            const double tp0 = now_s(), gp0 = g_gpu_s;
            double tp1 = tp0, tp2 = tp0;
#endif
            n = pass_size(m, c->pos, T - t0 < c->n_slot ? T - t0 : c->n_slot);
            w0 = !fn ? n : from > t0 ? from - t0 : 0;
            {
                int nw = hcd + E + 128 + DF_ST_N, bad = 0, b;
                cu_ptr res = g->res;
                void *a[] = {&c->stage, &res, &nw, &n, &c->slab};
                (void)b;
                if (nx_n == n && nx_pos == c->pos) { float *h = c->host_all; c->host_all = c->host_nx; c->host_nx = h; }   /* formed during the last pass */
                else bad = host_all_in(c, n, nw, 0, 0);
                nx_n = 0;
                if (bad) return c->bad = 1;
                htod(c->stage, c->host_all, 4 * (size_t)nw * (size_t)n);
                fire(c, c->f_in_b, (size_t)nw * (size_t)n, BXW, a);
            }
            mark(c, P_IO);
            DIAG(tp1 = now_s());
            c->nb = n;
            layers(c);
            { void *a[] = {&c->G}; kick(c, c->k_finite, (size_t)hcd, a, 1); }
            if (w0 < n) { c->so = (cu_ptr)w0 * c->slab; c->nb = n - w0; head(c); }
            c->so = 0;
            if (m->mtp) {   /* the MTP block's caches at indices q - 1 for the pass's positions q: pairs (trunk streams at q - 1, token q); then mh */
                int back = c->pos > 0, k = n - !back;
                if (c->mtp_on && k > 0) {
                    c->nb = k;
                    if (mtp_in(c, c->pos - back, c->tok + c->pos + !back)) return c->bad = 1;
                    mtp_block(c, c->pos - back, back, n - 1);
                } else copy(c, c->mh, g->res + (cu_ptr)(n - 1) * c->slab, (size_t)hcd);
            }
            c->nb = 0;
            if (c->host_nx && opt_nx() && t0 + n < T) {   /* the next pass's host parts while the GPU runs this one */
                const int pn = c->pos + n, rem = T - t0 - n;
                cu_commit();
                nx_n = pass_size(m, pn, rem < c->n_slot ? rem : c->n_slot); nx_pos = pn;
                if (host_all_at(c, nx_n, hcd + E + 128 + DF_ST_N, 0, 0, pn, c->host_nx)) nx_n = 0;
            }
            wait_all();
            DIAG(tp2 = now_s());
            mark(c, P_HEAD);
            dtoh(&flag, g->flag, 4);
            if (flag) return c->bad = 1;
            for (int b = w0; b < n; b++) {
                dtoh(c->logits, g->logits + (c->last_only ? 0 : (cu_ptr)b * c->slab), 4 * (size_t)m->n_vocab);
                if (df_nonfinite(c->logits, (size_t)m->n_vocab)) return c->bad = 1;
                fn(user, c->pos + b, c->logits);
            }
            mark(c, P_IO);
            c->pos += n;
#ifndef DF_INFERENCE
            if (pass_t) fprintf(stderr, "pass at %d, %d positions: host in %.1f ms, encode + run %.1f ms (GPU %.1f), logits %.1f ms\n", c->pos - n, n,
                                1e3 * (tp1 - tp0), 1e3 * (tp2 - tp1), 1e3 * (g_gpu_s - gp0), 1e3 * (now_s() - tp2));
            c->pre_n += n;
            c->pre_launches += c->launches - l0; c->launches = l0;
#endif
        }
        DIAG(c->gpu_pre += g_gpu_s - g0);
        return 0;
    }
}
int df_card_prefill(df_card *c, const int32_t *tok, int T, int from, df_logits_fn fn, void *user) {
    const df_model *m = c->m;
    if (c->bad || T < 0 || T > c->n_ctx - c->pos) return c->bad = 1;
    if (c->last_only && fn && T > 1 && from < T - 1) return c->bad = 1;
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= m->n_vocab) return c->bad = 1;
    memcpy(c->tok + c->pos, tok, sizeof(int32_t) * (size_t)T);
    text_cells(c, c->pos, T, c->rpos);
    if (prefill_core(c, T, from, fn, user)) return c->bad = 1;
    c->rpos += T;
    return 0;
}
/* df_feed_picture on the card: the cells' rows in place of token rows, their positions [t, y, x]. */
int df_card_feed_picture(df_card *c, const float *rows, int nx, int ny, df_logits_fn fn, void *user) {
    const df_model *m = c->m;
    int p0 = c->pos, r = c->rpos, T, bad;
    if (c->bad || !rows || nx < 1 || ny < 1 || nx > c->n_ctx || ny > c->n_ctx || (long)nx * ny > c->n_ctx - p0 ||
        r > (1 << 24) - (nx > ny ? nx : ny) - 1) return c->bad = 1;
    T = nx * ny;
    if (c->last_only && fn && T > 1) return c->bad = 1;
    if (df_nonfinite(rows, (size_t)T * (size_t)m->n_embd)) return c->bad = 1;
    for (int t = 0; t < T; t++) {
        int32_t *q = c->rp + 3 * (size_t)(p0 + t);
        c->tok[p0 + t] = (int32_t)m->ple_img;
        q[0] = r; q[1] = r + t / nx; q[2] = r + t % nx;
    }
    c->pic = rows; c->pic_p0 = p0; c->pic_n = T;
    bad = prefill_core(c, T, 0, fn, user);
    c->pic = NULL; c->pic_n = 0;
    if (bad) return c->bad = 1;
    c->rpos = r + (nx > ny ? nx : ny);
    return 0;
}

int df_card_pos(const df_card *c) { return c->pos; }
int df_card_rpos(const df_card *c) { return c->rpos; }
void df_card_reset(df_card *c) {
    pre_drop();
    if (c->rec_n) dev_zero(c->rec, (size_t)c->rec_n);
    dev_zero(c->g.flag, 4);                 /* a refused pass's mark goes with it */
    c->pos = 0; c->rpos = 0; c->bad = 0;
}

/* ---- checkpoints (df_ctx_keep): the recurrent region and the trunk's last residual streams ---- */

int df_card_keep(df_card *c, int n) {
    if (n < 1 || n > 4096 || c->ck_pos) return 1;
    if (!c->f_copy) c->f_copy = kget(c, "k_copy", &BXW, 0).f;
    c->ck_stride = ((size_t)c->rec_n + (c->mh ? 4 * (size_t)c->g.hc * (size_t)c->g.E : 0) + 255) & ~(size_t)255;
    c->ck_pos = (int *)xalloc((size_t)n * 2, sizeof(int));
    c->ck_rpos = c->ck_pos + n;
    for (int i = 0; i < n; i++) c->ck_pos[i] = -1;
    c->ck = room(c, (size_t)n * c->ck_stride);
    c->n_ck = n;
    return 0;
}
static void ck_copy(df_card *c, int slot, int out) {
    cu_ptr q = c->ck + (cu_ptr)slot * c->ck_stride;
    if (c->rec_n) { if (out) copy(c, q, c->rec, (size_t)c->rec_n / 4); else copy(c, c->rec, q, (size_t)c->rec_n / 4); }
    if (c->mh) { if (out) copy(c, q + c->rec_n, c->mh, (size_t)c->g.hc * (size_t)c->g.E); else copy(c, c->mh, q + c->rec_n, (size_t)c->g.hc * (size_t)c->g.E); }
}
int df_card_save(df_card *c, int slot) {
    if (c->bad || slot < 0 || slot >= c->n_ck) return 1;
    ck_copy(c, slot, 1);
    c->ck_pos[slot] = c->pos; c->ck_rpos[slot] = c->rpos;
    return 0;
}
int df_card_back(df_card *c, int slot) {
    pre_drop();
    if (slot < 0 || slot >= c->n_ck || c->ck_pos[slot] < 0) return 1;
    ck_copy(c, slot, 0);
    dev_zero(c->g.flag, 4);
    c->pos = c->ck_pos[slot]; c->rpos = c->ck_rpos[slot]; c->bad = 0;
    return 0;
}

/* ---- stash (df_run): a conversation set aside in host memory, as a checkpoint and the caches before it ---- */

static size_t stash_pools(const df_card *c, int pos) { return (size_t)(pos / c->m->kpool + 1); }
size_t df_card_stash_bytes(const df_card *c, int pos) {
    size_t n = c->ck_stride;
    for (int il = 0; il < c->m->n_layer; il++)        /* the trunk's: plain steps leave the MTP layer's unread */
        if (c->L[il].pc[0]) n += (size_t)pos * (c->pc_row[0] + c->pc_row[1] + c->pc_row[2] + c->pc_row[4] + c->pc_row[5] + c->pc_row[6]) + stash_pools(c, pos) * c->pc_row[3];
    return n + sizeof(int32_t) * (3 * (size_t)pos + 1);     /* then the cells' RoPE positions and the next text position */
}
/* The caches of positions [from, pos) (pools from from's on) between the card and h, laid out for pos. */
static uint8_t *stash_caches(df_card *c, uint8_t *h, int from, int pos, int out) {
    for (int il = 0; il < c->m->n_layer; il++) {
        const clayer *L = &c->L[il];
        if (!L->pc[0]) continue;
        for (int k = 0; k < 7; k++) {
            if (!c->pc_row[k]) continue;
            size_t row = c->pc_row[k], a = k != 3 ? (size_t)from : (size_t)(from / c->m->kpool), b = k != 3 ? (size_t)pos : stash_pools(c, pos);
            if (b > a) {
                if (out) dtoh(h + a * row, L->pc[k] + (cu_ptr)(a * row), (b - a) * row);
                else htod(L->pc[k] + (cu_ptr)(a * row), h + a * row, (b - a) * row);
            }
            h += b * row;
        }
    }
    return h;
}
int df_card_stash_out(df_card *c, int slot, void *host) {
    if (slot < 0 || slot >= c->n_ck || c->ck_pos[slot] < 0) return 1;
    wait_all();
    dtoh(host, c->ck + (cu_ptr)slot * c->ck_stride, c->ck_stride);
    int pos = c->ck_pos[slot];
    uint8_t *t = stash_caches(c, (uint8_t *)host + c->ck_stride, 0, pos, 1);
    memcpy(t, c->rp, sizeof(int32_t) * 3 * (size_t)pos);
    memcpy(t + sizeof(int32_t) * 3 * (size_t)pos, &c->ck_rpos[slot], sizeof(int32_t));
    return 0;
}
void df_card_bind(df_card *c) { (void)c; }
int df_card_stash_in(df_card *c, const void *host, const int32_t *ids, int from, int pos) {
    pre_drop();
    const uint8_t *h = (const uint8_t *)host;
    if (pos < 1 || pos > c->n_ctx || from < 0 || from > pos || !c->ck_pos) return 1;
    wait_all();
    memcpy(c->tok + from, ids + from, sizeof(int32_t) * (size_t)(pos - from));    /* the n-gram rows read them */
    if (c->rec_n) htod(c->rec, h, (size_t)c->rec_n);
    if (c->mh) htod(c->mh, h + c->rec_n, 4 * (size_t)c->g.hc * (size_t)c->g.E);
    const uint8_t *t = stash_caches(c, (uint8_t *)h + c->ck_stride, from, pos, 0);
    memcpy(c->rp + 3 * (size_t)from, t + sizeof(int32_t) * 3 * (size_t)from, sizeof(int32_t) * 3 * (size_t)(pos - from));
    memcpy(&c->rpos, t + sizeof(int32_t) * 3 * (size_t)pos, sizeof(int32_t));
    dev_zero(c->g.flag, 4);
    c->pos = pos; c->bad = 0;
    return 0;
}

/* ---- generation with MTP drafts ---- */

int df_card_mtp(df_card *c, int on) {
    pre_drop();
    if (!on) { c->mtp_on = 0; return 0; }
    if (!c->m->mtp) return 1;
    mtl_wire_deferred();
    if (!c->sd) c->sd = room(c, (size_t)DF_MTP_MAX * (size_t)c->rec_n) - c->rec;     /* a snapshot per draft */
    c->mtp_on = 1;
    return 0;
}
#ifndef DF_INFERENCE
void df_card_draft(df_card *c, df_draft_fn fn, void *user) { c->draft = fn; c->draft_user = user; }
#endif

/* L-7: the largest value, the lower id on a tie. */
static int32_t argmax(const float *lg, int n) {
    int32_t best = 0;
    for (int j = 1; j < n; j++) if (lg[j] > lg[best]) best = j;
    return best;
}
/* The logits of slot b into lg; nonzero if one is not finite (L-1). */
static int logits_of(df_card *c, int b, float *lg) {
    size_t V = (size_t)c->m->n_vocab;
    dtoh(lg, c->g.logits + (cu_ptr)b * c->slab, 4 * V);
    return df_nonfinite(lg, V);
}
static int flagged(df_card *c) {
    int flag = 0;
    wait_all();
    dtoh(&flag, c->g.flag, 4);
    return flag;
}

/* df_generate on the card, the same bytes (df_model.c), and the same schedule as the CUDA backend
   (df_card.c). A cycle at position p, y not yet fed: the block at index p - 1 on (mh, y) gives
   draft 1 and writes the block's caches there for good; each further draft is the block on its own
   streams and the draft before. Then one pass of the trunk on y and the drafts with a snapshot
   after each position but the last; the prefix the trunk itself picks is kept, and the state goes
   back to the snapshot after it. Last, the block's caches at the kept indices p .. p + a - 1, and
   mh = the trunk's streams at p + a. Cells the drafts wrote past those are written again before
   anything reads them, as in the CPU pass. */
int df_card_generate(df_card *c, int32_t y0, int n, int D, df_pick_fn fn, void *user, int32_t *next, df_mtp_stats *st) {
    @autoreleasepool {
        const df_model *m = c->m; const df_dev *g = &c->g;
        int E = m->n_embd, hcd = m->hc * E, V = m->n_vocab, nw = hcd + E + 128 + DF_ST_N, done = 0;
        const double g0 = g_gpu_s; (void)g0;
#ifndef DF_INFERENCE
        const double s0 = c->gpu_step;     /* a pass with no drafts is a df_card_step: its time is the generation's */
#endif
        if (c->bad || n < 0 || D < 0 || D > DF_MTP_MAX || y0 < 0 || y0 >= V || c->pos + n > c->n_ctx) return c->bad = 1;
        if (D > 0 && (!c->mtp_on || c->last_only || c->n_slot < D + 1)) return c->bad = 1;
        float *lg = (float *)xalloc((size_t)(D + 1) * (size_t)V, sizeof(float));
        int32_t y = y0, tok[DF_MTP_MAX + 1];
        for (int fed = 0; fed < n && !done && !c->bad;) {
            int p = c->pos, Dc = n - fed - 1 < D ? n - fed - 1 : D, a = 0;
            if (p == 0 || pass_size(m, p, Dc + 1) < Dc + 1) Dc = 0;     /* no trunk state yet to seed a draft */
            tok[0] = y;
            text_cells(c, p, Dc + 1, c->rpos);     /* the drafts' cells; the trunk pass writes the same */
            if (!Dc) {
                if (df_card_step(c, y, lg)) break;
            } else {
                c->nb = 0; c->so = 0;
                for (int d = 1; d <= Dc; d++) {
                    if (mtp_in(c, p + d - 2, tok + d - 1)) { c->bad = 1; break; }
                    mtp_block(c, p + d - 2, d == 1, -1);
                    head_with(c, c->mtp_head_norm, c->mtp_down, c->mtp_up);
                    if (flagged(c) || logits_of(c, 0, lg)) { c->bad = 1; break; }
                    tok[d] = argmax(lg, V);
#ifndef DF_INFERENCE
                    if (c->draft) tok[d] = c->draft(c->draft_user, p + d, tok[d], lg);
                    if (tok[d] < 0 || tok[d] >= V) { c->bad = 1; break; }
#endif
                }
                if (c->bad) break;
                int T = Dc + 1, bad = 0;
                cu_ptr res = g->res;
                void *in[] = {&c->stage, &res, &nw, &T, &c->slab}, *f[] = {&c->G};
                memcpy(c->tok + p, tok, sizeof(int32_t) * (size_t)T);
                for (int b = 0; b < T; b++) bad |= host_in(c, p + b, c->host_all + (size_t)b * (size_t)nw, 1);
                if (bad) { c->bad = 1; break; }
                htod(c->stage, c->host_all, 4 * (size_t)nw * (size_t)T);
                fire(c, c->f_in_b, (size_t)nw * (size_t)T, BXW, in);
                c->nb = T; c->snap_on = 1;
                layers(c);
                c->snap_on = 0;
                kick(c, c->k_finite, (size_t)hcd, f, 1);
                head(c);
                c->nb = 0;
                if (flagged(c)) { c->bad = 1; break; }
                for (int t = 0; t < T && !bad; t++) bad = logits_of(c, t, lg + (size_t)t * (size_t)V);
                if (bad) { c->bad = 1; break; }
                while (a < Dc && tok[a + 1] == argmax(lg + (size_t)a * (size_t)V, V)) a++;
            }
            for (int t = 0; t <= a; t++)
                if (fn && fn(user, p + t, lg + (size_t)t * (size_t)V)) { a = t; done = 1; break; }
            if (Dc) {
                if (a < Dc && c->rec_n) restore(c, a);
                if (a > 0) {
                    c->nb = a;
                    if (mtp_in(c, p, tok + 1)) { c->bad = 1; break; }
                    mtp_block(c, p, 0, a);
                    c->nb = 0;
                } else copy(c, c->mh, g->res, (size_t)hcd);
                if (flagged(c)) { c->bad = 1; break; }
                c->pos = p + a + 1; c->rpos += a + 1;
            }
            y = argmax(lg + (size_t)a * (size_t)V, V);
            fed += a + 1;
            if (st) { st->passes++; st->drafted += Dc; st->accepted += a; }
        }
        c->nb = 0; c->snap_on = 0;
        if (next) *next = y;
        free(lg);
        DIAG(c->gpu_gen += g_gpu_s - g0; c->gpu_step = s0);
        return c->bad;
    }
}

#ifndef DF_INFERENCE
void df_card_report(const df_card *c, FILE *f) {
    size_t fr = 0, tot = 0;
    dev_mem(&fr, &tot);
    fprintf(f, "card memory: %.2f GiB mapped/held (%.2f GiB wired in MTLResidencySet, %d spillover expert layers)",
            (double)c->bytes / 1073741824.0, (double)g_wired_bytes / 1073741824.0, c->n_spill);
    if (tot) fprintf(f, ", %.2f GiB working-set limit", (double)tot / 1073741824.0);
    fprintf(f, "\nlaunches per step %.1f; %ld steps batched in Metal command buffers\n",
            c->steps ? (double)c->launches / (double)c->steps : 0.0, c->steps);
    if (opt_fuse) fprintf(f, "--fuse %d; kernels fitting 32-simdgroup threadgroups: k_mv_deep %d, k_mv_q8_deep %d, k_up_mix %d, k_up_mix_q6 %d\n",
                          opt_fuse, c->k_mv_deep.bar, c->k_mv_q8_deep.bar, c->k_up_mix.bar, c->k_up_mix_q6.bar);
    if (c->profile && c->steps + c->pre_n)
        for (int i = 0; i < P_N; i++) fprintf(f, "profile %-18s %9.3f ms per position\n", prof_name[i], 1e3 * c->prof[i] / (double)(c->steps + c->pre_n));
    fprintf(f, "gpu busy: prefill %.3f s, steps %.3f s, generate %.3f s (each command buffer's GPU start to end)\n", c->gpu_pre, c->gpu_step, c->gpu_gen);
    if (c->pre_n) fprintf(f, "prefill: %ld positions, up to %d in a pass, %.1f launches per position\n", c->pre_n, c->n_slot, (double)c->pre_launches / (double)c->pre_n);
    if (c->kprof && c->steps + c->pre_n) {
        long units = c->steps + c->pre_n;
        fprintf(f, "max threads per threadgroup:");
        for (int k = 0; k < c->n_kn; k++) fprintf(f, " %s %d%s", c->kn[k].name, func_regs(c->kn[k].fn), k < c->n_kn - 1 ? "," : "\n");
        fprintf(f, "each launch waited for and timed alone (a wait is part of every figure):\n");
        for (int i = 0; i < c->n_kt; i++) {
            const char *n = "?";
            for (int k = 0; k < c->n_kn; k++) if (c->kn[k].fn == c->kt[i].fn) n = c->kn[k].name;
            fprintf(f, "kernel %-18s %-12s nb %4d %10zu threads n %6ld %7.1f per position  mean %8.1f us  least %8.1f us  %8.3f ms per position\n", n,
                    c->kt[i].tag ? c->kt[i].tag : "", c->kt[i].nb, c->kt[i].threads, c->kt[i].n, (double)c->kt[i].n / (double)units,
                    1e6 * c->kt[i].t / (double)c->kt[i].n, 1e6 * c->kt[i].tmin, 1e3 * c->kt[i].t / (double)units);
        }
    }
}
#endif
#endif /* !DF_M1_ONLY */
