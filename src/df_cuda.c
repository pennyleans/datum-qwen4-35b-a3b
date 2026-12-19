/* Datum CUDA backend. Loads ptx/df_kern.ptx through the driver library, resolved by name
   at run time: no CUDA header or toolkit takes part in the build. Every wrapper copies its
   inputs to the card, launches, and copies the result back; weights are uploaded once.
   With -DDF_EMU the same wrappers run the kernels on the CPU (df_emu.cpp).
   A failed driver call refuses: message on stderr, exit 3. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "df.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if !defined(_WIN32)
#include <sched.h>
#endif

typedef unsigned long long cu_ptr;

static void refuse(const char *what, int rc) {
    fprintf(stderr, "df_cuda: refused: %s (%d)\n", what, rc);
    exit(3);
}

#ifdef DF_EMU
void *df_emu_lookup(const char *name);
void df_emu_launch(void *fn, unsigned threads, void **params);

static cu_ptr dev_alloc(size_t n) { void *p = malloc(n); if (!p) refuse("malloc", 0); return (cu_ptr)(uintptr_t)p; }
#ifdef DF_CARD     /* used by the forward pass only (df_card.c) */
static void dev_zero(cu_ptr d, size_t n) { memset((void *)(uintptr_t)d, 0, n); }
static inline void dev_mem(size_t *fr, size_t *tot) { *fr = *tot = 0; }
static void *host_alloc(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) refuse("host memory", 0); return p; }
static void *pin_alloc(size_t n) { (void)n; return NULL; }     /* the caller stages through plain memory */
static void pin_free(void *p) { free(p); }
static void htod_queue(cu_ptr d, const void *h, size_t n) { memcpy((void *)(uintptr_t)d, h, n); }
#endif
static void htod(cu_ptr d, const void *h, size_t n) { memcpy((void *)(uintptr_t)d, h, n); }
static void dtoh(void *h, cu_ptr d, size_t n) { memcpy(h, (void *)(uintptr_t)d, n); }
#ifndef DF_INFERENCE
static void *function(const char *name) { void *f = df_emu_lookup(name); if (!f) refuse(name, 0); return f; }
static void launch(void *fn, unsigned gx, unsigned bx, void **params) { df_emu_launch(fn, gx * bx, params); }
#endif
static void open_driver(const char *ptx, size_t n, char *name, int cap) { (void)ptx; (void)n; snprintf(name, (size_t)cap, "host emulation"); }
static inline void cu_bind(void) {}
#else
#if defined(_WIN32)
#include <windows.h>
#define CU_API __stdcall
static void *lib_open(void) { return (void *)LoadLibraryA("nvcuda.dll"); }
static void *lib_sym(void *l, const char *n) { return (void *)GetProcAddress((HMODULE)l, n); }
#else
#include <dlfcn.h>
#define CU_API
static void *lib_open(void) {
    void *l = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    return l ? l : dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
}
static void *lib_sym(void *l, const char *n) { return dlsym(l, n); }
#endif

/* Driver API entry points, in the order of cu_names. */
static struct {
    int (CU_API *init)(unsigned);
    int (CU_API *device_get)(int *, int);
    int (CU_API *device_name)(char *, int, int);
    int (CU_API *ctx_retain)(void **, int);
    int (CU_API *ctx_push)(void *);
    int (CU_API *module_load)(void **, const void *, unsigned, int *, void **);
    int (CU_API *module_function)(void **, void *, const char *);
    int (CU_API *mem_alloc)(cu_ptr *, size_t);
    int (CU_API *copy_htod)(cu_ptr, const void *, size_t);
    int (CU_API *copy_dtoh)(void *, cu_ptr, size_t);
    int (CU_API *launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    int (CU_API *sync)(void);
    int (CU_API *memset8)(cu_ptr, unsigned char, size_t);
    int (CU_API *mem_info)(size_t *, size_t *);
} cu;
static const char *const cu_names[] = {
    "cuInit", "cuDeviceGet", "cuDeviceGetName", "cuDevicePrimaryCtxRetain", "cuCtxPushCurrent_v2",
    "cuModuleLoadDataEx", "cuModuleGetFunction", "cuMemAlloc_v2", "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2",
    "cuLaunchKernel", "cuCtxSynchronize", "cuMemsetD8_v2", "cuMemGetInfo_v2"};
_Static_assert(sizeof cu == sizeof cu_names, "one name per entry point");

static void *module;

static cu_ptr dev_alloc(size_t n) {
    cu_ptr p;
    int r = cu.mem_alloc(&p, n ? n : 1);
    if (r) {    /* say which side is short: a refusal with room left on the card comes from the system's memory */
        size_t fr = 0, tot = 0;
        if (!cu.mem_info(&fr, &tot)) fprintf(stderr, "df_cuda: asked the card for %zu bytes; it reports %zu of %zu free\n", n, fr, tot);
        refuse("cuMemAlloc", r);
    }
    return p;
}
static void htod(cu_ptr d, const void *h, size_t n) { int r = cu.copy_htod(d, h, n); if (r) refuse("cuMemcpyHtoD", r); }
static void dtoh(void *h, cu_ptr d, size_t n) { int r = cu.copy_dtoh(h, d, n); if (r) refuse("cuMemcpyDtoH", r); }
#ifdef DF_CARD
static void dev_zero(cu_ptr d, size_t n) { int r = cu.memset8(d, 0, n); if (r) refuse("cuMemsetD8", r); }
static inline void dev_mem(size_t *fr, size_t *tot) { int r = cu.mem_info(fr, tot); if (r) refuse("cuMemGetInfo", r); }
#endif
static void *function_in(void *mod, const char *name) { void *f; int r = cu.module_function(&f, mod, name); if (r) refuse(name, r); return f; }
static inline void *function(const char *name) { return function_in(module, name); }
/* Queue a launch; cu_wait returns when everything queued has run. */
static void launch_q(void *fn, unsigned gx, unsigned bx, void **params) {
    int r = cu.launch(fn, gx, 1, 1, bx, 1, 1, 0, NULL, params, NULL);
    if (r) refuse("cuLaunchKernel", r);
}
/* DF_CUDA_WAIT_S=N (N > 0): a wait polls the queue with cuStreamQuery (on a WDDM driver a query also
   hands batched work to the card) and gives up after N seconds: a message on stderr and exit status
   75, so a caller can run the work again. Unset or 0: cuCtxSynchronize alone, as before. */
static void *cu_lib;
static int (CU_API *cu_query)(void *);
static double wait_limit = -1.0;   /* -1: DF_CUDA_WAIT_S not read yet */
#if defined(_WIN32)
static double mono_s(void) { return (double)GetTickCount64() * 1e-3; }
static void nap(void) { Sleep(0); }
#else
static double mono_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void nap(void) { sched_yield(); }
#endif
static void cu_wait(void) {
    if (wait_limit < 0) {
        const char *e = getenv("DF_CUDA_WAIT_S");
        wait_limit = e ? atof(e) : 0.0;
        if (wait_limit > 0 && !(cu_query = (int (CU_API *)(void *))lib_sym(cu_lib, "cuStreamQuery"))) wait_limit = 0.0;
    }
    if (wait_limit > 0) {
        const double t0 = mono_s();
        for (unsigned i = 0;; i++) {
            const int q = cu_query(NULL);
            if (q == 0) break;
            if (q != 600) refuse("cuStreamQuery", q);     /* 600: CUDA_ERROR_NOT_READY */
            if (i < 64) continue;                         /* a short spin first: most waits end within it */
            nap();
            if (mono_s() - t0 > wait_limit) {
                fprintf(stderr, "df_cuda: the card has not finished its queued work in %g s (DF_CUDA_WAIT_S); stopping\n", wait_limit);
                exit(75);
            }
        }
    }
    int r = cu.sync(); if (r) refuse("cuCtxSynchronize", r);
}
static inline void launch(void *fn, unsigned gx, unsigned bx, void **params) { launch_q(fn, gx, bx, params); cu_wait(); }
static int jit_regs;        /* not 0: the most registers a thread of the next modules may take (the driver's compiler spills the rest) */
static void *load_module(const char *ptx) {
    static char log[8192];
    int r, opt[3] = {5, 6, 0};      /* CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_MAX_REGISTERS */
    void *val[3] = {log, (void *)(uintptr_t)sizeof log, (void *)(uintptr_t)jit_regs}, *mod;
    if ((r = cu.module_load(&mod, ptx, jit_regs ? 3 : 2, opt, val))) { fprintf(stderr, "%s\n", log); refuse("cuModuleLoadDataEx", r); }
    return mod;
}
static void *cu_lib, *cu_ctx;
static int (CU_API *cu_set)(void *);
/* Registers per thread the driver's compiler gave a kernel (CU_FUNC_ATTRIBUTE_NUM_REGS), or -1. It bounds
   how many warps a multiprocessor holds at once. */
static inline int func_regs(void *fn) {
    int (CU_API *fa)(int *, int, void *) = (int (CU_API *)(int *, int, void *))lib_sym(cu_lib, "cuFuncGetAttribute");
    int v = -1;
    return fa && !fa(&v, 4, fn) ? v : -1;
}
/* A device attribute (CU_DEVICE_ATTRIBUTE_*), or -1. */
static int cu_dev;
static inline int dev_attr(int attr) {
    int (CU_API *da)(int *, int, int) = (int (CU_API *)(int *, int, int))lib_sym(cu_lib, "cuDeviceGetAttribute");
    int v = -1;
    return da && !da(&v, attr, cu_dev) ? v : -1;
}
#ifdef DF_CARD
/* Zero-filled host memory the driver keeps page-locked (after open_driver): a copy to or from it
   skips the driver's staging copy. Plain memory when the driver has none to give. It lives as long
   as the process. */
static void *host_alloc(size_t n) {
    int (CU_API *ah)(void **, size_t) = (int (CU_API *)(void **, size_t))lib_sym(cu_lib, "cuMemAllocHost_v2");
    void *p = NULL;
    if (!ah || ah(&p, n ? n : 1) || !p) p = malloc(n ? n : 1);
    if (!p) refuse("host memory", 0);
    memset(p, 0, n);
    return p;
}
/* Page-locked host memory for an upload's staging buffers, given back with pin_free; NULL when the
   driver has none to give (the caller stages through plain memory then). */
static void *pin_alloc(size_t n) {
    int (CU_API *ah)(void **, size_t) = (int (CU_API *)(void **, size_t))lib_sym(cu_lib, "cuMemAllocHost_v2");
    void *p = NULL;
    return ah && !ah(&p, n ? n : 1) ? p : NULL;
}
static void pin_free(void *p) {
    int (CU_API *fh)(void *) = (int (CU_API *)(void *))lib_sym(cu_lib, "cuMemFreeHost");
    if (p && fh) (void)fh(p);
}
/* A copy to the card queued on the default stream: from page-locked memory it runs while the host
   goes on (the caller waits with cu_wait before it reuses the bytes). The query after it hands the
   copy to the card at once on a driver that batches work (WDDM, WSL). */
static void htod_queue(cu_ptr d, const void *h, size_t n) {
    static int (CU_API *qa)(cu_ptr, const void *, size_t, void *);
    static int (CU_API *sq)(void *);
    static int looked;
    if (!looked) {
        looked = 1;
        qa = (int (CU_API *)(cu_ptr, const void *, size_t, void *))lib_sym(cu_lib, "cuMemcpyHtoDAsync_v2");
        sq = (int (CU_API *)(void *))lib_sym(cu_lib, "cuStreamQuery");
    }
    if (!qa) { htod(d, h, n); return; }
    int r = qa(d, h, n, NULL);
    if (r) refuse("cuMemcpyHtoDAsync", r);
    if (sq) (void)sq(NULL);
}
#endif
static void open_driver(const char *ptx, size_t n, char *name, int cap) {
    int dev, r;
    void *ctx, *lib = lib_open();
    (void)n;
    if (!lib) refuse("CUDA driver library not found", 0);
    cu_lib = lib;
    for (size_t i = 0; i < sizeof cu_names / sizeof cu_names[0]; i++) {
        void *s = lib_sym(lib, cu_names[i]);
        if (!s) refuse(cu_names[i], 0);
        memcpy((char *)&cu + i * sizeof s, &s, sizeof s);
    }
    if ((r = cu.init(0))) refuse("cuInit", r);
    if ((r = cu.device_get(&dev, 0))) refuse("cuDeviceGet", r);
    cu_dev = dev;
    if ((r = cu.device_name(name, cap, dev))) refuse("cuDeviceGetName", r);
    if ((r = cu.ctx_retain(&ctx, dev))) refuse("cuDevicePrimaryCtxRetain", r);
    if ((r = cu.ctx_push(ctx))) refuse("cuCtxPushCurrent", r);
    cu_ctx = ctx;
    if (!(cu_set = (int (CU_API *)(void *))lib_sym(lib, "cuCtxSetCurrent"))) refuse("cuCtxSetCurrent", 0);
    if (ptx) module = load_module(ptx);
}
/* The driver keeps a current context per thread: another thread that drives the card makes it current first. */
static inline void cu_bind(void) { int r = cu_set(cu_ctx); if (r) refuse("cuCtxSetCurrent", r); }

#ifdef DF_GRAPH     /* a fixed chain of launches recorded once and replayed with one call */
typedef struct { void *func; unsigned gx, gy, gz, bx, by, bz, shared; void **params, **extra; void *kern, *ctx; } cu_knode;
static struct {
    int (CU_API *create)(void **, unsigned);
    int (CU_API *add_kernel)(void **, void *, void *const *, size_t, const cu_knode *);
    int (CU_API *instantiate)(void **, void *, unsigned long long);
    int (CU_API *run)(void *, void *);
    int (CU_API *dev_attr)(int *, int, int);
} cg;
static void *sym2(const char *a, const char *b) { void *s = lib_sym(cu_lib, a); return s || !b ? s : lib_sym(cu_lib, b); }
/* NULL when the driver library has the graph entry points, else the name it lacks. */
static const char *graph_open(void) {
    void *s[5] = {sym2("cuGraphCreate", NULL), sym2("cuGraphAddKernelNode_v2", "cuGraphAddKernelNode"),
                  sym2("cuGraphInstantiateWithFlags", "cuGraphInstantiate_v2"), sym2("cuGraphLaunch", NULL),
                  sym2("cuDeviceGetAttribute", NULL)};
    static const char *const nm[5] = {"cuGraphCreate", "cuGraphAddKernelNode", "cuGraphInstantiate", "cuGraphLaunch", "cuDeviceGetAttribute"};
    for (int i = 0; i < 5; i++) if (!s[i]) return nm[i];
    memcpy(&cg, s, sizeof cg);
    return NULL;
}
static void *graph_new(void) { void *g; int r = cg.create(&g, 0); if (r) refuse("cuGraphCreate", r); return g; }
/* Add a launch that runs after the n launches in deps. Parameters are copied now. */
static void *graph_add(void *g, void **deps, int n, void *fn, unsigned gx, unsigned bx, void **params) {
    cu_knode k; void *node;
    memset(&k, 0, sizeof k);
    k.func = fn; k.gx = gx; k.gy = k.gz = 1; k.bx = bx; k.by = k.bz = 1; k.params = params;
    int r = cg.add_kernel(&node, g, n ? deps : NULL, (size_t)n, &k);
    if (r) refuse("cuGraphAddKernelNode", r);
    return node;
}
static void *graph_exec(void *g) { void *e; int r = cg.instantiate(&e, g, 0); if (r) refuse("cuGraphInstantiate", r); return e; }
static void graph_run(void *e) { int r = cg.run(e, NULL); if (r) refuse("cuGraphLaunch", r); }
static inline int dev_sm_count(void) { int v = 0, r = cg.dev_attr(&v, 16, cu_dev); if (r) refuse("cuDeviceGetAttribute", r); return v; }
#endif
#endif

#if !defined(DF_INFERENCE) && !defined(DF_GLUE_ONLY)     /* DF_GLUE_ONLY: the driver glue alone (df_vis_card.c) */
/* ---- M1 kernel wrappers ---- */

enum { BX = 128, NSCRATCH = 6, NWEIGHTS = 16 };
static struct { cu_ptr p; size_t cap; } scratch[NSCRATCH];
static struct { const void *host; size_t bytes; cu_ptr p; } weights[NWEIGHTS];

static cu_ptr buf(int i, size_t bytes) {        /* earlier, smaller buffers are left to the context */
    if (bytes > scratch[i].cap) { scratch[i].p = dev_alloc(bytes); scratch[i].cap = bytes; }
    return scratch[i].p;
}
static cu_ptr up(int i, const void *host, size_t bytes) { cu_ptr p = buf(i, bytes); htod(p, host, bytes); return p; }
static cu_ptr weight(const void *host, size_t bytes) {
    int i = 0;
    for (; i < NWEIGHTS && weights[i].host; i++)
        if (weights[i].host == host && weights[i].bytes == bytes) return weights[i].p;
    if (i == NWEIGHTS) refuse("weight table full", 0);
    weights[i].host = host; weights[i].bytes = bytes; weights[i].p = dev_alloc(bytes);
    htod(weights[i].p, host, bytes);
    return weights[i].p;
}
static void run(void *fn, int threads, void **params) { launch(fn, (unsigned)(threads + BX - 1) / BX, BX, params); }

static void *f_act_quant, *f_iq4xs_exact, *f_q4k_exact, *f_iq4xs_float, *f_q4k_float, *f_bf16, *f_f32,
            *f_stripes, *f_tree, *f_rmsnorm, *f_exp, *f_max, *f_exp_sub, *f_div, *f_exp_bits;

int df_cuda_open(const char *ptx_path, char *name, int cap, uint8_t ptx_sha[32]) {
    char *ptx = NULL;
    size_t n = 0;
#ifndef DF_EMU
    FILE *f = fopen(ptx_path, "rb");
    if (!f) refuse(ptx_path, 0);
    fseek(f, 0, SEEK_END); n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    ptx = malloc(n + 1);
    if (!ptx || fread(ptx, 1, n, f) != n) refuse("read PTX", 0);
    ptx[n] = 0;
    fclose(f);
#else
    (void)ptx_path;
#endif
    df_sha256(ptx ? ptx : "", n, ptx_sha);
    open_driver(ptx, n, name, cap);
    f_act_quant = function("k_act_quant"); f_iq4xs_exact = function("k_iq4xs_exact");
    f_q4k_exact = function("k_q4k_exact"); f_iq4xs_float = function("k_iq4xs_float");
    f_q4k_float = function("k_q4k_float"); f_bf16 = function("k_bf16_matvec"); f_f32 = function("k_f32_matvec");
    f_stripes = function("k_stripes"); f_tree = function("k_tree"); f_rmsnorm = function("k_rmsnorm");
    f_exp = function("k_exp"); f_max = function("k_max"); f_exp_sub = function("k_exp_sub");
    f_div = function("k_div"); f_exp_bits = function("k_exp_bits");
    free(ptx);
    return 0;
}

/* ---- kernels ---- */

static void act_quant(const float *x, df_act *a) {
    int nb = a->n / DF_QK;
    cu_ptr X = up(0, x, 4 * (size_t)a->n), Q = buf(1, (size_t)a->n), D = buf(2, 4 * (size_t)nb), S = buf(3, 32 * (size_t)nb);
    void *p[] = {&X, &Q, &D, &S, &nb};
    run(f_act_quant, nb, p);
    dtoh(a->q, Q, (size_t)a->n); dtoh(a->d, D, 4 * (size_t)nb); dtoh(a->sub, S, 32 * (size_t)nb);
}

static void iq4xs_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    cu_ptr W = weight(w, (size_t)n_out * nb * DF_IQ4XS_BYTES), Q = up(1, a->q, (size_t)n_in), D = up(2, a->d, 4 * (size_t)nb), Y = buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &Q, &D, &Y, &nb, &n_out};
    run(f_iq4xs_exact, n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}

static void q4k_exact(const uint8_t *w, int n_in, int n_out, const df_act *a, float *y) {
    int nb = n_in / DF_QK;
    cu_ptr W = weight(w, (size_t)n_out * nb * DF_Q4K_BYTES), Q = up(1, a->q, (size_t)n_in), D = up(2, a->d, 4 * (size_t)nb),
           S = up(3, a->sub, 32 * (size_t)nb), Y = buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &Q, &D, &S, &Y, &nb, &n_out};
    run(f_q4k_exact, n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}

static void quant_float(void *fn, const uint8_t *w, int bytes, int n_in, int n_out, const float *x, float *y) {
    int nb = n_in / DF_QK;
    cu_ptr W = weight(w, (size_t)n_out * nb * bytes), X = up(0, x, 4 * (size_t)n_in), Y = buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &X, &Y, &nb, &n_out};
    run(fn, 32 * n_out, p);        /* one warp per output row */
    dtoh(y, Y, 4 * (size_t)n_out);
}
static void iq4xs_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { quant_float(f_iq4xs_float, w, DF_IQ4XS_BYTES, n_in, n_out, x, y); }
static void q4k_float(const uint8_t *w, int n_in, int n_out, const float *x, float *y) { quant_float(f_q4k_float, w, DF_Q4K_BYTES, n_in, n_out, x, y); }

static void matvec(void *fn, const void *w, int elem, int n_in, int n_out, const float *x, float *y) {
    cu_ptr W = weight(w, (size_t)n_out * n_in * elem), X = up(0, x, 4 * (size_t)n_in), Y = buf(4, 4 * (size_t)n_out);
    void *p[] = {&W, &X, &Y, &n_in, &n_out};
    run(fn, 32 * n_out, p);
    dtoh(y, Y, 4 * (size_t)n_out);
}
static void bf16_matvec(const uint16_t *w, int n_in, int n_out, const float *x, float *y) { matvec(f_bf16, w, 2, n_in, n_out, x, y); }
static void f32_matvec(const float *w, int n_in, int n_out, const float *x, float *y) { matvec(f_f32, w, 4, n_in, n_out, x, y); }

static float stripes_tree(const float *x, int n, int sq) {
    float out;
    cu_ptr X = up(0, x, 4 * (size_t)n), S = buf(5, 128), O = buf(4, 4);
    void *p[] = {&X, &S, &n, &sq}, *t[] = {&S, &O};
    run(f_stripes, 32, p);
    run(f_tree, 1, t);
    dtoh(&out, O, 4);
    return out;
}
static float sum(const float *x, int n) { return stripes_tree(x, n, 0); }
static float sumsq(const float *x, int n) { return stripes_tree(x, n, 1); }

static void rmsnorm(const float *x, const float *g, int n, float eps, float *y) {
    int sq = 1;
    cu_ptr X = up(0, x, 4 * (size_t)n), G = up(1, g, 4 * (size_t)n), S = buf(5, 128), Y = buf(4, 4 * (size_t)n);
    void *p[] = {&X, &S, &n, &sq}, *q[] = {&X, &G, &S, &Y, &n, &eps};
    run(f_stripes, 32, p);
    run(f_rmsnorm, n, q);
    dtoh(y, Y, 4 * (size_t)n);
}

static void expv(const float *x, int n, float *y) {
    cu_ptr X = up(0, x, 4 * (size_t)n), Y = buf(4, 4 * (size_t)n);
    void *p[] = {&X, &Y, &n};
    run(f_exp, n, p);
    dtoh(y, Y, 4 * (size_t)n);
}

static void softmax(const float *x, int n, float *y) {
    int sq = 0;
    cu_ptr X = up(0, x, 4 * (size_t)n), M = buf(2, 4), S = buf(5, 128), Y = buf(4, 4 * (size_t)n);
    void *a[] = {&X, &M, &n}, *b[] = {&X, &M, &Y, &n}, *c[] = {&Y, &S, &n, &sq}, *d[] = {&Y, &S, &n};
    run(f_max, 1, a);
    run(f_exp_sub, n, b);
    run(f_stripes, 32, c);
    run(f_div, n, d);
    dtoh(y, Y, 4 * (size_t)n);
}

/* y[i] = exp(bits(base + i)) for i < n, computed on the card. */
void df_cuda_exp_bits(uint32_t base, int n, float *y) {
    cu_ptr Y = buf(4, 4 * (size_t)n);
    void *p[] = {&Y, &base, &n};
    run(f_exp_bits, n, p);
    dtoh(y, Y, 4 * (size_t)n);
}

/* M2 generic product and dot: the reference for now. */
static float dot_host(const float *a, const float *b, int n) { return df_ref.dot(a, b, n); }
static void matvec_any(int type, const void *w, int n_in, int n_out, const float *x, float *y) {
    df_ref.matvec(type, w, n_in, n_out, x, y);
}

const df_kernels df_cuda = {"cuda", act_quant, iq4xs_exact, q4k_exact, iq4xs_float, q4k_float,
                            bf16_matvec, f32_matvec, sum, sumsq, rmsnorm, expv, softmax, df_topk, matvec_any, dot_host,
    df_act32_quant, df_int_matvec, NULL};
#endif
