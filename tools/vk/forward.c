/* A test of the projection boundary. We run every matrix projection on
 * Vulkan and keep the reference graph, quantization and state on the CPU.
 * This single-context check deliberately makes every transfer visible. */
#include "probe.h"
#include "residency.h"
#include "df_model.h"
#include <inttypes.h>
#include <time.h>

static Probe gpu;
static Cache weights;
static uint64_t calls, moved, outputs, by_type[1003];
static int audit;
static double seconds(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1.e-9;
}

static void matrix(int type, const void *w, int n, int rows,
                   const float *x, const df_act32 *a, float *y) {
    if (rows <= 0 || n <= 0 || n > CAPACITY/8) fail("bad dimensions");
    if (a) {
        if (!df_int_covers(type, n) || n != a->n) fail("unhandled coded type");
    } else if (type != DF_F32 && type != DF_F16 && type != DF_BF16) {
        fail("unhandled plain type");
    }
    size_t stride = df_row_bytes(type, n);
    size_t extra = a ? (size_t)n + n/32*4 : (size_t)n*4;
    if (!stride || stride > CAPACITY-extra-3) fail("unsupported row width");
    size_t capacity = (CAPACITY-extra-3)/stride;
    if (capacity > 65535) capacity = 65535;
    for (int r = 0; r < rows;) {
        int nr = (size_t)(rows-r) < capacity ? rows-r : (int)capacity;
        size_t size = nr*stride, off = (size+3)/4;
        const uint8_t *base = (const uint8_t *)w + r*stride;
        /* F32 also carries changing attention and recurrent state. */
        size_t sent = bind_weights(&weights, &gpu, base, size, type != DF_F32);
        Params p = {type,n,off,0};
        if (a) {
            p.q = off*4;
            p.d = off+n/4;
            memcpy(gpu.input+off, a->q, n);
            memcpy(gpu.input+p.d, a->d, n/32*4);
        } else {
            memcpy(gpu.input+off, x, extra);
        }
        dispatch(&gpu, p, nr, nr);
        memcpy(y+r, gpu.output, 4*nr);
        if (audit) {
            float *expected = malloc(4*nr);
            if (!expected) fail("reference allocation");
            if (a) df_ref.int_matvec(type, base, n, nr, a, expected);
            else df_ref.matvec(type, base, n, nr, x, expected);
            for (int i = 0; i < nr; i++) if (memcmp(y+r+i, expected+i, 4)) {
                fprintf(stderr, "type %d row %d width %d: %a differs from %a\n",
                        type, r+i, n, (double)y[r+i], (double)expected[i]);
                fail("projection mismatch");
            }
            free(expected);
        }
        moved += sent + extra + 4*nr;
        outputs += nr;
        calls++;
        by_type[type] += nr;
        r += nr;
    }
}
static void coded(int t, const uint8_t *w, int n, int rows, const df_act32 *a, float *y) {
    matrix(t, w, n, rows, NULL, a, y);
}
static void plain(int t, const void *w, int n, int rows, const float *x, float *y) {
    matrix(t, w, n, rows, x, NULL, y);
}

typedef struct {
    int vocab, pos, total, check;
    int32_t next;
    float *all;
    uint8_t digest[64];
} Run;

static void collect(void *data, int pos, const float *logits) {
    Run *r = data;
    if (pos != r->pos || pos >= r->total || df_nonfinite(logits, r->vocab)) fail("invalid logits");
    float *row = r->all + (size_t)pos*r->vocab;
    size_t bytes = (size_t)r->vocab*4;
    if (r->check) {
        if (memcmp(row, logits, bytes)) {
            fprintf(stderr, "first different position %d\n", pos);
            fail("logit bytes");
        }
    } else memcpy(row, logits, bytes);
    df_sha256(logits, bytes, r->digest+32);
    df_sha256(r->digest, 64, r->digest);
    r->next = 0;
    for (int k = 1; k < r->vocab; k++) if (logits[k] > logits[r->next]) r->next = k;
    r->pos++;
    if (r->total <= 32 || r->pos % 100 == 0)
        printf("position=%d dispatches=%" PRIu64 " staged-bytes=%" PRIu64 "\n", r->pos, calls, moved);
}
static int pick(void *data, int pos, const float *logits) {
    collect(data, pos, logits);
    return 0;
}

static void test(const df_model *m, const df_kernels *k, int32_t *ids, int prompt, int total, int batch,
                 float *all, const char *pin, int draft) {
    df_ctx *ctx = df_ctx_new(m, k, total, 1);
    if (!ctx || (draft && df_ctx_mtp(ctx, 1))) fail("context");
    float *lg = malloc((size_t)m->n_vocab*4);
    if (!lg) fail("logits");
    Run r = {.all=all, .total=total, .vocab=m->n_vocab, .check=batch!=0};
    double start = seconds();
    for (int i = 0; i < prompt;) {
        if (batch == 0) {
            if (df_step(ctx, ids[i], lg)) fail("step");
            collect(&r, i, lg);
            i++;
        } else {
            int n = prompt-i < batch ? prompt-i : batch;
            if (df_prefill(ctx, ids+i, n, 0, collect, &r)) fail("prefill");
            i += n;
        }
    }
    if (draft) {
        df_mtp_stats stats = {0};
        int32_t next;
        if (df_generate(ctx, r.next, total-prompt, draft, pick, &r, &next, &stats)) fail("draft");
        if (!stats.drafted || next != r.next) fail("no drafts or wrong next token");
        printf("MTP %d drafted=%ld accepted=%ld\n", draft, stats.drafted, stats.accepted);
    } else {
        for (int i = prompt; i < total; i++) {
            ids[i] = r.next;
            if (df_step(ctx, ids[i], lg)) fail("decode");
            collect(&r, i, lg);
        }
    }
    char hex[65];
    df_hex(r.digest, 32, hex);
    printf("batch=%d positions=%d logits=%zu digest=%s elapsed=%.3fs\n",
           batch, r.pos, (size_t)r.pos*r.vocab, hex, seconds()-start);
    printf("weight-limit=%zu allocated=%zu peak-used=%zu hits=%" PRIu64 " misses=%" PRIu64
           " evicted=%" PRIu64 " uploaded=%" PRIu64 " avoided=%" PRIu64 "\n",
           weights.limit, weights.allocated, weights.peak, weights.hits, weights.misses,
           weights.evicted, weights.copied, weights.avoided);
    if (r.pos != total || strcmp(pin, hex)) fail("reference digest");
    df_ctx_free(ctx);
    free(lg);
}

static void restore(const df_model *m, const df_kernels *k, const int32_t *ids, int total, float *all) {
    df_ctx *c = df_ctx_new(m, k, total, 1);
    int n = total < 16 ? 1 : 7;
    if (!c || df_ctx_keep(c, 1) || df_prefill(c, ids, n, 0, NULL, NULL) || df_ctx_save(c, 0)) fail("save");
    size_t bytes = df_ctx_stash_bytes(c, n);
    void *buf = malloc(bytes);
    float *lg = malloc((size_t)m->n_vocab*4);
    if (!buf || !lg || df_ctx_stash_out(c, 0, buf)) fail("export state");
    for (int i = 0; i < 2; i++) {
        if (!i) {
            if (df_step(c, (ids[n]+1)%m->n_vocab, lg) || df_ctx_back(c, 0)) fail("rewind");
        } else {
            df_ctx_reset(c);
            if (df_ctx_stash_in(c, buf, ids, 0, n)) fail("restore");
        }
        if (df_ctx_pos(c) != n || df_step(c, ids[n], lg) ||
            memcmp(lg, all+(size_t)n*m->n_vocab, (size_t)m->n_vocab*4)) fail("restored bytes");
    }
    printf("checkpoint and stash matched at position %d, %zu bytes\n", n, bytes);
    free(buf);
    free(lg);
    df_ctx_free(c);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 6 || argc > 8) fail("usage: forward SPV MODE PIN IDS MODEL [MORE [MORE]]");
    int real = !strcmp(argv[2], "gt1"), mtp = !strcmp(argv[2], "mtp");
    if (!real && !mtp && strcmp(argv[2], "tiny")) fail("unsupported mode");
    const int prompt = real ? 5 : mtp ? 20 : 300;
    const int total = real ? 32 : mtp ? 60 : 300;
    audit = getenv("VK_AUDIT") != NULL;
    FILE *file = fopen(argv[4], "r");
    if (!file) fail("cannot read ids");
    int32_t ids[300];
    for (int i = 0; i < prompt; i++) if (fscanf(file, "%" SCNd32, ids+i) != 1) fail("prompt too short");
    fclose(file);
    open_probe(&gpu, argv[1], 0);
    cache_init(&weights, &gpu);
    printf("Vulkan matrix products. CPU graph, input preparation, non-matrix operations and state. Audit=%d\n", audit);
    const char *paths[3];
    for (int i = 5; i < argc; i++) paths[i-5] = argv[i];
    char error[512];
    df_model *m = df_model_load(paths, argc-5, error, sizeof error);
    if (!m) fail(error);
    if (real && (!m->gt || m->n_vocab != 248320)) fail("expected the GT1 release pair");
    df_kernels k = df_ref;
    k.name = "vk-matrix";
    k.matvec = plain;
    k.int_matvec = coded;
    float *all = malloc((size_t)total*m->n_vocab*4);
    if (!all) fail("logit storage");
    test(m, &k, ids, prompt, total, 0, all, argv[3], 0);
    test(m, &k, ids, prompt, total, real ? 2 : 7, all, argv[3], 0);
    test(m, &k, ids, prompt, total, prompt, all, argv[3], 0);
    restore(m, &k, ids, total, all);
    if (m->mtp && total > prompt) test(m, &k, ids, prompt, total, prompt, all, argv[3], 3);
    for (int i = 0; i < 1003; i++) if (by_type[i]) printf("type=%d rows=%" PRIu64 "\n", i, by_type[i]);
    printf("dispatches=%" PRIu64 " outputs=%" PRIu64 " staged-bytes=%" PRIu64 "\n", calls, outputs, moved);
    if (!calls || (m->gt && !by_type[1001] && !by_type[1002])) fail("projection coverage");
    free(all);
    df_model_free(m);
    cache_close(&weights, &gpu);
    close_probe(&gpu);
    return 0;
}
