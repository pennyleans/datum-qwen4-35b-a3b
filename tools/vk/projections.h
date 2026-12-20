/* Single-model, synchronous test driver. */
#include "probe.h"
#include "residency.h"
#include "df_model.h"
#include <inttypes.h>
#include <time.h>

static Probe gpu;
static Cache weights;
static uint64_t calls, moved, outputs, by_type[1003];
static int audit;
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

static df_kernels vk_projections(const char *path) {
    audit = getenv("VK_AUDIT") != NULL;
    open_probe(&gpu, path, 0);
    cache_init(&weights, &gpu);
    df_kernels k = df_ref;
    k.name = "vk-matrix";
    k.matvec = plain;
    k.int_matvec = coded;
    return k;
}
