/* Exercise the allocator without creating a Vulkan device. */
#include "probe.h"
#include "residency.h"
#include <assert.h>
#include <inttypes.h>

static Cache pool;
static char keys[4000];
static uint32_t state = 123;

static void check_partition(Slot *s) {
    size_t avail = 0, used = 0, end = 0;
    for (Slot *u = pool.free; u; u = u->next) {
        assert(!u->key);
        avail += u->space;
    }
    for (Slot *u = pool.old; u; u = u->next) {
        assert(u->key);
        used += u->space;
    }
    assert(pool.used == used && avail + used == pool.limit);
    while (s->left) s = s->left;
    for (; s; s = s->right) {
        assert(s->start == end && s->space % pool.alignment == 0);
        if (s->right) assert(s->right->left == s);
        end += s->space;
    }
    assert(end == pool.limit);
}

int main(void) {
    Probe gpu = {0};
    pool.alignment = 256;
    pool.allocated = pool.limit = CAPACITY;
    slot_new(&pool, 0, 0, pool.limit);
    int upload;
    for (int i = 0; i < 200000; i++) {
        state = state * 1664525u + 1013904223u;
        unsigned j = (state >> 6) % sizeof keys;
        size_t n = (1 + j % 32) * 501;
        int repeat = i % 4 == 0 && pool.young && i % 10000 != 0;
        if (repeat) {
            j = (unsigned)((const char *)pool.young->key - keys);
            n = pool.young->bytes;
        } else if (i % 10000 == 0) n = pool.limit;
        Slot *s = acquire_slot(&pool, &gpu, keys + j, n, &upload);
        assert(!repeat || !upload);
        assert(s == pool.young && s->key == keys + j && s->space >= n && s->bytes == n);
        assert(pool.used <= pool.limit);
        if (i % 101 == 0) check_partition(s);
    }
    assert(pool.hits && pool.evicted && pool.hits + pool.misses == 200000);
    printf("hits=%" PRIu64 " misses=%" PRIu64 " evictions=%" PRIu64 "\n",
           pool.hits, pool.misses, pool.evicted);
    cache_close(&pool, &gpu);
    return 0;
}
