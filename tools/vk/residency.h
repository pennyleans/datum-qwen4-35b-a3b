/* One model per probe. Only immutable mapped weight slices are cached.
 * Each synchronous dispatch retires before its slot can be reused. */
enum { PAGE_MIB = 128, MAX_PAGES = 128, BUCKETS = 32768 };
typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
} Page;
typedef struct Slot Slot;
struct Slot {
    Slot *left, *right;             /* adjacent slices of one allocation */
    Slot *prev, *next;              /* free list or age order */
    Slot *chain;
    const void *key;
    size_t bytes, start, space;
    int page;
};

typedef struct {
    Page pages[MAX_PAGES];
    int count;
    size_t limit, allocated, used, peak, alignment;
    Slot *map[BUCKETS], *free, *old, *young;
    uint64_t hits, misses, evicted, copied, avoided;
} Cache;

static size_t bucket(const void *addr, size_t size) {
    uint64_t u = (uintptr_t)addr ^ size;
    return (u * UINT64_C(11400714819323198485)) >> 49;
}

static Slot *slot_new(Cache *c, int page, size_t start, size_t space) {
    Slot *s = calloc(1, sizeof *s);
    if (!s) fail("cache index allocation");
    s->page = page;
    s->start = start;
    s->space = space;
    s->next = c->free;
    if (s->next) s->next->prev = s;
    c->free = s;
    return s;
}

static void unlink_free(Cache *c, Slot *s) {
    if (s->prev) s->prev->next = s->next;
    else c->free = s->next;
    if (s->next) s->next->prev = s->prev;
}

static void unlink_active(Cache *c, Slot *s) {
    if (s->prev) s->prev->next = s->next;
    else c->old = s->next;
    if (s->next) s->next->prev = s->prev;
    else c->young = s->prev;
}

static void make_newest(Cache *c, Slot *s) {
    s->prev = c->young;
    s->next = NULL;
    if (s->prev) s->prev->next = s;
    else c->old = s;
    c->young = s;
}

static void evict(Cache *c) {
    Slot *s = c->old;
    if (!s) fail("weight slice exceeds cache capacity");
    Slot **link = &c->map[bucket(s->key, s->bytes)];
    while (*link != s) link = &(*link)->chain;
    *link = s->chain;
    unlink_active(c, s);
    c->used -= s->space;
    c->evicted++;
    s->key = NULL;
    if (s->left && !s->left->key) {
        Slot *left = s->left;
        unlink_free(c, left);
        s->space += left->space;
        s->start = left->start;
        s->left = left->left;
        if (s->left) s->left->right = s;
        free(left);
    }
    if (s->right && !s->right->key) {
        Slot *right = s->right;
        unlink_free(c, right);
        s->space += right->space;
        s->right = right->right;
        if (s->right) s->right->left = s;
        free(right);
    }
    s->next = c->free;
    if (s->next) s->next->prev = s;
    s->prev = NULL;
    c->free = s;
}

static void add_page(Cache *c, Probe *p) {
    size_t bytes = c->limit-c->allocated;
    if (bytes > (PAGE_MIB << 20)) bytes = PAGE_MIB << 20;
    if (!bytes || c->count >= MAX_PAGES) fail("device cache size");
    Page *page = &c->pages[c->count];
    VkBufferCreateInfo info = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=bytes,
        .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VK(vkCreateBuffer(p->dev, &info, NULL, &page->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(p->dev, page->buffer, &req);
    if (req.size > c->limit-c->allocated) fail("device cache alignment exceeds budget");
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(p->physical, &mp);
    uint32_t i = 0;
    while (i < mp.memoryTypeCount && (!(req.memoryTypeBits & (1u<<i)) ||
           !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) i++;
    if (i == mp.memoryTypeCount) fail("no device-local weight memory");
    VkMemoryAllocateInfo a = {.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize=req.size, .memoryTypeIndex=i};
    VK(vkAllocateMemory(p->dev, &a, NULL, &page->memory));
    VK(vkBindBufferMemory(p->dev, page->buffer, page->memory, 0));
    slot_new(c, c->count++, 0, bytes);
    c->allocated += req.size;
}

static void cache_init(Cache *c, Probe *p) {
    const char *opt = getenv("VK_WEIGHT_MIB");
    if (!opt) return;
    char *end;
    long mib = strtol(opt, &end, 10);
    if (opt == end || *end || mib < 0 || mib > PAGE_MIB*MAX_PAGES || (mib && mib < 8))
        fail("VK_WEIGHT_MIB expects 0 or 8 to 16384");
    c->limit = (size_t)mib << 20;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(p->physical, &props);
    c->alignment = props.limits.minStorageBufferOffsetAlignment;
    if (c->alignment < 4) c->alignment = 4;
}

static Slot *acquire_slot(Cache *c, Probe *p, const void *key, size_t bytes, int *upload) {
    size_t h = bucket(key, bytes);
    for (Slot *s = c->map[h]; s; s = s->chain) {
        if (s->key != key || s->bytes != bytes) continue;
        unlink_active(c, s);
        make_newest(c, s);
        c->hits++;
        c->avoided += bytes;
        *upload = 0;
        return s;
    }
    size_t need = (bytes+c->alignment-1) & ~(c->alignment-1);
    Slot *s;
    for (;;) {
        for (s = c->free; s && s->space < need; s = s->next) {}
        if (s) break;
        if (c->allocated < c->limit) add_page(c, p);
        else evict(c);
    }
    unlink_free(c, s);
    if (s->space > need) {
        Slot *tail = slot_new(c, s->page, s->start+need, s->space-need);
        tail->right = s->right;
        if (tail->right) tail->right->left = tail;
        tail->left = s;
        s->right = tail;
        s->space = need;
    }
    s->key = key;
    s->bytes = bytes;
    s->chain = c->map[h];
    c->map[h] = s;
    make_newest(c, s);
    c->misses++;
    c->copied += bytes;
    c->used += need;
    if (c->used > c->peak) c->peak = c->used;
    *upload = 1;
    return s;
}

static size_t bind_weights(Cache *c, Probe *p, const void *key, size_t bytes, int immutable) {
    size_t size = (bytes+3) & ~(size_t)3;
    VkDescriptorBufferInfo info = {p->buffer,0,size};
    int copy = 1;
    if (c->limit && immutable) {
        Slot *s = acquire_slot(c, p, key, bytes, &copy);
        info.buffer = c->pages[s->page].buffer;
        info.offset = s->start;
        if (copy) {
            p->upload = info.buffer;
            p->copy = (VkBufferCopy){0,s->start,size};
        }
    }
    if (copy) {
        memcpy(p->input, key, bytes);
        memset((uint8_t *)p->input+bytes, 0, size-bytes);
    }
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet=p->set, .dstBinding=2, .descriptorCount=1,
        .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&info};
    vkUpdateDescriptorSets(p->dev, 1, &write, 0, NULL);
    return copy ? bytes : 0;
}

static void cache_close(Cache *c, Probe *p) {
    for (int i = 0; i < c->count; i++) {
        vkDestroyBuffer(p->dev, c->pages[i].buffer, NULL);
        vkFreeMemory(p->dev, c->pages[i].memory, NULL);
    }
    while (c->old) {
        Slot *s = c->old;
        unlink_active(c, s);
        free(s);
    }
    while (c->free) {
        Slot *s = c->free;
        unlink_free(c, s);
        free(s);
    }
}
