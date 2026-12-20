/* Reuse the tower and picture-script tests with Vulkan projection callbacks.
 * Keep the scalar reference intact for VK_AUDIT. */
#include "projections.h"

static df_kernels picture_kernels;
#define df_ref picture_kernels
#define main picture_test
#ifdef TOWER
#include "../../src/vis.c"
#else
#include "../../src/m2pic.c"
#endif
#undef main
#undef df_ref

int main(int argc, char **argv) {
    if (argc < 3) fail("expected a shader and picture test arguments");
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--threads") || !strcmp(argv[i], "--check"))
            fail("use a single context and VK_AUDIT");
    picture_kernels = vk_projections(argv[1]);
    int rc = picture_test(argc-1, argv+1);
    if (!rc && !calls) fail("no Vulkan projections");
    printf("dispatches=%" PRIu64 " projected=%" PRIu64 " staged-bytes=%" PRIu64 "\n",
           calls, outputs, moved);
    cache_close(&weights, &gpu);
    close_probe(&gpu);
    return rc;
}
