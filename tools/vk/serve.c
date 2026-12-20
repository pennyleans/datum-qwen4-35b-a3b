/* Exercise the existing loopback server with one model per process.
 * The CPU graph calls our projection kernels in the serialized answer path. */
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include "projections.h"

static df_kernels projection_set;
#define df_ref projection_set
#include "../../src/df_run.c"
#undef _POSIX_C_SOURCE
#define main command_main
#include "../../src/datum.c"
#undef main
#undef df_ref

int main(int argc, char **argv) {
    if (argc < 4 || argc > 6) fail("expected SHADER PORT MODEL [ENGRAM [PROJECTOR]]");
    setvbuf(stdout, NULL, _IONBF, 0);
    projection_set = vk_projections(argv[1]);
    char *args[16] = {argv[0], "serve", "--keep-alive", "0", "--host", "127.0.0.1",
                      "--port", argv[2], "--ctx", argc == 4 ? "4096" : "512"};
    int n = 10;
    if (argc == 6) {
        args[n++] = "--mmproj";
        args[n++] = argv[5];
    }
    args[n++] = "1";
    args[n++] = argv[3];
    if (argc >= 5) args[n++] = argv[4];
    int rc = command_main(n, args);
    cache_close(&weights, &gpu);
    close_probe(&gpu);
    return rc;
}
