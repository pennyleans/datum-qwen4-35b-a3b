/* SHA-256 of files read past the page cache 64 MiB at a time, as a mod's pin check (df_mod.c) reads
 * the files it pins: one line a file, the digest, the bytes and the seconds it took.
 * build: cc -std=c17 -O2 -Isrc tools/sha_file.c src/sha256.c -o sha_file */
#define _GNU_SOURCE
#include "df.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
    const size_t span = (size_t)64 << 20;
    void *buf = NULL;
    if (argc < 2) { fprintf(stderr, "usage: sha_file FILE...\n"); return 2; }
    if (posix_memalign(&buf, 4096, span)) { fprintf(stderr, "refused: host memory\n"); return 3; }
    for (int a = 1; a < argc; a++) {
        int fd = -1;
#ifdef O_DIRECT
        fd = open(argv[a], O_RDONLY | O_DIRECT);
#endif
        if (fd < 0) fd = open(argv[a], O_RDONLY);
        if (fd < 0) { perror(argv[a]); return 1; }
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        df_sha256_ctx c;
        df_sha256_init(&c);
        size_t total = 0;
        ssize_t r;
        while ((r = read(fd, buf, span)) > 0) { df_sha256_update(&c, buf, (size_t)r); total += (size_t)r; }
        close(fd);
        if (r < 0) { perror(argv[a]); return 1; }
        uint8_t h[32];
        char hex[65];
        df_sha256_final(&c, h);
        df_hex(h, 32, hex);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        printf("%s  %s  %zu bytes  %.2f s\n", hex, argv[a], total, (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec));
    }
    free(buf);
    return 0;
}
