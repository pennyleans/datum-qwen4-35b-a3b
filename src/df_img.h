/* df_img: a picture file in memory to 8-bit RGB. PNG and baseline or progressive JPEG through stb_image
 * (compiled scalar only, STBI_NO_SIMD, so every machine decodes the same bytes), and binary PPM (P6, maxval 255). */
#ifndef DF_IMG_H
#define DF_IMG_H
#include <stddef.h>
#include <stdint.h>

#define DF_IMG_MAX_SIDE 8192     /* a decoded picture is at most 192 MiB (a 64 MiB request could otherwise unpack to 768 MiB) */

/* Decodes buf[0..n). On success *rgb is malloc'd w*h*3 bytes (row-major, top row first) and 0 is returned;
 * otherwise err gets the reason and -1 is returned. Alpha is dropped as stock does (no blend). */
int df_img_decode(const uint8_t *buf, size_t n, uint8_t **rgb, int *w, int *h, char *err, size_t errn);

#endif
