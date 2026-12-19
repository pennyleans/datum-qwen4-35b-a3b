/* The pictures of one chat request: content parts in (data URIs or base64), their size in rows for the
 * prompt (df_chat_opts.image), their cells among the prompt's ids (df_run_pic), and their rows from the vision
 * tower only when the context must feed them (df_rows_fn). A picture's key is the SHA-256 of its file's digest
 * and its size, so the same file at the same budget is the same cells to the context. */
#ifndef DF_PICS_H
#define DF_PICS_H
#include "df_json.h"
#include "df_run.h"
#include "df_vis.h"

typedef struct df_pics df_pics;

/* v: the opened tower; K, threads: its CPU kernels; min_tok, max_tok: the rows a picture may take. */
df_pics *df_pics_new(const df_vis *v, const df_kernels *K, int threads, int min_tok, int max_tok);
void df_pics_free(df_pics *p);
/* The rows from enc(user, rgb, W, H, out) (0 on success; the bytes of df_vis_encode) instead of the CPU tower. */
void df_pics_encoder(df_pics *p, int (*enc)(void *, const uint8_t *, int, int, float *), void *user);
/* df_chat_opts.image: a part (an image or image_url object, or a base64 string) read and sized; its rows. */
int df_pics_part(void *p, const dj *part, char *err, int cap);
/* The pictures' cells: each run of pad among ids[0 .. n), in order, is the next picture. Nonzero when the runs
   do not match the pictures read. */
int df_pics_place(df_pics *p, const int32_t *ids, int n, int32_t pad);
int df_pics_count(const df_pics *p);
const df_run_pic *df_pics_list(const df_pics *p);
/* df_rows_fn: picture i's rows from the tower (held until the next call); NULL on refusal. */
const float *df_pics_rows(void *p, int i);
/* Rows the tower made in this request, and its seconds. */
void df_pics_stats(const df_pics *p, int *rows, double *seconds);
#endif
