/* One model and one context held across many requests (chat turns, server calls), on the card when the
 * build has one and on the CPU otherwise. The context remembers the ids it holds. A new prompt goes back
 * to the latest checkpoint at or before its first id that differs and feeds only the rest; by the law the
 * bytes are those of the whole prompt fed from position 0. */
#ifndef DF_RUN_H
#define DF_RUN_H
#include "df_model.h"

typedef struct df_run df_run;

/* target: the PTX file (CUDA), the Metal source (Metal) or the thread count (CPU). paths: mods, the
 * model, its table, as df_model_load takes them. n_ctx: positions the context holds. n_keep: checkpoints. */
df_run *df_run_open(const char *target, const char **paths, int n_paths, int n_ctx, int n_keep, char *err, int cap);
void df_run_close(df_run *r);
int df_run_kv(int fmt);     /* the experiment --kv (0, 16, 8, 3) for the next df_run_open; 1 refused */
const df_model *df_run_model(const df_run *r);
const char *df_run_device(const df_run *r);
int df_run_ctx(const df_run *r);
int df_run_pos(const df_run *r);
const int32_t *df_run_ids(const df_run *r);     /* the ids the context holds, df_run_pos of them */

/* Make the context hold ids[0 .. n) and leave the logits of position n - 1 in df_run_logits. A checkpoint
 * is saved after ids[0 .. marks[i]) for each mark (ascending; turn starts; a mark of n is saved at n - 1,
 * so the same prompt again feeds one id), so a later prompt that shares that much goes back there. *fed: the ids fed by this call (n less the ids reused). Nonzero on refusal
 * (n outside 1 .. n_ctx, a bad id, a refused pass); the context then holds nothing. */
int df_run_feed(df_run *r, const int32_t *ids, int n, const int *marks, int n_marks, int *fed);
/* Pictures among the prompt: picture i fills cells pics[i].at .. at + nx * ny (ascending, apart, each cell
 * holding the model's image id, ple_img) with rows of the trunk's width at M-RoPE positions (df_feed_picture).
 * key: a digest that names the picture's rows (the caller's: its file and size budget); the context compares
 * keys where it compares ids, so a picture already held is not fed again. rows(user, i) is called only for a
 * picture that must be fed and gives its nx * ny rows (held by the caller until the next call), or NULL to
 * refuse. A prompt may not end inside a picture, and a mark inside one moves to its start. */
typedef struct { int at, nx, ny; uint8_t key[32]; } df_run_pic;
typedef const float *(*df_rows_fn)(void *user, int i);
int df_run_feed_pics(df_run *r, const int32_t *ids, int n, const df_run_pic *pics, int n_pics, df_rows_fn rows, void *user,
                     const int *marks, int n_marks, int *fed);
/* 1 when this build feeds pictures (df_run_feed_pics); every build does now. */
int df_run_has_pictures(const df_run *r);
/* One more id at df_run_pos; its logits in df_run_logits. Nonzero on refusal (full context, bad id). */
int df_run_step(df_run *r, int32_t id);
const float *df_run_logits(const df_run *r);
/* Forget the context's ids and checkpoints (position 0). */
void df_run_reset(df_run *r);
/* The stash: up to bytes of host memory for conversations set aside (0: none). When a prompt shares little of
 * the context's conversation, that one's latest checkpoint and the caches before it go to the stash; a later
 * prompt that continues it comes back from there with a copy instead of feeding it again. */
void df_run_stash(df_run *r, size_t bytes);
/* restored: 0 none, 1 from the stash, 2 from the store. */
void df_run_stash_stats(const df_run *r, int *n, size_t *bytes, int *restored);
/* The store: up to bytes of disk in dir (made if missing; 0 or NULL: none) for conversations set aside, one file
 * each, kept across processes. Whatever the stash takes also goes there, and df_run_park adds the context's own;
 * a prompt that continues one further than the context and the stash can comes back from its file, read whole
 * and checked against its state digest first. Over bytes, the files used longest ago go. paths: as
 * df_run_open took them (the files' fingerprint names the model). Nonzero when dir cannot be used. */
int df_run_store(df_run *r, const char *dir, size_t bytes, const char **paths, int n_paths);
void df_run_store_stats(const df_run *r, int *n, size_t *bytes);
/* Before the model leaves memory: the context's conversation (its latest checkpoint) into the store. */
void df_run_park(df_run *r);
#endif
