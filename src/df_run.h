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
/* One more id at df_run_pos; its logits in df_run_logits. Nonzero on refusal (full context, bad id). */
int df_run_step(df_run *r, int32_t id);
const float *df_run_logits(const df_run *r);
/* Forget the context's ids and checkpoints (position 0). */
void df_run_reset(df_run *r);
/* The stash: up to bytes of host memory for conversations set aside (0: none). When a prompt shares little of
 * the context's conversation, that one's latest checkpoint and the caches before it go to the stash; a later
 * prompt that continues it comes back from there with a copy instead of feeding it again. */
void df_run_stash(df_run *r, size_t bytes);
void df_run_stash_stats(const df_run *r, int *n, size_t *bytes, int *restored);
#endif
