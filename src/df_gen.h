/* One answer: a prompt fed through df_run, then ids drawn one at a time (L-7: the argmax, or df_sample keyed
 * on the drawn id's position) until the caller ends it, the limit, or the context is full. The digests are
 * ask.sh's (the SHA-256 of the prompt ids on one line, and of the answer ids one a line), so a receipt of a
 * single question can be checked against ask.sh. */
#ifndef DF_GEN_H
#define DF_GEN_H
#include "df_run.h"

enum { DF_FIN_STOP, DF_FIN_LENGTH, DF_FIN_CANCEL, DF_FIN_REFUSED, DF_FIN_DEAD };     /* DEAD: the grammar allowed no id */

/* A constraint on the next id (JSON mode): fills ok[i] for the n candidates (best first, in L-7 order)
 * with 1 for each id allowed. */
typedef void (*df_allow_fn)(void *user, const int32_t *cand, int n, uint8_t *ok);

typedef struct {
    df_sampler s;               /* temp 0: greedy */
    int max;                    /* most answer ids, the end id included */
    int (*on_id)(void *user, int32_t id);     /* nonzero: the answer ends with this id */
    void *user;
    df_allow_fn allow; void *allow_user;      /* NULL: every id */
    volatile int *cancel;       /* nonzero: no further id */
    int think_max;              /* > 0: the answer starts in its think block, and its think_max-th id there is think_close */
    int32_t think_close;
    const df_run_pic *pics; int n_pics;       /* pictures among the prompt (df_run_feed_pics), their rows from rows */
    df_rows_fn rows; void *rows_user;
} df_gen_opts;

typedef struct {
    int n_prompt, fed, n;       /* prompt ids, prompt ids fed (the rest reused), answer ids */
    int32_t *ids;               /* the answer ids (malloc'd) */
    int finish;                 /* DF_FIN_* */
    int think_capped;           /* 1: the think budget closed the reasoning (think_max reached before the model closed it) */
    double t_feed, t_gen;       /* seconds feeding the prompt, drawing the answer */
    char prompt_sha[65], answer_sha[65];
} df_gen_out;

int df_gen(df_run *r, const int32_t *prompt, int n, const int *marks, int n_marks, const df_gen_opts *o, df_gen_out *out);
void df_gen_free(df_gen_out *out);
double df_now(void);
/* The SHA-256 of ids as text, one line of n ids (sep ' ', end '\n') or one id a line (sep '\n'), as hex. */
void df_ids_sha(const int32_t *ids, int n, char sep, char hex[65]);
#endif
