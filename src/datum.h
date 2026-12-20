/* What datum's commands share: the settings of one run and the receipt of an answer. */
#ifndef DATUM_H
#define DATUM_H
#include "df_chat.h"
#include "df_gen.h"
#include "df_pics.h"

#define DATUM_VERSION "0.3.0"

typedef struct {
    const char *target;                 /* PTX, Metal source, or CPU threads */
    const char *paths[8]; int n_paths;  /* the model's files, as df_model_load takes them */
    const char *model;                  /* the model file (its tokenizer and chat protocol) */
    const char *name;                   /* the model's name in the API */
    int ctx, keep, max;                 /* positions, checkpoints, most answer ids (0: the context's room) */
    df_sampler s;
    const char *effort;                 /* xhigh, high, low, off */
    int think;                          /* chat: 1 show reasoning, 0 hide it */
    int think_max;                      /* > 0: reasoning ends after this many ids (</think> takes the last place) */
    const char *host; int port;         /* serve */
    const char *receipts;               /* serve: a directory for one receipt per answer, or NULL */
    int stash_mb;                       /* serve: host memory for conversations set aside (multi-chat cache) */
    int keep_alive;                     /* serve: seconds with no request before the model leaves memory (0: never);
                                           a worker process holds the model and exits, the next request starts one */
    int worker;                         /* serve: >= 0 in the worker, the socket its connections come on; -1 else */
    char **argv;                        /* serve: the command line, for starting a worker */
    const char *store; int store_mb;    /* serve, feed: a directory for conversations set aside on disk, and its bound */
    int think_inline;                   /* serve: reasoning inside the content as <think>...</think> (else reasoning_content) */
    int cors_all;                       /* serve: any web page may call (else this machine's own pages only) */
    const char *api_key;                /* serve: a key every request must carry, or NULL */
    const char *mmproj;                 /* the vision tower file, or NULL: pictures refused */
    int image_max;                      /* rows a picture may take (8 .. 4096) */
    const df_vis *vis; const df_kernels *vis_k; int vis_threads; int32_t image_pad;     /* set when mmproj opens */
    void *vis_card;                     /* the tower on the card (df_vis_card), when the build has one and its module is found */
} datum_cfg;
/* The pictures of one request when the tower is open, else NULL. */
df_pics *datum_pics(const datum_cfg *cfg);

/* The receipt of one answer as a JSON object: what replays it (files, sampler, prompt and answer digests). */
void datum_receipt(db *b, const datum_cfg *cfg, const char *device, const df_sampler *s, const char *effort, int think_max, const df_gen_out *g);
const char *datum_finish(int finish);   /* the OpenAI finish reason: stop, length, ... */

int datum_chat(df_run *r, df_chat *c, datum_cfg *cfg);
int datum_serve(df_run *r, df_chat *c, datum_cfg *cfg);     /* r NULL: the front, which starts a worker to hold the model */
/* serve with --store, before the model loads (before any other thread): SIGTERM, SIGINT and SIGHUP go to one
   thread, which keeps the context's conversation in the store once the server runs, then ends the process. */
void datum_serve_signals(void);
/* The prompt of a request (an OpenAI chat or text completion body) as the server makes it: its ids on one
 * line, or with segments its segments, one JSON [special, text] a line. */
/* An answer again from its receipt file (serve --receipts): the same prompt ids, sampler and JSON constraint,
 * id by id. 0 when every id matches. */
int datum_replay(df_run *r, df_chat *c, datum_cfg *cfg, const char *text, size_t n);
int datum_render(df_chat *c, const datum_cfg *cfg, const char *body, size_t n, int segments);
#endif
