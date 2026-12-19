/* datum chat: a conversation in the terminal on one resident model. Each turn renders the whole conversation
 * with the upstream encoder (reasoning kept, as upstream does) and feeds only what the context does not
 * hold yet, so a turn costs its own text. */
#define _POSIX_C_SOURCE 200809L
#include "datum.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

static volatile sig_atomic_t stop_now, generating;
static void on_int(int sig) {
    (void)sig;
    if (generating) { stop_now = 1; signal(SIGINT, on_int); return; }
    fputs("\n", stderr);
    _Exit(0);
}

typedef struct {
    df_stream *st;
    int tty, think, part, shown_think, n_think;
    db text, reasoning, calls;
} turn;

static void emit(void *u, int part, const char *s, size_t n) {
    turn *t = (turn *)u;
    if (part == DF_PART_THINK) {
        db_put(&t->reasoning, s, n);
        if (!t->think) return;
        if (!t->shown_think) { fputs(t->tty ? "\033[2m" : "<think>\n", stdout); t->shown_think = 1; }
        fwrite(s, 1, n, stdout);
    } else {
        if (t->shown_think && t->part == DF_PART_THINK) fputs(t->tty ? "\033[0m\n\n" : "\n</think>\n\n", stdout);
        if (part == DF_PART_CALL) {
            db name = {0}, args = {0};
            if (!df_chat_call(s, n, NULL, &name, &args)) {
                if (t->calls.n) db_s(&t->calls, ",");
                db_s(&t->calls, "{\"type\":\"function\",\"function\":{\"name\":"); db_str(&t->calls, name.p ? name.p : "", name.n);
                db_s(&t->calls, ",\"arguments\":"); db_str(&t->calls, args.p, args.n); db_s(&t->calls, "}}");
                printf("%s[tool call] %s %s%s\n", t->tty ? "\033[36m" : "", name.p ? name.p : "", args.p, t->tty ? "\033[0m" : "");
            }
            db_free(&name); db_free(&args);
        } else {
            db_put(&t->text, s, n);
            fwrite(s, 1, n, stdout);
        }
    }
    t->part = part;
    fflush(stdout);
}
static int on_id(void *u, int32_t id) {
    turn *t = (turn *)u;
    if (t->part == DF_PART_THINK) {
        t->n_think++;
        if (!t->think && t->tty && t->n_think % 16 == 1) { printf("\r\033[2mthinking ... %d tokens\033[0m", t->n_think); fflush(stdout); }
    }
    int end = df_stream_push(t->st, id);
    if (!t->think && t->tty && t->part != DF_PART_THINK && t->n_think) { /* the counter line goes once text starts */ }
    return end;
}

/* One line, or several between lines of three double quotes. NULL at the end of input. */
static char *read_input(int tty) {
    db b = {0};
    char line[4096];
    int multi = 0;
    for (;;) {
        if (!fgets(line, sizeof line, stdin)) { if (b.n) break; db_free(&b); return NULL; }
        size_t L = strlen(line);
        int whole = L && line[L - 1] == '\n';
        if (!multi && !b.n && !strcmp(line, "\"\"\"\n")) { multi = 1; continue; }
        if (multi && !strcmp(line, "\"\"\"\n")) break;
        db_put(&b, line, L);
        if (!multi && whole) break;
        if (multi && whole && tty) { fputs(". ", stdout); fflush(stdout); }
    }
    while (b.n && (b.p[b.n - 1] == '\n' || b.p[b.n - 1] == '\r')) b.p[--b.n] = 0;
    if (!b.p) db_put(&b, "", 0);
    return b.p;
}

static void help(void) {
    puts("  /effort xhigh|high|low|off   how much the model reasons first\n"
         "  /think show|hide             show the reasoning as it comes, or only count it\n"
         "  /system TEXT                 a system message at the start (/system alone clears it)\n"
         "  /temp T  /seed S             sampling (temp 0: greedy, the same answer every time)\n"
         "  /retry                       draw the last answer again (the next seed when sampling)\n"
         "  /reset                       a new conversation\n"
         "  /save FILE  /load FILE       the conversation as OpenAI chat messages (JSON)\n"
         "  /receipt                     the last answer's receipt\n"
         "  /quit                        leave (or Ctrl-D); Ctrl-C stops an answer\n"
         "  \"\"\" on a line of its own starts and ends a message of several lines");
}

int datum_chat(df_run *r, df_chat *c, datum_cfg *cfg) {
    int tty = isatty(fileno(stdout)), in_tty = isatty(fileno(stdin));
    db hist = {0}, sys = {0}, receipt = {0};      /* hist: the messages after the system one, comma-separated */
    size_t user_end = 0;                         /* hist bytes through the last user message (for /retry) */
    char err[256];
    signal(SIGINT, on_int);
    if (in_tty) {
        printf("%sDatum %s%s  %s on %s, %d positions\n", tty ? "\033[1m" : "", DATUM_VERSION, tty ? "\033[0m" : "", cfg->name, df_run_device(r), df_run_ctx(r));
        printf("effort %s, %s; /help for commands\n", cfg->effort, cfg->s.temp > 0.0f ? "sampled" : "greedy (temp 0)");
    }
    for (;;) {
        if (in_tty) { printf("\n%s>%s ", tty ? "\033[1m" : "", tty ? "\033[0m" : ""); fflush(stdout); }
        char *in = read_input(in_tty);
        if (!in) break;
        int retry = 0;
        if (in[0] == '/') {
            char *arg = strchr(in, ' ');
            if (arg) *arg++ = 0;
            if (!strcmp(in, "/quit") || !strcmp(in, "/exit")) { free(in); break; }
            else if (!strcmp(in, "/help")) help();
            else if (!strcmp(in, "/effort") && arg && (!strcmp(arg, "xhigh") || !strcmp(arg, "high") || !strcmp(arg, "low") || !strcmp(arg, "off"))) {
                static char e[8]; snprintf(e, sizeof e, "%s", arg); cfg->effort = e; printf("effort %s\n", e);
            }
            else if (!strcmp(in, "/think") && arg && (!strcmp(arg, "show") || !strcmp(arg, "hide"))) cfg->think = !strcmp(arg, "show");
            else if (!strcmp(in, "/system")) { sys.n = 0; if (arg && *arg) db_str(&sys, arg, strlen(arg)); }
            else if (!strcmp(in, "/temp") && arg && df_sampler_flag(&cfg->s, "--temp", arg) == 1) printf("temp %g\n", (double)cfg->s.temp);
            else if (!strcmp(in, "/seed") && arg && df_sampler_flag(&cfg->s, "--seed", arg) == 1) printf("seed %llu\n", (unsigned long long)cfg->s.seed);
            else if (!strcmp(in, "/reset")) { hist.n = 0; user_end = 0; if (hist.p) hist.p[0] = 0; puts("a new conversation"); }
            else if (!strcmp(in, "/receipt")) puts(receipt.n ? receipt.p : "no answer yet");
            else if (!strcmp(in, "/retry") && user_end && user_end < hist.n) { hist.n = user_end; hist.p[hist.n] = 0; retry = 1; cfg->s.seed++; }
            else if (!strcmp(in, "/save") && arg) {
                FILE *f = fopen(arg, "wb");
                if (!f) printf("cannot write %s\n", arg);
                else {
                    fputs("[", f);
                    if (sys.n) fprintf(f, "{\"role\":\"system\",\"content\":%s}%s", sys.p, hist.n ? "," : "");
                    fprintf(f, "%s]\n", hist.n ? hist.p : "");
                    fclose(f); printf("saved %s\n", arg);
                }
            }
            else if (!strcmp(in, "/load") && arg) {
                FILE *f = fopen(arg, "rb");
                size_t n = 0; char *t = NULL;
                long L = f && !fseek(f, 0, SEEK_END) ? ftell(f) : -1;           /* a regular file */
                if (f && L >= 0 && !fseek(f, 0, SEEK_SET)) { n = (size_t)L; t = (char *)malloc(n + 1); if (t && fread(t, 1, n, f) != n) n = 0; }
                if (f) fclose(f);
                dj *m = t ? dj_parse(t, n, err, sizeof err) : NULL;
                if (!m || m->t != DJ_ARR) printf("cannot read %s: %s\n", arg, m ? "expected an array" : t ? err : "not a readable file");
                else {
                    hist.n = 0; sys.n = 0; user_end = 0; db_put(&hist, "", 0);
                    for (dj *x = m->kid; x; x = x->next) {
                        const char *role = dj_str(dj_get(x, "role"));
                        if (role && !strcmp(role, "system") && !sys.n && x == m->kid) { const dj *ct = dj_get(x, "content"); if (ct && ct->t == DJ_STR) db_str(&sys, ct->s, ct->n); continue; }
                        if (hist.n) db_s(&hist, ",");
                        db_json(&hist, x);
                        if (role && !strcmp(role, "user")) user_end = hist.n;
                    }
                    printf("loaded %d messages\n", dj_count(m));
                }
                dj_free(m); free(t);
            }
            else puts("unknown command or value; /help lists them");
            if (!retry) { free(in); continue; }
        }
        if (!retry) {
            if (!in[0]) { free(in); continue; }
            if (hist.n) db_s(&hist, ",");
            db_s(&hist, "{\"role\":\"user\",\"content\":"); db_str(&hist, in, strlen(in)); db_s(&hist, "}");
            user_end = hist.n;                  /* /retry cuts the history back to here */
        }
        free(in);
        /* the whole conversation, rendered */
        db all = {0};
        db_s(&all, "[");
        if (sys.n) { db_s(&all, "{\"role\":\"system\",\"content\":"); db_put(&all, sys.p, sys.n); db_s(&all, "}"); if (hist.n) db_s(&all, ","); }
        if (hist.n) db_put(&all, hist.p, hist.n);
        db_s(&all, "]");
        dj *msgs = dj_parse(all.p, all.n, err, sizeof err);
        db_free(&all);
        int32_t *ids = NULL; int marks[3], nm = 0;
        df_chat_opts co = {cfg->effort, 1, NULL, NULL, NULL, NULL};
        int n = msgs ? df_chat_render(c, msgs, NULL, &co, &ids, marks, &nm, err, sizeof err) : -1;
        dj_free(msgs);
        if (n < 0) { printf("refused: %s\n", err); continue; }
        if (n >= df_run_ctx(r)) { printf("the conversation (%d ids) fills the context of %d; /reset to start again\n", n, df_run_ctx(r)); free(ids); continue; }
        turn t = {0};
        t.tty = tty; t.think = cfg->think; t.part = strcmp(cfg->effort, "off") ? DF_PART_THINK : DF_PART_TEXT;
        t.st = df_stream_new(c, t.part == DF_PART_THINK, NULL, 0, emit, &t);
        df_gen_opts o = {cfg->s, cfg->max ? cfg->max : df_run_ctx(r) - n, on_id, &t, NULL, NULL, (volatile int *)&stop_now,
                         t.part == DF_PART_THINK ? cfg->think_max : 0, df_chat_id(c, DF_THINK_C), NULL, 0, NULL, NULL};
        df_gen_out g;
        stop_now = 0; generating = 1;
        if (in_tty) putchar('\n');
        df_gen(r, ids, n, marks, nm, &o, &g);
        generating = 0;
        df_stream_end(t.st);
        if (t.shown_think && t.part == DF_PART_THINK) fputs(tty ? "\033[0m\n" : "\n</think>\n", stdout);
        if (!t.think && tty && t.n_think) printf("\r\033[K");
        receipt.n = 0; datum_receipt(&receipt, cfg, df_run_device(r), &cfg->s, cfg->effort, o.think_max, &g);
        if (in_tty)
            printf("\n%s[%d ids, %.1f ids/s; prompt %d ids, %d reused, %.1f s%s%s]%s\n", tty ? "\033[2m" : "", g.n,
                   g.t_gen > 0 ? (double)g.n / g.t_gen : 0.0, g.n_prompt, g.n_prompt - g.fed, g.t_feed,
                   g.finish == DF_FIN_STOP ? "" : "; ", g.finish == DF_FIN_STOP ? "" : datum_finish(g.finish), tty ? "\033[0m" : "");
        else putchar('\n');
        fflush(stdout);
        if (g.finish != DF_FIN_REFUSED) {    /* the answer joins the conversation as the encoder renders it */
            db_s(&hist, ",{\"role\":\"assistant\",\"content\":"); db_str(&hist, t.text.p ? t.text.p : "", t.text.n);
            if (t.reasoning.n) { db_s(&hist, ",\"reasoning_content\":"); db_str(&hist, t.reasoning.p, t.reasoning.n); }
            if (t.calls.n) { db_s(&hist, ",\"tool_calls\":["); db_put(&hist, t.calls.p, t.calls.n); db_s(&hist, "]"); }
            db_s(&hist, "}");
        } else printf("refused: the forward pass failed; the context starts again\n");
        df_stream_free(t.st); db_free(&t.text); db_free(&t.reasoning); db_free(&t.calls);
        df_gen_free(&g); free(ids);
    }
    db_free(&hist); db_free(&sys); db_free(&receipt);
    return 0;
}
