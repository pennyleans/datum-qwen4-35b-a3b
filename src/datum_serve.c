/* datum serve: the OpenAI and Ollama HTTP APIs on one resident model.
 * One answer at a time (the forward pass has no batch axis): requests wait their turn in order of arrival,
 * and cheap requests (models, health) are answered at once. An answer stops when its client goes away.
 *   OpenAI  GET /v1/models, POST /v1/chat/completions, POST /v1/completions
 *   Ollama  GET /api/tags, /api/version, /api/ps, POST /api/chat, /api/generate, /api/show
 *   GET /health
 * At temperature 0 an answer is a function of the request alone: the same request gives the same bytes,
 * whatever the context held before, and every answer carries its receipt. */
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <direct.h>
#define gmtime_r(src, dst) gmtime_s((dst), (src))
typedef SOCKET net_fd;
#define NET_INVALID INVALID_SOCKET
#define net_close closesocket
#define net_interrupted() (WSAGetLastError() == WSAEINTR)
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <sys/time.h>
#ifdef __linux__
/* Keep the C17 library ABI when building against recent glibc headers. */
extern int accept4(int, struct sockaddr *, socklen_t *, int);
#endif
typedef int net_fd;
#define NET_INVALID (-1)
#define net_close close
#define net_interrupted() (errno == EINTR)
#endif
#include "datum.h"
#include "df_grammar.h"
#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

typedef struct {
    df_run *r; df_chat *c; datum_cfg *cfg;
    df_gvocab *gv;                           /* JSON mode: the bytes of every id */
    pthread_mutex_t mu; pthread_cond_t cv;
    unsigned long next_ticket, serving;      /* answers in order of arrival */
    unsigned long count;                     /* answers given, for ids */
    long long started;
    int loopback, live;                      /* bound to this machine only; connections open */
    int ctx; char device[64];                /* the run's */
    double last;                             /* worker: when the last connection came or answer ended */
    int front;                               /* no model here: a worker process holds it (keep_alive > 0) */
    pthread_mutex_t hand;                    /* front: one handoff at a time */
    pid_t worker; int pass;                  /* front: the worker and the socket connections go over */
    time_t handed;                           /* front: when the worker last took a connection */
    int leaving, turn_held;                  /* worker: on its way out (no connection is taken); the keeper holds the turn */
} server;

#define BODY_MAX (8L << 20)                 /* bytes a request body may take */
#define BODY_MAX_PICS (64L << 20)           /* with the tower open: pictures come as base64 */
static long body_max = BODY_MAX;
#define LIVE_MAX 64                         /* connections at once */
#define IDLE_S 300                          /* seconds a connection may wait to send its next request */
#define STALL_S 60                          /* seconds a client may leave an answer unread */

typedef struct { server *s; net_fd fd; char peer[64]; } conn;

/* ---- HTTP ---- */

typedef struct {
    char method[8], path[512];
    int keep, http10;
    char origin[256], auth[512], host[256];
    char *body; size_t n;
} request;

static int send_all(net_fd fd, const char *p, size_t n) {
    while (n) {
        ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k < 0 && net_interrupted()) continue;
        if (k <= 0) return 1;
        p += k; n -= (size_t)k;
    }
    return 0;
}

/* Reads one request; buf keeps bytes past it for the next one on the connection. 0 ok, 1 closed, 2 bad, 3 too large. */
static int read_request(net_fd fd, db *buf, request *q) {
    memset(q, 0, sizeof *q);
    size_t he = 0;
    for (;;) {
        char *e = buf->p ? strstr(buf->p, "\r\n\r\n") : NULL;
        if (e) { he = (size_t)(e - buf->p) + 4; break; }
        if (buf->n > 65536) return 3;
        char t[8192];
        ssize_t k = recv(fd, t, sizeof t, 0);
        if (k < 0 && net_interrupted()) continue;
        if (k <= 0) return 1;
        db_put(buf, t, (size_t)k);
    }
    char ver[16] = "";
    if (sscanf(buf->p, "%7s %511s %15s", q->method, q->path, ver) != 3) return 2;
    q->http10 = !strcmp(ver, "HTTP/1.0");
    q->keep = !q->http10;
    long len = 0;
    int chunked = 0;
    for (char *h = strstr(buf->p, "\r\n") + 2; h < buf->p + he - 2;) {
        char *eol = strstr(h, "\r\n");
        char *colon = memchr(h, ':', (size_t)(eol - h));
        if (colon) {
            char *v = colon + 1;
            while (*v == ' ' || *v == '\t') v++;
            size_t kl = (size_t)(colon - h), vl = (size_t)(eol - v);
            if (kl == 14 && !strncasecmp(h, "content-length", 14)) len = strtol(v, NULL, 10);
            else if (kl == 10 && !strncasecmp(h, "connection", 10)) { if (!strncasecmp(v, "close", 5)) q->keep = 0; else if (!strncasecmp(v, "keep-alive", 10)) q->keep = 1; }
            else if (kl == 17 && !strncasecmp(h, "transfer-encoding", 17) && !strncasecmp(v, "chunked", 7)) chunked = 1;
            else if (kl == 6 && !strncasecmp(h, "origin", 6) && vl < sizeof q->origin) { memcpy(q->origin, v, vl); q->origin[vl] = 0; }
            else if (kl == 4 && !strncasecmp(h, "host", 4) && vl < sizeof q->host) { memcpy(q->host, v, vl); q->host[vl] = 0; }
            else if (kl == 13 && !strncasecmp(h, "authorization", 13) && vl < sizeof q->auth) { memcpy(q->auth, v, vl); q->auth[vl] = 0; }
        }
        h = eol + 2;
    }
    if (chunked) return 2;
    if (len < 0 || len > body_max) return 3;
    while (buf->n - he < (size_t)len) {
        char t[65536];
        ssize_t k = recv(fd, t, sizeof t, 0);
        if (k < 0 && net_interrupted()) continue;
        if (k <= 0) return 1;
        db_put(buf, t, (size_t)k);
    }
    q->n = (size_t)len;
    q->body = (char *)malloc(q->n + 1);
    if (!q->body) return 3;
    memcpy(q->body, buf->p + he, q->n); q->body[q->n] = 0;
    memmove(buf->p, buf->p + he + len, buf->n - he - (size_t)len);
    buf->n -= he + (size_t)len; buf->p[buf->n] = 0;
    return 0;
}

/* Browsers may call only from this machine's own pages (as Ollama does); --cors * opens it. */
static int origin_ok(const char *o) {
    static const char *const ok[] = {"http://localhost", "https://localhost", "http://127.0.0.1", "https://127.0.0.1", "http://[::1]", "https://[::1]",
                                     "app://", "file://", "tauri://", "vscode-webview://", "vscode-file://", "chrome-extension://", "moz-extension://", "safari-web-extension://"};
    if (!*o) return 0;
    for (size_t i = 0; i < sizeof ok / sizeof *ok; i++) {
        size_t L = strlen(ok[i]);
        if (!strncmp(o, ok[i], L) && (ok[i][L - 1] == '/' || o[L] == 0 || o[L] == ':' || o[L] == '/')) return 1;
    }
    return 0;
}

/* A server on this machine's loopback answers only requests addressed to this machine by name or number: a web page
 * that points its own domain at 127.0.0.1 (DNS rebinding) sends its own name. Docker's host.docker.internal passes. */
static int host_ok(const char *h) {
    char name[256];
    size_t n = strlen(h);
    if (!n) return 1;                                     /* HTTP/1.0 without Host */
    if (h[0] == '[') return 1;                            /* an IPv6 address */
    const char *c = strrchr(h, ':');
    if (c) n = (size_t)(c - h);
    if (n >= sizeof name) return 0;
    for (size_t i = 0; i < n; i++) name[i] = (char)tolower((unsigned char)h[i]);
    name[n] = 0;
    int digits = 1;
    for (size_t i = 0; i < n; i++) if (!isdigit((unsigned char)name[i]) && name[i] != '.') digits = 0;
    if (digits) return 1;                                 /* an IPv4 address */
    static const char *const end[] = {".localhost", ".local", ".internal"};
    if (!strcmp(name, "localhost")) return 1;
    for (size_t i = 0; i < sizeof end / sizeof *end; i++) { size_t L = strlen(end[i]); if (n > L && !strcmp(name + n - L, end[i])) return 1; }
    char me[256];
    if (!gethostname(me, sizeof me)) { me[sizeof me - 1] = 0; if (!strcasecmp(name, me)) return 1; }
    return 0;
}

static void head(conn *k, const request *q, int code, const char *type, long long len, int keep) {
    const char *why = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 403 ? "Forbidden" : code == 404 ? "Not Found" :
                      code == 405 ? "Method Not Allowed" : code == 413 ? "Payload Too Large" : code == 501 ? "Not Implemented" : code == 503 ? "Service Unavailable" : "Error";
    db h = {0};
    db_printf(&h, "HTTP/1.1 %d %s\r\nServer: datum/" DATUM_VERSION "\r\nContent-Type: %s\r\n", code, why, type);
    if (len >= 0) db_printf(&h, "Content-Length: %lld\r\n", len);
    db_s(&h, keep ? "Connection: keep-alive\r\n" : "Connection: close\r\n");
    if (len < 0) db_s(&h, "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n");
    if (k->s->cfg->cors_all || origin_ok(q->origin))
        db_printf(&h, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n",
                  k->s->cfg->cors_all ? "*" : q->origin);
    db_s(&h, "\r\n");
    send_all(k->fd, h.p, h.n);
    db_free(&h);
}
static void reply(conn *k, const request *q, int code, const char *type, const char *body, size_t n) {
    head(k, q, code, type, (long long)n, q->keep);
    if (strcmp(q->method, "HEAD")) send_all(k->fd, body, n);
}
static void reply_db(conn *k, const request *q, int code, db *b) { reply(k, q, code, "application/json", b->p ? b->p : "", b->n); }
/* OpenAI's error object, or Ollama's {"error": text} under /api/. type context_length_exceeded is OpenAI's code
 * of that name, of type invalid_request_error. */
static void error(conn *k, const request *q, int code, const char *type, const char *msg) {
    db b = {0};
    int ctx = !strcmp(type, "context_length_exceeded");
    db_s(&b, "{\"error\":");
    if (!strncmp(q->path, "/api/", 5)) db_str(&b, msg, strlen(msg));
    else {
        db_s(&b, "{\"message\":"); db_str(&b, msg, strlen(msg));
        db_printf(&b, ",\"type\":\"%s\",\"param\":null,\"code\":%s}", ctx ? "invalid_request_error" : type, ctx ? "\"context_length_exceeded\"" : "null");
    }
    db_s(&b, "}");
    reply_db(k, q, code, &b);
    db_free(&b);
}

/* 1 when the client has closed its side (an answer for it can stop). */
static int gone(net_fd fd) {
    struct pollfd p = {fd, POLLIN, 0};
#ifdef _WIN32
    if (WSAPoll(&p, 1, 0) <= 0) return 0;
#else
    if (poll(&p, 1, 0) <= 0) return 0;
#endif
    if (p.revents & (POLLHUP | POLLERR)) return 1;
    char c;
#ifdef _WIN32
    int k = recv(fd, &c, 1, MSG_PEEK);
#else
    ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
#endif
    return k == 0;
}

/* ---- one answer ---- */

enum { API_OPENAI_CHAT, API_OPENAI_TEXT, API_OLLAMA_CHAT, API_OLLAMA_GEN };

typedef struct {
    conn *k; const request *q;
    int api, stream, include_usage, think_inline, has_tools, json;
    const dj *tools;                    /* the request's, for the types of call arguments */
    char id[48]; long long created;
    df_stream *st;
    db text, reasoning, calls;          /* the whole answer */
    int n_calls, started_text, in_think_inline, failed;
    volatile int cancel;
    int tokens;
    df_grammar *g;                      /* JSON mode */
    int thinking;                       /* the answer is in its think block */
} job;

static void sse(job *j, db *b) {          /* one event or line of the stream */
    if (j->failed) return;
    db o = {0};
    if (j->api == API_OPENAI_CHAT || j->api == API_OPENAI_TEXT) { db_s(&o, "data: "); db_put(&o, b->p, b->n); db_s(&o, "\n\n"); }
    else { db_put(&o, b->p, b->n); db_s(&o, "\n"); }
    if (send_all(j->k->fd, o.p, o.n)) { j->failed = 1; j->cancel = 1; }
    db_free(&o);
}
static void chunk_open(job *j, db *b) {
    const char *model = j->k->s->cfg->name;
    if (j->api == API_OPENAI_CHAT) {
        db_printf(b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", j->id, j->created);
        db_str(b, model, strlen(model)); db_s(b, ",\"system_fingerprint\":\"datum-" DATUM_VERSION "\",\"choices\":[{\"index\":0,\"delta\":{");
    } else if (j->api == API_OPENAI_TEXT) {
        db_printf(b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":", j->id, j->created);
        db_str(b, model, strlen(model)); db_s(b, ",\"choices\":[{\"index\":0,\"text\":");
    } else {
        db_s(b, "{\"model\":"); db_str(b, model, strlen(model));
        char ts[40]; time_t t = (time_t)j->created; struct tm tm; gmtime_r(&t, &tm); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", &tm);
        db_printf(b, ",\"created_at\":\"%s\",", ts);
        db_s(b, j->api == API_OLLAMA_CHAT ? "\"message\":{\"role\":\"assistant\"," : "");
    }
}
/* A piece of the answer, sent as it comes when the request streams. */
static void stream_piece(job *j, int part, const char *s, size_t n) {
    db b = {0};
    chunk_open(j, &b);
    if (j->api == API_OPENAI_CHAT) {
        if (part == DF_PART_THINK && !j->think_inline) { db_s(&b, "\"reasoning_content\":"); db_str(&b, s, n); }
        else {
            db t = {0};
            if (part == DF_PART_THINK && !j->in_think_inline) { db_s(&t, "<think>\n"); j->in_think_inline = 1; }
            if (part == DF_PART_TEXT && j->in_think_inline) { db_s(&t, "\n</think>\n\n"); j->in_think_inline = 0; }
            db_put(&t, s, n);
            db_s(&b, "\"content\":"); db_str(&b, t.p, t.n); db_free(&t);
        }
        db_s(&b, "},\"finish_reason\":null}]}");
    } else if (j->api == API_OPENAI_TEXT) {
        if (part == DF_PART_THINK) { db_free(&b); return; }
        db_str(&b, s, n); db_s(&b, ",\"finish_reason\":null}]}");
    } else if (j->api == API_OLLAMA_CHAT) {
        db_s(&b, part == DF_PART_THINK ? "\"thinking\":" : "\"content\":"); db_str(&b, s, n);
        db_s(&b, part == DF_PART_THINK ? ",\"content\":\"\"},\"done\":false}" : "},\"done\":false}");
    } else {
        db_s(&b, part == DF_PART_THINK ? "\"thinking\":" : "\"response\":"); db_str(&b, s, n);
        db_s(&b, part == DF_PART_THINK ? ",\"response\":\"\",\"done\":false}" : ",\"done\":false}");
    }
    sse(j, &b);
    db_free(&b);
}
static void emit(void *u, int part, const char *s, size_t n) {
    job *j = (job *)u;
    if (part == DF_PART_CALL) {
        db name = {0}, args = {0};
        if (!j->has_tools || df_chat_call(s, n, j->tools, &name, &args)) {      /* not a call this request can take: text */
            db t = {0};
            db_s(&t, "<tool_call>"); db_put(&t, s, n); db_s(&t, "</tool_call>");
            db_put(&j->text, t.p, t.n);
            if (j->stream) stream_piece(j, DF_PART_TEXT, t.p, t.n);
            db_free(&t); db_free(&name); db_free(&args);
            return;
        }
        if (j->calls.n) db_s(&j->calls, ",");
        if (j->api == API_OPENAI_CHAT) {
            db_printf(&j->calls, "{\"index\":%d,\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", j->n_calls, strchr(j->id, '-') + 1, j->n_calls);
            db_str(&j->calls, name.p ? name.p : "", name.n); db_s(&j->calls, ",\"arguments\":"); db_str(&j->calls, args.p, args.n); db_s(&j->calls, "}}");
        } else {
            db_s(&j->calls, "{\"function\":{\"name\":"); db_str(&j->calls, name.p ? name.p : "", name.n); db_s(&j->calls, ",\"arguments\":"); db_put(&j->calls, args.p, args.n); db_s(&j->calls, "}}");
        }
        j->n_calls++;
        db_free(&name); db_free(&args);
        return;
    }
    db_put(part == DF_PART_THINK ? &j->reasoning : &j->text, s, n);
    if (j->stream) stream_piece(j, part, s, n);
}
static int on_id(void *u, int32_t id) {
    job *j = (job *)u;
    j->tokens++;
    if (j->g) df_grammar_push(j->g, id);
    int end = df_stream_push(j->st, id);
    if (!end && (j->tokens & 7) == 0 && gone(j->k->fd)) j->cancel = 1;
    return end;
}
static void allow(void *u, const int32_t *cand, int n, uint8_t *ok) { df_grammar_allow(((job *)u)->g, cand, n, ok); }

/* ---- request settings ---- */

typedef struct {
    const dj *messages, *tools, *stop, *format;
    const char *prompt, *system, *effort;
    int stream, max, raw, preserve, include_usage, json, think_inline;
    df_sampler s;
    char err[256];
} params;

static int sampler_num(df_sampler *s, const char *flag, const dj *v, char *err) {
    if (!v || v->t == DJ_NULL) return 0;
    if (v->t != DJ_NUM) { snprintf(err, 256, "%s: expected a number", flag + 2); return 1; }
    char t[64];
    double x = strtod(v->s, NULL);
    if (!strcmp(flag, "--seed")) { if (x < 0) x = -x; snprintf(t, sizeof t, "%.0f", x); }     /* negative seeds: their magnitude */
    else if (!strcmp(flag, "--top-k")) { if (x <= 0) return 0; if (x > DF_TOP_K_MAX) x = DF_TOP_K_MAX; snprintf(t, sizeof t, "%d", (int)x); }
    else if (!strcmp(flag, "--top-p")) { if (x <= 0 || x >= 1) { s->top_p = 1000000; return 0; } snprintf(t, sizeof t, "%.6f", x); }
    else { if (x < 0) x = 0; if (x > 16) x = 16; snprintf(t, sizeof t, "%.6f", x); }
    if (df_sampler_flag(s, flag, t) != 1) { snprintf(err, 256, "%s %s out of range", flag + 2, t); return 1; }
    return 0;
}

static const char *effort_of(const char *e) {           /* OpenAI and Qwen names to the protocol's four */
    if (!e) return NULL;
    if (!strcmp(e, "xhigh") || !strcmp(e, "high") || !strcmp(e, "low") || !strcmp(e, "off")) return e;
    if (!strcmp(e, "medium")) return "high";
    if (!strcmp(e, "minimal") || !strcmp(e, "none")) return "off";
    return NULL;
}

static int read_params(int api, const dj *b, const datum_cfg *cfg, params *p) {
    memset(p, 0, sizeof *p);
    p->s = cfg->s; p->effort = cfg->effort; p->preserve = 1; p->think_inline = cfg->think_inline;
    p->stream = api == API_OLLAMA_CHAT || api == API_OLLAMA_GEN;         /* Ollama streams unless told not to */
    p->stream = dj_bool(dj_get(b, "stream"), p->stream);
    const dj *opt = api == API_OLLAMA_CHAT || api == API_OLLAMA_GEN ? dj_get(b, "options") : b;
    if (sampler_num(&p->s, "--temp", dj_get(opt, "temperature"), p->err) || sampler_num(&p->s, "--top-k", dj_get(opt, "top_k"), p->err) ||
        sampler_num(&p->s, "--top-p", dj_get(opt, "top_p"), p->err) || sampler_num(&p->s, "--seed", dj_get(opt, "seed"), p->err)) return 1;
    const dj *mx = dj_get(opt, api == API_OLLAMA_CHAT || api == API_OLLAMA_GEN ? "num_predict" : "max_completion_tokens");
    if (!mx || mx->t != DJ_NUM) mx = dj_get(opt, "max_tokens");
    double v = mx && mx->t == DJ_NUM ? dj_num(mx, 0) : 0;
    p->max = v >= 1 ? (v < 1e9 ? (int)v : 1000000000) : cfg->max;            /* the context bounds it later */
    p->stop = dj_get(opt, "stop");
    p->include_usage = dj_bool(dj_get(dj_get(b, "stream_options"), "include_usage"), 0);
    /* thinking: reasoning_effort, chat_template_kwargs (enable_thinking, reasoning_effort, preserve_thinking), Ollama's think */
    const dj *kw = dj_get(b, "chat_template_kwargs");
    const char *e = dj_str(dj_get(b, "reasoning_effort"));
    if (!e) e = dj_str(dj_get(kw, "reasoning_effort"));
    if (e && !(p->effort = effort_of(e))) { snprintf(p->err, sizeof p->err, "reasoning_effort %s: expected xhigh, high, medium, low, minimal or none", e); return 1; }
    const dj *th = dj_get(kw, "enable_thinking");
    if (!th) th = dj_get(b, "think");
    if (th && th->t == DJ_FALSE) p->effort = "off";
    else if (th && th->t == DJ_TRUE && !strcmp(p->effort, "off")) p->effort = "high";
    else if (th && th->t == DJ_STR && effort_of(th->s)) p->effort = effort_of(th->s);       /* Ollama: "high", "medium", "low" */
    p->preserve = dj_bool(dj_get(kw, "preserve_thinking"), 1);
    /* JSON: response_format (OpenAI) or format (Ollama: "json" or a schema) */
    const dj *rf = dj_get(b, "response_format");
    if (rf) {
        const char *ty = dj_str(dj_get(rf, "type"));
        if (ty && !strcmp(ty, "json_object")) p->json = 1;
        else if (ty && !strcmp(ty, "json_schema")) { p->json = 1; p->format = dj_get(dj_get(rf, "json_schema"), "schema"); }
        else if (ty && strcmp(ty, "text")) { snprintf(p->err, sizeof p->err, "response_format type %s: expected text, json_object or json_schema", ty); return 1; }
    }
    const dj *fm = dj_get(b, "format");
    if (fm && fm->t == DJ_STR && !strcmp(fm->s, "json")) p->json = 1;
    else if (fm && fm->t == DJ_OBJ) { p->json = 1; p->format = fm; }
    p->messages = dj_get(b, "messages");
    p->tools = dj_get(b, "tools");
    const char *tc = dj_str(dj_get(b, "tool_choice"));
    if (tc && !strcmp(tc, "none")) p->tools = NULL;
    p->prompt = dj_str(dj_get(b, "prompt"));
    p->system = dj_str(dj_get(b, "system"));
    p->raw = dj_bool(dj_get(b, "raw"), 0);
    const dj *n = dj_get(b, "n");
    if (n && n->t == DJ_NUM && dj_num(n, 1) != 1) { snprintf(p->err, sizeof p->err, "n: one answer per request"); return 1; }
    return 0;
}

/* The prompt ids of a request. */
static int prompt_of(df_chat *c, int api, const params *p, const df_chat_opts *seg, df_pics *pics, int32_t pad, int32_t **ids, int marks[3], int *nm, char *err) {
    df_chat_opts co = {p->effort, p->preserve, seg ? seg->seg : NULL, seg ? seg->seg_user : NULL, pics ? df_pics_part : NULL, pics};
    if (api == API_OPENAI_CHAT || api == API_OLLAMA_CHAT) {
        int k = df_chat_render(c, p->messages, p->tools, &co, ids, marks, nm, err, 256);
        if (k > 0 && pics && df_pics_place(pics, *ids, k, pad)) { snprintf(err, 256, "the pictures' cells do not match the prompt"); free(*ids); *ids = NULL; return -1; }
        return k;
    }
    if (!p->prompt) { snprintf(err, 256, "prompt: expected a string"); return -1; }
    if (api == API_OPENAI_TEXT || p->raw) {     /* the text as it is, control tokens written in it included */
        int k = df_tok_encode(df_chat_tok(c), p->prompt, strlen(p->prompt), 0, 1, ids);
        if (k <= 0) { snprintf(err, 256, k == 0 ? "prompt: empty" : "host memory"); return -1; }
        marks[0] = k; *nm = 1;
        return k;
    }
    /* Ollama generate: the prompt as one user turn, after the system text */
    db m = {0};
    db_s(&m, "[");
    if (p->system) { db_s(&m, "{\"role\":\"system\",\"content\":"); db_str(&m, p->system, strlen(p->system)); db_s(&m, "},"); }
    db_s(&m, "{\"role\":\"user\",\"content\":"); db_str(&m, p->prompt, strlen(p->prompt)); db_s(&m, "}]");
    dj *msgs = dj_parse(m.p, m.n, err, 256);
    db_free(&m);
    int k = msgs ? df_chat_render(c, msgs, NULL, &co, ids, marks, nm, err, 256) : -1;
    dj_free(msgs);
    return k;
}

/* n_think: answer ids spent in the reasoning, its close included; clients count them apart from the answer. */
static void usage_json(db *b, const df_gen_out *g, int n_think) {
    db_printf(b, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},"
              "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}", g->n_prompt, g->n, g->n_prompt + g->n, g->n_prompt - g->fed, n_think);
}

static void write_receipt(server *s, const job *j, const request *q, const db *rc, const int32_t *prompt, int n, const df_gen_out *g) {
    if (!s->cfg->receipts) return;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.json", s->cfg->receipts, j->id);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "datum: cannot write the receipt %s\n", path); return; }
    fprintf(f, "{\"receipt\":%s,\"path\":", rc->p);
    db t = {0}; db_str(&t, q->path, strlen(q->path)); fwrite(t.p, 1, t.n, f); db_free(&t);
    fputs(",\"prompt\":[", f);
    for (int i = 0; i < n; i++) fprintf(f, i ? ",%d" : "%d", prompt[i]);
    fputs("],\"answer\":[", f);
    for (int i = 0; i < g->n; i++) fprintf(f, i ? ",%d" : "%d", g->ids[i]);
    fputs("],\"request\":", f);
    fwrite(q->body, 1, q->n, f);
    fputs("}\n", f);
    fclose(f);
}

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + t.tv_nsec * 1e-9; }

#ifndef _WIN32
/* The worker (it holds the model) exits after keep_alive seconds with no connection open and no answer running or
   waiting: only the process ending gives the card and host memory back. The front starts a new worker at the
   next request that needs the model. */
/* The one way out of a server holding the model (the keeper, a stop signal, the front gone): with a store and no
   answer running, the context's conversation goes to the store first. */
static void leave(server *s, int code) {
    static pthread_mutex_t once = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&once);                  /* never unlocked: a second caller waits for the exit */
    pthread_mutex_lock(&s->mu);
    s->leaving = 1;
    int turn = s->turn_held || s->serving == s->next_ticket;
    if (turn && !s->turn_held) s->next_ticket++;    /* no answer starts after this */
    pthread_mutex_unlock(&s->mu);
    if (turn && s->r && s->cfg->store) {
        df_run_park(s->r);
        int n; size_t b;
        df_run_store_stats(s->r, &n, &b);
        fprintf(stderr, "datum: the store holds %d conversation start(s), %zu MiB\n", n, b >> 20);
    }
    fflush(stderr);
    _exit(code);
}

static void *keeper(void *arg) {
    server *s = (server *)arg;
    pid_t front = getppid();
    for (;;) {
        struct timespec w = {1, 0}; nanosleep(&w, NULL);
        if (getppid() != front) leave(s, 0);    /* the front is gone */
        pthread_mutex_lock(&s->mu);
        int idle = s->serving == s->next_ticket && s->live == 0 && now_s() - s->last >= s->cfg->keep_alive;
        if (idle) { s->next_ticket++; s->turn_held = 1; s->leaving = 1; }     /* no answer starts, no connection comes */
        pthread_mutex_unlock(&s->mu);
        if (!idle) continue;
        fprintf(stderr, "datum: the model left memory after %d s with no request; the next request loads it again\n", s->cfg->keep_alive);
        leave(s, 0);
    }
    return NULL;
}

#endif
static void answer(conn *k, const request *q, int api, const dj *body) {
    server *s = k->s;
    if (!s->r) { error(k, q, 503, "server_error", "the model did not load (the server's log says why)"); return; }
    params p;
    if (read_params(api, body, s->cfg, &p)) { error(k, q, 400, "invalid_request_error", p.err); return; }
    if ((api == API_OPENAI_CHAT || api == API_OLLAMA_CHAT) && (!p.messages || p.messages->t != DJ_ARR)) { error(k, q, 400, "invalid_request_error", "messages: expected an array"); return; }
    if (api == API_OLLAMA_GEN && (!p.prompt || !*p.prompt)) {       /* Ollama loads a model with an empty prompt: it is loaded */
        db b = {0};
        db_s(&b, "{\"model\":"); db_str(&b, s->cfg->name, strlen(s->cfg->name)); db_s(&b, ",\"response\":\"\",\"done\":true,\"done_reason\":\"load\"}");
        reply_db(k, q, 200, &b); db_free(&b); return;
    }
    char err[256];
    int32_t *ids = NULL; int marks[3], nm = 0;
    df_pics *pics = datum_pics(s->cfg);
    int n = prompt_of(s->c, api, &p, NULL, pics, s->cfg->image_pad, &ids, marks, &nm, err);
    if (n < 0) { error(k, q, 400, "invalid_request_error", err); df_pics_free(pics); return; }
    if (n >= s->ctx) {
        snprintf(err, sizeof err, "the prompt has %d tokens; the context holds %d (start datum with a larger --ctx)", n, s->ctx);
        error(k, q, 400, "context_length_exceeded", err); free(ids); df_pics_free(pics); return;
    }
    /* stop strings */
    const char *stops[16]; int n_stops = 0;
    if (p.stop && p.stop->t == DJ_STR && p.stop->n) stops[n_stops++] = p.stop->s;
    else if (p.stop && p.stop->t == DJ_ARR) for (dj *x = p.stop->kid; x && n_stops < 16; x = x->next) if (x->t == DJ_STR && x->n) stops[n_stops++] = x->s;
    job j;
    memset(&j, 0, sizeof j);
    j.k = k; j.q = q; j.api = api; j.stream = p.stream; j.include_usage = p.include_usage; j.think_inline = p.think_inline;
    j.has_tools = p.tools && p.tools->t == DJ_ARR && p.tools->kid;
    j.tools = p.tools;
    j.created = (long long)time(NULL);
    int thinking = api != API_OPENAI_TEXT && !(api == API_OLLAMA_GEN && p.raw) && strcmp(p.effort, "off");     /* raw: generate only */
    j.st = df_stream_new(s->c, thinking, stops, n_stops, emit, &j);
    if (p.json) {
        j.g = df_grammar_new(s->gv, p.format, thinking, err, sizeof err);
        if (!j.g) { error(k, q, 400, "invalid_request_error", err); df_stream_free(j.st); free(ids); df_pics_free(pics); return; }
    }
    /* wait for the turn */
    pthread_mutex_lock(&s->mu);
    unsigned long t = s->next_ticket++;
    while (s->serving != t) pthread_cond_wait(&s->cv, &s->mu);
    snprintf(j.id, sizeof j.id, "%s-%lx%x%06lx", api == API_OPENAI_CHAT ? "chatcmpl" : api == API_OPENAI_TEXT ? "cmpl" : "datum", (unsigned long)s->started,
             (unsigned)getpid() & 0xffffu, ++s->count);
    pthread_mutex_unlock(&s->mu);
    if (gone(k->fd)) j.failed = 1;              /* left while it waited: its turn passes */
    if (j.stream && !j.failed) {
        head(k, q, 200, api == API_OPENAI_CHAT || api == API_OPENAI_TEXT ? "text/event-stream" : "application/x-ndjson", -1, 0);
        if (api == API_OPENAI_CHAT) {           /* the role first, as OpenAI sends it */
            db b = {0}; chunk_open(&j, &b); db_s(&b, "\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}"); sse(&j, &b); db_free(&b);
        }
    }
    int room = df_run_ctx(s->r) - n;
    df_gen_opts o = {p.s, p.max > 0 && p.max < room ? p.max : room, on_id, &j, j.g ? allow : NULL, &j, &j.cancel,
                     thinking ? s->cfg->think_max : 0, df_chat_id(s->c, DF_THINK_C),
                     pics ? df_pics_list(pics) : NULL, pics ? df_pics_count(pics) : 0, df_pics_rows, pics};
    df_gen_out g;
    memset(&g, 0, sizeof g);
    int ran = !j.failed;
    if (ran) df_gen(s->r, ids, n, marks, nm, &o, &g);
    df_stream_end(j.st);
    int n_think = 0;                            /* the answer starts in the think block when thinking */
    if (ran && thinking) {
        int32_t close = df_chat_id(s->c, DF_THINK_C);
        while (n_think < g.n && g.ids[n_think] != close) n_think++;
        if (n_think < g.n) n_think++;
    }
    /* A call written in the reasoning, with the think block never closed: the turn would end with no answer and
       no call, and an agent would take that as done. The call goes out as a call. */
    int taken = 0;
    if (ran && !j.failed && j.has_tools && !j.n_calls && !j.text.n && j.reasoning.n && g.finish == DF_FIN_STOP) {
        size_t at[16], to[16], cut;
        taken = df_chat_tail_calls(j.reasoning.p, j.reasoning.n, j.tools, &cut, at, to, 16);
        for (int i = 0; i < taken; i++) {
            db m = {0};
            db_s(&m, "\n"); db_put(&m, j.reasoning.p + at[i], to[i] - at[i]); db_s(&m, "\n");
            emit(&j, DF_PART_CALL, m.p, m.n);
            db_free(&m);
        }
        if (taken) { j.reasoning.n = cut; j.reasoning.p[cut] = 0; }
    }
    db rc = {0};
    datum_receipt(&rc, s->cfg, df_run_device(s->r), &p.s, p.effort, o.think_max, &g);
    if (ran) write_receipt(s, &j, q, &rc, ids, n, &g);
    int n_st, restored; size_t st_bytes;
    df_run_stash_stats(s->r, &n_st, &st_bytes, &restored);
    char flags[128] = "";                       /* what an agent would not see: worth a line in the log */
    if (ran && !j.failed) snprintf(flags, sizeof flags, "%s%s%s", g.think_capped ? "; the think budget closed the reasoning" : "",
                                   taken ? "; a call taken from the reasoning" : "", !j.text.n && !j.n_calls ? "; no text and no call" : "");
    int vis_rows = 0; double vis_s = 0;
    if (pics) df_pics_stats(pics, &vis_rows, &vis_s);
    char vis_note[96] = "";
    if (pics && df_pics_count(pics)) snprintf(vis_note, sizeof vis_note, ", %d picture(s), %d rows from the tower in %.2f s", df_pics_count(pics), vis_rows, vis_s);
    fprintf(stderr, "datum: %s %s: prompt %d ids (%d reused%s%s), answer %d ids in %.2f s, %s%s; %d set aside (%zu MiB)\n", q->path, j.id, n, n - g.fed,
            restored == 2 ? ", from the store" : restored ? ", from the stash" : "", vis_note, g.n, g.t_feed + g.t_gen, !ran ? "client gone before its turn" : j.failed ? "client gone" : datum_finish(g.finish),
            flags, n_st, st_bytes >> 20);
    pthread_mutex_lock(&s->mu);
    s->serving++;
    s->last = now_s();
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);

    const char *fin = g.finish == DF_FIN_LENGTH ? "length" : j.n_calls ? "tool_calls" : "stop";
    const char *why = g.finish == DF_FIN_REFUSED ? "the forward pass refused (L-8); the context starts again" :
                      g.finish == DF_FIN_DEAD ? "the JSON schema left no token to go on with (the answer so far is in the receipt)" : NULL;
    db b = {0};
    if (!ran) {}
    else if (why && !j.stream) error(k, q, 500, "server_error", why);
    else if (why) {                             /* a stream ends with the error, as OpenAI's and Ollama's do */
        if (api == API_OPENAI_CHAT || api == API_OPENAI_TEXT) { db_s(&b, "{\"error\":{\"message\":"); db_str(&b, why, strlen(why)); db_s(&b, ",\"type\":\"server_error\",\"param\":null,\"code\":null}}"); }
        else { db_s(&b, "{\"error\":"); db_str(&b, why, strlen(why)); db_s(&b, "}"); }
        sse(&j, &b);
        if (!j.failed && (api == API_OPENAI_CHAT || api == API_OPENAI_TEXT)) send_all(k->fd, "data: [DONE]\n\n", 14);
    } else if (api == API_OPENAI_CHAT) {
        if (j.stream) {
            if (j.in_think_inline) { db t = {0}; chunk_open(&j, &t); db_s(&t, "\"content\":\"\\n</think>\\n\\n\"},\"finish_reason\":null}]}"); sse(&j, &t); db_free(&t); }
            if (j.n_calls) { chunk_open(&j, &b); db_s(&b, "\"tool_calls\":["); db_put(&b, j.calls.p, j.calls.n); db_s(&b, "]},\"finish_reason\":null}]}"); sse(&j, &b); b.n = 0; }
            chunk_open(&j, &b); db_printf(&b, "},\"finish_reason\":\"%s\"}]", fin);
            if (!j.include_usage) { db_s(&b, ","); usage_json(&b, &g, n_think); }
            db_s(&b, ",\"datum\":"); db_put(&b, rc.p, rc.n); db_s(&b, "}"); sse(&j, &b); b.n = 0;
            if (j.include_usage) {
                db_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", j.id, j.created);
                db_str(&b, s->cfg->name, strlen(s->cfg->name)); db_s(&b, ",\"choices\":[],"); usage_json(&b, &g, n_think); db_s(&b, "}"); sse(&j, &b); b.n = 0;
            }
            if (!j.failed) send_all(k->fd, "data: [DONE]\n\n", 14);
        } else {
            db_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", j.id, j.created);
            db_str(&b, s->cfg->name, strlen(s->cfg->name));
            db_s(&b, ",\"system_fingerprint\":\"datum-" DATUM_VERSION "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (j.think_inline && j.reasoning.n) {
                db t = {0}; db_s(&t, "<think>\n"); db_put(&t, j.reasoning.p, j.reasoning.n); db_s(&t, "\n</think>\n\n"); db_put(&t, j.text.p, j.text.n);
                db_str(&b, t.p, t.n); db_free(&t);
            } else if (j.text.n || !j.n_calls) db_str(&b, j.text.p ? j.text.p : "", j.text.n); else db_s(&b, "null");
            if (j.reasoning.n && !j.think_inline) { db_s(&b, ",\"reasoning_content\":"); db_str(&b, j.reasoning.p, j.reasoning.n); }
            if (j.n_calls) { db_s(&b, ",\"tool_calls\":["); db_put(&b, j.calls.p, j.calls.n); db_s(&b, "]"); }
            db_printf(&b, "},\"finish_reason\":\"%s\"}],", fin);
            usage_json(&b, &g, n_think);
            db_s(&b, ",\"datum\":"); db_put(&b, rc.p, rc.n); db_s(&b, "}");
            reply_db(k, q, 200, &b);
        }
    } else if (api == API_OPENAI_TEXT) {
        if (j.stream) {
            chunk_open(&j, &b); db_printf(&b, "\"\",\"finish_reason\":\"%s\"}],", fin); usage_json(&b, &g, n_think);
            db_s(&b, ",\"datum\":"); db_put(&b, rc.p, rc.n); db_s(&b, "}"); sse(&j, &b);
            if (!j.failed) send_all(k->fd, "data: [DONE]\n\n", 14);
        } else {
            db_printf(&b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":", j.id, j.created);
            db_str(&b, s->cfg->name, strlen(s->cfg->name));
            db_s(&b, ",\"choices\":[{\"index\":0,\"text\":"); db_str(&b, j.text.p ? j.text.p : "", j.text.n);
            db_printf(&b, ",\"finish_reason\":\"%s\"}],", fin); usage_json(&b, &g, n_think);
            db_s(&b, ",\"datum\":"); db_put(&b, rc.p, rc.n); db_s(&b, "}");
            reply_db(k, q, 200, &b);
        }
    } else {                                    /* Ollama: the last line carries the counts in nanoseconds */
        chunk_open(&j, &b);
        if (api == API_OLLAMA_CHAT) {
            db_s(&b, "\"content\":");
            if (j.stream) db_s(&b, "\"\""); else db_str(&b, j.text.p ? j.text.p : "", j.text.n);
            if (!j.stream && j.reasoning.n) { db_s(&b, ",\"thinking\":"); db_str(&b, j.reasoning.p, j.reasoning.n); }
            if (j.n_calls) { db_s(&b, ",\"tool_calls\":["); db_put(&b, j.calls.p, j.calls.n); db_s(&b, "]"); }
            db_s(&b, "},");
        } else {
            db_s(&b, "\"response\":");
            if (j.stream) db_s(&b, "\"\""); else db_str(&b, j.text.p ? j.text.p : "", j.text.n);
            if (!j.stream && j.reasoning.n) { db_s(&b, ",\"thinking\":"); db_str(&b, j.reasoning.p, j.reasoning.n); }
            db_s(&b, ",");
        }
        db_printf(&b, "\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"load_duration\":0,\"prompt_eval_count\":%d,\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld",
                  g.finish == DF_FIN_LENGTH ? "length" : "stop", (long long)((g.t_feed + g.t_gen) * 1e9), g.fed, (long long)(g.t_feed * 1e9), g.n, (long long)(g.t_gen * 1e9));
        db_s(&b, ",\"datum\":"); db_put(&b, rc.p, rc.n); db_s(&b, "}");
        if (j.stream) sse(&j, &b); else reply_db(k, q, 200, &b);
    }
    db_free(&b); db_free(&rc);
    if (j.stream) ((request *)q)->keep = 0;
    df_stream_free(j.st); df_grammar_free(j.g);
    db_free(&j.text); db_free(&j.reasoning); db_free(&j.calls);
    df_gen_free(&g); free(ids); df_pics_free(pics);
}

/* ---- the other endpoints ---- */

static long long model_bytes(const datum_cfg *cfg) {
    long long t = 0;
    for (int i = 0; i < cfg->n_paths; i++) {
        struct stat st;
        if (!stat(cfg->paths[i], &st)) t += (long long)st.st_size;
    }
    return t;
}

static void route(conn *k, request *q) {
    server *s = k->s;
    const char *name = s->cfg->name;
    char *qs = strchr(q->path, '?');
    if (qs) *qs = 0;
    if (s->loopback && !host_ok(q->host)) { error(k, q, 403, "permission_error", "this server answers requests addressed to this machine (Host)"); return; }
    if (*q->origin && !s->cfg->cors_all && !origin_ok(q->origin)) {      /* a web page elsewhere: not even a simple request */
        error(k, q, 403, "permission_error", "this server takes requests from this machine's own pages (start it with --cors-all to allow any page)"); return;
    }
    if (!strcmp(q->method, "OPTIONS")) { head(k, q, 204, "text/plain", 0, q->keep); return; }
    if (s->cfg->api_key) {
        const char *key = s->cfg->api_key, *got = !strncmp(q->auth, "Bearer ", 7) ? q->auth + 7 : "";
        size_t L = strlen(key), G = strlen(got);
        unsigned diff = (unsigned)(L != G);
        for (size_t i = 0; i < L; i++) diff |= (unsigned char)(key[i] ^ (i < G ? got[i] : 0));    /* as long for any key sent */
        if (diff) { error(k, q, 401, "authentication_error", "this server takes an API key (Authorization: Bearer KEY)"); return; }
    }
    db b = {0};
    if (!strcmp(q->method, "GET") || !strcmp(q->method, "HEAD")) {
        if (!strcmp(q->path, "/") ) { static const char t[] = "Datum is running\n"; reply(k, q, 200, "text/plain", t, sizeof t - 1); return; }
        if (!strcmp(q->path, "/health")) { db_s(&b, "{\"status\":\"ok\"}"); reply_db(k, q, 200, &b); db_free(&b); return; }
        if (!strcmp(q->path, "/v1/models") || !strncmp(q->path, "/v1/models/", 11)) {
            if (q->path[10] == '/' && strcmp(q->path + 11, name)) { error(k, q, 404, "invalid_request_error", "no such model"); return; }
            if (q->path[10] != '/') db_s(&b, "{\"object\":\"list\",\"data\":[");
            db_s(&b, "{\"id\":"); db_str(&b, name, strlen(name));
            db_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"datum\",\"meta\":{\"n_ctx\":%d,\"device\":", s->started, s->ctx);
            db_str(&b, s->device, strlen(s->device)); db_s(&b, "}}");
            if (q->path[10] != '/') db_s(&b, "]}");
            reply_db(k, q, 200, &b); db_free(&b); return;
        }
        if (!strcmp(q->path, "/api/version")) { db_s(&b, "{\"version\":\"" DATUM_VERSION "\"}"); reply_db(k, q, 200, &b); db_free(&b); return; }
        if (!strcmp(q->path, "/api/tags") || !strcmp(q->path, "/api/ps")) {
            char ts[40]; time_t t = (time_t)s->started; struct tm tm; gmtime_r(&t, &tm); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", &tm);
            db_s(&b, "{\"models\":[{\"name\":"); db_str(&b, name, strlen(name)); db_s(&b, ",\"model\":"); db_str(&b, name, strlen(name));
            db_printf(&b, ",\"modified_at\":\"%s\",\"size\":%lld,\"digest\":\"\",\"details\":{\"format\":\"gguf\",\"family\":\"qwen4\",\"families\":[\"qwen4\"],\"parameter_size\":\"35B\",\"quantization_level\":\"GT1\"}", ts, model_bytes(s->cfg));
            if (!strcmp(q->path, "/api/ps")) {       /* what is in memory now, and until when */
                pthread_mutex_lock(&s->mu);
                int held = s->front ? s->worker > 0 : 1;
                time_t e = s->front ? s->handed + s->cfg->keep_alive : time(NULL) + (time_t)(s->cfg->keep_alive - (now_s() - s->last));
                pthread_mutex_unlock(&s->mu);
                char ex[40] = "2999-01-01T00:00:00Z";
                if (s->cfg->keep_alive > 0) { struct tm te; gmtime_r(&e, &te); strftime(ex, sizeof ex, "%Y-%m-%dT%H:%M:%SZ", &te); }
                if (!held) { b.n = 0; db_s(&b, "{\"models\":[]}"); reply_db(k, q, 200, &b); db_free(&b); return; }
                db_printf(&b, ",\"expires_at\":\"%s\",\"size_vram\":%lld,\"context_length\":%d", ex, model_bytes(s->cfg), s->ctx);
            }
            db_s(&b, "}]}");
            reply_db(k, q, 200, &b); db_free(&b); return;
        }
        error(k, q, 404, "invalid_request_error", "no such path");
        return;
    }
    if (strcmp(q->method, "POST")) { error(k, q, 405, "invalid_request_error", "GET, POST or OPTIONS"); return; }
    char err[256];
    dj *body = dj_parse(q->body ? q->body : "", q->n, err, sizeof err);
    if (!body && !strcmp(q->path, "/api/show")) body = dj_parse("{}", 2, err, sizeof err);
    if (!body || body->t != DJ_OBJ) { error(k, q, 400, "invalid_request_error", body ? "expected a JSON object" : err); dj_free(body); return; }
    if (!strcmp(q->path, "/v1/chat/completions") || !strcmp(q->path, "/chat/completions")) answer(k, q, API_OPENAI_CHAT, body);
    else if (!strcmp(q->path, "/v1/completions") || !strcmp(q->path, "/completions")) answer(k, q, API_OPENAI_TEXT, body);
    else if (!strcmp(q->path, "/api/chat")) answer(k, q, API_OLLAMA_CHAT, body);
    else if (!strcmp(q->path, "/api/generate")) answer(k, q, API_OLLAMA_GEN, body);
    else if (!strcmp(q->path, "/api/show")) {
        db_printf(&b, "{\"license\":\"Apache-2.0\",\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"\",\"details\":{\"format\":\"gguf\",\"family\":\"qwen4\",\"families\":[\"qwen4\"],\"parameter_size\":\"35B\",\"quantization_level\":\"GT1\"},"
                      "\"model_info\":{\"general.architecture\":\"qwen4exp\",\"qwen4exp.context_length\":%d},\"capabilities\":[\"completion\",\"tools\",\"thinking\"]}", s->ctx);
        reply_db(k, q, 200, &b);
    }
    else if (!strcmp(q->path, "/api/pull") || !strcmp(q->path, "/api/embed") || !strcmp(q->path, "/api/embeddings") || !strcmp(q->path, "/v1/embeddings"))
        error(k, q, 501, "not_implemented", "Datum serves one model it already holds, with no embeddings");
    else error(k, q, 404, "invalid_request_error", "no such path");
    db_free(&b);
    dj_free(body);
}

#ifndef _WIN32
/* ---- the front and its worker (keep_alive > 0) ----
 * The front listens and never holds the model. A connection whose first request is a POST goes to the worker,
 * a process started from this same program with --worker FD that loads the model and takes connections over
 * a socket pair (SCM_RIGHTS), one byte back for each it took. Other requests the front answers itself. Every
 * connection carries one request (Connection: close), so no idle connection holds the worker, and the worker
 * exits keep_alive seconds after its last one: the card and host memory go back with the process. */

static char exe_path[4096];
static void find_exe(const char *argv0) {
#if defined(__APPLE__)
    uint32_t n = sizeof exe_path;
    char r[4096];
    if (!_NSGetExecutablePath(exe_path, &n)) { if (realpath(exe_path, r)) snprintf(exe_path, sizeof exe_path, "%s", r); return; }
#else
    ssize_t k = readlink("/proc/self/exe", exe_path, sizeof exe_path - 1);
    if (k > 0) { exe_path[k] = 0; return; }
#endif
    if (!realpath(argv0, exe_path)) snprintf(exe_path, sizeof exe_path, "%s", argv0);
}

static int send_fd(int sock, int fd) {
    char b = 'c';
    struct iovec io = {&b, 1};
    union { struct cmsghdr h; char c[CMSG_SPACE(sizeof(int))]; } u;
    memset(&u, 0, sizeof u);
    struct msghdr m;
    memset(&m, 0, sizeof m);
    m.msg_iov = &io; m.msg_iovlen = 1; m.msg_control = u.c; m.msg_controllen = sizeof u.c;
    struct cmsghdr *h = CMSG_FIRSTHDR(&m);
    h->cmsg_level = SOL_SOCKET; h->cmsg_type = SCM_RIGHTS; h->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(h), &fd, sizeof fd);
    ssize_t k;
    do k = sendmsg(sock, &m, MSG_NOSIGNAL); while (k < 0 && net_interrupted());
    return k != 1;
}

static int recv_fd(int sock) {             /* -1: the front is gone */
    char b;
    struct iovec io = {&b, 1};
    union { struct cmsghdr h; char c[CMSG_SPACE(sizeof(int))]; } u;
    struct msghdr m;
    memset(&m, 0, sizeof m);
    m.msg_iov = &io; m.msg_iovlen = 1; m.msg_control = u.c; m.msg_controllen = sizeof u.c;
    ssize_t k;
    do k = recvmsg(sock, &m, 0); while (k < 0 && net_interrupted());
    struct cmsghdr *h = k == 1 ? CMSG_FIRSTHDR(&m) : NULL;
    if (!h || h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS) return -1;
    int fd;
    memcpy(&fd, CMSG_DATA(h), sizeof fd);
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    return fd;
}

/* The worker: this program again with --worker inserted after "serve". Called with s->hand held. */
static int spawn(server *s) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return 1;
    fcntl(sv[0], F_SETFD, FD_CLOEXEC); fcntl(sv[1], F_SETFD, FD_CLOEXEC);
    char num[16];
    snprintf(num, sizeof num, "%d", sv[1]);
    int n = 0;
    while (s->cfg->argv[n]) n++;
    char **av = (char **)calloc((size_t)n + 3, sizeof *av);
    if (!av) { close(sv[0]); close(sv[1]); return 1; }
    av[0] = s->cfg->argv[0]; av[1] = s->cfg->argv[1]; av[2] = (char *)"--worker"; av[3] = num;
    for (int i = 2; i < n; i++) av[i + 2] = s->cfg->argv[i];
    fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {                             /* the front's blocked stop signals are the worker's again */
        sigset_t none; sigemptyset(&none); sigprocmask(SIG_SETMASK, &none, NULL);
        fcntl(sv[1], F_SETFD, 0); execv(exe_path, av); _exit(127);
    }
    free(av); close(sv[1]);
    if (pid < 0) { close(sv[0]); return 1; }
    pthread_mutex_lock(&s->mu); s->worker = pid; s->pass = sv[0]; pthread_mutex_unlock(&s->mu);
    fprintf(stderr, "datum: loading the model for a request (worker %d)\n", (int)pid);
    return 0;
}

/* Waits for a worker that has gone (or, with stop, ends it first). Called with s->hand held. */
static void reap(server *s, int stop) {
    if (s->worker <= 0) return;
    if (stop) kill(s->worker, SIGTERM);
    if (waitpid(s->worker, NULL, stop ? 0 : WNOHANG) == 0) return;
    pthread_mutex_lock(&s->mu); close(s->pass); s->worker = 0; s->pass = -1; pthread_mutex_unlock(&s->mu);
}

static void *reaper(void *arg) {
    server *s = (server *)arg;
    for (;;) {
        struct timespec w = {1, 0}; nanosleep(&w, NULL);
        if (pthread_mutex_trylock(&s->hand)) continue;      /* a handoff is on: the worker is wanted */
        reap(s, 0);
        pthread_mutex_unlock(&s->hand);
    }
    return NULL;
}

/* SIGTERM, SIGINT, SIGHUP at the front go to the worker, and the front ends after it (a worker with a store
   keeps the context's conversation there first). */
static void *front_signals(void *arg) {
    server *s = (server *)arg;
    sigset_t set;
    sigemptyset(&set); sigaddset(&set, SIGTERM); sigaddset(&set, SIGINT); sigaddset(&set, SIGHUP);
    int sig = 0;
    sigwait(&set, &sig);
    pthread_mutex_lock(&s->mu); pid_t w = s->worker; pthread_mutex_unlock(&s->mu);
    if (w > 0) { kill(w, SIGTERM); waitpid(w, NULL, 0); }
    fflush(stderr);
    _exit(0);
}

/* 0: the worker took the connection (the front closes its copy). 1: no worker could; the front answers. */
static int handoff(server *s, int fd) {
    int done = 0, spawned = 0;
    pthread_mutex_lock(&s->hand);
    for (;;) {
        if (s->worker <= 0 && (spawned++ || spawn(s))) break;
        char a;
        ssize_t k = -1;
        if (!send_fd(s->pass, fd)) do k = read(s->pass, &a, 1); while (k < 0 && net_interrupted());
        if (k == 1) { done = 1; break; }
        reap(s, 1);                             /* it left as the connection came, or it did not load */
    }
    if (done) { pthread_mutex_lock(&s->mu); s->handed = time(NULL); pthread_mutex_unlock(&s->mu); }
    pthread_mutex_unlock(&s->hand);
    return !done;
}

/* The method's first bytes, left in the socket for read_request. */
static int is_post(int fd) {
    char m[4];
    for (int tries = 0; tries < 500; tries++) {
        ssize_t n = recv(fd, m, sizeof m, MSG_PEEK);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        if (n == 4) return !memcmp(m, "POST", 4);
        struct timespec w = {0, 10000000}; nanosleep(&w, NULL);
    }
    return 0;
}

#endif
static void *serve_conn(void *u) {
    conn *k = (conn *)u;
    db buf = {0};
#ifndef _WIN32
    if (k->s->front && is_post(k->fd) && !handoff(k->s, k->fd)) goto done;
#endif
    for (;;) {
        request q;
        int r = read_request(k->fd, &buf, &q);
        if (r == 1) break;
        if (r) { q.keep = 0; error(k, &q, r == 3 ? 413 : 400, "invalid_request_error", r == 3 ? "request too large" : "malformed request (chunked bodies are not taken)"); free(q.body); break; }
        if (k->s->cfg->keep_alive > 0) q.keep = 0;     /* one request a connection: none stays open on the worker */
        route(k, &q);
        free(q.body);
        if (!q.keep) break;
    }
#ifndef _WIN32
done:
#endif
    db_free(&buf);
    net_close(k->fd);
    pthread_mutex_lock(&k->s->mu); k->s->live--; pthread_mutex_unlock(&k->s->mu);
    free(k);
    return NULL;
}

static void seg_line(void *u, int special, const char *s, size_t n) {
    db b = {0};
    (void)u;
    db_printf(&b, "[%s,", special ? "true" : "false"); db_str(&b, s, n); db_s(&b, "]\n");
    fwrite(b.p, 1, b.n, stdout);
    db_free(&b);
}
int datum_render(df_chat *c, const datum_cfg *cfg, const char *body, size_t n, int segments) {
    char err[256];
    params p;
    dj *b = dj_parse(body, n, err, sizeof err);
    if (!b) { fprintf(stderr, "refused: the request is not JSON: %s\n", err); return 3; }
    int api = dj_get(b, "messages") ? API_OPENAI_CHAT : API_OPENAI_TEXT;
    if (read_params(api, b, cfg, &p)) { fprintf(stderr, "refused: %s\n", p.err); dj_free(b); return 3; }
    df_chat_opts seg = {NULL, 0, segments ? seg_line : NULL, NULL, NULL, NULL};
    int32_t *ids = NULL; int marks[3], nm = 0;
    df_pics *pics = datum_pics(cfg);
    int k = prompt_of(c, api, &p, &seg, pics, cfg->image_pad, &ids, marks, &nm, err);
    df_pics_free(pics);
    if (k < 0) { fprintf(stderr, "refused: %s\n", err); dj_free(b); return 3; }
    for (int i = 0; i < k && !segments; i++) printf(i ? " %d" : "%d", ids[i]);
    if (!segments) printf("\n");
    free(ids); dj_free(b);
    return 0;
}

/* ---- replay ---- */

static int api_of(const char *path) {
    if (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions")) return API_OPENAI_CHAT;
    if (!strcmp(path, "/v1/completions") || !strcmp(path, "/completions")) return API_OPENAI_TEXT;
    if (!strcmp(path, "/api/chat")) return API_OLLAMA_CHAT;
    if (!strcmp(path, "/api/generate")) return API_OLLAMA_GEN;
    return -1;
}
static int32_t *ids_of(const dj *a, int *n) {
    *n = dj_count(a);
    int32_t *v = (int32_t *)malloc(((size_t)*n + 1) * sizeof *v);
    int i = 0;
    for (const dj *x = a && a->t == DJ_ARR ? a->kid : NULL; v && x; x = x->next) {
        if (x->t != DJ_NUM) { free(v); return NULL; }
        v[i++] = (int32_t)dj_num(x, -1);
    }
    return v;
}
static int replay_id(void *u, int32_t id) { if (u) df_grammar_push((df_grammar *)u, id); return 0; }
static void replay_allow(void *u, const int32_t *cand, int n, uint8_t *ok) { df_grammar_allow((df_grammar *)u, cand, n, ok); }

int datum_replay(df_run *r, df_chat *c, datum_cfg *cfg, const char *text, size_t len) {
    char err[256];
    dj *f = dj_parse(text, len, err, sizeof err);
    if (!f) { fprintf(stderr, "refused: the receipt is not JSON: %s\n", err); return 3; }
    const dj *rc = dj_get(f, "receipt"), *req = dj_get(f, "request"), *sm = dj_get(rc, "sampler");
    const char *path = dj_str(dj_get(f, "path"));
    int api = path ? api_of(path) : -1, np = 0, na = 0, rcode = 3;
    int32_t *prompt = ids_of(dj_get(f, "prompt"), &np), *ans = ids_of(dj_get(f, "answer"), &na);
    df_gvocab *gv = NULL; df_grammar *g = NULL;
    params p;
    if (!rc || !req || !sm || api < 0 || !prompt || !ans || np < 1) { fprintf(stderr, "refused: not a receipt file of datum serve --receipts\n"); goto out; }
    if (read_params(api, req, cfg, &p)) { fprintf(stderr, "refused: %s\n", p.err); goto out; }
    /* the sampler the answer was drawn with, as the receipt states it */
    df_sampler s0 = DF_SAMPLER_INIT;
    p.s = s0;
    static const char *const flag[4] = {"--temp", "--top-k", "--top-p", "--seed"}, *const key[4] = {"temp", "top_k", "top_p", "seed"};
    for (int i = 0; i < 4; i++) {
        const dj *v = dj_get(sm, key[i]);
        if (!v || v->t != DJ_NUM || df_sampler_flag(&p.s, flag[i], v->s) != 1) { fprintf(stderr, "refused: the receipt's sampler %s\n", key[i]); goto out; }
    }
    char sha[65];
    df_ids_sha(prompt, np, ' ', sha);
    const char *want = dj_str(dj_get(rc, "prompt_sha256"));
    if (!want || strcmp(sha, want)) { fprintf(stderr, "refused: the prompt ids do not give the receipt's prompt digest\n"); goto out; }
    for (int i = 0; i < np; i++)
        if (prompt[i] == cfg->image_pad && cfg->image_pad >= 0) { fprintf(stderr, "refused: the prompt holds pictures; replay reads text prompts only for now\n"); goto out; }
    const char *re = effort_of(dj_str(dj_get(rc, "effort")));       /* the server's default effort, when the request named none */
    if (re) p.effort = re;
    int thinking = api != API_OPENAI_TEXT && !(api == API_OLLAMA_GEN && p.raw) && strcmp(p.effort, "off");     /* raw: generate only */
    if (p.json && (!(gv = df_gvocab_new(c)) || !(g = df_grammar_new(gv, p.format, thinking, err, sizeof err)))) { fprintf(stderr, "refused: %s\n", gv ? err : "host memory"); goto out; }
    printf("receipt: %d prompt ids, %d answer ids, %s, temp %g top-k %d top-p %g seed %llu%s\n", np, na,
           dj_str(dj_get(rc, "device")) ? dj_str(dj_get(rc, "device")) : "?", (double)p.s.temp, p.s.top_k, p.s.top_p / 1e6,
           (unsigned long long)p.s.seed, g ? ", JSON mode" : "");
    for (const dj *fl = dj_get(rc, "files") ? dj_get(rc, "files")->kid : NULL; fl; fl = fl->next) {
        const char *nm = dj_str(dj_get(fl, "name"));
        int found = 0;
        for (int i = 0; i < cfg->n_paths && nm; i++) { const char *b = strrchr(cfg->paths[i], '/'); if (!strcmp(b ? b + 1 : cfg->paths[i], nm)) found = 1; }
        if (!found) printf("note: the receipt names the file %s, not loaded here\n", nm ? nm : "?");
    }
    const dj *tm = dj_get(rc, "think_max");
    df_gen_opts o = {p.s, na, replay_id, g, g ? replay_allow : NULL, g, NULL, thinking && tm ? (int)dj_num(tm, 0) : 0, df_chat_id(c, DF_THINK_C), NULL, 0, NULL, NULL};
    df_gen_out out;
    if (df_gen(r, prompt, np, NULL, 0, &o, &out)) { fprintf(stderr, "refused: the forward pass refused\n"); goto out; }
    int same = 0;
    while (same < out.n && same < na && out.ids[same] == ans[same]) same++;
    const char *wa = dj_str(dj_get(rc, "answer_sha256"));
    printf("replay on %s: %d of %d answer ids equal, answer digest %s %s\n", df_run_device(r), same, na, out.answer_sha,
           same == na && out.n == na && wa && !strcmp(wa, out.answer_sha) ? "MATCH" : "DIFFERS");
    if (same < na) printf("first difference at answer id %d: %d here, %d in the receipt\n", same, same < out.n ? out.ids[same] : -1, ans[same]);
    rcode = same == na && out.n == na ? 0 : 1;
    df_gen_free(&out);
out:
    df_grammar_free(g); df_gvocab_free(gv); free(prompt); free(ans); dj_free(f);
    return rcode;
}

#ifndef _WIN32
/* SIGTERM, SIGINT, SIGHUP with a store: taken by the parker from before the model loads. Once the server runs, it
   leaves: with no answer running, the context's conversation goes to the store first. */
static server *volatile parked;
static void *parker(void *arg) {
    sigset_t *set = (sigset_t *)arg;
    int sig = 0;
    sigwait(set, &sig);
    if (!parked) _exit(128 + sig);              /* still loading: nothing to keep */
    leave(parked, 0);
    return NULL;
}
void datum_serve_signals(void) {
    static sigset_t set;
    sigemptyset(&set); sigaddset(&set, SIGTERM); sigaddset(&set, SIGINT); sigaddset(&set, SIGHUP);
    pthread_t th;
    if (pthread_sigmask(SIG_BLOCK, &set, NULL)) return;
    if (pthread_create(&th, NULL, parker, &set)) { pthread_sigmask(SIG_UNBLOCK, &set, NULL); return; }
    pthread_detach(th);
}

#else
void datum_serve_signals(void) {}
#endif
static void start_conn(server *s, net_fd cfd) {    /* s->live already counts it */
    conn *k = (conn *)calloc(1, sizeof *k);
    if (!k) { net_close(cfd); pthread_mutex_lock(&s->mu); s->live--; pthread_mutex_unlock(&s->mu); return; }
    k->s = s; k->fd = cfd;
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&at, 1 << 20);
    if (pthread_create(&th, &at, serve_conn, k)) { net_close(cfd); free(k); pthread_mutex_lock(&s->mu); s->live--; pthread_mutex_unlock(&s->mu); }
    pthread_attr_destroy(&at);
}

int datum_serve(df_run *r, df_chat *c, datum_cfg *cfg) {
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#else
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2,2), &wsa)) { fprintf(stderr, "refused: cannot start Winsock\n"); return 3; }
#endif
    static server s;                           /* the connection threads may outlive a return */
    memset(&s, 0, sizeof s);
    s.r = r; s.c = c; s.cfg = cfg; s.front = !r; s.pass = -1;
    if (r) {
        if (!(s.gv = df_gvocab_new(c))) { fprintf(stderr, "refused: out of memory\n"); return 3; }
        df_run_stash(r, (size_t)cfg->stash_mb << 20);
    }
    if (cfg->vis) body_max = BODY_MAX_PICS;
    s.started = (long long)time(NULL);
    s.ctx = r ? df_run_ctx(r) : cfg->ctx;
    snprintf(s.device, sizeof s.device, "%s", r ? df_run_device(r) : "loaded on request");
    s.last = now_s();
    s.loopback = !strcmp(cfg->host, "127.0.0.1") || !strcmp(cfg->host, "localhost") || !strcmp(cfg->host, "::1");
    pthread_mutex_init(&s.mu, NULL); pthread_mutex_init(&s.hand, NULL); pthread_cond_init(&s.cv, NULL);
#ifndef _WIN32
    if (cfg->receipts) mkdir(cfg->receipts, 0755);
    if (r && cfg->store) {                           /* the parker (datum_serve_signals) may keep the start from here on */
        int n; size_t b;
        df_run_store_stats(r, &n, &b);
        fprintf(stderr, "datum: the store %s holds %d conversation start(s), %zu MiB of %d MiB\n", cfg->store, n, b >> 20, cfg->store_mb);
        parked = &s;
    }
    pthread_t th;
    if (r && cfg->worker >= 0) {                /* the worker: connections come from the front */
        fprintf(stderr, "datum: the model is in memory on %s, %d positions (worker %d)\n", s.device, s.ctx, (int)getpid());
        if (!pthread_create(&th, NULL, keeper, &s)) pthread_detach(th);
        for (;;) {
            int cfd = recv_fd(cfg->worker);
            if (cfd < 0) leave(&s, 0);                  /* the front is gone */
            pthread_mutex_lock(&s.mu);
            int going = s.leaving;
            if (!going) { s.live++; s.last = now_s(); }
            pthread_mutex_unlock(&s.mu);
            if (going) { net_close(cfd); leave(&s, 0); }    /* no byte back: the front starts a new worker for it */
            char a = 'k';
            if (write(cfg->worker, &a, 1) != 1) leave(&s, 0);
            start_conn(&s, cfd);
        }
    }
#else
    if (cfg->receipts) _mkdir(cfg->receipts);
#endif
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
    char port[16];
    snprintf(port, sizeof port, "%d", cfg->port);
    if (getaddrinfo(cfg->host, port, &hints, &ai) || !ai) { fprintf(stderr, "refused: cannot resolve %s\n", cfg->host); return 3; }
    net_fd fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    int one = 1;
    if (fd == NET_INVALID) { perror("socket"); freeaddrinfo(ai); return 3; }
#ifndef _WIN32
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#else
    setsockopt(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&one, sizeof one);
#endif
    if (bind(fd, ai->ai_addr, ai->ai_addrlen) || listen(fd, 64)) {
        fprintf(stderr, "refused: cannot listen on %s:%d (%s)%s\n", cfg->host, cfg->port, strerror(errno),
                errno == EADDRINUSE && cfg->port == 11434 ? "; Ollama may be running: stop it, or pass --port 8080" : "");
        freeaddrinfo(ai); net_close(fd); return 3;
    }
    freeaddrinfo(ai);
#ifndef _WIN32
    if (s.front) {
        find_exe(cfg->argv[0]);
        sigset_t set;                           /* blocked here, before the other threads, and taken by one */
        sigemptyset(&set); sigaddset(&set, SIGTERM); sigaddset(&set, SIGINT); sigaddset(&set, SIGHUP);
        if (!pthread_sigmask(SIG_BLOCK, &set, NULL) && !pthread_create(&th, NULL, front_signals, &s)) pthread_detach(th);
        if (!pthread_create(&th, NULL, reaper, &s)) pthread_detach(th);
        fprintf(stderr, "Datum %s serving %s, %d positions: the model loads at the first request and leaves memory after %d s with none (--keep-alive; 0 keeps it)\n",
                DATUM_VERSION, cfg->name, s.ctx, cfg->keep_alive);
    } else
#endif
    fprintf(stderr, "Datum %s serving %s on %s, %d positions\n", DATUM_VERSION, cfg->name, s.device, s.ctx);
    fprintf(stderr, "  OpenAI API  http://%s:%d/v1   (model \"%s\")\n  Ollama API  http://%s:%d\n", cfg->host, cfg->port, cfg->name, cfg->host, cfg->port);
    for (;;) {
        struct sockaddr_storage a;
        socklen_t al = sizeof a;
#if defined(__linux__)
        net_fd cfd = accept4(fd, (struct sockaddr *)&a, &al, SOCK_CLOEXEC);     /* no connection leaks into a worker */
#elif defined(_WIN32)
        net_fd cfd = accept(fd, (struct sockaddr *)&a, &al);
#else
        net_fd cfd = accept(fd, (struct sockaddr *)&a, &al);
        if (cfd >= 0) fcntl(cfd, F_SETFD, FD_CLOEXEC);
#endif
#ifdef _WIN32
        if (cfd == INVALID_SOCKET) {
            int err = WSAGetLastError();
            if (err == WSAEINTR || err == WSAECONNRESET) continue;
            fprintf(stderr, "accept failed (%d)\n", err); break;
        }
        DWORD idle = IDLE_S * 1000, stall = STALL_S * 1000;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&idle, sizeof idle);
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&stall, sizeof stall);
#else
        if (cfd < 0) {
            if (errno == EMFILE || errno == ENFILE) { struct timespec w = {0, 100000000}; nanosleep(&w, NULL); continue; }     /* out of files: wait */
            if (errno == EINTR || errno == ECONNABORTED) continue;
            perror("accept"); break;
        }
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval idle = {IDLE_S, 0}, stall = {STALL_S, 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle);
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stall, sizeof stall);
#endif
#ifdef SO_NOSIGPIPE
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
        pthread_mutex_lock(&s.mu);
        int full = s.live >= LIVE_MAX;
        if (!full) s.live++;
        pthread_mutex_unlock(&s.mu);
        if (full) {
            static const char busy[] = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 22\r\nConnection: close\r\n\r\ntoo many connections\r\n";
            send_all(cfd, busy, sizeof busy - 1); net_close(cfd); continue;
        }
        start_conn(&s, cfd);
    }
    net_close(fd);
#ifndef _WIN32
    if (s.front) { pthread_mutex_lock(&s.hand); reap(&s, 1); pthread_mutex_unlock(&s.hand); }
#else
    WSACleanup();
#endif
    return 0;
}
