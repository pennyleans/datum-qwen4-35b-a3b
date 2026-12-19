/* The Qwen4 chat protocol of the upstream encoder (Qwen/Qwen4-35B-A3B, encoding_qwen4.py): OpenAI chat
 * messages and tools in, prompt ids out; answer ids in, reasoning, text and tool calls out as they come.
 * Protocol text is tokenized with control tokens on; message text with them off, so nothing a message
 * says can become a control token. */
#ifndef DF_CHAT_H
#define DF_CHAT_H
#include "df_json.h"
#include "df_tok.h"

typedef struct df_chat df_chat;
enum { DF_THINK_O, DF_THINK_C, DF_CALL_O, DF_CALL_C, DF_IM_START, DF_IM_END, DF_EOT, DF_N_CONTROL };

df_chat *df_chat_open(const char *model_path, char *err, int cap);
void df_chat_close(df_chat *c);
const df_tok *df_chat_tok(const df_chat *c);
int32_t df_chat_id(const df_chat *c, int control);

/* effort: xhigh, high, low or off (written into the first system turn; off also closes the think block of
 * the generation prompt). preserve: earlier assistant turns keep their reasoning (the upstream default).
 * seg, when set, gets each segment of the prompt in order (special: control tokens recognized), as the
 * upstream encoder's encode() lists them. */
typedef struct {
    const char *effort; int preserve;
    void (*seg)(void *user, int special, const char *s, size_t n); void *seg_user;
    /* image, when set, reads each picture in order (an image or image_url content part, or a string of an
     * Ollama message's images) and gives the rows it becomes, or -1 with the reason in err. A picture renders
     * as <|vision_start|>, that many <|image_pad|>, <|vision_end|>, as upstream with its pad expanded. Without
     * it a picture is refused. Video and audio are refused. */
    int (*image)(void *user, const dj *part, char *err, int cap); void *image_user;
} df_chat_opts;

/* The prompt: ids (malloc'd) and their count, or -1 with the reason in err (a 400 for the server).
 * marks get the positions worth a checkpoint: after the leading system turns, before the last message,
 * and the whole prompt. */
int df_chat_render(df_chat *c, const dj *messages, const dj *tools, const df_chat_opts *o,
                   int32_t **ids, int marks[3], int *n_marks, char *err, int cap);
/* One text as one user turn (ask.sh's layout). */
int df_chat_render_text(df_chat *c, const char *text, const char *effort, int32_t **ids, char *err, int cap);

/* The answer as it streams. Reasoning (until </think>), text, and tool calls (each whole, the bytes between
 * <tool_call> and </tool_call>) go to emit in order, in valid UTF-8, outer white space trimmed. A stop string
 * in the text ends the text before it. */
enum { DF_PART_THINK, DF_PART_TEXT, DF_PART_CALL };
typedef void (*df_emit_fn)(void *user, int part, const char *s, size_t n);
typedef struct df_stream df_stream;
df_stream *df_stream_new(const df_chat *c, int thinking, const char *const *stops, int n_stops, df_emit_fn emit, void *user);
/* One answer id. 1 when the answer is over (an end token or a stop string); the id is not text then. */
int df_stream_push(df_stream *s, int32_t id);
void df_stream_end(df_stream *s);       /* the rest of what is held back */
void df_stream_free(df_stream *s);

/* A tool call's bytes as {"name": ..., "arguments": {...}} pieces: name and the arguments object as compact
 * JSON (a parameter's value is its JSON when it parses, else the string; a value that parses but is not of a
 * type the tool's schema gives, when that type admits a string, stays the string: "2024" for a string path).
 * tools: the request's tools, or NULL. Nonzero when the markup is not a call. */
int df_chat_call(const char *s, size_t n, const dj *tools, db *name, db *args);
/* Tool calls written at the end of a reasoning that the model never closed: it put its call in the think block and
 * ended its turn there. Each is a <function=NAME> block naming one of tools, optionally in <tool_call> markup written
 * as text, and the last ends r (white space aside). Returns how many (at most max, in order), each one's markup in
 * [at[i], to[i]) as df_chat_call takes it once a new line goes before and after, and *cut: the reasoning before them. */
int df_chat_tail_calls(const char *r, size_t n, const dj *tools, size_t *cut, size_t *at, size_t *to, int max);
#endif
