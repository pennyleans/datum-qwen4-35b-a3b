/* Tokenizer: text to token ids and back, as the stock runtime gives them for this model family
 * (byte-level BPE, pre-tokenizer "qwen4" or "qwen35"). Bytes and integers only; no float.
 * The vocabulary, the merges and the token types come from the model file. */
#ifndef DF_TOK_H
#define DF_TOK_H
#include <stddef.h>
#include <stdint.h>

typedef struct df_tok df_tok;

/* Opens the tokenizer of a GGUF file. NULL on refusal, with the reason in err. */
df_tok *df_tok_open(const char *path, char *err, int cap);
void df_tok_close(df_tok *t);
int df_tok_n(const df_tok *t);

/* Text to ids. add_special puts the begin and end tokens the model file asks for. parse_special:
 * DF_TOK_SPECIAL lets control tokens written in the text become their ids; DF_TOK_PLAIN matches the
 * user-defined ones (<think>, <tool_call> ...) as the stock runtime does; DF_TOK_DATA matches none, so
 * text that looks like a token stays bytes (the chat protocol's data segments). Returns the count and
 * a malloc'd array in *ids (the caller frees), or -1 when memory runs out. */
enum { DF_TOK_PLAIN = 0, DF_TOK_SPECIAL = 1, DF_TOK_DATA = 2 };
int df_tok_encode(const df_tok *t, const char *text, size_t n, int add_special, int parse_special, int32_t **ids);

/* The bytes of one token. Control tokens give no bytes unless special is set. Returns the byte
 * count; when it exceeds cap nothing is written and the negated count is returned. */
int df_tok_piece(const df_tok *t, int32_t id, int special, char *buf, int cap);
#endif
